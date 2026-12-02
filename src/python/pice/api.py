"""
User-facing Formula API (`pice.fit(...)`) and `PICEFit` object for PICE 2.0.

Example:
    fit_res = pice.fit(
        "Y ~ climate(W) * adapt(A) | region + time | X0..X7",
        iv="iv_shift_share",
        mu="mu_clim",
        data=train_df,
    )
    print(fit_res.summary())
"""

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from .dgp import SimConfig
from .estimator import PICEEstimator, twoway_demean
from .scc import build_standard_evaluators, compute_scc_comparison


def _expand_var_list(expr: str, columns: List[str]) -> List[str]:
    """Expand 'X0..X7' or 'X0 + X1' or comma-separated control specs."""
    expr = expr.strip()
    if not expr:
        return []
    tokens = [t.strip() for t in re.split(r"[+,]", expr) if t.strip()]
    out: List[str] = []
    for tok in tokens:
        m = re.match(r"^([A-Za-z_]+)(\d+)\.\.\1(\d+)$", tok)
        if m:
            prefix, start, end = m.group(1), int(m.group(2)), int(m.group(3))
            for i in range(start, end + 1):
                col = f"{prefix}{i}"
                if col in columns:
                    out.append(col)
        elif tok in columns:
            out.append(tok)
        else:
            raise KeyError(f"Control variable '{tok}' not found in DataFrame columns.")
    return out


def parse_pice_formula(formula: str, columns: List[str]) -> Dict[str, object]:
    """
    Parse formula string of form:
      'Y ~ climate(W) * adapt(A) | region + time | X0..X7'
    Controls block (`| X0..X7`) is optional.
    """
    if "~" not in formula:
        raise ValueError(f"Invalid PICE formula '{formula}': missing '~'.")
    lhs, rhs = [s.strip() for s in formula.split("~", 1)]
    parts = [p.strip() for p in rhs.split("|")]
    treat_part = parts[0]

    m_clim = re.search(r"climate\(\s*([A-Za-z0-9_]+)\s*\)", treat_part)
    m_adapt = re.search(r"adapt\(\s*([A-Za-z0-9_]+)\s*\)", treat_part)
    if not m_clim or not m_adapt:
        raise ValueError(f"Formula treatment block '{treat_part}' must specify climate(W) and adapt(A).")

    fe_part = parts[1] if len(parts) >= 2 else "region + time"
    fe_tokens = [t.strip() for t in re.split(r"[+,]", fe_part) if t.strip()]
    if len(fe_tokens) != 2:
        raise ValueError(f"Fixed effects block '{fe_part}' must name exactly 2 variables (region + time).")

    ctrl_part = parts[2] if len(parts) >= 3 else ""
    x_cols = _expand_var_list(ctrl_part, columns)

    return {
        "y_col": lhs,
        "w_col": m_clim.group(1),
        "a_col": m_adapt.group(1),
        "id_col": fe_tokens[0],
        "time_col": fe_tokens[1],
        "x_cols": x_cols,
    }


@dataclass
class PICEFit:
    estimator: PICEEstimator
    train_df: pd.DataFrame
    spec: Dict[str, object]

    @property
    def beta_hat(self) -> np.ndarray:
        return self.estimator.result_.beta_hat

    @property
    def w_star(self) -> float:
        return self.estimator.result_.w_star_used

    def predict_damage(self, df: pd.DataFrame) -> np.ndarray:
        work = df.rename(columns={
            self.spec["w_col"]: "W",
            self.spec["a_col"]: "A",
        })
        return self.estimator.predict_damage(work)

    def marginal_effect(self, w: np.ndarray, a: np.ndarray) -> np.ndarray:
        return self.estimator.marginal_effect(np.asarray(w, dtype=float), np.asarray(a, dtype=float))

    def scc(self, pulse: float = 1.0, discount_rate: float = 0.025, horizon_years: int = 100) -> Dict[str, object]:
        cfg = SimConfig()
        evals = build_standard_evaluators(
            cfg=cfg,
            beta_pice_iv=self.beta_hat if self.estimator.basis_type == "hinge" else None,
            beta_pice_ispline=self.beta_hat if self.estimator.basis_type == "ispline" else None,
            w_star_discovered=self.w_star,
        )
        return compute_scc_comparison(
            self.train_df, evals, cfg,
            horizon_years=horizon_years, discount_rate=discount_rate, pulse_gtc=pulse,
        )

    def summary(self) -> str:
        res = self.estimator.result_
        names = (
            ["W", "W x A", "Hinge2", "Hinge2 x A"]
            if res.basis_type == "hinge"
            else ["W", "W x A", "ISpline1", "ISpline2"]
        )
        lines = [
            "=== PICE 2.0 Estimation Summary ===",
            f"Basis: {res.basis_type} | IV: {res.iv_method if res.use_iv else 'None'} | Nuisance: {res.nuisance_method}",
            f"Observations: {len(self.train_df):,} | Discovered W*: {res.w_star_used:.3f} | Constraint Active: {res.constraint_active}",
        ]
        if res.use_iv:
            lines.append(f"First-Stage F_min: {res.first_stage['f_min']:.2f} (F_W={res.first_stage['f_W']:.1f}, F_hinge2={res.first_stage['f_hinge2']:.1f})")
        lines.append("-" * 50)
        for nm, b_p, b_u in zip(names, res.beta_hat, res.beta_unconstrained):
            lines.append(f"  {nm:<12s} | PICE = {b_p:9.4f} | Unconstrained = {b_u:9.4f}")
        return "\n".join(lines)

    def to_latex(self) -> str:
        res = self.estimator.result_
        names = ["$W$", "$W \\times A$", "$\\max(0, W-W^*)^2$", "$\\max(0, W-W^*)^2 \\times A$"]
        rows = [f"{n} & {b:.4f} \\\\" for n, b in zip(names, res.beta_hat)]
        return "\n".join([r"\begin{tabular}{lc}\toprule", r"Term & Estimate \\\midrule", *rows, r"\bottomrule\end{tabular}"])

    def plot_damage(self, out_path: str | Path) -> str:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        w_grid = np.linspace(0.0, 4.2, 150)
        a_med = float(self.train_df["A"].median())
        df_grid = pd.DataFrame({"W": w_grid, "A": np.full_like(w_grid, a_med)})
        dmg = self.estimator.predict_damage(df_grid)

        fig, ax = plt.subplots(figsize=(6.5, 4.2), dpi=160)
        ax.plot(w_grid, dmg, color="#0284c7", lw=2.4, label=f"PICE ({self.estimator.basis_type})")
        ax.axvline(self.w_star, color="#444444", ls="--", lw=1.2, label=f"W* = {self.w_star:.2f}")
        ax.set_xlabel("Climate Anomaly W")
        ax.set_ylabel("Predicted Causal Damage")
        ax.set_title("PICE 2.0 Estimated Damage Curve")
        ax.legend()
        fig.tight_layout()
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=160)
        plt.close(fig)
        return str(out_path)


def fit(
    formula: str,
    data: pd.DataFrame,
    iv: Optional[str] = None,
    mu: Optional[str] = None,
    basis: str = "hinge",
    iv_method: str = "fuller",
    nuisance: str = "hgb",
    w_star: Optional[float] = 1.8,
    discover_w_star: bool = True,
    lambda_phys: float = 2.5,
    alpha_convexity: float = 1.0,
    seed: int = 42,
) -> PICEFit:
    """High-level formula API for PICE 2.0."""
    spec = parse_pice_formula(formula, list(data.columns))
    work = pd.DataFrame({
        "region": data[spec["id_col"]].values,
        "time": data[spec["time_col"]].values,
        "Y": data[spec["y_col"]].values,
        "W": data[spec["w_col"]].values,
        "A": data[spec["a_col"]].values,
    })
    if "lat" in data.columns and "lon" in data.columns:
        work["lat"] = data["lat"].values
        work["lon"] = data["lon"].values
    else:
        work["lat"] = 0.0
        work["lon"] = 0.0
    if "spatial_cluster" in data.columns:
        work["spatial_cluster"] = data["spatial_cluster"].values

    for c in spec["x_cols"]:
        work[c] = data[c].values
    if iv is not None:
        work["iv_shift_share"] = data[iv].values
    if mu is not None:
        work["mu_clim"] = data[mu].values

    est = PICEEstimator(
        w_star=w_star,
        discover_threshold_flag=discover_w_star,
        lambda_phys=lambda_phys,
        alpha_convexity=alpha_convexity,
        use_iv=(iv is not None),
        basis_type=basis,
        iv_method=iv_method,
        nuisance_method=nuisance,
        seed=seed,
    ).fit(work, spec["x_cols"])

    return PICEFit(estimator=est, train_df=work, spec=spec)
