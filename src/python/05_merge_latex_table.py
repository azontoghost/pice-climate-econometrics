"""
src/python/05_merge_latex_table.py
Merges Stata's TWFE benchmark CSV, R's PICE-IV-DML Conley ST-HAC + Boundary-Bootstrap CSV,
and Python's diagnostics JSON into a unified publication-ready booktabs LaTeX table.
"""

import argparse
from pathlib import Path
import sys
from typing import Dict, Tuple
import numpy as np
import pandas as pd
from scipy.stats import norm

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from pice.config import load_config
from pice.io_handoff import load_json


ROW_SPEC = [
    ("W", r"Local Climate Anomaly ($W_{it}$)"),
    ("W_x_A", r"$W_{it} \times$ Adaptation Stock ($A_{it}$)"),
    ("W2", r"Quadratic Climate ($W_{it}^2$)"),
    ("W2_x_A", r"$W_{it}^2 \times A_{it}$"),
    ("Hinge2", r"Post-Tipping Convexity ($\max(0, W_{it}-\hat{W}^*)^2$)"),
    ("Hinge2_x_A", r"Post-Tipping $\times A_{it}$"),
]

STATA_TO_CANONICAL = {
    "W": "W",
    "W_A": "W_x_A",
    "W2": "W2",
    "W2_A": "W2_x_A",
    "hinge2": "Hinge2",
    "hinge2A": "Hinge2_x_A",
}


def _stars_from_t(t_stat: float) -> str:
    p_val = 2.0 * (1.0 - norm.cdf(abs(t_stat)))
    if p_val < 0.01:
        return "***"
    if p_val < 0.05:
        return "**"
    if p_val < 0.10:
        return "*"
    return ""


def parse_stata_esttab_csv(csv_path: str) -> Tuple[Dict[str, Dict[str, Tuple[str, str]]], Dict[str, list]]:
    raw = pd.read_csv(csv_path, dtype=str).fillna("")
    raw = raw.apply(lambda col: col.str.replace('"', "", regex=False).str.strip())

    model_cols = list(raw.columns[1:5])
    coefs: Dict[str, Dict[str, Tuple[str, str]]] = {k: {} for k, _ in ROW_SPEC}
    stats: Dict[str, list] = {}

    i = 0
    while i < len(raw):
        label = raw.iloc[i, 0]
        if label in STATA_TO_CANONICAL:
            canon = STATA_TO_CANONICAL[label]
            se_row = raw.iloc[i + 1] if i + 1 < len(raw) else None
            for m_idx, col in enumerate(model_cols):
                b_str = raw.iloc[i][col]
                s_str = se_row[col] if se_row is not None else ""
                if b_str:
                    s_clean = s_str if s_str.startswith("(") else f"({s_str})"
                    coefs[canon][f"m{m_idx + 1}"] = (b_str, s_clean)
            i += 2
        else:
            if label in {"N", "rmse_in", "rmse_ood"}:
                stats[label] = [raw.iloc[i][col] for col in model_cols]
            i += 1
    return coefs, stats


def parse_r_conley_csv(csv_path: str) -> Dict[str, Tuple[str, str, str]]:
    df = pd.read_csv(csv_path)
    out: Dict[str, Tuple[str, str, str]] = {}
    for _, row in df.iterrows():
        param = str(row["Parameter"]).strip()
        est = float(row["Estimate"])
        se = float(row["Conley_SE"])
        t_stat = float(row["t_stat"])
        b_lo = float(row["Boot_CI_Low"]) if "Boot_CI_Low" in row else float(row["CI_95_Low"])
        b_hi = float(row["Boot_CI_High"]) if "Boot_CI_High" in row else float(row["CI_95_High"])
        out[param] = (
            f"{est:.3f}{_stars_from_t(t_stat)}",
            f"({se:.3f})",
            f"[{b_lo:.3f}, {b_hi:.3f}]",
        )
    return out


def build_unified_latex(
    stata_csv: str,
    r_csv: str,
    diag_json: str,
    out_tex: str,
    cfg: dict,
) -> str:
    stata_coefs, stata_stats = parse_stata_esttab_csv(stata_csv)
    pice_coefs = parse_r_conley_csv(r_csv)
    diag = load_json(diag_json)

    m_twfe = diag["metrics"]["Panel TWFE"]
    m_hinge = diag["metrics"]["Hinged TWFE"]
    m_pice = diag["metrics"]["PICE-IV-DML"]
    w_star_hat = diag["w_star_discovered"]
    f_min = diag["first_stage_f"]["f_min"]
    cutoff_km = cfg["conley_inference"]["dist_cutoff_km"]
    max_lag = cfg["conley_inference"]["max_lag"]

    lines = [
        r"\begin{table}[htbp]\centering",
        r"\def\sym#1{\ifmmode^{#1}\else\(^{#1}\)\fi}",
        r"\caption{Climate Damage Estimates: Benchmark TWFE vs. Physics-Informed Causal Econometrics (PICE 2.0)}",
        r"\label{tab:pice_main}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l*{5}{c}}",
        r"\toprule",
        r" & (1) & (2) & (3) & (4) & (5) \\",
        r" & Quadratic TWFE & Quadratic + Controls & Heterogeneous Quad. & Hinged TWFE & \textbf{PICE-IV-DML} \\",
        r"\midrule",
    ]

    for canon, display_label in ROW_SPEC:
        b_cells, se_cells, ci_cells = [], [], []
        for m in ["m1", "m2", "m3", "m4"]:
            b_val, se_val = stata_coefs.get(canon, {}).get(m, ("", ""))
            b_cells.append(b_val)
            se_cells.append(se_val)
            ci_cells.append("")

        p_b, p_se, p_ci = pice_coefs.get(canon, ("", "", ""))
        b_cells.append(p_b)
        se_cells.append(p_se)
        ci_cells.append(p_ci)

        lines.append(f"{display_label} & " + " & ".join(b_cells) + r" \\")
        lines.append(" & " + " & ".join(se_cells) + r" \\")
        if p_ci:
            lines.append(r"{\footnotesize\itshape Wild-bootstrap 95\% CI} & " + " & ".join(ci_cells) + r" \\[0.4em]")
        else:
            lines.append(r" &  &  &  &  &  \\[0.2em]")

    n_vals = stata_stats.get("N", ["---"] * 4) + [f"{diag['n_train_obs']:,}"]
    in_vals = stata_stats.get("rmse_in", ["---"] * 4) + [f"{m_pice['in_rmse']:.3f}"]
    ood_vals = stata_stats.get("rmse_ood", ["---"] * 4) + [f"{m_pice['ood_rmse']:.3f}"]

    lines.extend([
        r"\midrule",
        "Observations & " + " & ".join(n_vals) + r" \\",
        "In-sample damage RMSE & " + " & ".join(in_vals) + r" \\",
        "Out-of-sample damage RMSE & " + " & ".join(ood_vals) + r" \\",
        rf"Discovered tipping threshold $\hat{{W}}^*$ ($^\circ$C) & --- & --- & --- & {w_star_hat:.2f} & {w_star_hat:.2f} \\",
        rf"Minimum first-stage $F$-statistic & --- & --- & --- & --- & {f_min:.1f} \\",
        rf"Post-tipping slope violation (\%) & --- & {m_twfe['tail_viol_pct']:.1f}\% & --- & {m_hinge['tail_viol_pct']:.1f}\% & {m_pice['tail_viol_pct']:.1f}\% \\",
        rf"100-year SCC bias (\%) & --- & {m_twfe['scc_bias_pct']:+.1f}\% & --- & {m_hinge['scc_bias_pct']:+.1f}\% & {m_pice['scc_bias_pct']:+.1f}\% \\",
        r"Region \& year fixed effects & Yes & Yes & Yes & Yes & DML-orthogonalized \\",
        r"Nonlinear confounding ($g_0(\mathbf{X})$) & No & No & No & No & Yes \\",
        r"Physical shift-share IV & No & No & No & No & Yes \\",
        r"Thermodynamic monotonicity penalty & No & No & No & No & Yes \\",
        r"Standard errors & Region-clustered & Region-clustered & Region-clustered & Region-clustered & Conley spatial--temporal HAC \\",
        r"\bottomrule",
        r"\end{tabular}}",
        r"\begin{minipage}{\textwidth}\vspace{0.4em}\footnotesize",
        rf"\textit{{Notes:}} Columns (1)--(4) report benchmark two-way fixed-effects regressions with region-clustered standard errors. "
        rf"Column (5) reports PICE-IV-DML estimates (discovered tipping threshold $\hat{{W}}^* = {w_star_hat:.2f}^\circ\text{{C}}$) with Conley spatial--temporal HAC standard errors "
        rf"({cutoff_km}\,km spatial Bartlett cutoff, {max_lag}-year Newey--West lag) and boundary-valid Rademacher cluster-bootstrap 95\% confidence intervals in brackets. "
        r"$^{*}p<0.10$, $^{**}p<0.05$, $^{***}p<0.01$.",
        r"\end{minipage}",
        r"\end{table}",
    ])

    tex_str = "\n".join(lines) + "\n"
    Path(out_tex).parent.mkdir(parents=True, exist_ok=True)
    Path(out_tex).write_text(tex_str, encoding="utf-8")
    return tex_str


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge Stata TWFE + R Conley + Python diagnostics into LaTeX.")
    parser.add_argument("--config", default="config/params.json")
    args = parser.parse_args()

    cfg = load_config(args.config)
    paths = cfg["paths"]
    build_unified_latex(
        stata_csv=paths["stata_twfe_csv"],
        r_csv=paths["r_conley_csv"],
        diag_json=paths["diagnostics_json"],
        out_tex=paths["final_latex_tex"],
        cfg=cfg,
    )
    print(f"[05_merge_latex_table] Written unified booktabs table -> {paths['final_latex_tex']}")


if __name__ == "__main__":
    main()
