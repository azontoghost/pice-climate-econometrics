"""
src/python/pice_monte_carlo.py
Parallel Multi-Scenario Monte Carlo Horse Race (Scenarios A-D) comparing 7 estimators:
  1. Panel TWFE (Quadratic)
  2. Random Forest (Unconstrained ML)
  3. Unconstrained DML
  4. PICE-DML (Physics penalty, no IV)
  5. PICE-IV-DML (2SLS + Physics)
  6. PICE-Fuller-IV (Fuller-LIML k-class + Physics)
  7. PICE-I-Spline (Shape-constrained I-Splines + Fuller-LIML + Physics)

Auto-writes output/tables/monte_carlo_summary.csv AND docs/LEADERBOARD.md.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import os
for _env_k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "LOKY_MAX_CPU_COUNT",
):
    os.environ.setdefault(_env_k, "1")
from pathlib import Path
import sys
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from pice.config import load_config
from pice.dgp import SimConfig, get_scenario_config, simulate_coupled_dgp
from pice.estimator import (
    PICEEstimator,
    compute_analytical_violation_rate,
    estimate_dml_unconstrained,
    estimate_rf,
    estimate_twfe_quad,
)
from pice.scc import build_standard_evaluators, compute_scc_comparison

SCENARIOS = ["baseline", "heavy_confounding", "extreme_ood", "small_sparse"]


def _run_single_rep(task: Tuple[str, int, dict]) -> List[dict]:
    """Top-level picklable worker executing one Monte Carlo replication."""
    scen, rep, cfg_dict = task
    est_cfg = cfg_dict["pice_estimator"]
    scc_cfg = cfg_dict["scc"]

    base_cfg = SimConfig(
        n_regions=int(cfg_dict["regime"]["sim_n_regions"]),
        t_train=int(cfg_dict["regime"]["sim_t_train"]),
        t_ood=int(cfg_dict["regime"]["sim_t_ood"]),
        w_star=float(est_cfg["w_star_true"]),
        lambda_phys=float(est_cfg["lambda_phys"]),
        alpha_convexity=float(est_cfg["alpha_convexity"]),
        rho_adapt=float(cfg_dict["adaptation_decay"]["rho_adapt"]),
        kappa_decay=float(cfg_dict["adaptation_decay"]["kappa_decay"]),
    )
    sc_cfg = get_scenario_config(scen, base_cfg)
    seed = 500 + 37 * rep

    train_df, ood_df = simulate_coupled_dgp(sc_cfg, seed=seed)
    full_df = pd.concat([train_df, ood_df], axis=0).reset_index(drop=True)
    x_cols = [f"X{k}" for k in range(sc_cfg.n_controls)]
    n_sp = int(est_cfg["n_spatial_clusters"])
    n_tb = int(est_cfg["n_time_blocks"])
    t_buf = int(est_cfg["time_buffer"])

    pice_2sls = PICEEstimator(
        w_star=sc_cfg.w_star,
        discover_threshold_flag=True,
        w_star_grid_min=float(est_cfg["w_star_grid_min"]),
        w_star_grid_max=float(est_cfg["w_star_grid_max"]),
        w_star_grid_n=13,
        lambda_phys=sc_cfg.lambda_phys,
        alpha_convexity=sc_cfg.alpha_convexity,
        use_iv=True,
        basis_type="hinge",
        iv_method="2sls",
        n_spatial_clusters=n_sp,
        n_time_blocks=n_tb,
        time_buffer=t_buf,
        seed=seed,
    ).fit(train_df, x_cols)
    w_hat = pice_2sls.result_.w_star_used

    pice_fuller = PICEEstimator(
        w_star=w_hat, discover_threshold_flag=False,
        lambda_phys=sc_cfg.lambda_phys, alpha_convexity=sc_cfg.alpha_convexity,
        use_iv=True, basis_type="hinge", iv_method="fuller",
        n_spatial_clusters=n_sp, n_time_blocks=n_tb, time_buffer=t_buf, seed=seed,
    ).fit(train_df, x_cols)

    pice_ispline = PICEEstimator(
        w_star=w_hat, discover_threshold_flag=False,
        lambda_phys=sc_cfg.lambda_phys, alpha_convexity=sc_cfg.alpha_convexity,
        use_iv=True, basis_type="ispline", iv_method="fuller",
        n_spatial_clusters=n_sp, n_time_blocks=n_tb, time_buffer=t_buf, seed=seed,
    ).fit(train_df, x_cols)

    pice_dml = PICEEstimator(
        w_star=w_hat, discover_threshold_flag=False,
        lambda_phys=sc_cfg.lambda_phys, alpha_convexity=sc_cfg.alpha_convexity,
        use_iv=False, n_spatial_clusters=n_sp, n_time_blocks=n_tb, time_buffer=t_buf, seed=seed,
    ).fit(train_df, x_cols)

    p_unc_in, beta_unc = estimate_dml_unconstrained(
        train_df, train_df, x_cols, w_star=w_hat, use_iv=False,
        n_spatial_clusters=n_sp, n_time_blocks=n_tb, time_buffer=t_buf, seed=seed,
    )
    p_unc_ood, _ = estimate_dml_unconstrained(
        train_df, ood_df, x_cols, w_star=w_hat, use_iv=False,
        n_spatial_clusters=n_sp, n_time_blocks=n_tb, time_buffer=t_buf, seed=seed,
    )

    p_twfe_in, beta_twfe = estimate_twfe_quad(train_df, train_df, x_cols)
    p_twfe_ood, _ = estimate_twfe_quad(train_df, ood_df, x_cols)

    p_rf_in, rf_model, x_means = estimate_rf(train_df, train_df, x_cols, seed=seed)
    p_rf_ood, _, _ = estimate_rf(train_df, ood_df, x_cols, seed=seed)

    evaluators = build_standard_evaluators(
        cfg=sc_cfg,
        beta_twfe=beta_twfe,
        beta_dml=beta_unc,
        beta_pice_dml=pice_dml.result_.beta_hat,
        beta_pice_iv=pice_2sls.result_.beta_hat,
        beta_pice_fuller=pice_fuller.result_.beta_hat,
        beta_pice_ispline=pice_ispline.result_.beta_hat,
        w_star_discovered=w_hat,
        rf_model=rf_model,
        x_cols=x_cols,
        x_means=x_means,
    )
    scc_res = compute_scc_comparison(
        full_df, evaluators, sc_cfg,
        horizon_years=int(scc_cfg["horizon_years"]),
        discount_rate=float(scc_cfg["discount_rate"]),
        pulse_gtc=float(scc_cfg["pulse_gtc"]),
    )

    preds_map = {
        "Panel TWFE": (p_twfe_in, p_twfe_ood, compute_analytical_violation_rate(ood_df, sc_cfg.w_star, "quad", beta=beta_twfe), np.nan, np.nan),
        "Random Forest": (p_rf_in, p_rf_ood, compute_analytical_violation_rate(ood_df, sc_cfg.w_star, "rf", rf_model=rf_model, x_cols=x_cols, x_means=x_means), np.nan, np.nan),
        "Unconstrained DML": (p_unc_in, p_unc_ood, compute_analytical_violation_rate(ood_df, sc_cfg.w_star, "hinge", beta=beta_unc, w_star_model=w_hat), abs(w_hat - sc_cfg.w_star), np.nan),
        "PICE-DML": (pice_dml.predict_damage(train_df), pice_dml.predict_damage(ood_df), compute_analytical_violation_rate(ood_df, sc_cfg.w_star, "hinge", beta=pice_dml.result_.beta_hat, w_star_model=w_hat), abs(w_hat - sc_cfg.w_star), np.nan),
        "PICE-IV-DML": (pice_2sls.predict_damage(train_df), pice_2sls.predict_damage(ood_df), compute_analytical_violation_rate(ood_df, sc_cfg.w_star, "hinge", beta=pice_2sls.result_.beta_hat, w_star_model=w_hat), abs(w_hat - sc_cfg.w_star), float(pice_2sls.result_.first_stage["f_min"])),
        "PICE-Fuller-IV": (pice_fuller.predict_damage(train_df), pice_fuller.predict_damage(ood_df), compute_analytical_violation_rate(ood_df, sc_cfg.w_star, "hinge", beta=pice_fuller.result_.beta_hat, w_star_model=w_hat), abs(w_hat - sc_cfg.w_star), float(pice_fuller.result_.first_stage["f_min"])),
        "PICE-I-Spline": (pice_ispline.predict_damage(train_df), pice_ispline.predict_damage(ood_df), compute_analytical_violation_rate(ood_df, sc_cfg.w_star, "ispline", beta=pice_ispline.result_.beta_hat, w_star_model=w_hat), abs(w_hat - sc_cfg.w_star), float(pice_ispline.result_.first_stage["f_min"])),
    }

    truth_in = train_df["true_damage"].values
    truth_ood = ood_df["true_damage"].values
    rep_rows = []
    for name, (pin, pood, viol, w_err, f_min) in preds_map.items():
        rep_rows.append({
            "Scenario": scen,
            "Rep": rep,
            "Estimator": name,
            "In_Sample_RMSE": float(np.sqrt(np.mean((pin - truth_in) ** 2))),
            "OOD_RMSE": float(np.sqrt(np.mean((pood - truth_ood) ** 2))),
            "Tail_Violation_Pct": float(viol),
            "Abs_SCC_Bias_Pct": abs(float(scc_res["scc_bias_pct"][name])),
            "W_Star_Err": w_err,
            "FS_F_Min": f_min,
        })
    return rep_rows


def write_leaderboard_md(summary: pd.DataFrame, out_md: Path) -> None:
    agg = (
        summary.groupby("Estimator", as_index=False, observed=False)
        .agg(
            Mean_OOD_RMSE=("OOD_RMSE", "mean"),
            Mean_In_RMSE=("In_Sample_RMSE", "mean"),
            Mean_Tail_Viol=("Tail_Violation_Pct", "mean"),
            Mean_Abs_SCC_Bias=("Abs_SCC_Bias_Pct", "mean"),
            Median_Abs_SCC_Bias=("Median_Abs_SCC_Bias_Pct", "median"),
        )
        .sort_values(["Mean_OOD_RMSE", "Mean_Tail_Viol", "Mean_Abs_SCC_Bias"])
        .reset_index(drop=True)
    )
    lines = [
        "# Open Climate-Damage Estimator Leaderboard (PICE 2.0)",
        "",
        "Averaged across all 4 stress-test regimes (`baseline`, `heavy_confounding`, `extreme_ood`, `small_sparse`).",
        "Lower is better on every metric.",
        "",
        "| Rank | Estimator | Mean OOD RMSE | Mean In-Sample RMSE | Analytical Tail Viol. (%) | Mean \\|SCC Bias\\| (%) | Median \\|SCC Bias\\| (%) |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for rank, row in agg.iterrows():
        lines.append(
            f"| {rank + 1} | **{row['Estimator']}** | {row['Mean_OOD_RMSE']:.3f} | "
            f"{row['Mean_In_RMSE']:.3f} | {row['Mean_Tail_Viol']:.2f}% | {row['Mean_Abs_SCC_Bias']:.1f}% | {row['Median_Abs_SCC_Bias']:.1f}% |"
        )
    lines.extend([
        "",
        "## Submitting New Estimators",
        "Add an estimator wrapper implementing `fit(train_df, x_cols)` and `predict_damage(ood_df)` "
        "in `src/python/pice_monte_carlo.py` and run `python src/python/pice_monte_carlo.py --reps 10 --workers 4`.",
    ])
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_monte_carlo(
    n_reps: int = 6,
    scenarios: List[str] | None = None,
    config_path: str = "config/params.json",
    out_csv: str | None = None,
    workers: int = 4,
) -> pd.DataFrame:
    cfg_dict = load_config(config_path)
    scenarios = scenarios or SCENARIOS
    tasks = [(scen, rep, cfg_dict) for scen in scenarios for rep in range(n_reps)]

    all_rows: List[dict] = []
    use_workers = max(1, min(workers, len(tasks)))
    n_total = len(tasks)
    if use_workers > 1:
        try:
            with ProcessPoolExecutor(max_workers=use_workers) as pool:
                for idx, rep_rows in enumerate(pool.map(_run_single_rep, tasks), start=1):
                    all_rows.extend(rep_rows)
                    if idx % 10 == 0 or idx == n_total:
                        print(f"[MC] Completed {idx}/{n_total} tasks", flush=True)
        except (PermissionError, OSError):
            all_rows = []
            for idx, t in enumerate(tasks, start=1):
                all_rows.extend(_run_single_rep(t))
                if idx % 10 == 0 or idx == n_total:
                    print(f"[MC] Completed {idx}/{n_total} tasks", flush=True)
    else:
        for idx, t in enumerate(tasks, start=1):
            all_rows.extend(_run_single_rep(t))
            if idx % 10 == 0 or idx == n_total:
                print(f"[MC] Completed {idx}/{n_total} tasks", flush=True)

    raw_df = pd.DataFrame(all_rows)
    est_order = [
        "Panel TWFE", "Random Forest", "Unconstrained DML",
        "PICE-DML", "PICE-IV-DML", "PICE-Fuller-IV", "PICE-I-Spline",
    ]
    summary = (
        raw_df.groupby(["Scenario", "Estimator"], as_index=False)
        .agg(
            In_Sample_RMSE=("In_Sample_RMSE", "mean"),
            OOD_RMSE=("OOD_RMSE", "mean"),
            Median_OOD_RMSE=("OOD_RMSE", "median"),
            Tail_Violation_Pct=("Tail_Violation_Pct", "mean"),
            Abs_SCC_Bias_Pct=("Abs_SCC_Bias_Pct", "mean"),
            Median_Abs_SCC_Bias_Pct=("Abs_SCC_Bias_Pct", "median"),
            IQR_Abs_SCC_Bias_Pct=("Abs_SCC_Bias_Pct", lambda s: float(np.percentile(s, 75) - np.percentile(s, 25))),
            Mean_W_Star_Err=("W_Star_Err", "mean"),
            Mean_FS_F_Min=("FS_F_Min", "mean"),
        )
    )
    summary["Scenario"] = pd.Categorical(summary["Scenario"], categories=scenarios, ordered=True)
    summary["Estimator"] = pd.Categorical(summary["Estimator"], categories=est_order, ordered=True)
    summary = summary.sort_values(["Scenario", "Estimator"]).reset_index(drop=True)

    out_path = Path(out_csv or cfg_dict["paths"]["mc_summary_csv"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_path, index=False, float_format="%.4f")

    repo_root = Path(__file__).resolve().parents[2]
    write_leaderboard_md(summary, repo_root / "docs" / "LEADERBOARD.md")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run parallel multi-scenario PICE 2.0 Monte Carlo horse race.")
    parser.add_argument("--reps", type=int, default=6)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--scenarios", nargs="+", default=SCENARIOS)
    parser.add_argument("--config", default="config/params.json")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    print(f"Running Parallel PICE 2.0 Monte Carlo ({args.reps} reps x {len(args.scenarios)} scenarios, workers={args.workers})...")
    res = run_monte_carlo(
        n_reps=args.reps,
        scenarios=args.scenarios,
        config_path=args.config,
        out_csv=args.out,
        workers=args.workers,
    )
    print("\n=== Monte Carlo Horse Race Summary ===")
    print(res.to_string(index=False))
