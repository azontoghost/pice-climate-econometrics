"""
src/python/02_estimate_pice.py
Stage 2: Fits PICE-IV-DML (2SLS + Fuller-LIML + I-Spline), PICE-DML, Unconstrained DML,
Panel TWFE, Hinged TWFE, and Random Forest; runs empirical falsification battery; computes
100-year SCC impulse responses; validates schema contracts; and writes cross-language handoffs.
"""

import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from pice.config import load_config
from pice.dgp import SimConfig
from pice.estimator import (
    PICEEstimator,
    compute_analytical_violation_rate,
    estimate_dml_unconstrained,
    estimate_rf,
    estimate_twfe_hinge,
    estimate_twfe_quad,
)
from pice.falsification import run_falsification_battery
from pice.io_handoff import load_handoff, save_handoff, save_json
from pice.scc import build_standard_evaluators, compute_scc_comparison
from pice.schema import validate_beta_schema, validate_panel_schema, validate_residuals_schema


def main() -> None:
    parser = argparse.ArgumentParser(description="Estimate PICE 2.0 and export cross-language handoffs.")
    parser.add_argument("--config", default="config/params.json")
    parser.add_argument("--panel", default=None)
    parser.add_argument("--out-resid", default=None)
    parser.add_argument("--out-beta", default=None)
    parser.add_argument("--out-diag", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    paths = cfg["paths"]
    est_cfg = cfg["pice_estimator"]
    ebm_cfg = cfg["physics_ebm"]
    adp_cfg = cfg["adaptation_decay"]
    scc_cfg = cfg["scc"]

    panel_path = args.panel or paths["panel_base"]
    resid_base = args.out_resid or paths["residuals_base"]
    beta_base = args.out_beta or paths["beta_base"]
    diag_path = args.out_diag or paths["diagnostics_json"]

    df = load_handoff(panel_path)
    validate_panel_schema(df, w_star=float(est_cfg["w_star_true"]))

    train_df = df[df["is_train"] == 1].copy().reset_index(drop=True)
    ood_df = df[df["is_train"] == 0].copy().reset_index(drop=True)
    x_cols = sorted([c for c in df.columns if c.startswith("X") and c[1:].isdigit()], key=lambda s: int(s[1:]))

    sim_cfg = SimConfig(
        n_regions=int(df["region"].nunique()),
        t_train=int(train_df["time"].nunique()),
        t_ood=int(ood_df["time"].nunique()),
        n_controls=len(x_cols),
        w_star=float(est_cfg["w_star_true"]),
        lambda_phys=float(est_cfg["lambda_phys"]),
        alpha_convexity=float(est_cfg["alpha_convexity"]),
        rho_adapt=float(adp_cfg["rho_adapt"]),
        kappa_decay=float(adp_cfg["kappa_decay"]),
        c_surface=float(ebm_cfg["c_surface"]),
        c_deep=float(ebm_cfg["c_deep"]),
        lam_feedback=float(ebm_cfg["lam_feedback"]),
        gamma_exchange=float(ebm_cfg["gamma_exchange"]),
        m0_co2=float(ebm_cfg["m0_co2"]),
        eta_forcing=float(ebm_cfg["eta_forcing"]),
        delta0_sink=float(ebm_cfg["delta0_sink"]),
        kappa_sink=float(ebm_cfg["kappa_sink"]),
        phi_airborne=float(ebm_cfg["phi_airborne"]),
    )

    n_sp = int(est_cfg["n_spatial_clusters"])
    n_tb = int(est_cfg["n_time_blocks"])
    t_buf = int(est_cfg["time_buffer"])

    # 1. Proposed PICE-IV-DML (2SLS for exact R Conley sandwich parity + unknown W* discovery)
    pice_iv = PICEEstimator(
        w_star=float(est_cfg["w_star_true"]),
        discover_threshold_flag=bool(est_cfg["discover_w_star"]),
        w_star_grid_min=float(est_cfg["w_star_grid_min"]),
        w_star_grid_max=float(est_cfg["w_star_grid_max"]),
        w_star_grid_n=int(est_cfg["w_star_grid_n"]),
        lambda_phys=float(est_cfg["lambda_phys"]),
        alpha_convexity=float(est_cfg["alpha_convexity"]),
        use_iv=True,
        basis_type="hinge",
        iv_method="2sls",
        n_spatial_clusters=n_sp,
        n_time_blocks=n_tb,
        time_buffer=t_buf,
        seed=42,
    ).fit(train_df, x_cols)

    res_iv = pice_iv.result_
    w_star_hat = res_iv.w_star_used

    # 2. PICE-Fuller-IV (Fuller-LIML k-class) & PICE-I-Spline
    pice_fuller = PICEEstimator(
        w_star=w_star_hat, discover_threshold_flag=False,
        lambda_phys=float(est_cfg["lambda_phys"]), alpha_convexity=float(est_cfg["alpha_convexity"]),
        use_iv=True, basis_type="hinge", iv_method="fuller",
        n_spatial_clusters=n_sp, n_time_blocks=n_tb, time_buffer=t_buf, seed=42,
    ).fit(train_df, x_cols)

    pice_ispline = PICEEstimator(
        w_star=w_star_hat, discover_threshold_flag=False,
        lambda_phys=float(est_cfg["lambda_phys"]), alpha_convexity=float(est_cfg["alpha_convexity"]),
        use_iv=True, basis_type="ispline", iv_method="fuller",
        n_spatial_clusters=n_sp, n_time_blocks=n_tb, time_buffer=t_buf, seed=42,
    ).fit(train_df, x_cols)

    # 3. Ablation & Benchmarks
    pice_dml = PICEEstimator(
        w_star=w_star_hat, discover_threshold_flag=False,
        lambda_phys=float(est_cfg["lambda_phys"]), alpha_convexity=float(est_cfg["alpha_convexity"]),
        use_iv=False, n_spatial_clusters=n_sp, n_time_blocks=n_tb, time_buffer=t_buf, seed=42,
    ).fit(train_df, x_cols)

    pred_unc_dml_in, beta_unc_dml = estimate_dml_unconstrained(
        train_df, train_df, x_cols, w_star=w_star_hat, use_iv=False,
        n_spatial_clusters=n_sp, n_time_blocks=n_tb, time_buffer=t_buf, seed=42,
    )
    pred_unc_dml_ood, _ = estimate_dml_unconstrained(
        train_df, ood_df, x_cols, w_star=w_star_hat, use_iv=False,
        n_spatial_clusters=n_sp, n_time_blocks=n_tb, time_buffer=t_buf, seed=42,
    )

    pred_twfe_in, beta_twfe = estimate_twfe_quad(train_df, train_df, x_cols)
    pred_twfe_ood, _ = estimate_twfe_quad(train_df, ood_df, x_cols)

    pred_hinge_in, beta_hinge = estimate_twfe_hinge(train_df, train_df, x_cols, w_star=w_star_hat)
    pred_hinge_ood, _ = estimate_twfe_hinge(train_df, ood_df, x_cols, w_star=w_star_hat)

    pred_rf_in, rf_model, x_means = estimate_rf(train_df, train_df, x_cols, seed=42)
    pred_rf_ood, _, _ = estimate_rf(train_df, ood_df, x_cols, seed=42)

    y_true_in = train_df["true_damage"].values if "true_damage" in train_df else None
    y_true_ood = ood_df["true_damage"].values if "true_damage" in ood_df else None

    def _rmse(pred: np.ndarray, truth: np.ndarray | None) -> float | None:
        return None if truth is None else float(np.sqrt(np.mean((pred - truth) ** 2)))

    w_true = float(est_cfg["w_star_true"])
    metrics = {
        "Panel TWFE": {
            "in_rmse": _rmse(pred_twfe_in, y_true_in),
            "ood_rmse": _rmse(pred_twfe_ood, y_true_ood),
            "tail_viol_pct": compute_analytical_violation_rate(ood_df, w_true, "quad", beta=beta_twfe),
        },
        "Hinged TWFE": {
            "in_rmse": _rmse(pred_hinge_in, y_true_in),
            "ood_rmse": _rmse(pred_hinge_ood, y_true_ood),
            "tail_viol_pct": compute_analytical_violation_rate(ood_df, w_true, "hinge", beta=beta_hinge, w_star_model=w_star_hat),
        },
        "Random Forest": {
            "in_rmse": _rmse(pred_rf_in, y_true_in),
            "ood_rmse": _rmse(pred_rf_ood, y_true_ood),
            "tail_viol_pct": compute_analytical_violation_rate(ood_df, w_true, "rf", rf_model=rf_model, x_cols=x_cols, x_means=x_means),
        },
        "Unconstrained DML": {
            "in_rmse": _rmse(pred_unc_dml_in, y_true_in),
            "ood_rmse": _rmse(pred_unc_dml_ood, y_true_ood),
            "tail_viol_pct": compute_analytical_violation_rate(ood_df, w_true, "hinge", beta=beta_unc_dml, w_star_model=w_star_hat),
        },
        "PICE-DML": {
            "in_rmse": _rmse(pice_dml.predict_damage(train_df), y_true_in),
            "ood_rmse": _rmse(pice_dml.predict_damage(ood_df), y_true_ood),
            "tail_viol_pct": compute_analytical_violation_rate(ood_df, w_true, "hinge", beta=pice_dml.result_.beta_hat, w_star_model=w_star_hat),
        },
        "PICE-IV-DML": {
            "in_rmse": _rmse(pice_iv.predict_damage(train_df), y_true_in),
            "ood_rmse": _rmse(pice_iv.predict_damage(ood_df), y_true_ood),
            "tail_viol_pct": compute_analytical_violation_rate(ood_df, w_true, "hinge", beta=res_iv.beta_hat, w_star_model=w_star_hat),
        },
        "PICE-Fuller-IV": {
            "in_rmse": _rmse(pice_fuller.predict_damage(train_df), y_true_in),
            "ood_rmse": _rmse(pice_fuller.predict_damage(ood_df), y_true_ood),
            "tail_viol_pct": compute_analytical_violation_rate(ood_df, w_true, "hinge", beta=pice_fuller.result_.beta_hat, w_star_model=w_star_hat),
        },
        "PICE-I-Spline": {
            "in_rmse": _rmse(pice_ispline.predict_damage(train_df), y_true_in),
            "ood_rmse": _rmse(pice_ispline.predict_damage(ood_df), y_true_ood),
            "tail_viol_pct": compute_analytical_violation_rate(ood_df, w_true, "ispline", beta=pice_ispline.result_.beta_hat, w_star_model=w_star_hat),
        },
    }

    # 4. 100-Year Coupled SCC Impulse-Response Comparison
    evaluators = build_standard_evaluators(
        cfg=sim_cfg,
        beta_twfe=beta_twfe,
        beta_twfe_hinge=beta_hinge,
        beta_dml=beta_unc_dml,
        beta_pice_dml=pice_dml.result_.beta_hat,
        beta_pice_iv=res_iv.beta_hat,
        beta_pice_fuller=pice_fuller.result_.beta_hat,
        beta_pice_ispline=pice_ispline.result_.beta_hat,
        w_star_discovered=w_star_hat,
        rf_model=rf_model,
        x_cols=x_cols,
        x_means=x_means,
    )
    scc_res = compute_scc_comparison(
        panel_df=df,
        evaluators=evaluators,
        cfg=sim_cfg,
        horizon_years=int(scc_cfg["horizon_years"]),
        discount_rate=float(scc_cfg["discount_rate"]),
        pulse_gtc=float(scc_cfg["pulse_gtc"]),
    )
    for m_name, bias_val in scc_res["scc_bias_pct"].items():
        if m_name in metrics:
            metrics[m_name]["scc_usd_tco2"] = float(scc_res["scc_values"][m_name])
            metrics[m_name]["scc_bias_pct"] = float(bias_val)

    # 5. Empirical Falsification & Placebo Battery
    falsif = run_falsification_battery(train_df, x_cols, w_star_hat, res_iv.beta_hat)

    # 6. Export Validated Residuals & Beta Handoffs
    resid_df = pd.DataFrame({
        "region": train_df["region"].astype(np.int32),
        "time": train_df["time"].astype(np.int32),
        "lat": train_df["lat"].astype(np.float64),
        "lon": train_df["lon"].astype(np.float64),
        "y_res": res_iv.y_res.astype(np.float64),
        "d_res_0": res_iv.d_res[:, 0].astype(np.float64),
        "d_res_1": res_iv.d_res[:, 1].astype(np.float64),
        "d_res_2": res_iv.d_res[:, 2].astype(np.float64),
        "d_res_3": res_iv.d_res[:, 3].astype(np.float64),
        "z_res_0": res_iv.z_res[:, 0].astype(np.float64),
        "z_res_1": res_iv.z_res[:, 1].astype(np.float64),
        "z_res_2": res_iv.z_res[:, 2].astype(np.float64),
        "z_res_3": res_iv.z_res[:, 3].astype(np.float64),
    }).sort_values(["region", "time"]).reset_index(drop=True)
    validate_residuals_schema(resid_df)
    save_handoff(resid_df, resid_base, write_dta=False)

    param_names = ["W", "W_x_A", "Hinge2", "Hinge2_x_A"]
    beta_df = pd.DataFrame({
        "param_name": param_names,
        "beta_pice": res_iv.beta_hat.astype(np.float64),
        "beta_2sls": res_iv.beta_unconstrained.astype(np.float64),
        "beta_fuller": pice_fuller.result_.beta_hat.astype(np.float64),
        "beta_ispline": pice_ispline.result_.beta_hat.astype(np.float64),
        "beta_pice_dml": pice_dml.result_.beta_hat.astype(np.float64),
        "beta_unc_dml": beta_unc_dml.astype(np.float64),
        "w_star_used": np.full(4, w_star_hat, dtype=np.float64),
    })
    validate_beta_schema(beta_df)
    save_handoff(beta_df, beta_base, write_dta=False)

    diag_payload = {
        "n_train_obs": int(len(train_df)),
        "n_ood_obs": int(len(ood_df)),
        "n_regions": int(df["region"].nunique()),
        "w_star_true": w_true,
        "w_star_discovered": float(w_star_hat),
        "constraint_active": bool(res_iv.constraint_active),
        "threshold_test": res_iv.threshold_test,
        "first_stage_f": res_iv.first_stage,
        "falsification": falsif,
        "betas": {
            "param_names": param_names,
            "pice_iv_dml": res_iv.beta_hat.tolist(),
            "pice_fuller_iv": pice_fuller.result_.beta_hat.tolist(),
            "pice_ispline": pice_ispline.result_.beta_hat.tolist(),
            "unconstrained_iv_dml": res_iv.beta_unconstrained.tolist(),
            "pice_dml": pice_dml.result_.beta_hat.tolist(),
            "unconstrained_dml": beta_unc_dml.tolist(),
            "twfe_quad": beta_twfe.tolist(),
            "twfe_hinge": beta_hinge.tolist(),
        },
        "metrics": metrics,
        "scc": scc_res,
    }
    save_json(diag_payload, diag_path)

    print(f"[02_estimate_pice] Discovered W* = {w_star_hat:.3f} (Hansen sup-Wald = {res_iv.threshold_test['sup_wald']:.2f}, p = {res_iv.threshold_test['p_value']:.4f})")
    print(f"[02_estimate_pice] First-stage F_min = {res_iv.first_stage['f_min']:.2f} | Lead2 p = {falsif['lead2_placebo_pval']:.3f} | Oster delta = {falsif['oster_delta_bound']:.2f}")
    for k, v in metrics.items():
        print(f"  {k:<18s} | In-RMSE={v['in_rmse']:.4f} | OOD-RMSE={v['ood_rmse']:.4f} | Viol={v['tail_viol_pct']:.1f}% | SCC Bias={v.get('scc_bias_pct', float('nan')):+.1f}%")


if __name__ == "__main__":
    main()
