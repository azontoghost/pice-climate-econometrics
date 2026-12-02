"""
tests/test_pice_physics.py
Comprehensive unit & econometric verification suite for PICE 2.0.
Compatible with both `python -m unittest` and `pytest`.
"""

from pathlib import Path
import sys
import unittest
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_PY = REPO_ROOT / "src" / "python"
if str(SRC_PY) not in sys.path:
    sys.path.insert(0, str(SRC_PY))

from pice.dgp import SimConfig, simulate_coupled_dgp
from pice.ebm import TwoBoxEBM, generate_realistic_exog_forcing, simulate_exogenous_ebm
from pice.estimator import (
    PICEEstimator,
    build_damage_basis,
    build_iv_basis,
    compute_analytical_violation_rate,
    compute_first_stage_f,
    estimate_twfe_quad,
    physics_penalty,
    twoway_demean,
)
from pice.scc import build_standard_evaluators, compute_scc_comparison


class TestPICEPhysicsAndEconometrics(unittest.TestCase):
    def test_01_ebm_energy_conservation_and_equilibrium(self):
        ebm = TwoBoxEBM()
        f_const = 3.7
        t_surf = 0.0
        t_deep = 0.0

        for _ in range(1500):
            dt_surf = (
                f_const
                - ebm.lam_feedback * t_surf
                - ebm.gamma_exchange * (t_surf - t_deep)
            ) / ebm.c_surface
            dt_deep = (ebm.gamma_exchange * (t_surf - t_deep)) / ebm.c_deep

            net_uptake = ebm.c_surface * dt_surf + ebm.c_deep * dt_deep
            toa_imbalance = f_const - ebm.lam_feedback * t_surf
            self.assertTrue(np.isclose(net_uptake, toa_imbalance, atol=1e-12))

            t_surf += dt_surf
            t_deep += dt_deep

        t_eq = f_const / ebm.lam_feedback
        self.assertTrue(np.isclose(t_surf, t_eq, rtol=1e-3))
        self.assertTrue(np.isclose(t_deep, t_eq, rtol=1e-2))

    def test_02_carbon_sink_feedback_is_positive(self):
        ebm = TwoBoxEBM()
        m_cool, _, _, _ = ebm.step(m_prev=400.0, t_surf_prev=0.5, t_deep_prev=0.2, emissions_t=10.0)
        m_warm, _, _, _ = ebm.step(m_prev=400.0, t_surf_prev=3.0, t_deep_prev=1.0, emissions_t=10.0)
        self.assertGreater(m_warm, m_cool)

    def test_03_adaptation_decay_erodes_under_extremes_and_stays_bounded(self):
        cfg = SimConfig(n_regions=20, t_train=30, t_ood=15, rho_adapt=0.65, kappa_decay=0.25)
        train_df, ood_df = simulate_coupled_dgp(cfg, seed=77)
        full = pd.concat([train_df, ood_df], axis=0)
        self.assertGreaterEqual(float(full["A"].min()), 0.05)
        self.assertLessEqual(float(full["A"].max()), 0.95)
        # In hotter OOD period, adaptation stock A is eroded relative to baseline Z
        self.assertLess(float(ood_df["A"].mean()), float(ood_df["Z"].mean()))

    def test_04_thermodynamic_penalty_and_analytical_tail_monotonicity(self):
        w_star = 1.8
        beta_valid = np.array([-0.35, 0.16, -0.85, 0.13])
        beta_viol = np.array([-0.10, 0.05, +0.60, 0.00])
        self.assertEqual(physics_penalty(beta_valid, w_star), 0.0)
        self.assertGreater(physics_penalty(beta_viol, w_star), 0.0)

        cfg = SimConfig(n_regions=30, t_train=35, t_ood=20, lambda_phys=2.5)
        train_df, ood_df = simulate_coupled_dgp(cfg, seed=101)
        x_cols = [f"X{k}" for k in range(cfg.n_controls)]
        est = PICEEstimator(w_star=cfg.w_star, discover_threshold_flag=False, lambda_phys=2.5).fit(train_df, x_cols)

        viol_rate = compute_analytical_violation_rate(
            ood_df, cfg.w_star, "hinge", beta=est.result_.beta_hat, w_star_model=est.result_.w_star_used
        )
        self.assertEqual(viol_rate, 0.0)

    def test_05_realistic_shift_share_iv_strong_first_stage(self):
        cfg = SimConfig(n_regions=50, t_train=45, t_ood=15)
        train_df, _ = simulate_coupled_dgp(cfg, seed=202)
        d_raw = build_damage_basis(train_df["W"].values, train_df["A"].values, cfg.w_star)
        z_raw = build_iv_basis(
            train_df["iv_shift_share"].values,
            train_df["A"].values,
            train_df["mu_clim"].values,
            cfg.w_star,
        )
        d_dm = twoway_demean(d_raw, train_df["region"].values, train_df["time"].values)
        z_dm = twoway_demean(z_raw, train_df["region"].values, train_df["time"].values)

        fs = compute_first_stage_f(d_dm, z_dm, n_regions=cfg.n_regions, n_times=cfg.t_train)
        self.assertGreater(fs["f_min"], 10.0, f"Weak IV detected: {fs}")

    def test_06_unknown_threshold_discovery_and_hansen_test(self):
        cfg = SimConfig(n_regions=45, t_train=45, t_ood=15)
        train_df, _ = simulate_coupled_dgp(cfg, seed=303)
        x_cols = [f"X{k}" for k in range(cfg.n_controls)]
        est = PICEEstimator(
            discover_threshold_flag=True,
            w_star_grid_min=1.1,
            w_star_grid_max=2.3,
            w_star_grid_n=17,
            lambda_phys=2.5,
        ).fit(train_df, x_cols)

        w_hat = est.result_.w_star_used
        self.assertLessEqual(abs(w_hat - cfg.w_star), 0.30, f"Discovered W*={w_hat} too far from {cfg.w_star}")
        self.assertLess(est.result_.threshold_test["p_value"], 0.10)

    def test_07_pice_beats_twfe_on_ood_rmse_and_scc_bias(self):
        cfg = SimConfig(n_regions=45, t_train=45, t_ood=25, confound_scale=1.5, endog_strength=0.40)
        train_df, ood_df = simulate_coupled_dgp(cfg, seed=404)
        full_df = pd.concat([train_df, ood_df], axis=0).reset_index(drop=True)
        x_cols = [f"X{k}" for k in range(cfg.n_controls)]

        est = PICEEstimator(w_star=cfg.w_star, discover_threshold_flag=False, lambda_phys=2.5).fit(train_df, x_cols)
        pred_pice = est.predict_damage(ood_df)
        pred_twfe, beta_twfe = estimate_twfe_quad(train_df, ood_df, x_cols)

        rmse_pice = float(np.sqrt(np.mean((pred_pice - ood_df["true_damage"].values) ** 2)))
        rmse_twfe = float(np.sqrt(np.mean((pred_twfe - ood_df["true_damage"].values) ** 2)))
        self.assertLess(rmse_pice, rmse_twfe)

        evals = build_standard_evaluators(
            cfg=cfg, beta_twfe=beta_twfe, beta_pice_iv=est.result_.beta_hat, w_star_discovered=cfg.w_star
        )
        scc = compute_scc_comparison(full_df, evals, cfg)
        self.assertLess(abs(scc["scc_bias_pct"]["PICE-IV-DML"]), abs(scc["scc_bias_pct"]["Panel TWFE"]))

    def test_08_realistic_exog_forcing_properties(self):
        rng = np.random.default_rng(99)
        f_ex = generate_realistic_exog_forcing(60, rng)
        self.assertEqual(len(f_ex), 60)
        # Contains negative volcanic aerosol spikes
        self.assertLess(float(np.min(f_ex)), -1.0)
        t_ex = simulate_exogenous_ebm(TwoBoxEBM(), f_ex)
        self.assertTrue(np.all(np.isfinite(t_ex)))


if __name__ == "__main__":
    unittest.main()
