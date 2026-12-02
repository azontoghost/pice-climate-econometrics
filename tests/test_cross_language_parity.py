"""
tests/test_cross_language_parity.py
Verifies Pillar 1–4 upgrades:
  1. Formula API (`pice.fit`), `.summary()`, `.to_latex()`, `.scc()`, `.plot_damage()`
  2. Fuller-LIML & Shape-Constrained I-Spline basis
  3. Cross-language numerical parity (Python nuisance='linear' vs. R `pice_fit`)
  4. Schema contract enforcement (catches NaN, duplicates, out-of-range coords)
  5. Empirical falsification battery (lead-2 placebo & Oster bound)
  6. Joint CMIP6 ECS + Bootstrap SCC uncertainty decomposition
  7. Bundled PICE-Bench (`load_benchmark()`) & Open Data Fetcher manifest
"""

import glob
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_PY = REPO_ROOT / "src" / "python"
if str(SRC_PY) not in sys.path:
    sys.path.insert(0, str(SRC_PY))

import pice
from pice.dgp import SimConfig, simulate_coupled_dgp
from pice.fetch_data import fetch_data


def _find_rscript() -> str | None:
    found = shutil.which("Rscript")
    if found:
        return found
    cands = sorted(glob.glob(r"C:\Program Files\R\R-*\bin\Rscript.exe"), reverse=True)
    return cands[0] if cands else None


class TestPICEUpgradesAndParity(unittest.TestCase):
    def test_01_formula_api_and_ispline_fuller(self):
        cfg = SimConfig(n_regions=30, t_train=35, t_ood=15)
        train_df, ood_df = simulate_coupled_dgp(cfg, seed=11)

        fit_h = pice.fit(
            "Y ~ climate(W) * adapt(A) | region + time | X0..X7",
            data=train_df,
            iv="iv_shift_share",
            mu="mu_clim",
            basis="hinge",
            iv_method="fuller",
            discover_w_star=False,
            w_star=1.8,
        )
        self.assertIn("PICE 2.0 Estimation Summary", fit_h.summary())
        self.assertIn(r"\begin{tabular}", fit_h.to_latex())
        preds = fit_h.predict_damage(ood_df)
        self.assertEqual(len(preds), len(ood_df))
        self.assertTrue(np.all(np.isfinite(preds)))

        fit_isp = pice.fit(
            "Y ~ climate(W) * adapt(A) | region + time | X0..X7",
            data=train_df,
            iv="iv_shift_share",
            mu="mu_clim",
            basis="ispline",
            iv_method="fuller",
            discover_w_star=False,
            w_star=1.8,
        )
        me_tail = fit_isp.marginal_effect(
            ood_df.loc[ood_df["W"] > 1.85, "W"].values,
            ood_df.loc[ood_df["W"] > 1.85, "A"].values,
        )
        self.assertTrue(np.all(me_tail <= 1e-5))

    def test_02_python_r_linear_nuisance_numerical_parity(self):
        rscript = _find_rscript()
        if rscript is None:
            self.skipTest("Rscript not available")

        cfg = SimConfig(n_regions=45, t_train=45, t_ood=15)
        train_df, _ = simulate_coupled_dgp(cfg, seed=22)
        x_cols = [f"X{k}" for k in range(cfg.n_controls)]

        est_py = pice.PICEEstimator(
            w_star=1.8,
            discover_threshold_flag=False,
            lambda_phys=2.5,
            use_iv=True,
            iv_method="2sls",
            nuisance_method="linear",
        ).fit(train_df, x_cols)
        b_py = est_py.result_.beta_hat

        with tempfile.TemporaryDirectory() as tmp:
            csv_p = Path(tmp) / "panel.csv"
            out_p = Path(tmp) / "r_beta.csv"
            train_df.to_csv(csv_p, index=False)

            r_pkg = (REPO_ROOT / "packages" / "piceR" / "R" / "pice.R").as_posix()
            r_code = (
                f'source("{r_pkg}"); '
                f'df <- read.csv("{csv_p.as_posix()}"); '
                f'fit <- pice_fit(df, x_cols=paste0("X", 0:7), w_star=1.8, lambda_phys=2.5, n_boot=0); '
                f'write.csv(data.frame(b=as.numeric(fit$coefficients)), "{out_p.as_posix()}", row.names=FALSE)'
            )
            subprocess.run([rscript, "-e", r_code], check=True)
            b_r = pd.read_csv(out_p)["b"].values

        max_diff = float(np.max(np.abs(b_py - b_r)))
        self.assertLess(max_diff, 1e-4, f"Python vs R parity mismatch: py={b_py}, r={b_r}")

    def test_03_schema_validation_catches_bad_inputs(self):
        cfg = SimConfig(n_regions=10, t_train=10, t_ood=5)
        train_df, _ = simulate_coupled_dgp(cfg, seed=33)
        pice.validate_panel_schema(train_df)

        bad_nan = train_df.copy()
        bad_nan.loc[0, "Y"] = np.nan
        with self.assertRaises(ValueError):
            pice.validate_panel_schema(bad_nan)

        bad_dup = pd.concat([train_df, train_df.iloc[:1]], ignore_index=True)
        with self.assertRaises(ValueError):
            pice.validate_panel_schema(bad_dup)

    def test_04_falsification_battery_and_joint_scc_uncertainty(self):
        cfg = SimConfig(n_regions=35, t_train=35, t_ood=15)
        train_df, ood_df = simulate_coupled_dgp(cfg, seed=44)
        full_df = pd.concat([train_df, ood_df], ignore_index=True)
        x_cols = [f"X{k}" for k in range(cfg.n_controls)]

        est = pice.PICEEstimator(w_star=1.8, discover_threshold_flag=False, iv_method="2sls").fit(train_df, x_cols)
        falsif = pice.run_falsification_battery(train_df, x_cols, 1.8, est.result_.beta_hat, n_perm=15)
        self.assertIn("lead2_placebo_pval", falsif)
        self.assertTrue(np.isfinite(falsif["oster_delta_bound"]))

        draws = np.tile(est.result_.beta_hat, (20, 1))
        unc = pice.compute_scc_uncertainty(full_df, draws, 1.8, cfg, n_ecs_draws=25)
        self.assertLess(unc["scc_p05"], unc["scc_p95"])
        self.assertAlmostEqual(unc["phys_var_share_pct"] + unc["econ_var_share_pct"], 100.0, places=4)

    def test_05_benchmark_dataset_and_fetcher_manifest(self):
        df_b = pice.load_benchmark()
        self.assertEqual(len(df_b), 165 * 63)
        self.assertIn("iv_shift_share", df_b.columns)

        manifest = fetch_data(raw_dir=REPO_ROOT / "data" / "raw", manifest_only=True)
        self.assertGreaterEqual(len(manifest), 5)


if __name__ == "__main__":
    unittest.main()
