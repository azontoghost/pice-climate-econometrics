"""
tests/test_extensions_and_empirical.py
Verifies:
  1. Regularized PICE-I-Spline OOD RMSE (< 0.65) and 0% thermodynamic violation
  2. GADM GeoPackage Admin-1 choropleth rendering path in 06_generate_figures.py
  3. Frontier 2 (TP-GVAR): trade-network spillover sign & persistence
  4. Frontier 4 (VIIRS Nightlights): flat pre-trend and significant negative heatwave IRF
"""

import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
import geopandas as gpd
import numpy as np
from shapely.geometry import box

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_PY = REPO_ROOT / "src" / "python"
if str(SRC_PY) not in sys.path:
    sys.path.insert(0, str(SRC_PY))

import pice
from pice.dgp import SimConfig, simulate_coupled_dgp
from pice.extensions import (
    TPGVARModel,
    estimate_local_projections,
    extract_satellite_features,
    simulate_monthly_satellite_grid,
)


class TestExtensionsAndEmpirical(unittest.TestCase):
    def test_01_regularized_ispline_ood_accuracy(self):
        cfg = SimConfig(n_regions=45, t_train=45, t_ood=20)
        train_df, ood_df = simulate_coupled_dgp(cfg, seed=71)
        x_cols = [f"X{k}" for k in range(cfg.n_controls)]

        est = pice.PICEEstimator(
            w_star=1.8, discover_threshold_flag=False,
            basis_type="ispline", iv_method="fuller", lambda_phys=2.5,
        ).fit(train_df, x_cols)
        preds = est.predict_damage(ood_df)
        ood_rmse = float(np.sqrt(np.mean((preds - ood_df["true_damage"].values) ** 2)))
        viol = pice.compute_analytical_violation_rate(
            ood_df, 1.8, "ispline", beta=est.result_.beta_hat, w_star_model=1.8
        )
        self.assertLess(ood_rmse, 0.65)
        self.assertEqual(viol, 0.0)

    def test_02_gadm_choropleth_map_rendering(self):
        spec = importlib.util.spec_from_file_location("fig_mod", SRC_PY / "06_generate_figures.py")
        fig_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fig_mod)

        cfg = SimConfig(n_regions=6, t_train=10, t_ood=6)
        train_df, ood_df = simulate_coupled_dgp(cfg, seed=19)
        full_df = pice.io_handoff.pd.concat([train_df, ood_df], ignore_index=True)

        polys = [box(i * 10, 0, (i + 1) * 10, 10) for i in range(6)]
        gdf = gpd.GeoDataFrame({"region": list(range(6)), "geometry": polys}, crs="EPSG:4326")

        diag = {
            "w_star_discovered": 1.8,
            "betas": {"pice_iv_dml": [-0.35, 0.16, -0.85, 0.13]},
        }
        with tempfile.TemporaryDirectory() as tmp:
            gpkg = Path(tmp) / "mock_gadm.gpkg"
            out_png = Path(tmp) / "choropleth.png"
            gdf.to_file(gpkg, driver="GPKG")
            fig_mod.plot_spatial_damage_map(full_df, diag, out_png, gadm_path=gpkg)
            self.assertTrue(out_png.exists() and out_png.stat().st_size > 10_000)

    def test_03_frontier2_tpgvar_spillovers(self):
        cfg = SimConfig(n_regions=12, t_train=30, t_ood=10)
        train_df, _ = simulate_coupled_dgp(cfg, seed=88)
        tpg = TPGVARModel(w_star=1.8).fit(train_df)
        girf = tpg.simulate_girf(hub_region=0, temp_shock_c=2.0, horizon=12)
        self.assertEqual(len(girf), 12)
        # Hub GDP and trade partner GDP both experience negative spillover losses past h=1
        self.assertLess(float(girf.loc[girf["horizon"] == 2, "hub_gdp_irf"].iloc[0]), 0.0)
        self.assertLess(float(girf["foreign_total_gdp_irf"].min()), 0.0)

    def test_04_frontier4_satellite_nightlights_lp(self):
        raw = simulate_monthly_satellite_grid(n_cells=60, n_months=60, seed=55)
        clean = extract_satellite_features(raw)
        irf = estimate_local_projections(clean, shock_col="shock_heat", outcome_col="log_ntl", pre_horizons=3, post_horizons=8)

        pre_p = float(irf.loc[irf["horizon"] == -3, "p_value"].iloc[0])
        h0_coef = float(irf.loc[irf["horizon"] == 0, "coef"].iloc[0])
        h0_p = float(irf.loc[irf["horizon"] == 0, "p_value"].iloc[0])
        self.assertGreater(pre_p, 0.05)
        self.assertLess(h0_coef, -0.02)
        self.assertLess(h0_p, 0.01)


if __name__ == "__main__":
    unittest.main()
