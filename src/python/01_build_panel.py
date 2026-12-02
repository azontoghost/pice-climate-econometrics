"""
src/python/01_build_panel.py
Unified Stage-1 panel builder for PICE 2.0.

Supports:
  --mode synthetic (default when raw empirical rasters are absent or PICE_SMOKE_TEST=1):
      Generates a coupled Block A + Block B panel using pice.dgp.simulate_coupled_dgp
      and writes data/interim/pice_panel.{csv,dta[,parquet]}.
  --mode empirical:
      Invokes the empirical ERA5 + WorldPop + Kummu + SHDI pipeline if raw data exists.
"""

import argparse
import importlib.util
from pathlib import Path
import sys
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from pice.config import load_config
from pice.dgp import SimConfig, get_scenario_config, simulate_coupled_dgp
from pice.io_handoff import save_handoff
from pice.schema import validate_panel_schema


def build_sim_config_from_dict(cfg_dict: dict, scenario: str = "baseline") -> SimConfig:
    reg = cfg_dict["regime"]
    ebm = cfg_dict["physics_ebm"]
    adp = cfg_dict["adaptation_decay"]
    est = cfg_dict["pice_estimator"]
    base = SimConfig(
        n_regions=int(reg["sim_n_regions"]),
        t_train=int(reg["sim_t_train"]),
        t_ood=int(reg["sim_t_ood"]),
        w_star=float(est["w_star_true"]),
        lambda_phys=float(est["lambda_phys"]),
        alpha_convexity=float(est["alpha_convexity"]),
        rho_adapt=float(adp["rho_adapt"]),
        kappa_decay=float(adp["kappa_decay"]),
        c_surface=float(ebm["c_surface"]),
        c_deep=float(ebm["c_deep"]),
        lam_feedback=float(ebm["lam_feedback"]),
        gamma_exchange=float(ebm["gamma_exchange"]),
        m0_co2=float(ebm["m0_co2"]),
        eta_forcing=float(ebm["eta_forcing"]),
        delta0_sink=float(ebm["delta0_sink"]),
        kappa_sink=float(ebm["kappa_sink"]),
        phi_airborne=float(ebm["phi_airborne"]),
    )
    return get_scenario_config(scenario, base)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build PICE 2.0 harmonized climate-economy panel.")
    parser.add_argument("--config", default="config/params.json")
    parser.add_argument("--mode", choices=["auto", "synthetic", "empirical"], default="auto")
    parser.add_argument("--scenario", default="baseline")
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--out", default=None, help="Output base path without extension")
    args = parser.parse_args()

    cfg_dict = load_config(args.config)
    out_base = args.out or cfg_dict["paths"]["panel_base"]

    mode = args.mode
    if mode == "auto":
        raw_era5 = Path("data/raw/era5")
        raw_kummu = Path("data/raw/kummu_2025_gdp_pc_1990_2022.tif")
        if raw_era5.exists() and any(raw_era5.glob("*.nc")) and raw_kummu.exists():
            mode = "empirical"
        else:
            mode = "synthetic"

    if mode == "empirical":
        raw_dir = Path("data/raw")
        gadm_path = raw_dir / "gadm_admin1.gpkg"
        gdl_shp = raw_dir / "gdl_shapefile.shp"
        kummu_tif = raw_dir / "kummu_2025_gdp_pc_1990_2022.tif"
        worldpop_tif = raw_dir / "worldpop_2020_1km.tif"
        shdi_csv = raw_dir / "gdl_shdi_v8.csv"
        erf_csv = raw_dir / "ipcc_ar6_erf.csv"
        era5_dir = raw_dir / "era5"

        required_files = [gadm_path, kummu_tif, worldpop_tif]
        missing = [str(p) for p in required_files if not p.exists()]
        if not era5_dir.exists() or not any(era5_dir.glob("*.nc")):
            missing.append(str(era5_dir / "era5_hourly_*.nc"))
        if missing:
            raise FileNotFoundError(
                "Empirical mode missing required raw file(s):\n  - "
                + "\n  - ".join(missing)
                + "\nRun `python -m pice fetch-data --download` first or use `--mode synthetic`."
            )

        def _load_mod(fname: str):
            spec = importlib.util.spec_from_file_location(fname.replace(".py", ""), SCRIPT_DIR / fname)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod

        cw_out = None
        if gdl_shp.exists() and shdi_csv.exists():
            cw_out = "data/interim/gadm_to_gdl_crosswalk.csv"
            _load_mod("00_build_gadm_gdl_crosswalk.py").build_gadm_gdl_crosswalk(
                gadm_path=str(gadm_path), gdl_path=str(gdl_shp), out_csv=cw_out
            )

        era5_out = "data/interim/era5_admin1_wetbulb"
        _load_mod("01a_era5_wetbulb_admin1.py").process_era5_to_admin1(
            era5_glob=str(era5_dir / "era5_hourly_*.nc"),
            admin1_path=str(gadm_path),
            worldpop_path=str(worldpop_tif),
            out_path=era5_out,
            wb_threshold=float(cfg_dict["pice_estimator"]["wb_threshold_c"]),
        )

        merged_df = _load_mod("01b_merge_kummu_gdp.py").build_merged_panel(
            gdp_tif=str(kummu_tif),
            admin1_path=str(gadm_path),
            era5_handoff=era5_out,
            out_base=out_base,
            shdi_csv=str(shdi_csv) if shdi_csv.exists() else None,
            crosswalk_csv=cw_out,
            erf_csv=str(erf_csv) if erf_csv.exists() else None,
            start_year=int(cfg_dict["regime"]["start_year"]),
            train_end_year=int(cfg_dict["regime"]["train_end_year"]),
            worldpop_path=str(worldpop_tif),
            rho_adapt=float(cfg_dict["adaptation_decay"]["rho_adapt"]),
            kappa_decay=float(cfg_dict["adaptation_decay"]["kappa_decay"]),
            w_star=float(cfg_dict["pice_estimator"]["w_star_true"]),
        )
        validate_panel_schema(merged_df, w_star=float(cfg_dict["pice_estimator"]["w_star_true"]))
        print(f"[01_build_panel] Built empirical Admin-1 panel ({len(merged_df):,} rows) -> {out_base}")
        return

    sim_cfg = build_sim_config_from_dict(cfg_dict, scenario=args.scenario)
    train_df, ood_df = simulate_coupled_dgp(
        sim_cfg,
        seed=args.seed,
        start_year=int(cfg_dict["regime"]["start_year"]),
    )
    full_df = pd.concat([train_df, ood_df], axis=0).sort_values(["region", "time"]).reset_index(drop=True)
    validate_panel_schema(full_df, w_star=float(cfg_dict["pice_estimator"]["w_star_true"]))
    written = save_handoff(full_df, out_base, write_dta=True)

    print(
        f"[01_build_panel] Built synthetic coupled panel ({len(full_df):,} rows, "
        f"{sim_cfg.n_regions} regions x {sim_cfg.t_train + sim_cfg.t_ood} yrs, scenario={args.scenario})."
    )
    print(f"[01_build_panel] Written: {written}")


if __name__ == "__main__":
    main()
