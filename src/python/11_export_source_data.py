"""
src/python/11_export_source_data.py
Exports Nature Portfolio Source Data CSVs (and combined Excel workbook when openpyxl is available)
for all Main Figures (Fig. 1-5) and Extended Data Figures (ED Fig. 1-6).
"""

import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_PY = REPO_ROOT / "src" / "python"
if str(SRC_PY) not in sys.path:
    sys.path.insert(0, str(SRC_PY))

from pice.config import load_config
from pice.dgp import true_damage_function


def _hinge_eval(w: np.ndarray, a: float, coef: list, w_star: float) -> np.ndarray:
    h2 = np.maximum(0.0, w - w_star) ** 2
    return coef[0] * w + coef[1] * w * a + coef[2] * h2 + coef[3] * h2 * a


def _quad_eval(w: np.ndarray, a: float, coef: list) -> np.ndarray:
    return coef[0] * w + coef[1] * w * a + coef[2] * (w ** 2) + coef[3] * (w ** 2) * a


def main() -> None:
    cfg = load_config(str(REPO_ROOT / "config" / "params.json"))
    diag = json.loads((REPO_ROOT / cfg["paths"]["diagnostics_json"]).read_text(encoding="utf-8"))
    bench_panel = pd.read_csv(REPO_ROOT / f"{cfg['paths']['panel_base']}.csv")
    emp_diag = json.loads((REPO_ROOT / "data" / "empirical" / "pice_emp_diagnostics.json").read_text(encoding="utf-8"))
    emp_panel = pd.read_csv(REPO_ROOT / "data" / "empirical" / "pice_empirical_panel.csv")
    strength = json.loads((REPO_ROOT / "data" / "empirical" / "pice_strengthening_results.json").read_text(encoding="utf-8"))

    out_dir = REPO_ROOT / "submission" / "source_data"
    out_dir.mkdir(parents=True, exist_ok=True)
    exported = {}

    # Main Fig 1: OOD damage curves
    w_s = float(diag["w_star_discovered"])
    a_med = float(bench_panel["A"].median())
    w_grid = np.linspace(0.0, 4.4, 220)
    f1_df = pd.DataFrame({
        "warming_anomaly_c": w_grid,
        "median_adaptation_stock": a_med,
        "true_damage": true_damage_function(w_grid, np.full_like(w_grid, a_med), w_star=float(diag["w_star_true"])),
        "panel_twfe_quad": _quad_eval(w_grid, a_med, diag["betas"]["twfe_quad"]),
        "unconstrained_dml": _hinge_eval(w_grid, a_med, diag["betas"]["unconstrained_dml"], w_s),
        "pice_iv_dml": _hinge_eval(w_grid, a_med, diag["betas"]["pice_iv_dml"], w_s),
    })
    exported["Fig1_OOD_Damage_Curves"] = f1_df

    # Main Fig 2: 100-Yr impulse response & SCC comparison
    scc_irf = pd.DataFrame(diag["scc"]["irf_paths"])
    scc_irf.insert(0, "horizon_year", np.arange(len(scc_irf)))
    scc_bars = pd.DataFrame([
        {
            "estimator": k,
            "scc_usd_tco2": v,
            "scc_bias_pct": diag["scc"]["scc_bias_pct"].get(k, 0.0),
        }
        for k, v in diag["scc"]["scc_values"].items()
    ])
    exported["Fig2a_SCC_Impulse_Paths"] = scc_irf
    exported["Fig2b_SCC_Comparison_Bars"] = scc_bars

    # Main Fig 3 -> PDF Fig 4: Threshold discovery & Joint SCC Fan
    tw = diag["threshold_test"]
    su = diag["scc_uncertainty"]
    f4a_df = pd.DataFrame({
        "candidate_w_star": tw["grid_w"],
        "concentrated_ssr": tw["grid_ssr"],
        "hansen_wald_stat": tw["grid_wald"],
    })
    f4b_df = pd.DataFrame({
        "horizon_year": np.arange(len(su["irf_p50"])),
        "irf_p05": su["irf_p05"],
        "irf_p25": su["irf_p25"],
        "irf_p50": su["irf_p50"],
        "irf_p75": su["irf_p75"],
        "irf_p95": su["irf_p95"],
    })
    exported["Fig3a_Threshold_Profile"] = f4a_df
    exported["Fig3b_Benchmark_SCC_Fan"] = f4b_df

    # Main Fig 4 -> PDF Fig 5: Spatial OOD Damage Map
    ood_b = bench_panel[bench_panel["is_train"] == 0].copy()
    ood_b["pice_pred_damage"] = _hinge_eval(ood_b["W"].values, float(ood_b["A"].median()), diag["betas"]["pice_iv_dml"], w_s)
    ood_b["adapt_erosion"] = np.maximum(0.0, ood_b["Z"] - ood_b["A"])
    f5_df = ood_b.groupby("region", as_index=False).agg(
        lon=("lon", "first"),
        lat=("lat", "first"),
        mean_ood_warming_c=("W", "mean"),
        mean_true_damage=("true_damage", "mean"),
        mean_adapt_erosion=("adapt_erosion", "mean"),
    )
    exported["Fig4_Spatial_Benchmark_Map"] = f5_df

    # Main Fig 5 -> PDF Fig 9: Empirical Global Atlas
    emp_ood = emp_panel[emp_panel["is_train"] == 0].copy()
    emp_ood["adapt_erosion"] = np.maximum(0.0, emp_ood["Z"] - emp_ood["A"])
    f9_df = emp_ood.groupby("iso3", as_index=False).agg(
        country_name=("country_name", "first"),
        region_id=("region", "first"),
        lon=("lon", "first"),
        lat=("lat", "first"),
        mean_2011_2022_warming_c=("W", "mean"),
        mean_gdp_growth_pp=("Y", "mean"),
        mean_adapt_erosion=("adapt_erosion", "mean"),
    )
    exported["Fig5_Empirical_Global_Atlas"] = f9_df

    # Extended Data Figs 1-3 (MC, TP-GVAR, Satellite LP)
    exported["EDFig1_Monte_Carlo_Summary"] = pd.read_csv(REPO_ROOT / cfg["paths"]["mc_summary_csv"])
    exported["EDFig2_TPGVAR_GIRF"] = pd.read_csv(REPO_ROOT / "output" / "tables" / "tpgvar_spillover_summary.csv")
    exported["EDFig3_Satellite_LP_IRF"] = pd.read_csv(REPO_ROOT / "output" / "tables" / "satellite_lp_irf.csv")

    # Extended Data Fig 4: Empirical Damage Curves & Fan
    w_emp = np.linspace(0.0, 2.8, 200)
    a_emp_med = float(emp_panel["A"].median())
    ws_emp = float(emp_diag["w_star_discovered"])
    ed4a_df = pd.DataFrame({
        "warming_anomaly_c": w_emp,
        "median_hdi_stock": a_emp_med,
        "panel_twfe_quad": _quad_eval(w_emp, a_emp_med, emp_diag["betas"]["twfe_quad"]),
        "unconstrained_dml": _hinge_eval(w_emp, a_emp_med, emp_diag["betas"]["unconstrained_dml"], ws_emp),
        "pice_iv_dml": _hinge_eval(w_emp, a_emp_med, emp_diag["betas"]["pice_iv_dml"], ws_emp),
    })
    esu = emp_diag["scc_uncertainty"]
    ed4b_df = pd.DataFrame({
        "horizon_year": np.arange(len(esu["irf_p50"])),
        "irf_p05": esu["irf_p05"],
        "irf_p25": esu["irf_p25"],
        "irf_p50": esu["irf_p50"],
        "irf_p75": esu["irf_p75"],
        "irf_p95": esu["irf_p95"],
    })
    exported["EDFig4a_Empirical_Damage_Curves"] = ed4a_df
    exported["EDFig4b_Empirical_SCC_Fan"] = ed4b_df

    # Extended Data Fig 5: CMIP6 SSP trajectories & 2100 regional comparison
    ssp_rows = []
    ssp_summary = []
    for ssp_name, d in strength["cmip6_ssp_projections"].items():
        ssp_summary.append({
            "scenario": ssp_name,
            "t_surf_2100_c": d["t_surf_2100"],
            "global_gdp_impact_2100_pice_pct": d["gdp_impact_2100_pice_pct"],
            "global_gdp_impact_2100_twfe_pct": d["gdp_impact_2100_twfe_pct"],
            "tropical_loss_2100_pct": d["tropical_loss_2100_pct"],
            "temperate_loss_2100_pct": d["temperate_loss_2100_pct"],
            "share_past_wstar_2100_pct": d["share_countries_past_wstar_2100_pct"],
        })
        for yr, ts, gp, gt in zip(d["years"], d["t_surf"], d["pct_gdp_pice_path"], d["pct_gdp_twfe_path"]):
            ssp_rows.append({
                "scenario": ssp_name,
                "year": int(yr),
                "surface_warming_c": float(ts),
                "pice_cum_gdp_impact_pct": float(gp),
                "twfe_cum_gdp_impact_pct": float(gt),
            })
    exported["EDFig5a_CMIP6_SSP_Paths"] = pd.DataFrame(ssp_rows)
    exported["EDFig5b_CMIP6_2100_Summary"] = pd.DataFrame(ssp_summary)

    # Extended Data Fig 6: Sectoral curves & Ramsey / Equity SCC matrix
    w_sec = np.linspace(14.0, 34.0, 200)
    a_sec = 0.62
    w_ref = 18.0
    ed6a_dict = {"warmest_quarter_temp_c": w_sec}
    sec_sources = {
        "aggregate_gdp_pp": strength["long_window_1961_2022"],
        "agriculture_pp": strength["sectoral"]["Agriculture"],
        "industry_pp": strength["sectoral"]["Industry"],
        "services_pp": strength["sectoral"]["Services"],
    }
    for col_name, res_s in sec_sources.items():
        ed6a_dict[col_name] = (
            _hinge_eval(w_sec, a_sec, res_s["beta_pice"], float(res_s["w_star"]))
            - _hinge_eval(np.array([w_ref]), a_sec, res_s["beta_pice"], float(res_s["w_star"]))[0]
        )
    scc_rows = []
    for sched, d_map in strength["ramsey_equity_scc"].items():
        scc_rows.append({
            "discount_schedule": sched,
            "unweighted_usd_tco2": d_map["Unweighted (gamma=0.0)"]["point_usd_tco2"],
            "ecs_p05_usd_tco2": d_map["Unweighted (gamma=0.0)"]["ecs_p05"],
            "ecs_p95_usd_tco2": d_map["Unweighted (gamma=0.0)"]["ecs_p95"],
            "equity_gamma1_usd_tco2": d_map["Equity (gamma=1.0)"]["point_usd_tco2"],
            "equity_gamma1_5_usd_tco2": d_map["Equity (gamma=1.5)"]["point_usd_tco2"],
        })
    exported["EDFig6a_Sectoral_Responses"] = pd.DataFrame(ed6a_dict)
    exported["EDFig6b_Ramsey_Equity_SCC"] = pd.DataFrame(scc_rows)

    for fname, df in exported.items():
        df.to_csv(out_dir / f"{fname}.csv", index=False)

    xlsx_created = False
    try:
        with pd.ExcelWriter(out_dir / "PICE2_Source_Data_Master.xlsx") as writer:
            for sheet_name, df in exported.items():
                df.to_excel(writer, sheet_name=sheet_name[:31], index=False)
        xlsx_created = True
    except ImportError:
        pass

    readme_lines = [
        "# Nature Portfolio Source Data Archive",
        "",
        "Each CSV corresponds directly to a figure panel in the manuscript:",
        "",
        "- `Fig1_OOD_Damage_Curves.csv` -> Main Fig. 1 (`fig1_damage_ood_curves.png`)",
        "- `Fig2a_SCC_Impulse_Paths.csv`, `Fig2b_SCC_Comparison_Bars.csv` -> Main Fig. 2 (`fig2_scc_impulse_response.png`)",
        "- `Fig3a_Threshold_Profile.csv`, `Fig3b_Benchmark_SCC_Fan.csv` -> Main Fig. 3 (`fig4_threshold_profile_and_scc_fan.png`)",
        "- `Fig4_Spatial_Benchmark_Map.csv` -> Main Fig. 4 (`fig5_spatial_damage_map.png`)",
        "- `Fig5_Empirical_Global_Atlas.csv` -> Main Fig. 5 (`fig9_empirical_global_atlas.png`)",
        "- `EDFig1_Monte_Carlo_Summary.csv` -> Extended Data Fig. 1 (`fig3_monte_carlo_horserace.png`)",
        "- `EDFig2_TPGVAR_GIRF.csv` -> Extended Data Fig. 2 (`fig7_tpgvar_spillover_girf.png`)",
        "- `EDFig3_Satellite_LP_IRF.csv` -> Extended Data Fig. 3 (`fig8_satellite_nightlights_lp.png`)",
        "- `EDFig4a_Empirical_Damage_Curves.csv`, `EDFig4b_Empirical_SCC_Fan.csv` -> Extended Data Fig. 4 (`fig10_empirical_damage_curves.png`)",
        "- `EDFig5a_CMIP6_SSP_Paths.csv`, `EDFig5b_CMIP6_2100_Summary.csv` -> Extended Data Fig. 5 (`fig11_cmip6_ssp_projections_2100.png`)",
        "- `EDFig6a_Sectoral_Responses.csv`, `EDFig6b_Ramsey_Equity_SCC.csv` -> Extended Data Fig. 6 (`fig12_sectoral_and_ramsey_scc.png`)",
    ]
    if xlsx_created:
        readme_lines.extend(["", "Combined workbook: `PICE2_Source_Data_Master.xlsx`."])
    (out_dir / "README.md").write_text("\n".join(readme_lines) + "\n", encoding="utf-8")

    print(f"[11_export_source_data] Exported {len(exported)} Source Data tables (xlsx={xlsx_created}) -> {out_dir}")


if __name__ == "__main__":
    main()
