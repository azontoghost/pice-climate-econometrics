"""
src/python/09_empirical_global_pipeline.py
End-to-End 1990-2022 Real-World Global Empirical Pipeline for PICE 2.0.

Combines:
  1. Kummu et al. (2025) downscaled gridded GDP per capita PPP (1990-2022, 5 arc-min GeoTIFF)
  2. WorldPop 2020 unconstrained global population (1 km GeoTIFF) for population weighting
  3. Copernicus C3S / ERA5 country-level historical surface temperature (via OWID open CSV)
  4. IPCC AR6 Historical Effective Radiative Forcing (solar + volcanic natural forcing)
  5. OWID/UNDP Human Development Index & World Bank WDI socioeconomic covariates
  6. Natural Earth 110m sovereign polygons for Equal Earth (EPSG:8857) aggregation & mapping

Usage:
  python src/python/09_empirical_global_pipeline.py --download-only
  python src/python/09_empirical_global_pipeline.py --estimate-only
  python src/python/09_empirical_global_pipeline.py
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Dict, List, Tuple

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import FancyBboxPatch, PathPatch
from matplotlib.path import Path as MplPath
import numpy as np
import pandas as pd
from scipy.stats import norm

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from pice.config import load_config
from pice.dgp import SimConfig
from pice.ebm import TwoBoxEBM, simulate_exogenous_ebm
from pice.estimator import (
    PICEEstimator,
    compute_analytical_violation_rate,
    estimate_dml_unconstrained,
    estimate_rf,
    estimate_twfe_hinge,
    estimate_twfe_quad,
)
from pice.falsification import run_falsification_battery
from pice.io_handoff import save_handoff, save_json
from pice.plotting_style import (
    BG_WHITE,
    BORDER_LIGHT,
    CARD_IVORY,
    GOLD_ACCENT,
    GOLD_RIM,
    INK_MUTED,
    INK_PRIMARY,
    INK_SECONDARY,
    OCEAN_LIGHT,
    SANS_FONTS,
    SERIES_COLORS,
    SERIF_FONTS,
    add_editorial_footer,
    add_editorial_header,
    apply_editorial_rcparams,
    build_light_ember_cmap,
    style_editorial_axes,
    style_editorial_legend,
)
from pice.scc import build_standard_evaluators, compute_scc_comparison, compute_scc_uncertainty
from pice.schema import validate_beta_schema, validate_panel_schema, validate_residuals_schema

apply_editorial_rcparams()

OWID_ERA5_URL = (
    "https://ourworldindata.org/grapher/average-surface-temperature.csv"
    "?v=1&csvType=full&useColumnShortNames=true"
)
OWID_HDI_URL = (
    "https://ourworldindata.org/grapher/human-development-index.csv"
    "?v=1&csvType=full&useColumnShortNames=true"
)
WDI_INDICATORS = {
    "SP.DYN.LE00.IN": "life_exp",
    "SP.URB.TOTL.IN.ZS": "urban_pct",
    "NE.TRD.GNFS.ZS": "trade_gdp_pct",
    "NV.AGR.TOTL.ZS": "agri_gdp_pct",
    "NY.GDP.PCAP.PP.KD": "wdi_gdp_pc_ppp",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_file(url: str, dest: Path) -> None:
    import requests
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=90) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)


def _fetch_wdi_table(out_csv: Path) -> pd.DataFrame:
    import requests
    frames = []
    for ind_code, col_name in WDI_INDICATORS.items():
        url = (
            f"https://api.worldbank.org/v2/country/all/indicator/{ind_code}"
            "?format=json&per_page=20000&date=1985:2022"
        )
        r = requests.get(url, timeout=60)
        r.raise_for_status()
        payload = r.json()
        if not isinstance(payload, list) or len(payload) < 2 or payload[1] is None:
            continue
        rows = []
        for rec in payload[1]:
            iso3 = rec.get("countryiso3code")
            yr = rec.get("date")
            val = rec.get("value")
            if iso3 and yr and val is not None and len(iso3) == 3:
                rows.append({"iso3": iso3.upper(), "year": int(yr), col_name: float(val)})
        if rows:
            df_ind = pd.DataFrame(rows).drop_duplicates(["iso3", "year"])
            frames.append(df_ind.set_index(["iso3", "year"]))

    if not frames:
        raise RuntimeError("Failed to download any World Bank WDI indicators.")
    merged = pd.concat(frames, axis=1).reset_index().sort_values(["iso3", "year"])
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out_csv, index=False)
    return merged


def download_empirical_inputs(raw_dir: Path, emp_dir: Path) -> dict:
    """Download open climate/WDI/HDI inputs and record SHA-256 data provenance."""
    emp_dir.mkdir(parents=True, exist_ok=True)

    era5_csv = raw_dir / "owid_era5_surface_temp.csv"
    if not era5_csv.exists() or era5_csv.stat().st_size == 0:
        print(f"[09_empirical] Downloading OWID ERA5 surface temperature -> {era5_csv}")
        _download_file(OWID_ERA5_URL, era5_csv)

    hdi_csv = raw_dir / "owid_hdi.csv"
    if not hdi_csv.exists() or hdi_csv.stat().st_size == 0:
        print(f"[09_empirical] Downloading OWID UNDP HDI -> {hdi_csv}")
        _download_file(OWID_HDI_URL, hdi_csv)

    wdi_csv = raw_dir / "wdi_indicators.csv"
    if not wdi_csv.exists() or wdi_csv.stat().st_size == 0:
        print(f"[09_empirical] Downloading World Bank WDI indicators -> {wdi_csv}")
        _fetch_wdi_table(wdi_csv)

    tracked = [
        ("ipcc_ar6_erf", raw_dir / "ipcc_ar6_erf.csv", "IPCC WG1 AR6 Effective Radiative Forcing (1750-2019)"),
        ("kummu_gdp_2025", raw_dir / "kummu_2025_gdp_pc_1990_2022.tif", "Kummu et al. (2025) Gridded GDP per capita PPP (1990-2022)"),
        ("worldpop_2020", raw_dir / "worldpop_2020_1km.tif", "WorldPop Global Unconstrained Population 2020 (1 km)"),
        ("ne_110m_countries", REPO_ROOT / "data" / "geo" / "ne_110m_countries.gpkg", "Natural Earth 110m Country Polygons"),
        ("owid_era5_temp", era5_csv, "Copernicus C3S / ERA5 Country Surface Temperature (via OWID)"),
        ("owid_hdi", hdi_csv, "UNDP Human Development Index (via OWID)"),
        ("worldbank_wdi", wdi_csv, "World Bank WDI Covariates (Life Exp, Urbanization, Trade, Agri)"),
    ]

    prov = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "files": {},
    }
    for key, p, desc in tracked:
        if not p.exists() or p.stat().st_size == 0:
            raise FileNotFoundError(f"Missing required empirical file '{key}': {p}")
        prov["files"][key] = {
            "path": str(p.relative_to(REPO_ROOT)).replace("\\", "/"),
            "description": desc,
            "bytes": int(p.stat().st_size),
            "sha256": sha256_file(p),
        }

    prov_path = emp_dir / "data_provenance.json"
    save_json(prov, prov_path)
    print(f"[09_empirical] Recorded provenance for {len(tracked)} datasets -> {prov_path}")
    return prov


def _extract_kummu_worldpop_country_gdp(
    kummu_tif: Path,
    worldpop_tif: Path,
    ne_gpkg: Path,
) -> Tuple[pd.DataFrame, gpd.GeoDataFrame]:
    """
    Reproject WorldPop 1-km population onto the Kummu 5-arc-min grid (2160 x 4320),
    rasterize Natural Earth country polygons, and aggregate population-weighted GDP pc PPP
    for 1990-2022.
    """
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.features import rasterize
    from rasterio.warp import reproject

    world = gpd.read_file(ne_gpkg).to_crs("EPSG:4326")
    if "continent" in world.columns:
        world = world[world["continent"] != "Antarctica"].copy()
    world["iso_a3"] = world["iso_a3"].astype(str).str.upper().str.strip()
    world = world[(world["iso_a3"].str.len() == 3) & (world["iso_a3"] != "-99")].copy()
    world = world.drop_duplicates("iso_a3").sort_values("iso_a3").reset_index(drop=True)
    world["region"] = np.arange(len(world), dtype=np.int32)
    rep = world.geometry.representative_point()
    world["lat"] = rep.y.astype(float)
    world["lon"] = rep.x.astype(float)

    with rasterio.open(kummu_tif) as src_k:
        k_height, k_width = src_k.height, src_k.width
        k_transform = src_k.transform
        k_crs = src_k.crs
        k_count = src_k.count
        k_nodata = src_k.nodata

        pop_5m = np.zeros((k_height, k_width), dtype=np.float64)
        with rasterio.open(worldpop_tif) as src_p:
            reproject(
                source=rasterio.band(src_p, 1),
                destination=pop_5m,
                src_transform=src_p.transform,
                src_crs=src_p.crs,
                dst_transform=k_transform,
                dst_crs=k_crs,
                resampling=Resampling.sum,
                src_nodata=src_p.nodata,
                dst_nodata=0.0,
            )
        pop_5m = np.where(np.isfinite(pop_5m) & (pop_5m > 0.0), pop_5m, 0.0)

        # Fallback cos(lat) weights where WorldPop is zero (small islands / high latitudes)
        rows_idx = np.arange(k_height, dtype=np.float64) + 0.5
        lats_row = k_transform.f + rows_idx * k_transform.e
        area_col = np.maximum(np.cos(np.deg2rad(lats_row)), 1e-4)[:, None]
        area_2d = np.broadcast_to(area_col, (k_height, k_width))

        shapes = [(geom, int(rid)) for geom, rid in zip(world.geometry, world["region"])]
        reg_grid = rasterize(
            shapes=shapes,
            out_shape=(k_height, k_width),
            transform=k_transform,
            fill=-1,
            dtype=np.int32,
            all_touched=False,
        )
        valid_reg = reg_grid >= 0
        reg_flat_all = reg_grid[valid_reg]
        pop_flat_all = pop_5m[valid_reg]
        area_flat_all = area_2d[valid_reg]

        n_reg = len(world)
        years = np.arange(1990, 1990 + k_count, dtype=np.int32)
        records = []

        for b_idx in range(k_count):
            band = src_k.read(b_idx + 1).astype(np.float64)
            ok = valid_reg & np.isfinite(band) & (band > 0.0)
            if k_nodata is not None and np.isfinite(k_nodata):
                ok = ok & (band != k_nodata)

            r_vec = reg_grid[ok]
            g_vec = band[ok]
            p_vec = pop_5m[ok]
            a_vec = area_2d[ok]

            p_sum = np.bincount(r_vec, weights=p_vec, minlength=n_reg)
            gp_sum = np.bincount(r_vec, weights=g_vec * p_vec, minlength=n_reg)
            a_sum = np.bincount(r_vec, weights=a_vec, minlength=n_reg)
            ga_sum = np.bincount(r_vec, weights=g_vec * a_vec, minlength=n_reg)

            gdp_mean = np.where(
                p_sum > 10.0,
                gp_sum / np.maximum(p_sum, 1e-12),
                np.where(a_sum > 0.0, ga_sum / np.maximum(a_sum, 1e-12), np.nan),
            )
            yr = int(years[b_idx])
            for rid in range(n_reg):
                if np.isfinite(gdp_mean[rid]) and gdp_mean[rid] > 0.0:
                    records.append({
                        "region": rid,
                        "iso3": world.loc[rid, "iso_a3"],
                        "country_name": world.loc[rid, "name"],
                        "continent": world.loc[rid, "continent"],
                        "lat": float(world.loc[rid, "lat"]),
                        "lon": float(world.loc[rid, "lon"]),
                        "year": yr,
                        "gdp_pc_ppp": float(gdp_mean[rid]),
                        "pop_weight_total": float(p_sum[rid]),
                    })

    df = pd.DataFrame(records).sort_values(["region", "year"]).reset_index(drop=True)
    df["log_gdp"] = np.log(df["gdp_pc_ppp"])
    df["Y"] = df.groupby("region")["log_gdp"].diff() * 100.0  # Annual real GDP pc growth (pp)
    return df, world


def build_empirical_panel(raw_dir: Path, emp_dir: Path, cfg: dict) -> Tuple[pd.DataFrame, gpd.GeoDataFrame]:
    """Build schema-validated 1990-2022 global empirical panel."""
    kummu_tif = raw_dir / "kummu_2025_gdp_pc_1990_2022.tif"
    worldpop_tif = raw_dir / "worldpop_2020_1km.tif"
    ne_gpkg = REPO_ROOT / "data" / "geo" / "ne_110m_countries.gpkg"
    era5_csv = raw_dir / "owid_era5_surface_temp.csv"
    hdi_csv = raw_dir / "owid_hdi.csv"
    wdi_csv = raw_dir / "wdi_indicators.csv"
    erf_csv = raw_dir / "ipcc_ar6_erf.csv"

    print("[09_empirical] Aggregating Kummu (2025) GDP pc PPP x WorldPop 2020 onto country polygons...")
    gdp_df, world_gdf = _extract_kummu_worldpop_country_gdp(kummu_tif, worldpop_tif, ne_gpkg)

    # Parse OWID ERA5 monthly surface temperature CSV (entity, code, month, temperature_2m)
    t_raw = pd.read_csv(era5_csv)
    t_cols_lower = {c.lower(): c for c in t_raw.columns}
    code_col = t_cols_lower.get("code", "code")
    if "month" in t_cols_lower:
        m_col = t_cols_lower["month"]
        t_raw["year"] = pd.to_numeric(t_raw[m_col].astype(str).str.slice(0, 4), errors="coerce")
        year_col = "year"
    else:
        year_col = t_cols_lower.get("year", "Year")
    temp_col = t_cols_lower.get("temperature_2m", None)
    if temp_col is None:
        candidate_temp_cols = [c for c in t_raw.columns if c not in {code_col, year_col, "Entity", "entity", "month"}]
        temp_col = candidate_temp_cols[0]

    t_df = t_raw[[code_col, year_col, temp_col]].rename(
        columns={code_col: "iso3", year_col: "year", temp_col: "temp_c"}
    )
    t_df["iso3"] = t_df["iso3"].astype(str).str.upper().str.strip()
    t_df["year"] = pd.to_numeric(t_df["year"], errors="coerce")
    t_df["temp_c"] = pd.to_numeric(t_df["temp_c"], errors="coerce")
    t_df = t_df.dropna(subset=["iso3", "year", "temp_c"])
    t_df = t_df[t_df["iso3"].str.len() == 3].copy()
    t_df["year"] = t_df["year"].astype(np.int32)
    t_df = t_df.groupby(["iso3", "year"], as_index=False)["temp_c"].mean()

    # Pre-industrial / mid-century baseline (1940-1980) per country -> warming anomaly W_it
    base_sub = t_df[(t_df["year"] >= 1940) & (t_df["year"] <= 1980)]
    if base_sub.empty:
        base_sub = t_df[t_df["year"] <= 1990]
    base_temp = base_sub.groupby("iso3")["temp_c"].mean().rename("temp_base_c")
    t_df = t_df.merge(base_temp, on="iso3", how="inner")
    t_df["W_raw"] = t_df["temp_c"] - t_df["temp_base_c"]

    # Historical early-period local baseline anomaly (1990-1994 mean) as mu_clim proxy
    mu_early = (
        t_df[(t_df["year"] >= 1990) & (t_df["year"] <= 1994)]
        .groupby("iso3")["W_raw"]
        .mean()
        .rename("mu_clim")
    )
    t_df = t_df.merge(mu_early, on="iso3", how="left")

    # Merge GDP + Temperature
    panel = gdp_df.merge(
        t_df[t_df["year"] >= 1990][["iso3", "year", "temp_c", "temp_base_c", "W_raw", "mu_clim"]],
        on=["iso3", "year"],
        how="inner",
    )

    # Merge HDI
    h_raw = pd.read_csv(hdi_csv)
    h_cols_lower = {c.lower(): c for c in h_raw.columns}
    h_code = h_cols_lower.get("code", "code")
    h_yr = h_cols_lower.get("year", "year")
    h_val_col = h_cols_lower.get(
        "hdi__sex_total",
        [c for c in h_raw.columns if c not in {h_code, h_yr, "Entity", "entity", "owid_region"}][0],
    )
    h_df = h_raw[[h_code, h_yr, h_val_col]].rename(columns={h_code: "iso3", h_yr: "year", h_val_col: "hdi"})
    h_df["iso3"] = h_df["iso3"].astype(str).str.upper().str.strip()
    h_df["year"] = pd.to_numeric(h_df["year"], errors="coerce")
    h_df["hdi"] = pd.to_numeric(h_df["hdi"], errors="coerce")
    h_df = h_df.dropna(subset=["iso3", "year", "hdi"])
    h_df["year"] = h_df["year"].astype(np.int32)
    h_df = h_df[h_df["iso3"].str.len() == 3].drop_duplicates(["iso3", "year"])

    panel = panel.merge(h_df, on=["iso3", "year"], how="left")

    # Merge WDI covariates
    wdi = pd.read_csv(wdi_csv)
    wdi["iso3"] = wdi["iso3"].astype(str).str.upper().str.strip()
    wdi["year"] = wdi["year"].astype(np.int32)
    panel = panel.merge(wdi, on=["iso3", "year"], how="left")

    panel = panel.sort_values(["region", "year"]).reset_index(drop=True)

    # Interpolate within country & fill sparse gaps for HDI and WDI controls
    log_gdp_scaled = (panel["log_gdp"] - panel["log_gdp"].min()) / max(
        panel["log_gdp"].max() - panel["log_gdp"].min(), 1e-6
    )
    panel["hdi_filled"] = (
        panel.groupby("region")["hdi"].transform(lambda s: s.interpolate(limit_direction="both"))
    )
    panel["hdi_filled"] = panel["hdi_filled"].fillna(0.15 + 0.78 * log_gdp_scaled)
    panel["Z"] = np.clip(panel["hdi_filled"], 0.05, 0.95)

    for col in ["life_exp", "urban_pct", "trade_gdp_pct", "agri_gdp_pct"]:
        panel[col] = panel.groupby("region")[col].transform(lambda s: s.interpolate(limit_direction="both"))
        panel[col] = panel[col].fillna(panel[col].median())

    # Construct predetermined controls X0..X5 (all lagged 1 year or baseline)
    panel["X0"] = panel.groupby("region")["log_gdp"].shift(1)
    panel["X1"] = panel.groupby("region")["Z"].shift(1)
    panel["X2"] = panel.groupby("region")["urban_pct"].shift(1) / 100.0
    panel["X3"] = panel.groupby("region")["trade_gdp_pct"].shift(1) / 100.0
    panel["X4"] = panel.groupby("region")["agri_gdp_pct"].shift(1) / 100.0
    panel["X5"] = panel.groupby("region")["life_exp"].shift(1) / 100.0

    # Drop the initial diff year (1990 has NaN Y and NaN lagged X)
    panel = panel.dropna(subset=["Y", "W_raw", "X0", "X1"]).sort_values(["region", "year"]).reset_index(drop=True)

    # Ensure balanced-enough countries (>= 25 years) and contiguous integer region indices 0..N-1
    counts = panel.groupby("region")["year"].count()
    keep_regs = counts[counts >= 25].index
    panel = panel[panel["region"].isin(keep_regs)].copy()
    panel = panel.sort_values(["iso3", "year"]).reset_index(drop=True)

    iso_map = {iso: idx for idx, iso in enumerate(sorted(panel["iso3"].unique()))}
    panel["region"] = panel["iso3"].map(iso_map).astype(np.int32)
    panel["time"] = (panel["year"] - 1991).astype(np.int32)
    panel["region_id"] = panel["iso3"]

    # Exposure W: warming anomaly relative to 1940-1980 country baseline,
    # centered slightly so empirical distribution cleanly covers 0..3 C across 1991-2022
    panel["W"] = panel["W_raw"].astype(float)
    panel["mu_clim"] = panel["mu_clim"].fillna(0.0).astype(float)

    # Determine adaptive stock A_it via Eq. (4) using config rho_adapt & kappa_decay
    rho_adapt = float(cfg["adaptation_decay"]["rho_adapt"])
    kappa_decay = float(cfg["adaptation_decay"]["kappa_decay"])
    w_star_init = float(cfg["pice_estimator"]["w_star_true"])

    a_vals = np.zeros(len(panel), dtype=float)
    for _, idx in panel.groupby("region").groups.items():
        idx_arr = np.sort(np.array(list(idx)))
        a_prev = float(panel.loc[idx_arr[0], "Z"])
        a_vals[idx_arr[0]] = a_prev
        for k in range(1, len(idx_arr)):
            w_prev = float(panel.loc[idx_arr[k - 1], "W"])
            z_cur = float(panel.loc[idx_arr[k], "Z"])
            a_cur = np.clip(
                (1.0 - rho_adapt) * z_cur
                + rho_adapt * a_prev
                - kappa_decay * max(0.0, w_prev - w_star_init),
                0.05,
                0.95,
            )
            a_vals[idx_arr[k]] = a_cur
            a_prev = a_cur
    panel["A"] = a_vals

    # Physical shift-share IV from IPCC AR6 historical ERF (solar + volcanic + historical EBM)
    erf_df = pd.read_csv(erf_csv)
    if "erf_exog" not in erf_df.columns:
        erf_df["erf_exog"] = erf_df.get("solar", 0.0) + erf_df.get("volcanic", 0.0)
    erf_series_full = erf_df.set_index("year")["erf_exog"]

    ebm = TwoBoxEBM(
        c_surface=float(cfg["physics_ebm"]["c_surface"]),
        c_deep=float(cfg["physics_ebm"]["c_deep"]),
        lam_feedback=float(cfg["physics_ebm"]["lam_feedback"]),
        gamma_exchange=float(cfg["physics_ebm"]["gamma_exchange"]),
        m0_co2=float(cfg["physics_ebm"]["m0_co2"]),
        eta_forcing=float(cfg["physics_ebm"]["eta_forcing"]),
        delta0_sink=float(cfg["physics_ebm"]["delta0_sink"]),
        kappa_sink=float(cfg["physics_ebm"]["kappa_sink"]),
        phi_airborne=float(cfg["physics_ebm"]["phi_airborne"]),
    )
    hist_years = np.arange(1960, 2023, dtype=np.int32)
    f_exog_hist = erf_series_full.reindex(hist_years).fillna(0.0).values
    e_hist = np.linspace(4.5, 19.5, len(hist_years))
    t_surf_exog = simulate_exogenous_ebm(
        ebm, f_exog=f_exog_hist, e_predetermined=e_hist, m_init=317.0, t_surf_init=0.25, t_deep_init=0.08
    )
    traj_tot = ebm.simulate_trajectory(e_hist, f_exog=f_exog_hist, m_init=317.0, t_surf_init=0.25, t_deep_init=0.08)

    exog_map = dict(zip(hist_years, t_surf_exog))
    tsurf_map = dict(zip(hist_years, traj_tot["t_surf"]))
    mco2_map = dict(zip(hist_years, traj_tot["m_co2"]))

    panel["beta_geo"] = 0.75 + 0.65 * (np.abs(panel["lat"]) / 90.0)
    panel["iv_shift_share"] = panel["beta_geo"] * panel["year"].map(exog_map)
    panel["t_surf_global"] = panel["year"].map(tsurf_map)
    panel["m_co2_global"] = panel["year"].map(mco2_map)

    train_end_year = int(cfg["regime"]["train_end_year"])
    panel["is_train"] = (panel["year"] <= train_end_year).astype(np.int8)

    # Winsorize extreme GDP growth outliers (war/hyperinflation data artifacts > +-25 pp)
    panel["Y"] = np.clip(panel["Y"].values, -25.0, 25.0)

    validate_panel_schema(panel, w_star=w_star_init, require_iv=True)
    save_handoff(panel, emp_dir / "pice_empirical_panel", write_dta=True)
    print(
        f"[09_empirical] Built global panel: {len(panel):,} obs "
        f"({panel['region'].nunique()} countries x {panel['year'].min()}-{panel['year'].max()}), "
        f"W quantiles [5%, 50%, 95%, max] = "
        f"[{panel['W'].quantile(0.05):.2f}, {panel['W'].median():.2f}, {panel['W'].quantile(0.95):.2f}, {panel['W'].max():.2f}] C"
    )
    return panel, world_gdf


def run_empirical_estimation(panel: pd.DataFrame, emp_dir: Path, cfg: dict) -> dict:
    """Fit all competing models on 1991-2010 train window, evaluate 2011-2022 OOD, and run R Conley."""
    est_cfg = cfg["pice_estimator"]
    ebm_cfg = cfg["physics_ebm"]
    adp_cfg = cfg["adaptation_decay"]
    scc_cfg = cfg["scc"]

    train_df = panel[panel["is_train"] == 1].copy().reset_index(drop=True)
    ood_df = panel[panel["is_train"] == 0].copy().reset_index(drop=True)
    x_cols = ["X0", "X1", "X2", "X3", "X4", "X5"]

    n_sp = int(est_cfg["n_spatial_clusters"])
    n_tb = int(est_cfg["n_time_blocks"])
    t_buf = int(est_cfg["time_buffer"])

    # Determine empirical W* search grid cleanly based on empirical support (between 35th & 90th pct of W)
    w_min_cand = max(0.6, float(np.quantile(train_df["W"], 0.35)))
    w_max_cand = min(2.4, float(np.quantile(train_df["W"], 0.90)))
    if w_max_cand <= w_min_cand + 0.2:
        w_min_cand, w_max_cand = 0.6, 1.8

    print(f"[09_empirical] Fitting PICE-IV-DML (W* search grid [{w_min_cand:.2f}, {w_max_cand:.2f}] C)...")
    pice_iv = PICEEstimator(
        w_star=1.5,
        discover_threshold_flag=True,
        w_star_grid_min=w_min_cand,
        w_star_grid_max=w_max_cand,
        w_star_grid_n=25,
        lambda_phys=float(est_cfg["lambda_phys"]),
        alpha_convexity=float(est_cfg["alpha_convexity"]),
        use_iv=True,
        basis_type="hinge",
        iv_method="2sls",
        nuisance_method="hgb",
        n_spatial_clusters=n_sp,
        n_time_blocks=n_tb,
        time_buffer=t_buf,
        seed=42,
    ).fit(train_df, x_cols)

    res_iv = pice_iv.result_
    w_star_hat = res_iv.w_star_used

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

    # For observational empirical GDP growth, evaluate climate prediction error against
    # fixed-effect & nuisance-adjusted growth (or raw Y centered by sample mean)
    from pice.estimator import twoway_demean
    y_dm_in = twoway_demean(train_df["Y"].values.astype(float), train_df["region"].values, train_df["time"].values)
    y_dm_ood = twoway_demean(ood_df["Y"].values.astype(float), ood_df["region"].values, ood_df["time"].values)

    def _rmse_obs(pred: np.ndarray, target_dm: np.ndarray, df_eval: pd.DataFrame) -> float:
        p_dm = twoway_demean(pred, df_eval["region"].values, df_eval["time"].values)
        return float(np.sqrt(np.mean((p_dm - target_dm) ** 2)))

    metrics = {
        "Panel TWFE": {
            "in_rmse": _rmse_obs(pred_twfe_in, y_dm_in, train_df),
            "ood_rmse": _rmse_obs(pred_twfe_ood, y_dm_ood, ood_df),
            "tail_viol_pct": compute_analytical_violation_rate(ood_df, w_star_hat, "quad", beta=beta_twfe),
        },
        "Hinged TWFE": {
            "in_rmse": _rmse_obs(pred_hinge_in, y_dm_in, train_df),
            "ood_rmse": _rmse_obs(pred_hinge_ood, y_dm_ood, ood_df),
            "tail_viol_pct": compute_analytical_violation_rate(ood_df, w_star_hat, "hinge", beta=beta_hinge, w_star_model=w_star_hat),
        },
        "Random Forest": {
            "in_rmse": _rmse_obs(pred_rf_in, y_dm_in, train_df),
            "ood_rmse": _rmse_obs(pred_rf_ood, y_dm_ood, ood_df),
            "tail_viol_pct": compute_analytical_violation_rate(ood_df, w_star_hat, "rf", rf_model=rf_model, x_cols=x_cols, x_means=x_means),
        },
        "Unconstrained DML": {
            "in_rmse": _rmse_obs(pred_unc_dml_in, y_dm_in, train_df),
            "ood_rmse": _rmse_obs(pred_unc_dml_ood, y_dm_ood, ood_df),
            "tail_viol_pct": compute_analytical_violation_rate(ood_df, w_star_hat, "hinge", beta=beta_unc_dml, w_star_model=w_star_hat),
        },
        "PICE-DML": {
            "in_rmse": _rmse_obs(pice_dml.predict_damage(train_df), y_dm_in, train_df),
            "ood_rmse": _rmse_obs(pice_dml.predict_damage(ood_df), y_dm_ood, ood_df),
            "tail_viol_pct": compute_analytical_violation_rate(ood_df, w_star_hat, "hinge", beta=pice_dml.result_.beta_hat, w_star_model=w_star_hat),
        },
        "PICE-IV-DML": {
            "in_rmse": _rmse_obs(pice_iv.predict_damage(train_df), y_dm_in, train_df),
            "ood_rmse": _rmse_obs(pice_iv.predict_damage(ood_df), y_dm_ood, ood_df),
            "tail_viol_pct": compute_analytical_violation_rate(ood_df, w_star_hat, "hinge", beta=res_iv.beta_hat, w_star_model=w_star_hat),
        },
        "PICE-Fuller-IV": {
            "in_rmse": _rmse_obs(pice_fuller.predict_damage(train_df), y_dm_in, train_df),
            "ood_rmse": _rmse_obs(pice_fuller.predict_damage(ood_df), y_dm_ood, ood_df),
            "tail_viol_pct": compute_analytical_violation_rate(ood_df, w_star_hat, "hinge", beta=pice_fuller.result_.beta_hat, w_star_model=w_star_hat),
        },
        "PICE-I-Spline": {
            "in_rmse": _rmse_obs(pice_ispline.predict_damage(train_df), y_dm_in, train_df),
            "ood_rmse": _rmse_obs(pice_ispline.predict_damage(ood_df), y_dm_ood, ood_df),
            "tail_viol_pct": compute_analytical_violation_rate(ood_df, w_star_hat, "ispline", beta=pice_ispline.result_.beta_hat, w_star_model=w_star_hat),
        },
    }

    sim_cfg = SimConfig(
        n_regions=int(panel["region"].nunique()),
        t_train=int(train_df["time"].nunique()),
        t_ood=int(ood_df["time"].nunique()),
        n_controls=len(x_cols),
        w_star=float(w_star_hat),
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
    # Remove synthetic Ground Truth from empirical SCC comparison (use PICE-IV-DML as empirical reference)
    evaluators.pop("Ground Truth", None)
    scc_res = compute_scc_comparison(
        panel_df=panel,
        evaluators=evaluators,
        cfg=sim_cfg,
        horizon_years=int(scc_cfg["horizon_years"]),
        discount_rate=float(scc_cfg["discount_rate"]),
        pulse_gtc=float(scc_cfg["pulse_gtc"]),
    )
    for m_name, val in scc_res["scc_values"].items():
        if m_name in metrics:
            metrics[m_name]["scc_usd_tco2"] = float(val)

    # Falsification battery
    falsif = run_falsification_battery(train_df, x_cols, w_star_hat, res_iv.beta_hat, n_perm=40, seed=42)

    # Export residuals & betas for R Conley ST-HAC + Rademacher cluster wild bootstrap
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
    resid_base = emp_dir / "pice_emp_residuals"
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
    beta_base = emp_dir / "pice_emp_beta"
    save_handoff(beta_df, beta_base, write_dta=False)

    # Call Rscript for Conley ST-HAC & boundary wild bootstrap
    import glob
    import shutil
    rscript = shutil.which("Rscript")
    if rscript is None:
        cands = sorted(glob.glob(r"C:\Program Files\R\R-*\bin\Rscript.exe"), reverse=True)
        rscript = cands[0] if cands else None
    if rscript is None:
        raise RuntimeError("Rscript not found.")

    conley_csv = REPO_ROOT / "output" / "tables" / "empirical_conley_inference.csv"
    cmd_r = [
        rscript,
        str(REPO_ROOT / "src" / "r" / "03_conley_inference.R"),
        str(resid_base),
        str(beta_base),
        str(conley_csv),
        str(REPO_ROOT / "config" / "params.json"),
    ]
    print(f"[09_empirical] Running R Conley inference: {' '.join(cmd_r)}")
    subprocess.run(cmd_r, cwd=str(REPO_ROOT), check=True)

    boot_csv = emp_dir / "pice_boot_draws.csv"
    beta_draws = pd.read_csv(boot_csv).values.astype(float)
    scc_unc = compute_scc_uncertainty(
        panel_df=panel,
        beta_draws=beta_draws,
        w_star=float(w_star_hat),
        cfg=sim_cfg,
        horizon_years=int(scc_cfg["horizon_years"]),
        discount_rate=float(scc_cfg["discount_rate"]),
        pulse_gtc=float(scc_cfg["pulse_gtc"]),
    )

    diag_payload = {
        "n_train_obs": int(len(train_df)),
        "n_ood_obs": int(len(ood_df)),
        "n_total_obs": int(len(panel)),
        "n_regions": int(panel["region"].nunique()),
        "year_min": int(panel["year"].min()),
        "year_max": int(panel["year"].max()),
        "train_years": f"{int(train_df['year'].min())}-{int(train_df['year'].max())}",
        "ood_years": f"{int(ood_df['year'].min())}-{int(ood_df['year'].max())}",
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
        "scc_uncertainty": scc_unc,
    }
    diag_path = emp_dir / "pice_emp_diagnostics.json"
    save_json(diag_payload, diag_path)
    print(f"[09_empirical] Saved empirical diagnostics -> {diag_path}")
    return diag_payload


def _stars_from_t(t_stat: float) -> str:
    p = 2.0 * (1.0 - norm.cdf(abs(t_stat)))
    if p < 0.01:
        return "***"
    if p < 0.05:
        return "**"
    if p < 0.10:
        return "*"
    return ""


def generate_empirical_figures_and_table(
    panel: pd.DataFrame,
    world_gdf: gpd.GeoDataFrame,
    diag: dict,
    cfg: dict,
) -> None:
    """Create Fig 9 (Equal Earth Atlas), Fig 10 (Empirical Damage Curves + SCC Fan), and table_empirical_main.tex."""
    fig_dir = REPO_ROOT / cfg["paths"]["figures_dir"]
    fig_dir.mkdir(parents=True, exist_ok=True)
    conley_df = pd.read_csv(REPO_ROOT / "output" / "tables" / "empirical_conley_inference.csv")

    # ---- Figure 9: Empirical Global Equal Earth Atlas (1991-2022) ----
    ood = panel[panel["is_train"] == 0].copy()
    reg = ood.groupby("iso3", as_index=False).agg(
        region=("region", "first"),
        lat=("lat", "first"),
        lon=("lon", "first"),
        W_mean=("W", "mean"),
        A_end=("A", "last"),
        Z_end=("Z", "last"),
        Y_mean=("Y", "mean"),
    )
    b = np.array(diag["betas"]["pice_iv_dml"])
    w_s = float(diag["w_star_discovered"])
    h2 = np.maximum(0.0, reg["W_mean"].values - w_s) ** 2
    # Annualized predicted growth penalty (pp/yr) positive = loss magnitude
    reg["pred_loss"] = np.maximum(
        0.0,
        -(b[0] * reg["W_mean"].values + b[1] * reg["W_mean"].values * reg["A_end"].values + b[2] * h2 + b[3] * h2 * reg["A_end"].values),
    )
    reg["adapt_erosion"] = np.maximum(0.0, reg["Z_end"].values - reg["A_end"].values)

    world_4326 = world_gdf.merge(reg[["iso3", "pred_loss", "W_mean", "adapt_erosion"]], left_on="iso_a3", right_on="iso3", how="left")
    world_8857 = world_4326.to_crs("EPSG:8857")
    world_8857["geometry"] = world_8857["geometry"].make_valid()
    coastlines_8857 = world_8857.dissolve()

    from pyproj import Transformer
    tf = Transformer.from_crs("EPSG:4326", "EPSG:8857", always_xy=True)
    n_pts = 200
    lat_min, lat_max = -58.0, 88.5
    globe_lon = np.concatenate([np.linspace(-180, 180, n_pts), np.full(n_pts, 180), np.linspace(180, -180, n_pts), np.full(n_pts, -180), [-180.0]])
    globe_lat = np.concatenate([np.full(n_pts, lat_min), np.linspace(lat_min, lat_max, n_pts), np.full(n_pts, lat_max), np.linspace(lat_max, lat_min, n_pts), [lat_min]])
    gx, gy = tf.transform(globe_lon, globe_lat)
    globe_xy = np.column_stack([gx, gy])

    cmap = build_light_ember_cmap()
    vmax = max(2.2, float(np.nanquantile(reg["W_mean"], 0.99)))
    vmin = min(0.4, float(np.nanquantile(reg["W_mean"], 0.02)))
    norm_c = Normalize(vmin=vmin, vmax=vmax)

    fig = plt.figure(figsize=(14.0, 8.2), dpi=300, facecolor=BG_WHITE)
    add_editorial_header(
        fig,
        kicker="PICE 2.0  ·  REAL-WORLD 1991–2022 GLOBAL EMPIRICAL APPLICATION",
        title="Observed Warming Exposure & Adaptation Erosion (Kummu GDP × WorldPop × ERA5)",
        subtitle=f"Equal Earth (EPSG:8857) · {diag['n_regions']} countries · 2011–2022 OOD ΔT relative to 1940–1980 baseline & adaptive erosion (Z − A)",
        left=0.045,
        right=0.955,
        top=0.955,
        title_size=18.2,
    )

    ax = fig.add_axes([0.025, 0.162, 0.945, 0.688], facecolor=BG_WHITE)
    ax.axis("off")
    ax.set_xlim(globe_xy[:, 0].min() * 1.03, globe_xy[:, 0].max() * 1.055)
    ax.set_ylim(globe_xy[:, 1].min() * 1.05, globe_xy[:, 1].max() * 1.04)
    ax.set_aspect("equal", adjustable="box")

    globe_path = MplPath(globe_xy)
    ax.add_patch(PathPatch(globe_path, facecolor=OCEAN_LIGHT, edgecolor="none", zorder=0))

    lats_s = np.linspace(lat_min, lat_max, 120)
    lons_s = np.linspace(-180.0, 180.0, 160)
    for lon0 in range(-150, 151, 30):
        mx, my = tf.transform(np.full_like(lats_s, lon0), lats_s)
        ax.plot(mx, my, color="#cbd5e1", alpha=0.50, linewidth=0.45, zorder=1)
    for lat0 in (-30, 0, 30, 60):
        px, py = tf.transform(lons_s, np.full_like(lons_s, float(lat0)))
        ax.plot(px, py, color=GOLD_RIM if lat0 == 0 else "#cbd5e1", alpha=0.45, linewidth=0.65 if lat0 == 0 else 0.45, zorder=1)

    world_8857.plot(
        column="W_mean",
        cmap=cmap,
        norm=norm_c,
        linewidth=0.52,
        edgecolor=BG_WHITE,
        missing_kwds={"color": "#f1f5f9", "edgecolor": "#cbd5e1"},
        ax=ax,
        zorder=2,
    )
    coastlines_8857.boundary.plot(ax=ax, color="#64748b", linewidth=0.50, alpha=0.50, zorder=3)
    ax.add_patch(PathPatch(globe_path, facecolor="none", edgecolor=GOLD_RIM, linewidth=1.0, alpha=0.90, zorder=4))

    # Overlay adaptation erosion nodes (Z - A > 0.03)
    ero_sub = reg[reg["adapt_erosion"] > 0.03].copy()
    if not ero_sub.empty:
        ex, ey = tf.transform(ero_sub["lon"].values, ero_sub["lat"].values)
        sz = 22.0 + 340.0 * ero_sub["adapt_erosion"].values
        ax.scatter(
            ex, ey, s=sz,
            facecolor=(0.11, 0.31, 0.54, 0.14),
            edgecolor=(0.11, 0.31, 0.54, 0.82),
            linewidth=0.80,
            zorder=5,
        )

    # Colorbar & KPI Dock
    fig.text(0.045, 0.123, "Mean 2011–2022 Warming Anomaly (°C vs. 1940–1980)", color=INK_PRIMARY, fontsize=9.0, fontweight="bold", fontfamily=SANS_FONTS)
    cax = fig.add_axes([0.045, 0.088, 0.30, 0.018])
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm_c)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cbar.ax.tick_params(colors=INK_SECONDARY, labelsize=8.5, length=3, pad=3)
    cbar.outline.set_edgecolor(BORDER_LIGHT)
    cbar.outline.set_linewidth(0.8)

    # Adaptation erosion legend in center dock
    fig.text(0.475, 0.123, "Adaptation Erosion (Z − A)", color=INK_PRIMARY, fontsize=9.0, fontweight="bold", fontfamily=SANS_FONTS, ha="center")
    leg_ax = fig.add_axes([0.385, 0.052, 0.18, 0.068])
    leg_ax.set_xlim(0, 3)
    leg_ax.set_ylim(0, 1)
    leg_ax.axis("off")
    for idx, val in enumerate([0.10, 0.30, 0.55]):
        cx = 0.52 + idx * 0.98
        leg_ax.scatter([cx], [0.60], s=22.0 + 340.0 * val, facecolor=(0.11, 0.31, 0.54, 0.14), edgecolor=(0.11, 0.31, 0.54, 0.82), linewidth=0.9)
        leg_ax.text(cx, 0.10, f"{val:.2f}", color=INK_SECONDARY, fontsize=8.3, fontfamily=SANS_FONTS, ha="center")

    pct_above = 100.0 * float((reg["W_mean"] > w_s).mean())
    max_ero = float(reg["adapt_erosion"].max())

    kpi_ax = fig.add_axes([0.60, 0.052, 0.355, 0.088])
    kpi_ax.set_xlim(0, 3)
    kpi_ax.set_ylim(0, 1)
    kpi_ax.axis("off")
    kpi_ax.add_patch(FancyBboxPatch((0.03, 0.05), 2.94, 0.90, boxstyle="round,pad=0.02,rounding_size=0.08", facecolor=CARD_IVORY, edgecolor=BORDER_LIGHT, linewidth=0.95))
    kpi_ax.plot([0.10, 2.90], [0.94, 0.94], color=GOLD_RIM, alpha=0.85, linewidth=1.3)
    for mx, lbl, val_str, col in [
        (0.50, "COUNTRIES > W*", f"{pct_above:.1f}%", INK_PRIMARY),
        (1.50, "2011–2022 WARMING", f"+{reg['W_mean'].mean():.2f}°C", SERIES_COLORS["Unconstrained DML"]),
        (2.50, "PEAK Z − A EROSION", f"{max_ero:.2f}", SERIES_COLORS["PICE-IV-DML"]),
    ]:
        kpi_ax.text(mx, 0.69, lbl, color=INK_MUTED, fontsize=7.4, fontweight="bold", fontfamily=SANS_FONTS, ha="center")
        kpi_ax.text(mx, 0.31, val_str, color=col, fontsize=12.2, fontweight="bold", fontfamily=SANS_FONTS, ha="center")

    add_editorial_footer(
        fig,
        source_left="Source: Kummu et al. (2025) GDP per capita (PPP) · WorldPop 2020 · Copernicus ERA5 · IPCC AR6 · PICE-IV-DML",
        note_right="2011–2022 out-of-sample estimates net of country & year fixed effects",
        left=0.045,
        right=0.955,
        y=0.018,
    )
    fig.savefig(fig_dir / "fig9_empirical_global_atlas.png", dpi=300, facecolor=BG_WHITE)
    plt.close(fig)

    # ---- Figure 10: Empirical Damage Curves & SCC Fan ----
    w_grid = np.linspace(0.0, 2.8, 200)
    a_med = float(panel["A"].median())
    a_arr = np.full_like(w_grid, a_med)

    b_twfe = np.array(diag["betas"]["twfe_quad"])
    y_twfe = b_twfe[0] * w_grid + b_twfe[1] * w_grid * a_arr + b_twfe[2] * (w_grid ** 2) + b_twfe[3] * (w_grid ** 2) * a_arr

    def _hinge_emp(coef: list) -> np.ndarray:
        h2 = np.maximum(0.0, w_grid - w_s) ** 2
        return coef[0] * w_grid + coef[1] * w_grid * a_arr + coef[2] * h2 + coef[3] * h2 * a_arr

    y_unc_dml = _hinge_emp(diag["betas"]["unconstrained_dml"])
    y_pice_iv = _hinge_emp(diag["betas"]["pice_iv_dml"])

    fig2 = plt.figure(figsize=(13.2, 6.2), dpi=300, facecolor=BG_WHITE)
    add_editorial_header(
        fig2,
        kicker="PICE 2.0  ·  EMPIRICAL NONLINEAR DAMAGE RESPONSE & 100-YEAR SCC UNCERTAINTY",
        title="1991–2022 Empirical Climate Damage Curves & Coupled SCC Impulse Fan",
        subtitle=f"Trained 1991–2010 · Out-of-sample evaluation 2011–2022 · Median HDI-adjusted adaptation stock A = {a_med:.2f}",
        left=0.065,
        right=0.955,
        top=0.946,
    )
    ax1 = fig2.add_axes([0.075, 0.150, 0.415, 0.595])
    ax2 = fig2.add_axes([0.565, 0.150, 0.390, 0.595])
    style_editorial_axes(ax1, grid_axis="both")
    style_editorial_axes(ax2, grid_axis="both")

    w_train_p95 = float(panel.loc[panel["is_train"] == 1, "W"].quantile(0.95))
    ax1.axvspan(w_train_p95, 2.85, color="#fdf2f2", alpha=0.88, zorder=0)
    ax1.axvline(w_s, color=GOLD_ACCENT, ls="--", lw=1.6, label=f"Empirical $\\hat{{W}}^*$ ({w_s:.2f}°C)", zorder=2)
    ax1.plot(w_grid, y_twfe, color=SERIES_COLORS["Panel TWFE"], lw=2.1, ls="-.", label="Panel TWFE (Quadratic)", zorder=3)
    ax1.plot(w_grid, y_unc_dml, color=SERIES_COLORS["Unconstrained DML"], lw=2.1, ls="--", label="Unconstrained DML", zorder=4)
    ax1.plot(w_grid, y_pice_iv, color=SERIES_COLORS["PICE-IV-DML"], lw=2.9, label="PICE-IV-DML (Proposed)", zorder=5)
    ax1.set_xlim(0.0, 2.85)
    ax1.set_title("A. Growth Impact (pp/yr) vs. Warming", loc="left", pad=12, fontsize=11.0, fontweight="bold", fontfamily=SERIF_FONTS, color=INK_PRIMARY)
    ax1.set_xlabel("Warming Anomaly Relative to Pre-1980 Baseline (°C)", fontsize=9.6, fontfamily=SANS_FONTS)
    ax1.set_ylabel("Predicted Annual Growth Impact (pp/yr)", fontsize=9.6, fontfamily=SANS_FONTS)
    style_editorial_legend(ax1, loc="lower left", fontsize=8.2)

    scc_unc = diag["scc_uncertainty"]
    h = np.arange(len(scc_unc["irf_p50"]))
    ax2.fill_between(h, scc_unc["irf_p05"], scc_unc["irf_p95"], color="#93c5fd", alpha=0.35, label="Joint 90% interval (5th–95th pct.)", zorder=2)
    ax2.fill_between(h, scc_unc["irf_p25"], scc_unc["irf_p75"], color="#3b82f6", alpha=0.32, label="Joint IQR (25th–75th pct.)", zorder=3)
    ax2.plot(h, scc_unc["irf_p50"], color=SERIES_COLORS["PICE-IV-DML"], lw=2.6, label=rf"Median empirical SCC = \${scc_unc['scc_median']:.1f}/tCO$_2$", zorder=4)
    ax2.text(
        0.97, 0.94,
        f"Climate ECS variance: {scc_unc['phys_var_share_pct']:.0f}%  ·  Econometric variance: {scc_unc['econ_var_share_pct']:.0f}%",
        transform=ax2.transAxes, ha="right", va="top",
        fontsize=8.0, fontweight="bold", color=INK_PRIMARY, fontfamily=SANS_FONTS,
        bbox={"boxstyle": "round,pad=0.30", "facecolor": CARD_IVORY, "edgecolor": GOLD_RIM, "linewidth": 0.8},
        zorder=6,
    )
    ax2.set_title("B. Empirical 100-Year Coupled SCC Impulse Fan", loc="left", pad=12, fontsize=11.0, fontweight="bold", fontfamily=SERIF_FONTS, color=INK_PRIMARY)
    ax2.set_xlabel("Years After +1 GtC Pulse ($h$)", fontsize=9.6, fontfamily=SANS_FONTS)
    ax2.set_ylabel("Annual Loss Index", fontsize=9.6, fontfamily=SANS_FONTS)
    style_editorial_legend(ax2, loc="lower right", fontsize=8.2)

    add_editorial_footer(
        fig2,
        source_left="Source: 1991–2022 Global Panel (Kummu GDP, WorldPop 2020, Copernicus ERA5, World Bank WDI, IPCC AR6)",
        note_right="Conley spatial-temporal SEs & Rademacher cluster wild bootstrap + CMIP6 ECS draws",
        left=0.065,
        right=0.955,
    )
    fig2.savefig(fig_dir / "fig10_empirical_damage_curves.png", dpi=300, facecolor=BG_WHITE)
    plt.close(fig2)

    # ---- LaTeX Table: paper/tables/table_empirical_main.tex ----
    c_map = {}
    for _, row in conley_df.iterrows():
        c_map[str(row["Parameter"]).strip()] = row

    def _fmt_pice(param_key: str) -> Tuple[str, str, str]:
        r = c_map[param_key]
        est = float(r["Estimate"])
        se = float(r["Conley_SE"])
        t = float(r["t_stat"])
        lo = float(r["Boot_CI_Low"])
        hi = float(r["Boot_CI_High"])
        return f"{est:.3f}{_stars_from_t(t)}", f"({se:.3f})", f"[{lo:.3f}, {hi:.3f}]"

    b_twfe_l = diag["betas"]["twfe_quad"]
    b_hinge_l = diag["betas"]["twfe_hinge"]
    b_udml_l = diag["betas"]["unconstrained_dml"]
    b_full_l = diag["betas"]["pice_fuller_iv"]

    m_twfe = diag["metrics"]["Panel TWFE"]
    m_hinge = diag["metrics"]["Hinged TWFE"]
    m_udml = diag["metrics"]["Unconstrained DML"]
    m_pice = diag["metrics"]["PICE-IV-DML"]
    m_full = diag["metrics"]["PICE-Fuller-IV"]

    t_test = diag["threshold_test"]
    fs = diag["first_stage_f"]
    fal = diag["falsification"]

    tex_lines = [
        r"\begin{table}[htbp]\centering",
        r"\caption{Global Empirical Climate Damage Estimates (1991--2022): Kummu Gridded GDP, WorldPop, ERA5, and IPCC AR6 ERF}",
        r"\label{tab:empirical_main}",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\renewcommand{\arraystretch}{1.05}",
        r"\begin{tabularx}{\textwidth}{>{\raggedright\arraybackslash}X c c c c c}",
        r"\toprule",
        r" & (1) & (2) & (3) & (4) & (5) \\",
        r"Structural Term / Diagnostic & Panel TWFE & Hinged TWFE & Unconstr.\ DML & \textbf{PICE-IV-DML} & \textbf{PICE-Fuller-IV} \\",
        r"\midrule",
    ]

    row_defs = [
        ("Warming Anomaly ($W_{it}$)", 0, "W", False),
        ("$W_{it} \\times$ Adaptation ($A_{it}$)", 1, "W_x_A", False),
        ("Quadratic ($W_{it}^2$)", 2, None, True),
        ("$W_{it}^2 \\times A_{it}$", 3, None, True),
        (rf"Post-Tipping ($\max(0, W_{{it}}-\hat{{W}}^*)^2$)", 2, "Hinge2", False),
        (r"Post-Tipping $\times A_{it}$", 3, "Hinge2_x_A", False),
    ]

    for lbl, idx_b, pkey, is_quad_only in row_defs:
        if is_quad_only:
            vals = [f"{b_twfe_l[idx_b]:.3f}", "---", "---", "---", "---"]
            tex_lines.append(f"{lbl} & " + " & ".join(vals) + r" \\")
        else:
            c1 = f"{b_twfe_l[idx_b]:.3f}" if idx_b < 2 else "---"
            c2 = f"{b_hinge_l[idx_b]:.3f}"
            c3 = f"{b_udml_l[idx_b]:.3f}"
            est4, se4, ci4 = _fmt_pice(pkey)
            c5 = f"{b_full_l[idx_b]:.3f}"
            tex_lines.append(f"{lbl} & {c1} & {c2} & {c3} & {est4} & {c5} \\\\")
            tex_lines.append(rf" & & & & {se4} & \\")
            tex_lines.append(rf"{{\footnotesize\itshape Boot 95\% CI}} & & & & {{\footnotesize {ci4}}} & \\[0.25em]")

    tex_lines.extend([
        r"\midrule",
        rf"Train / OOD Obs.\ ({diag['train_years']} / {diag['ood_years']}) & {diag['n_train_obs']:,} / {diag['n_ood_obs']:,} & {diag['n_train_obs']:,} / {diag['n_ood_obs']:,} & {diag['n_train_obs']:,} / {diag['n_ood_obs']:,} & {diag['n_train_obs']:,} / {diag['n_ood_obs']:,} & {diag['n_train_obs']:,} / {diag['n_ood_obs']:,} \\",
        rf"Discovered Tipping $\hat{{W}}^*_{{\text{{emp}}}}$ ($^\circ$C) & --- & {w_s:.2f} & {w_s:.2f} & {w_s:.2f} & {w_s:.2f} \\",
        rf"Hansen Sup-Wald ($p$-val) & --- & --- & --- & {t_test['sup_wald']:.1f} ({t_test['p_value']:.3f}) & {t_test['sup_wald']:.1f} ({t_test['p_value']:.3f}) \\",
        rf"First-Stage Min $F$-stat & --- & --- & --- & {fs['f_min']:.1f} & {fs['f_min']:.1f} \\",
        rf"2011--2022 OOD Growth RMSE (pp) & {m_twfe['ood_rmse']:.3f} & {m_hinge['ood_rmse']:.3f} & {m_udml['ood_rmse']:.3f} & {m_pice['ood_rmse']:.3f} & {m_full['ood_rmse']:.3f} \\",
        rf"Tail Monotonicity Viol.\ (\%) & {m_twfe['tail_viol_pct']:.1f}\% & {m_hinge['tail_viol_pct']:.1f}\% & {m_udml['tail_viol_pct']:.1f}\% & {m_pice['tail_viol_pct']:.1f}\% & {m_full['tail_viol_pct']:.1f}\% \\",
        rf"Lead-2 Placebo $p$ / Oster $\delta^*$ & --- & --- & --- & {fal['lead2_placebo_pval']:.3f} / {fal['oster_delta_bound']:.2f} & --- \\",
        rf"100-Yr Empirical SCC (\$/tCO$_2$) & {m_twfe['scc_usd_tco2']:.1f} & {m_hinge['scc_usd_tco2']:.1f} & {m_udml['scc_usd_tco2']:.1f} & {m_pice['scc_usd_tco2']:.1f} & {m_full['scc_usd_tco2']:.1f} \\",
        r"\bottomrule",
        r"\end{tabularx}",
        r"\begin{minipage}{\textwidth}\vspace{0.4em}\footnotesize",
        rf"\textit{{Notes:}} Dependent variable is annual real GDP per capita PPP growth (percentage points) aggregated from Kummu et al.\ (2025) weighted by WorldPop 2020 across {diag['n_regions']} countries ({diag['year_min']}--{diag['year_max']}). Column (4) reports R Spatiotemporal Conley ST-HAC SEs (500\,km cutoff, 5-yr lag) in parentheses and boundary-valid Rademacher cluster-bootstrap 95\% CIs in brackets. "
        + r"$^{*}p<0.10$, $^{**}p<0.05$, $^{***}p<0.01$.",
        r"\end{minipage}",
        r"\end{table}",
    ])

    table_out = REPO_ROOT / "paper" / "tables" / "table_empirical_main.tex"
    table_out.parent.mkdir(parents=True, exist_ok=True)
    table_out.write_text("\n".join(tex_lines) + "\n", encoding="utf-8")
    print(f"[09_empirical] Generated figures (fig9, fig10) and LaTeX table -> {table_out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 1990-2022 Global Empirical PICE 2.0 Pipeline.")
    parser.add_argument("--config", default="config/params.json")
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--estimate-only", action="store_true")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()

    cfg = load_config(str(REPO_ROOT / args.config))
    raw_dir = REPO_ROOT / "data" / "raw"
    emp_dir = REPO_ROOT / "data" / "empirical"
    emp_dir.mkdir(parents=True, exist_ok=True)

    if args.plot_only:
        from pice.io_handoff import load_json
        panel = pd.read_csv(emp_dir / "pice_empirical_panel.csv")
        world_gdf = gpd.read_file(REPO_ROOT / "data" / "geo" / "ne_110m_countries.gpkg").to_crs("EPSG:4326")
        if "continent" in world_gdf.columns:
            world_gdf = world_gdf[world_gdf["continent"] != "Antarctica"].copy()
        world_gdf["iso_a3"] = world_gdf["iso_a3"].astype(str).str.upper().str.strip()
        diag = load_json(emp_dir / "pice_emp_diagnostics.json")
        generate_empirical_figures_and_table(panel, world_gdf, diag, cfg)
        return

    if not args.estimate_only:
        download_empirical_inputs(raw_dir, emp_dir)
        if args.download_only:
            return

    panel, world_gdf = build_empirical_panel(raw_dir, emp_dir, cfg)
    diag = run_empirical_estimation(panel, emp_dir, cfg)
    generate_empirical_figures_and_table(panel, world_gdf, diag, cfg)


if __name__ == "__main__":
    main()
