"""
src/python/01b_merge_kummu_gdp.py
Aggregates Kummu et al. (2025) gridded GDP GeoTIFFs to Admin-1 polygons,
computes log GDP per capita growth (Y_it), merges ERA5 climate panel, attaches
lagged Global Data Lab SHDI + adaptation-decay stock A_it, and constructs canonical
columns (W, Z, A, iv_shift_share, mu_clim, is_train) aligned with Stages 2-4.
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd

from pice.ebm import TwoBoxEBM, simulate_exogenous_ebm
from pice.io_handoff import load_handoff, save_handoff


def build_merged_panel(
    gdp_tif: str,
    admin1_path: str,
    era5_handoff: str,
    out_base: str,
    shdi_csv: str | None = None,
    crosswalk_csv: str | None = None,
    erf_csv: str | None = None,
    start_year: int = 1990,
    train_end_year: int = 2010,
    id_col: str = "GID_1",
    worldpop_path: str | None = None,
    rho_adapt: float = 0.65,
    kappa_decay: float = 0.25,
    w_star: float = 1.8,
) -> pd.DataFrame:
    import xarray as xr
    import rioxarray  # noqa: F401
    from rasterio.enums import Resampling
    import regionmask

    gdf = gpd.read_file(admin1_path).to_crs("EPSG:4326").reset_index(drop=True)
    da = rioxarray.open_rasterio(gdp_tif, masked=True)
    if da.rio.crs is None:
        da = da.rio.write_crs("EPSG:4326")

    years = np.arange(start_year, start_year + da.sizes["band"], dtype=np.int32)
    gdp_da = da.assign_coords(band=years).rename({"band": "time", "y": "lat", "x": "lon"}).drop_vars(
        "spatial_ref", errors="ignore"
    )

    regions = regionmask.from_geopandas(gdf, names=id_col, numbers=None)
    mask_3d = regions.mask_3D(gdp_da["lon"], gdp_da["lat"])
    area_weights = mask_3d * np.cos(np.deg2rad(gdp_da["lat"]))

    if worldpop_path is not None:
        pop = rioxarray.open_rasterio(worldpop_path, masked=True).squeeze("band", drop=True)
        if pop.rio.crs is None:
            pop = pop.rio.write_crs("EPSG:4326")
        template = gdp_da.isel(time=0).drop_vars("time").rio.set_spatial_dims(
            x_dim="lon", y_dim="lat"
        ).rio.write_crs("EPSG:4326")
        pop_aligned = pop.rio.reproject_match(template, resampling=Resampling.sum).rename(
            {"y": "lat", "x": "lon"}
        ).fillna(0.0).clip(min=0.0).drop_vars("spatial_ref", errors="ignore")
        pop_weights = mask_3d * pop_aligned
        weights = xr.where(pop_weights.sum(dim=("lat", "lon")) <= 0.0, area_weights, pop_weights)
    else:
        weights = area_weights

    agg = gdp_da.weighted(weights).mean(dim=("lat", "lon"))
    meta_df = pd.DataFrame(
        {"region": np.arange(len(gdf), dtype=np.int32), "region_id": gdf[id_col].astype(str)}
    )
    gdp_df = agg.to_dataframe(name="gdp_pc_ppp").reset_index().merge(meta_df, on="region", how="left")
    gdp_df["time"] = gdp_df["time"].astype(np.int32)
    gdp_df = gdp_df.sort_values(["region_id", "time"]).reset_index(drop=True)
    gdp_df["log_gdp"] = np.where(gdp_df["gdp_pc_ppp"] > 0.0, np.log(gdp_df["gdp_pc_ppp"]), np.nan)
    gdp_df["Y"] = gdp_df.groupby("region_id")["log_gdp"].diff()

    era5_df = load_handoff(era5_handoff)
    merged = era5_df.merge(gdp_df[["region_id", "time", "gdp_pc_ppp", "log_gdp", "Y"]], on=["region_id", "time"], how="inner")
    merged = merged.dropna(subset=["Y", "t2m_mean_c"]).sort_values(["region", "time"]).reset_index(drop=True)

    # Canonical climate exposure W: anomaly relative to 1990-1999 regional baseline
    base_clim = merged[merged["time"] <= start_year + 9].groupby("region")["t2m_mean_c"].mean().rename("mu_clim")
    merged = merged.merge(base_clim, on="region", how="left")
    merged["W"] = merged["t2m_mean_c"] - merged["mu_clim"]
    merged["year"] = merged["time"].astype(np.int32)

    # Adaptive capacity Z from SHDI (if provided) else normalized log GDP baseline
    if shdi_csv is not None:
        shdi = pd.read_csv(shdi_csv)
        shdi.columns = [c.strip().lower() for c in shdi.columns]
        shdi = shdi.rename(columns={"year": "time", "iso_code": "iso3"})
        shdi["time"] = shdi["time"].astype(np.int32)
        shdi["shdi"] = pd.to_numeric(shdi["shdi"], errors="coerce")
        merged["iso3"] = merged["region_id"].str.slice(0, 3).str.upper()

        if crosswalk_csv is not None:
            cw = pd.read_csv(crosswalk_csv)[["region_id", "gdlcode"]].drop_duplicates("region_id")
            subnat = shdi[shdi["level"].str.lower() == "subnat"][["gdlcode", "time", "shdi"]].dropna()
            merged = merged.merge(cw, on="region_id", how="left").merge(
                subnat.rename(columns={"shdi": "shdi_subnat"}), on=["gdlcode", "time"], how="left"
            )
        else:
            merged["shdi_subnat"] = np.nan

        nat = shdi[shdi["level"].str.lower() == "national"][["iso3", "time", "shdi"]].dropna()
        merged = merged.merge(nat.rename(columns={"shdi": "shdi_nat"}), on=["iso3", "time"], how="left")
        merged["Z"] = (
            merged["shdi_subnat"].combine_first(merged["shdi_nat"])
            .groupby(merged["region"]).transform(lambda s: s.interpolate(limit_direction="both"))
            .clip(0.05, 0.99)
        )
    else:
        gdp_norm = (merged["log_gdp"] - merged["log_gdp"].min()) / max(merged["log_gdp"].max() - merged["log_gdp"].min(), 1e-6)
        merged["Z"] = gdp_norm.clip(0.05, 0.95)

    # Construct predetermined adaptation-decay stock A_it
    merged = merged.sort_values(["region", "time"]).reset_index(drop=True)
    a_vals = np.zeros(len(merged), dtype=float)
    for _, idx in merged.groupby("region").groups.items():
        idx_arr = np.sort(np.array(list(idx)))
        a_prev = float(merged.loc[idx_arr[0], "Z"])
        a_vals[idx_arr[0]] = a_prev
        for k in range(1, len(idx_arr)):
            w_prev = float(merged.loc[idx_arr[k - 1], "W"])
            z_cur = float(merged.loc[idx_arr[k], "Z"])
            a_cur = np.clip((1.0 - rho_adapt) * z_cur + rho_adapt * a_prev - kappa_decay * max(0.0, w_prev - w_star), 0.05, 0.95)
            a_vals[idx_arr[k]] = a_cur
            a_prev = a_cur
    merged["A"] = a_vals

    # Physical shift-share instrument from exogenous radiative forcing + local pattern scaling
    ebm = TwoBoxEBM()
    unique_years = np.sort(merged["time"].unique())
    if erf_csv is not None and Path(erf_csv).exists():
        erf_df = pd.read_csv(erf_csv)
        if "erf_exog" not in erf_df.columns:
            if "total_natural" in erf_df.columns:
                erf_df["erf_exog"] = erf_df["total_natural"]
            else:
                erf_df["erf_exog"] = erf_df.get("solar", 0.0) + erf_df.get("volcanic", 0.0)
        erf_series = erf_df.set_index("year")["erf_exog"].reindex(unique_years).fillna(0.0).values
    else:
        erf_series = np.zeros(len(unique_years), dtype=float)
    t_surf_exog = simulate_exogenous_ebm(ebm, erf_series)
    exog_map = dict(zip(unique_years, t_surf_exog))

    # Pre-sample sensitivity beta_geo from absolute latitude gradient (pure physical geography)
    merged["beta_geo"] = 0.85 + 0.65 * (np.abs(merged["lat"]) / 90.0)
    merged["iv_shift_share"] = merged["beta_geo"] * merged["time"].map(exog_map)
    merged["is_train"] = (merged["time"] <= train_end_year).astype(np.int8)

    # Standardize baseline confounders X0..X7 if not externally attached
    merged["X0"] = merged.groupby("region")["log_gdp"].shift(1).fillna(merged["log_gdp"])
    merged["X1"] = merged.groupby("region")["Z"].shift(1).fillna(merged["Z"])
    for k in range(2, 8):
        merged[f"X{k}"] = 0.0

    save_handoff(merged, out_base, write_dta=True)
    return merged


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Merge Kummu GDP + GDL SHDI with ERA5.")
    parser.add_argument("--gdp-tif", required=True)
    parser.add_argument("--admin1", required=True)
    parser.add_argument("--era5-handoff", default="data/interim/era5_admin1_wetbulb")
    parser.add_argument("--shdi-csv", default=None)
    parser.add_argument("--gdl-crosswalk", default=None)
    parser.add_argument("--erf-csv", default=None)
    parser.add_argument("--out", default="data/interim/pice_panel")
    parser.add_argument("--start-year", type=int, default=1990)
    parser.add_argument("--train-end", type=int, default=2010)
    parser.add_argument("--id-col", default="GID_1")
    parser.add_argument("--worldpop", default=None)
    args = parser.parse_args()

    build_merged_panel(
        gdp_tif=args.gdp_tif,
        admin1_path=args.admin1,
        era5_handoff=args.era5_handoff,
        out_base=args.out,
        shdi_csv=args.shdi_csv,
        crosswalk_csv=args.gdl_crosswalk,
        erf_csv=args.erf_csv,
        start_year=args.start_year,
        train_end_year=args.train_end,
        id_col=args.id_col,
        worldpop_path=args.worldpop,
    )
