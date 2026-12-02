"""
src/python/01a_era5_wetbulb_admin1.py
Out-of-core ERA5 hourly wet-bulb temperature computation (Stull 2011) and
population-weighted Admin-1 aggregation using xarray, dask, rioxarray, and regionmask.
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd


def _import_raster_libs():
    import xarray as xr
    import rioxarray  # noqa: F401
    from rasterio.enums import Resampling
    import regionmask
    return xr, Resampling, regionmask


def normalize_era5_coords(ds):
    if "valid_time" in ds.coords:
        ds = ds.rename({"valid_time": "time"})
    if "latitude" in ds.coords:
        ds = ds.rename({"latitude": "lat", "longitude": "lon"})
    if float(ds["lon"].max()) > 180.0:
        ds = ds.assign_coords(lon=(((ds["lon"] + 180.0) % 360.0) - 180.0)).sortby("lon")
    return ds


def compute_wetbulb_stull(t2m_k, d2m_k):
    t_c = t2m_k - 273.15
    td_c = d2m_k - 273.15
    rh = 100.0 * np.exp((17.625 * td_c) / (243.04 + td_c)) / np.exp((17.625 * t_c) / (243.04 + t_c))
    rh = rh.clip(min=1.0, max=100.0)
    tw_c = (
        t_c * np.arctan(0.151977 * np.sqrt(rh + 8.313659))
        + np.arctan(t_c + rh)
        - np.arctan(rh - 1.676331)
        + 0.00391838 * (rh ** 1.5) * np.arctan(0.023101 * rh)
        - 4.686035
    )
    return tw_c.rename("tw_c")


def process_era5_to_admin1(
    era5_glob: str,
    admin1_path: str,
    worldpop_path: str,
    out_path: str,
    wb_threshold: float = 28.0,
    id_col: str = "GID_1",
    is_density: bool = False,
) -> pd.DataFrame:
    xr, Resampling, regionmask = _import_raster_libs()
    import rioxarray  # noqa: F401

    ds = xr.open_mfdataset(era5_glob, combine="by_coords", chunks={"time": 744}, parallel=True)
    ds = normalize_era5_coords(ds)
    tw_c = compute_wetbulb_stull(ds["t2m"], ds["d2m"])

    exceed_hour = (tw_c > wb_threshold).astype(np.float32)
    degree_hour = xr.where(tw_c > wb_threshold, tw_c - wb_threshold, 0.0).astype(np.float32)

    annual_ds = xr.Dataset(
        {
            "wb_exceed_hours": exceed_hour.groupby("time.year").sum(dim="time"),
            "wb_degree_hours": degree_hour.groupby("time.year").sum(dim="time"),
            "wb_annual_max_c": tw_c.groupby("time.year").max(dim="time"),
            "t2m_mean_c": (ds["t2m"] - 273.15).groupby("time.year").mean(dim="time"),
        }
    ).compute()

    gdf = gpd.read_file(admin1_path).to_crs("EPSG:4326").reset_index(drop=True)
    centroids = gdf.geometry.representative_point()
    meta_df = pd.DataFrame(
        {
            "region": np.arange(len(gdf), dtype=np.int32),
            "region_id": gdf[id_col].astype(str),
            "lat": centroids.y.astype(np.float64),
            "lon": centroids.x.astype(np.float64),
        }
    )

    regions = regionmask.from_geopandas(gdf, names=id_col, numbers=None)
    mask_3d = regions.mask_3D(annual_ds["lon"], annual_ds["lat"])

    pop = rioxarray.open_rasterio(worldpop_path, masked=True).squeeze("band", drop=True)
    if pop.rio.crs is None:
        pop = pop.rio.write_crs("EPSG:4326")
    template = annual_ds["t2m_mean_c"].isel(year=0).drop_vars("year").rio.set_spatial_dims(
        x_dim="lon", y_dim="lat"
    ).rio.write_crs("EPSG:4326")
    resampling_method = Resampling.average if is_density else Resampling.sum
    pop_aligned = pop.rio.reproject_match(template, resampling=resampling_method).rename(
        {"y": "lat", "x": "lon"}
    ).fillna(0.0).clip(min=0.0)
    if is_density:
        pop_aligned = pop_aligned * np.cos(np.deg2rad(pop_aligned["lat"]))
    pop_aligned = pop_aligned.drop_vars("spatial_ref", errors="ignore")

    region_pop_weights = mask_3d * pop_aligned
    zero_pop_regions = region_pop_weights.sum(dim=("lat", "lon")) <= 0.0
    fallback_area_weights = mask_3d * np.cos(np.deg2rad(annual_ds["lat"]))
    final_weights = xr.where(zero_pop_regions, fallback_area_weights, region_pop_weights)

    weighted_ds = annual_ds.weighted(final_weights).mean(dim=("lat", "lon"))
    panel_df = (
        weighted_ds.to_dataframe()
        .reset_index()
        .rename(columns={"region": "region", "year": "time"})
        .merge(meta_df, on="region", how="left")
    )
    panel_df["time"] = panel_df["time"].astype(np.int32)
    panel_df = panel_df.sort_values(["region", "time"]).reset_index(drop=True)

    from pice.io_handoff import save_handoff
    save_handoff(panel_df, Path(out_path).with_suffix(""), write_dta=False)
    return panel_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ERA5 wet-bulb to Admin-1 panel.")
    parser.add_argument("--era5", required=True)
    parser.add_argument("--admin1", required=True)
    parser.add_argument("--worldpop", required=True)
    parser.add_argument("--out", default="data/interim/era5_admin1_wetbulb")
    parser.add_argument("--threshold", type=float, default=28.0)
    parser.add_argument("--id-col", default="GID_1")
    parser.add_argument("--is-density", action="store_true")
    args = parser.parse_args()

    process_era5_to_admin1(
        era5_glob=args.era5,
        admin1_path=args.admin1,
        worldpop_path=args.worldpop,
        out_path=args.out,
        wb_threshold=args.threshold,
        id_col=args.id_col,
        is_density=args.is_density,
    )
