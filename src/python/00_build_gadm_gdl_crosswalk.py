"""
src/python/00_build_gadm_gdl_crosswalk.py
Spatially joins GADM Admin-1 polygons with the Global Data Lab (GDL) shapefile
by maximum area overlap in EPSG:6933 to generate region_id -> gdlcode crosswalk.
"""

import argparse
from pathlib import Path
import geopandas as gpd
import pandas as pd

EQUAL_AREA_CRS = "EPSG:6933"


def _find_col(gdf: gpd.GeoDataFrame, target: str) -> str:
    lookup = {c.lower(): c for c in gdf.columns}
    if target.lower() not in lookup:
        raise KeyError(f"Column '{target}' not found. Available: {list(gdf.columns)}")
    return lookup[target.lower()]


def build_gadm_gdl_crosswalk(
    gadm_path: str,
    gdl_path: str,
    out_csv: str,
    gadm_id_col: str = "GID_1",
    gdl_id_col: str = "GDLcode",
    min_overlap_share: float = 0.05,
) -> pd.DataFrame:
    gadm = gpd.read_file(gadm_path)
    gdl = gpd.read_file(gdl_path)

    gadm_col = _find_col(gadm, gadm_id_col)
    gdl_col = _find_col(gdl, gdl_id_col)

    gadm = gadm[[gadm_col, "geometry"]].rename(columns={gadm_col: "region_id"})
    gdl = gdl[[gdl_col, "geometry"]].rename(columns={gdl_col: "gdlcode"})

    gadm = gadm.to_crs(EQUAL_AREA_CRS)
    gdl = gdl.to_crs(EQUAL_AREA_CRS)

    gadm["geometry"] = gadm.geometry.make_valid()
    gdl["geometry"] = gdl.geometry.make_valid()

    gadm = gadm.dissolve(by="region_id", as_index=False)
    gdl = gdl.dissolve(by="gdlcode", as_index=False)
    gadm["gadm_area"] = gadm.geometry.area

    inter = gpd.overlay(
        gadm[["region_id", "gadm_area", "geometry"]],
        gdl[["gdlcode", "geometry"]],
        how="intersection",
        keep_geom_type=False,
    )
    inter["overlap_area"] = inter.geometry.area

    grouped = (
        inter.groupby(["region_id", "gdlcode"], as_index=False)
        .agg(overlap_area=("overlap_area", "sum"), gadm_area=("gadm_area", "first"))
    )
    grouped["overlap_share"] = grouped["overlap_area"] / grouped["gadm_area"].clip(lower=1.0)

    best_match = (
        grouped.sort_values("overlap_area", ascending=False)
        .drop_duplicates(subset=["region_id"], keep="first")
        .query("overlap_share >= @min_overlap_share")
        .sort_values("region_id")
        .reset_index(drop=True)
    )

    out_df = best_match[["region_id", "gdlcode", "overlap_share"]]
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_csv, index=False)
    return out_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build GADM-to-GDL crosswalk.")
    parser.add_argument("--gadm", required=True)
    parser.add_argument("--gdl", required=True)
    parser.add_argument("--out", default="data/interim/gadm_to_gdl_crosswalk.csv")
    parser.add_argument("--gadm-col", default="GID_1")
    parser.add_argument("--gdl-col", default="GDLcode")
    parser.add_argument("--min-overlap", type=float, default=0.05)
    args = parser.parse_args()

    build_gadm_gdl_crosswalk(
        gadm_path=args.gadm,
        gdl_path=args.gdl,
        out_csv=args.out,
        gadm_id_col=args.gadm_col,
        gdl_id_col=args.gdl_col,
        min_overlap_share=args.min_overlap,
    )
