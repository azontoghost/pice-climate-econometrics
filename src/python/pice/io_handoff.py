"""
Zero-loss cross-language handoff helpers (Parquet when PyArrow is installed + CSV + Stata .dta + JSON).
"""

import json
from pathlib import Path
from typing import Any, Dict, Iterable
import pandas as pd


def has_pyarrow() -> bool:
    try:
        import pyarrow  # noqa: F401
        return True
    except ImportError:
        return False


def save_handoff(
    df: pd.DataFrame,
    base_path: str | Path,
    write_dta: bool = False,
    write_csv: bool = True,
    write_parquet: bool = True,
) -> Dict[str, str]:
    """
    Save DataFrame to CSV (always full float64 precision), optional Stata 118 .dta,
    and Parquet whenever PyArrow is installed.
    """
    base = Path(base_path)
    # Strip known extension if caller passed one
    if base.suffix.lower() in {".csv", ".parquet", ".dta"}:
        base = base.with_suffix("")
    base.parent.mkdir(parents=True, exist_ok=True)

    written: Dict[str, str] = {}

    if write_csv:
        csv_path = base.with_suffix(".csv")
        df.to_csv(csv_path, index=False, float_format="%.12g")
        written["csv"] = str(csv_path)

    if write_dta:
        dta_path = base.with_suffix(".dta")
        df_dta = df.copy()
        for col in df_dta.select_dtypes(include=["object", "string"]).columns:
            df_dta[col] = df_dta[col].astype(str)
        df_dta.to_stata(dta_path, write_index=False, version=118)
        written["dta"] = str(dta_path)

    if write_parquet and has_pyarrow():
        pq_path = base.with_suffix(".parquet")
        df.to_parquet(pq_path, index=False, compression="snappy")
        written["parquet"] = str(pq_path)

    return written


def load_handoff(path_or_base: str | Path, prefer_parquet: bool = True) -> pd.DataFrame:
    """
    Load handoff table from Parquet (if available and PyArrow installed) or CSV.
    """
    p = Path(path_or_base)
    if p.suffix.lower() in {".csv", ".parquet", ".dta"}:
        base = p.with_suffix("")
        if p.exists():
            if p.suffix.lower() == ".parquet" and has_pyarrow():
                return pd.read_parquet(p)
            if p.suffix.lower() == ".csv":
                return pd.read_csv(p)
            if p.suffix.lower() == ".dta":
                return pd.read_stata(p)
    else:
        base = p

    pq_path = base.with_suffix(".parquet")
    csv_path = base.with_suffix(".csv")
    if prefer_parquet and pq_path.exists() and has_pyarrow():
        return pd.read_parquet(pq_path)
    if csv_path.exists():
        return pd.read_csv(csv_path)
    if pq_path.exists():
        raise ImportError(f"{pq_path} exists but pyarrow is not installed and {csv_path} is missing.")
    raise FileNotFoundError(f"Could not find handoff at {base} (.parquet or .csv).")


def save_json(payload: Dict[str, Any], path: str | Path) -> str:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return str(p)


def load_json(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
