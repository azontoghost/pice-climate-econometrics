"""
Strict Schema & Physical-Unit Contracts for PICE 2.0 handoffs.
Prevents NaN/Inf propagation, unbalanced/duplicate panel keys, invalid coordinates,
and silent unit mismatches (e.g., ERA5 degree-hours passed with a °C threshold).
"""

import warnings
from typing import Iterable, List
import numpy as np
import pandas as pd


def validate_panel_schema(
    df: pd.DataFrame,
    w_star: float = 1.8,
    require_iv: bool = True,
) -> None:
    required = ["region", "time", "lat", "lon", "Y", "W", "is_train"]
    if require_iv:
        required.append("iv_shift_share")
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Panel schema violation: missing columns {missing}")
    if "A" not in df.columns and "Z" not in df.columns:
        raise ValueError("Panel schema violation: requires adaptation column 'A' or 'Z'.")

    if len(df) == 0:
        raise ValueError("Panel schema violation: DataFrame is empty.")

    if df.duplicated(subset=["region", "time"]).any():
        n_dup = int(df.duplicated(subset=["region", "time"]).sum())
        raise ValueError(f"Panel schema violation: {n_dup} duplicate (region, time) keys.")

    num_cols = [c for c in ["Y", "W", "A", "Z", "lat", "lon", "iv_shift_share"] if c in df.columns]
    for c in num_cols:
        vals = pd.to_numeric(df[c], errors="coerce").values
        if not np.all(np.isfinite(vals)):
            raise ValueError(f"Panel schema violation: column '{c}' contains NaN or Inf.")

    if float(df["lat"].min()) < -90.0 or float(df["lat"].max()) > 90.0:
        raise ValueError("Panel schema violation: 'lat' out of [-90, 90] bounds.")
    if float(df["lon"].min()) < -180.0 or float(df["lon"].max()) > 360.0:
        raise ValueError("Panel schema violation: 'lon' out of [-180, 360] bounds.")

    a_col = "A" if "A" in df.columns else "Z"
    if float(df[a_col].min()) < 0.0 or float(df[a_col].max()) > 1.0:
        raise ValueError(f"Panel schema violation: '{a_col}' must lie in [0, 1].")

    if w_star < 5.0 and float(df["W"].quantile(0.95)) > 50.0:
        warnings.warn(
            f"Unit mismatch warning: W 95th percentile is {df['W'].quantile(0.95):.1f} "
            f"(looks like degree-hours) while w_star={w_star:.2f} (°C anomaly).",
            UserWarning,
        )


def validate_residuals_schema(df: pd.DataFrame) -> None:
    required = [
        "region", "time", "lat", "lon", "y_res",
        "d_res_0", "d_res_1", "d_res_2", "d_res_3",
        "z_res_0", "z_res_1", "z_res_2", "z_res_3",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Residuals schema violation: missing columns {missing}")
    if df.duplicated(subset=["region", "time"]).any():
        raise ValueError("Residuals schema violation: duplicate (region, time) keys.")
    for c in required:
        if not np.all(np.isfinite(df[c].values)):
            raise ValueError(f"Residuals schema violation: '{c}' has NaN or Inf.")


def validate_beta_schema(df: pd.DataFrame) -> None:
    required = ["param_name", "beta_pice", "beta_2sls"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Beta schema violation: missing columns {missing}")
    for c in ["beta_pice", "beta_2sls"]:
        if not np.all(np.isfinite(df[c].values)):
            raise ValueError(f"Beta schema violation: '{c}' has NaN or Inf.")
