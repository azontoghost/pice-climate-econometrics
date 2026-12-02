"""
Empirical Placebo & Falsification Battery for PICE 2.0:
  1. Future-Weather Lead Placebo (W_{i,t+2} should have no causal effect conditional on FEs/controls)
  2. Spatial-Shuffle Permutation Placebo (permuting climate trajectories across regions within year)
  3. Oster (2019) Proportional Selection Delta-Bound against omitted-variable confounding
"""

from typing import Dict, List
import numpy as np
import pandas as pd

from .estimator import build_damage_basis, twoway_demean


def run_falsification_battery(
    train_df: pd.DataFrame,
    x_cols: List[str],
    w_star: float,
    beta_hat: np.ndarray,
    n_perm: int = 30,
    seed: int = 42,
) -> Dict[str, object]:
    """Run lead placebo, spatial-shuffle permutation test, and Oster delta bound."""
    df = train_df.sort_values(["region", "time"]).reset_index(drop=True)
    a_col = "A" if "A" in df.columns else "Z"

    # 1. 2-Year Future-Weather Lead Placebo (strictly future climate W_{i,t+2})
    df["W_lead2"] = df.groupby("region")["W"].shift(-2)
    lead_df = df.dropna(subset=["W_lead2"]).copy()
    w_lead = lead_df["W_lead2"].values.astype(float)
    w_curr = lead_df["W"].values.astype(float)
    y_l = lead_df["Y"].values.astype(float)
    reg_l = lead_df["region"].values
    tim_l = lead_df["time"].values

    covs = np.column_stack([w_curr, lead_df[x_cols].values]) if x_cols else w_curr[:, None]
    y_dm = twoway_demean(y_l, reg_l, tim_l)
    wl_dm = twoway_demean(w_lead, reg_l, tim_l)
    c_dm = twoway_demean(covs, reg_l, tim_l)

    y_orth = y_dm - c_dm @ np.linalg.lstsq(c_dm, y_dm, rcond=None)[0]
    wl_orth = wl_dm - c_dm @ np.linalg.lstsq(c_dm, wl_dm, rcond=None)[0]

    lead_coef = float(np.dot(wl_orth, y_orth) / max(np.dot(wl_orth, wl_orth), 1e-12))
    resid_l = y_orth - lead_coef * wl_orth
    se_lead = float(np.sqrt(np.sum(resid_l ** 2) / max(len(y_orth) - covs.shape[1] - 1, 1) / max(np.dot(wl_orth, wl_orth), 1e-12)))
    lead_t = lead_coef / max(se_lead, 1e-12)
    from scipy.stats import norm
    lead_pval = float(2.0 * (1.0 - norm.cdf(abs(lead_t))))

    # 2. Spatial-Shuffle Permutation Placebo (permute W across regions within each year)
    rng = np.random.default_rng(seed)
    d_actual = build_damage_basis(df["W"].values, df[a_col].values, w_star)
    y_full_dm = twoway_demean(df["Y"].values, df["region"].values, df["time"].values)
    d_full_dm = twoway_demean(d_actual, df["region"].values, df["time"].values)
    actual_t2_mag = float(abs(beta_hat[2]))

    perm_mags = np.zeros(n_perm, dtype=float)
    times = df["time"].values
    unique_t = np.unique(times)
    w_base = df["W"].values.copy()
    a_base = df[a_col].values

    for p in range(n_perm):
        w_perm = w_base.copy()
        for tval in unique_t:
            idx_t = np.where(times == tval)[0]
            w_perm[idx_t] = rng.permutation(w_perm[idx_t])
        d_p = twoway_demean(build_damage_basis(w_perm, a_base, w_star), df["region"].values, times)
        b_p = np.linalg.lstsq(d_p, y_full_dm, rcond=None)[0]
        perm_mags[p] = abs(float(b_p[2]))

    perm_pval = float((1.0 + np.sum(perm_mags >= actual_t2_mag)) / (1.0 + n_perm))

    # 3. Oster (2019) Proportional Selection Sensitivity Bound (on W linear slope)
    w_dm = twoway_demean(df["W"].values, df["region"].values, times)
    b_unadj = float(np.dot(w_dm, y_full_dm) / max(np.dot(w_dm, w_dm), 1e-12))
    r2_unadj = float(np.corrcoef(w_dm, y_full_dm)[0, 1] ** 2)

    if x_cols:
        x_dm = twoway_demean(df[x_cols].values, df["region"].values, times)
        xd = np.column_stack([w_dm, x_dm])
        b_ctrl_vec = np.linalg.lstsq(xd, y_full_dm, rcond=None)[0]
        y_hat_ctrl = xd @ b_ctrl_vec
        r2_ctrl = float(1.0 - np.var(y_full_dm - y_hat_ctrl) / max(np.var(y_full_dm), 1e-12))
    else:
        r2_ctrl = r2_unadj

    b_pice_w = float(beta_hat[0])
    r_max = min(1.0, 1.3 * max(r2_ctrl, r2_unadj))
    denom = (b_unadj - b_pice_w) * max(r_max - r2_ctrl, 1e-4)
    if abs(denom) < 1e-8:
        oster_delta = 5.0
    else:
        oster_delta = abs(b_pice_w * max(r2_ctrl - r2_unadj, 1e-4) / denom)
    oster_delta = float(min(oster_delta, 25.0))

    return {
        "lead2_placebo_coef": lead_coef,
        "lead2_placebo_se": se_lead,
        "lead2_placebo_pval": lead_pval,
        "lead2_passes": bool(lead_pval > 0.05),
        "spatial_perm_pval": perm_pval,
        "spatial_perm_passes": bool(perm_pval < 0.10),
        "oster_delta_bound": oster_delta,
        "oster_robust": bool(oster_delta >= 1.0),
        "r2_controlled": r2_ctrl,
    }
