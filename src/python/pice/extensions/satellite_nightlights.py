"""
Frontier 4: Multimodal Satellite-to-Econometrics Pipeline (VIIRS Nightlights).

Simulates/ingests high-frequency monthly gridded satellite nighttime radiance
and land-surface/wet-bulb extremes, filters cloud contamination, and estimates
staggered monthly Local Projections (Jorda 2005) with grid-cell & year-month FEs.
"""

from typing import Dict
import numpy as np
import pandas as pd
from scipy.stats import norm

from ..estimator import twoway_demean


def simulate_monthly_satellite_grid(
    n_cells: int = 80,
    n_months: int = 72,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Simulate 0.25-deg sub-national monthly VIIRS nightlights & thermal anomalies
    for data-sparse regions where official annual GDP lags by years.
    """
    rng = np.random.default_rng(seed)
    alpha_cell = rng.normal(1.2, 0.5, size=n_cells)
    tau_month = np.linspace(0.0, 0.25, n_months) + 0.08 * np.sin(2.0 * np.pi * np.arange(n_months) / 12.0)

    # Staggered extreme heatwave events across cells & months
    shock_mat = np.zeros((n_cells, n_months), dtype=float)
    shock_months = rng.integers(12, n_months - 14, size=n_cells)
    for i in range(n_cells):
        shock_mat[i, shock_months[i]] = 1.0

    # Dynamic causal economic loss on log(nightlights): zero pre-trends, negative impact h=0..6
    true_irf = np.array([-0.065, -0.058, -0.046, -0.034, -0.022, -0.012, -0.005])
    log_ntl = np.zeros((n_cells, n_months), dtype=float)
    lst_anom = np.zeros((n_cells, n_months), dtype=float)
    cloud_frac = rng.uniform(0.05, 0.65, size=(n_cells, n_months))

    for t in range(n_months):
        dmg_t = np.zeros(n_cells)
        for h, coef in enumerate(true_irf):
            if t - h >= 0:
                dmg_t += coef * shock_mat[:, t - h]
        eps_t = rng.normal(0.0, 0.035, size=n_cells)
        log_ntl[:, t] = alpha_cell + tau_month[t] + dmg_t + eps_t
        lst_anom[:, t] = 0.6 + 2.4 * shock_mat[:, t] + rng.normal(0.0, 0.45, size=n_cells)

    # Raw radiance attenuated by heavy cloud cover
    ntl_rad = np.exp(log_ntl) * np.where(cloud_frac > 0.55, 0.45, 1.0)

    rows = []
    for i in range(n_cells):
        for t in range(n_months):
            rows.append({
                "cell_id": int(i),
                "month": int(t),
                "ntl_rad": float(ntl_rad[i, t]),
                "cloud_frac": float(cloud_frac[i, t]),
                "lst_anom": float(lst_anom[i, t]),
                "shock_heat": float(shock_mat[i, t]),
            })
    return pd.DataFrame(rows)


def extract_satellite_features(raw_df: pd.DataFrame, cloud_cutoff: float = 0.55) -> pd.DataFrame:
    """Clean cloud-contaminated pixels and construct log nightlights proxy."""
    df = raw_df.sort_values(["cell_id", "month"]).copy()
    df["ntl_clean"] = np.where(df["cloud_frac"] > cloud_cutoff, np.nan, df["ntl_rad"])
    df["ntl_clean"] = df.groupby("cell_id")["ntl_clean"].transform(lambda s: s.interpolate(limit_direction="both"))
    df["ntl_clean"] = df["ntl_clean"].fillna(df["ntl_rad"]).clip(lower=1e-4)
    df["log_ntl"] = np.log(df["ntl_clean"] + 0.01)
    return df


def estimate_local_projections(
    df: pd.DataFrame,
    shock_col: str = "shock_heat",
    outcome_col: str = "log_ntl",
    pre_horizons: int = 3,
    post_horizons: int = 12,
) -> pd.DataFrame:
    """
    Estimate staggered monthly Jorda (2005) Local Projections with cell & year-month
    fixed effects and cell-clustered standard errors. Horizon h = -1 is omitted reference.
    """
    work = df.sort_values(["cell_id", "month"]).copy()
    # Reference baseline at t - 1
    work["y_base"] = work.groupby("cell_id")[outcome_col].shift(1)

    rows = []
    horizons = list(range(-pre_horizons, 0)) + list(range(0, post_horizons + 1))
    for h in horizons:
        if h == -1:
            rows.append({"horizon": -1, "coef": 0.0, "se": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_value": 1.0, "n_obs": len(work)})
            continue

        work["y_lead"] = work.groupby("cell_id")[outcome_col].shift(-h)
        sub = work.dropna(subset=["y_lead", "y_base", shock_col]).copy()
        dy = (sub["y_lead"] - sub["y_base"]).values.astype(float)
        s = sub[shock_col].values.astype(float)
        cells = sub["cell_id"].values
        months = sub["month"].values

        dy_dm = twoway_demean(dy, cells, months)
        s_dm = twoway_demean(s, cells, months)

        denom = float(np.dot(s_dm, s_dm))
        coef = float(np.dot(s_dm, dy_dm) / max(denom, 1e-12))
        resid = dy_dm - coef * s_dm

        # Cell-clustered SE
        df_sub = pd.DataFrame({"cell": cells, "score": s_dm * resid})
        cluster_sums = df_sub.groupby("cell")["score"].sum().values
        n_cl = len(cluster_sums)
        dof_adj = (n_cl / max(n_cl - 1, 1))
        var_coef = dof_adj * float(np.sum(cluster_sums ** 2)) / max(denom ** 2, 1e-12)
        se = float(np.sqrt(max(var_coef, 1e-12)))
        z = coef / se
        pval = float(2.0 * (1.0 - norm.cdf(abs(z))))

        rows.append({
            "horizon": int(h),
            "coef": coef,
            "se": se,
            "ci_low": coef - 1.96 * se,
            "ci_high": coef + 1.96 * se,
            "p_value": pval,
            "n_obs": int(len(sub)),
        })

    return pd.DataFrame(rows).sort_values("horizon").reset_index(drop=True)
