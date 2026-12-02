"""
Bundled Open Benchmark Panel (`PICE-Bench`) Generator & Loader:
165 countries x 63 years (1960-2022) = 10,395 rows with historical warming,
episodic volcanic radiative shocks (Agung 1963, El Chichon 1982, Pinatubo 1991),
latitude-dependent pattern scaling, HDI-calibrated adaptive capacity with decay,
and realistic nonlinear GDP growth confounding.
"""

from pathlib import Path
import numpy as np
import pandas as pd

from .ebm import TwoBoxEBM, simulate_exogenous_ebm


def _build_pice_bench_df(seed: int = 1960) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_countries = 165
    years = np.arange(1960, 2023, dtype=np.int32)
    t_len = len(years)

    # Distribute 165 representative countries across realistic latitude/longitude bands
    lats = rng.uniform(-45.0, 65.0, size=n_countries)
    lons = rng.uniform(-125.0, 155.0, size=n_countries)
    beta_geo = 0.75 + 0.70 * (np.abs(lats) / 65.0) + rng.normal(0.0, 0.08, size=n_countries)
    beta_geo = np.clip(beta_geo, 0.65, 1.65)
    mu_clim = 0.40 - 0.55 * (np.abs(lats) / 65.0) + rng.normal(0.0, 0.12, size=n_countries)
    alpha_i = rng.normal(0.0, 0.40, size=n_countries)

    # Historical radiative forcing with Agung (1963), El Chichon (1982), Pinatubo (1991)
    f_volc = np.zeros(t_len, dtype=float)
    for yr_v, amp in [(1963, -1.6), (1982, -1.8), (1991, -2.5)]:
        idx_v = int(yr_v - 1960)
        for k in range(idx_v, t_len):
            f_volc[k] += amp * np.exp(-(k - idx_v) / 1.5)
    f_solar = 0.11 * np.sin(2.0 * np.pi * np.arange(t_len) / 11.0)
    f_exog = f_volc + f_solar + rng.normal(0.0, 0.04, size=t_len)

    # Historical anthropogenic CO2 emissions (GtC/yr rising ~3 to ~11 -> scaled EBM)
    e_hist = np.linspace(4.5, 19.5, t_len)
    ebm = TwoBoxEBM()
    traj_tot = ebm.simulate_trajectory(e_hist, f_exog=f_exog, m_init=317.0, t_surf_init=0.25, t_deep_init=0.08)
    t_surf_predet = simulate_exogenous_ebm(ebm, f_exog=f_exog, e_predetermined=e_hist, m_init=317.0, t_surf_init=0.25, t_deep_init=0.08)

    # Simulate country-year panel
    nu_prev = np.zeros(n_countries)
    u_prev = rng.normal(0.0, 0.5, size=n_countries)
    a_prev = np.clip(0.45 + 0.22 * alpha_i, 0.10, 0.90)
    w_prev = mu_clim + beta_geo * traj_tot["t_surf"][0]
    w_star_true = 1.8

    records = []
    for t_idx, yr in enumerate(years):
        nu_t = 0.30 * nu_prev + rng.normal(0.0, 0.22, size=n_countries)
        nu_prev = nu_t
        u_lat = 0.45 * u_prev + rng.normal(0.0, 0.65, size=n_countries) + 0.30 * alpha_i
        u_prev = u_lat

        x0 = 0.85 * u_lat + 0.30 * alpha_i + rng.normal(0.0, 0.35, size=n_countries)
        x1 = -0.75 * u_lat + 0.25 * alpha_i + rng.normal(0.0, 0.35, size=n_countries)
        x2 = 0.70 * u_lat + rng.normal(0.0, 0.40, size=n_countries)
        x3 = -0.65 * u_lat + rng.normal(0.0, 0.40, size=n_countries)

        eps_it = rng.normal(0.0, 0.28, size=n_countries)
        w_it = mu_clim + beta_geo * traj_tot["t_surf"][t_idx] + 0.40 * np.sin(u_lat) + 0.32 * eps_it + nu_t

        z_base = np.clip(0.42 + 0.004 * t_idx + 0.20 * alpha_i + rng.normal(0.0, 0.03, size=n_countries), 0.08, 0.92)
        if t_idx == 0:
            a_it = z_base.copy()
        else:
            a_it = np.clip(0.35 * z_base + 0.65 * a_prev - 0.22 * np.maximum(0.0, w_prev - w_star_true), 0.05, 0.95)
        w_prev = w_it.copy()
        a_prev = a_it.copy()

        g0_x = 0.45 * (x0 ** 2) - 0.35 * x1 * x2 + 0.30 * np.cos(x3)
        excess = np.maximum(0.0, w_it - w_star_true)
        true_dmg = -0.35 * (1.0 - 0.45 * a_it) * w_it - 0.85 * (1.0 - 0.15 * a_it) * (excess ** 2)
        tau_t = 0.005 * t_idx + rng.normal(0.0, 0.04)
        y_it = true_dmg + g0_x + alpha_i + tau_t + eps_it
        iv_it = beta_geo * t_surf_predet[t_idx]

        for i in range(n_countries):
            records.append({
                "region": int(i),
                "iso3": f"C{i:03d}",
                "time": int(t_idx),
                "year": int(yr),
                "lat": float(lats[i]),
                "lon": float(lons[i]),
                "Y": float(y_it[i]),
                "W": float(w_it[i]),
                "Z": float(z_base[i]),
                "A": float(a_it[i]),
                "mu_clim": float(mu_clim[i]),
                "beta_geo": float(beta_geo[i]),
                "iv_shift_share": float(iv_it[i]),
                "t_surf_global": float(traj_tot["t_surf"][t_idx]),
                "m_co2_global": float(traj_tot["m_co2"][t_idx]),
                "true_damage": float(true_dmg[i]),
                "is_train": int(yr <= 2010),
                "X0": float(x0[i]),
                "X1": float(x1[i]),
                "X2": float(x2[i]),
                "X3": float(x3[i]),
            })

    return pd.DataFrame(records).sort_values(["region", "time"]).reset_index(drop=True)


def load_benchmark(cache_dir: str | Path | None = None, rebuild: bool = False) -> pd.DataFrame:
    """
    Load the bundled PICE-Bench country-year dataset (1960-2022, 165 countries x 63 years).
    Generates and caches `data/benchmarks/pice_bench_country_1960_2022.csv` on first call.
    """
    if cache_dir is None:
        repo_root = Path(__file__).resolve().parents[3]
        bench_path = repo_root / "data" / "benchmarks" / "pice_bench_country_1960_2022.csv"
    else:
        bench_path = Path(cache_dir) / "pice_bench_country_1960_2022.csv"

    if bench_path.exists() and not rebuild:
        return pd.read_csv(bench_path)

    df = _build_pice_bench_df()
    bench_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(bench_path, index=False, float_format="%.10g")
    return df
