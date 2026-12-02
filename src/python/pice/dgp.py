"""
Block A + Block B Coupled Data Generating Process (DGP) for PICE 2.0.

Fixes all key econometric flaws:
  - True common-cause nonlinear confounders X_it (driven by latent factor U_it, NOT mediators of W_it)
  - Genuine contemporaneous + dynamic endogeneity (eps_it -> W_it and Y_{t-1} -> E_t)
  - Realistic episodic volcanic + 11-yr solar exogenous forcing propagated through parallel EBM
  - Dynamic adaptation-decay stock A_it eroding under lagged extremes
  - Realistic Haversine spatial coordinates & spatial/temporal AR(1) error correlation
  - 4 controlled stress-test scenarios: baseline, heavy_confounding, extreme_ood, small_sparse
"""

from dataclasses import dataclass
from typing import Dict, Tuple
import numpy as np
import pandas as pd

from .ebm import TwoBoxEBM, generate_realistic_exog_forcing, simulate_exogenous_ebm


@dataclass
class SimConfig:
    """Configuration for the coupled climate-economy DGP and estimator."""
    n_regions: int = 60
    t_train: int = 50
    t_ood: int = 30
    n_controls: int = 8
    w_star: float = 1.8
    theta_1: float = -0.35
    theta_2: float = -0.85
    lambda_phys: float = 2.5
    alpha_convexity: float = 1.0
    # Adaptation-decay parameters
    rho_adapt: float = 0.65
    kappa_decay: float = 0.25
    # Confounding & endogeneity strengths
    confound_scale: float = 1.0
    endog_strength: float = 0.35
    ood_accel: float = 1.0
    # Two-box EBM parameters
    c_surface: float = 8.0
    c_deep: float = 100.0
    lam_feedback: float = 1.13
    gamma_exchange: float = 0.70
    m0_co2: float = 280.0
    eta_forcing: float = 5.35
    delta0_sink: float = 0.015
    kappa_sink: float = 0.18
    phi_airborne: float = 0.48


def get_scenario_config(scenario: str, base_cfg: SimConfig | None = None) -> SimConfig:
    """Return SimConfig tailored to one of the 4 Monte Carlo stress-test regimes."""
    cfg = SimConfig(**vars(base_cfg)) if base_cfg is not None else SimConfig()
    name = scenario.lower()
    if name == "baseline":
        return cfg
    if name == "heavy_confounding":
        cfg.confound_scale = 2.0
        cfg.endog_strength = 0.45
        return cfg
    if name == "extreme_ood":
        cfg.ood_accel = 1.45
        return cfg
    if name == "small_sparse":
        cfg.n_regions = 35
        cfg.t_train = 30
        cfg.t_ood = 20
        return cfg
    raise ValueError(f"Unknown scenario '{scenario}'. Expected baseline, heavy_confounding, extreme_ood, small_sparse.")


def _haversine_matrix_km(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Vectorized pairwise Haversine distance matrix in kilometers."""
    r_earth = 6371.0
    lat_r = np.deg2rad(lat)[:, None]
    lon_r = np.deg2rad(lon)[:, None]
    dlat = lat_r - lat_r.T
    dlon = lon_r - lon_r.T
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat_r) * np.cos(lat_r.T) * np.sin(dlon / 2.0) ** 2
    return 2.0 * r_earth * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def _build_spatial_coords_and_weights(
    n_regions: int,
    rng: np.random.Generator,
    cutoff_km: float = 500.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Place regions across 5 realistic continental clusters so Conley spatial kernels
    and spatial block cross-fitting operate on non-trivial geographic clusters.
    """
    centers = np.array([
        [38.0, -95.0],   # North America
        [-10.0, -55.0],  # South America
        [48.0, 12.0],    # Europe
        [10.0, 20.0],    # Africa
        [24.0, 82.0],    # South/East Asia
    ])
    cluster_ids = np.arange(n_regions) % len(centers)
    rng.shuffle(cluster_ids)

    lat = centers[cluster_ids, 0] + rng.normal(0.0, 4.0, size=n_regions)
    lon = centers[cluster_ids, 1] + rng.normal(0.0, 5.0, size=n_regions)
    lat = np.clip(lat, -60.0, 70.0)
    lon = ((lon + 180.0) % 360.0) - 180.0

    dist_km = _haversine_matrix_km(lat, lon)
    w_raw = np.where((dist_km > 0.0) & (dist_km <= cutoff_km), 1.0 / np.maximum(dist_km, 25.0), 0.0)
    row_sums = w_raw.sum(axis=1, keepdims=True)
    w_spatial = np.divide(w_raw, np.where(row_sums > 0.0, row_sums, 1.0))
    return lat, lon, cluster_ids, w_spatial


def true_damage_function(
    w: np.ndarray,
    a: np.ndarray,
    theta_1: float = -0.35,
    theta_2: float = -0.85,
    w_star: float = 1.8,
) -> np.ndarray:
    """True heterogeneous physiological tipping damage function."""
    excess = np.maximum(0.0, w - w_star)
    return theta_1 * (1.0 - 0.45 * a) * w + theta_2 * (1.0 - 0.15 * a) * (excess ** 2)


def simulate_coupled_dgp(
    cfg: SimConfig,
    seed: int = 100,
    start_year: int = 1990,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Simulate coupled two-box climate + economic damage panel with:
      - Common-cause nonlinear confounding (U_it -> X_it and U_it -> W_it)
      - Contemporaneous economic-to-climate endogeneity (eps_it -> W_it)
      - Endogenous emissions feedback (Y_{t-1} -> E_t -> M_t -> T_t^s)
      - Predetermined adaptation-decay stock A_it
      - Strictly exogenous physical shift-share IV from parallel EBM
    """
    rng = np.random.default_rng(seed)
    n = cfg.n_regions
    t_total = cfg.t_train + cfg.t_ood

    ebm = TwoBoxEBM(
        c_surface=cfg.c_surface,
        c_deep=cfg.c_deep,
        lam_feedback=cfg.lam_feedback,
        gamma_exchange=cfg.gamma_exchange,
        m0_co2=cfg.m0_co2,
        eta_forcing=cfg.eta_forcing,
        delta0_sink=cfg.delta0_sink,
        kappa_sink=cfg.kappa_sink,
        phi_airborne=cfg.phi_airborne,
    )

    lat, lon, spatial_cluster, w_spatial = _build_spatial_coords_and_weights(n, rng)

    # Time-invariant regional geography, baseline climatology, and fixed effects
    beta_geo = rng.uniform(0.70, 1.60, size=n)
    mu_clim = rng.uniform(-0.15, 0.75, size=n)
    alpha_i = rng.normal(0.0, 0.45, size=n)
    tau_t = np.linspace(0.0, 0.35, t_total) + rng.normal(0.0, 0.04, size=t_total)

    # Exogenous radiative forcing (11-yr solar cycle + Pinatubo-scale volcanoes)
    f_exog = generate_realistic_exog_forcing(t_total, rng)

    # Baseline deterministic emissions schedule (accelerates in OOD regime)
    base_emissions = np.concatenate([
        np.linspace(5.0, 14.5, cfg.t_train),
        np.linspace(15.0 * cfg.ood_accel, 36.0 * cfg.ood_accel, cfg.t_ood),
    ])

    # Parallel predetermined EBM for physical shift-share IV:
    # Driven purely by exogenous solar/volcanic forcing + predetermined historical emissions
    # (completely independent of contemporaneous eps_it and confounders U_it)
    t_surf_predet = simulate_exogenous_ebm(
        ebm=ebm,
        f_exog=f_exog,
        e_predetermined=base_emissions,
        m_init=315.0,
        t_surf_init=0.35,
        t_deep_init=0.12,
    )

    # Coupled physical state trajectories
    m_co2 = np.zeros(t_total, dtype=float)
    t_surf = np.zeros(t_total, dtype=float)
    t_deep = np.zeros(t_total, dtype=float)
    m_co2[0] = 315.0
    t_surf[0] = 0.35
    t_deep[0] = 0.12

    # Latent states for spatial/temporal dynamics
    nu_prev = np.zeros(n, dtype=float)
    u_prev = rng.normal(0.0, 0.6, size=n)
    a_prev = np.clip(0.50 + 0.18 * alpha_i, 0.10, 0.90)
    y_prev_mean = 0.0

    # Pre-draw spatially correlated structural errors for efficiency
    cov_spatial = np.eye(n) + 0.30 * w_spatial
    chol_spatial = np.linalg.cholesky(cov_spatial @ cov_spatial.T)

    gamma_u = rng.uniform(0.6, 1.1, size=cfg.n_controls) * np.where(
        np.arange(cfg.n_controls) % 2 == 0, 1.0, -1.0
    )

    records = []
    for t in range(t_total):
        if t > 0:
            # Endogenous emissions feedback from prior-period economic activity
            emissions_t = float(base_emissions[t] * np.exp(0.06 * np.clip(y_prev_mean, -3.0, 3.0)))
            m_co2[t], _, t_surf[t], t_deep[t] = ebm.step(
                m_prev=m_co2[t - 1],
                t_surf_prev=t_surf[t - 1],
                t_deep_prev=t_deep[t - 1],
                emissions_t=emissions_t,
                f_exog_t=float(f_exog[t]),
            )

        # 1. Spatially & temporally correlated meteorological shock nu_it
        u_shock = chol_spatial @ rng.normal(0.0, 0.18, size=n)
        nu_t = 0.35 * nu_prev + 0.25 * (w_spatial @ nu_prev) + u_shock
        nu_prev = nu_t

        # 2. Latent common-cause confounder U_it (e.g., local urbanization/industrialization)
        u_lat = 0.45 * u_prev + rng.normal(0.0, 0.75, size=n) + 0.35 * alpha_i
        u_prev = u_lat

        # 3. Observed socioeconomic confounders X_it driven by U_it (NOT mediators of W_it!)
        x_mat = np.zeros((n, cfg.n_controls), dtype=float)
        for k in range(cfg.n_controls):
            x_mat[:, k] = (
                gamma_u[k] * u_lat
                + 0.30 * alpha_i
                + rng.normal(0.0, 0.40, size=n)
            )

        # Nonlinear confounding surface g_0(X_it)
        g0_x = cfg.confound_scale * (
            0.48 * (x_mat[:, 0] ** 2)
            - 0.38 * x_mat[:, 1] * x_mat[:, 2]
            + 0.32 * np.cos(x_mat[:, 3])
            + 0.25 * np.tanh(x_mat[:, 4])
        )

        # 4. Idiosyncratic economic growth shock eps_it (spatially correlated, serially i.i.d.)
        eps_it = chol_spatial @ rng.normal(0.0, 0.30, size=n)

        # 5. Local climate exposure W_it:
        #    Pattern scaling + geographic baseline + common-cause confounder + reverse-causality eps_it
        w_it = (
            mu_clim
            + beta_geo * t_surf[t]
            + 0.45 * cfg.confound_scale * np.sin(u_lat)
            + cfg.endog_strength * eps_it
            + nu_t
        )

        # 6. Dynamic predetermined adaptation stock A_it (eroded by prior-period extremes!)
        z_base = np.clip(0.42 + 0.004 * t + 0.20 * alpha_i + rng.normal(0.0, 0.04, size=n), 0.10, 0.90)
        if t == 0:
            a_it = z_base.copy()
        else:
            prev_excess = np.maximum(0.0, w_prev - cfg.w_star)
            a_it = np.clip(
                (1.0 - cfg.rho_adapt) * z_base
                + cfg.rho_adapt * a_prev
                - cfg.kappa_decay * prev_excess,
                0.05,
                0.95,
            )
        w_prev = w_it.copy()
        a_prev = a_it.copy()

        # 7. True causal damage & observed log GDP per capita growth Y_it
        true_dmg = true_damage_function(w_it, a_it, cfg.theta_1, cfg.theta_2, cfg.w_star)
        y_it = true_dmg + g0_x + alpha_i + tau_t[t] + eps_it
        y_prev_mean = float(np.mean(y_it))

        # 8. Multi-hazard drought & spatial spillover covariates for extended models
        drought_it = -0.35 * (w_it - mu_clim) + rng.normal(0.0, 0.5, size=n)
        w_compound = np.maximum(0.0, w_it - 0.5) * np.maximum(0.0, -drought_it)
        w_spillover = w_spatial @ w_it

        # 9. Strictly exogenous physical shift-share IV
        iv_raw = beta_geo * t_surf_predet[t]
        is_train = int(t < cfg.t_train)

        for i in range(n):
            row = {
                "region": int(i),
                "time": int(t),
                "year": int(start_year + t),
                "lat": float(lat[i]),
                "lon": float(lon[i]),
                "spatial_cluster": int(spatial_cluster[i]),
                "Y": float(y_it[i]),
                "W": float(w_it[i]),
                "Z": float(z_base[i]),
                "A": float(a_it[i]),
                "drought_idx": float(drought_it[i]),
                "W_compound": float(w_compound[i]),
                "W_spillover": float(w_spillover[i]),
                "mu_clim": float(mu_clim[i]),
                "beta_geo": float(beta_geo[i]),
                "iv_shift_share": float(iv_raw[i]),
                "t_surf_global": float(t_surf[t]),
                "m_co2_global": float(m_co2[t]),
                "true_damage": float(true_dmg[i]),
                "is_train": is_train,
            }
            for k in range(cfg.n_controls):
                row[f"X{k}"] = float(x_mat[i, k])
            records.append(row)

    df = pd.DataFrame(records).sort_values(["region", "time"]).reset_index(drop=True)
    train_df = df[df["is_train"] == 1].copy().reset_index(drop=True)
    ood_df = df[df["is_train"] == 0].copy().reset_index(drop=True)
    return train_df, ood_df
