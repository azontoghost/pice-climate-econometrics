"""
100-Year Coupled Social Cost of Carbon (SCC) Impulse-Response & Bias Module.

Injects a +1 GtC CO2 pulse at t = t_pulse into the Two-Box EBM, propagates
the resulting warming differential delta_T^s_{t+h} through regional pattern scaling
beta(G_i) and adaptation-decay dynamics A_it, and compares discounted cumulative
economic damages across competing estimators vs. Ground Truth.
"""

from typing import Callable, Dict, List, Tuple
import numpy as np
import pandas as pd

from .dgp import SimConfig, true_damage_function
from .ebm import TwoBoxEBM


def _make_damage_evaluator(
    model_kind: str,
    beta: np.ndarray | None = None,
    w_star: float = 1.8,
    rf_model=None,
    x_cols: List[str] | None = None,
    x_means: np.ndarray | None = None,
    cfg: SimConfig | None = None,
) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """Return vectorized f(W, A) damage evaluator for a given estimator."""
    if model_kind == "truth":
        assert cfg is not None
        return lambda w, a: true_damage_function(w, a, cfg.theta_1, cfg.theta_2, cfg.w_star)
    if model_kind == "quad":
        assert beta is not None
        return lambda w, a: (
            beta[0] * w + beta[1] * w * a + beta[2] * (w ** 2) + beta[3] * (w ** 2) * a
        )
    if model_kind == "hinge":
        assert beta is not None
        return lambda w, a: (
            beta[0] * w
            + beta[1] * w * a
            + beta[2] * (np.maximum(0.0, w - w_star) ** 2)
            + beta[3] * (np.maximum(0.0, w - w_star) ** 2) * a
        )
    if model_kind == "ispline":
        assert beta is not None
        from .estimator import _ispline_components
        def eval_isp(w: np.ndarray, a: np.ndarray) -> np.ndarray:
            i1, i2, _, _ = _ispline_components(w, w_star)
            return beta[0] * w + beta[1] * w * a + beta[2] * i1 + beta[3] * i2
        return eval_isp
    if model_kind == "rf":
        assert rf_model is not None and x_cols is not None and x_means is not None
        def eval_rf(w: np.ndarray, a: np.ndarray) -> np.ndarray:
            n = len(w)
            x_block = np.tile(x_means, (n, 1))
            mat_w = np.column_stack([w, a, x_block])
            mat_0 = np.column_stack([np.zeros(n), a, x_block])
            return rf_model.predict(mat_w) - rf_model.predict(mat_0)
        return eval_rf
    raise ValueError(f"Unknown model_kind '{model_kind}'.")


def compute_scc_comparison(
    panel_df: pd.DataFrame,
    evaluators: Dict[str, Callable[[np.ndarray, np.ndarray], np.ndarray]],
    cfg: SimConfig,
    horizon_years: int = 100,
    discount_rate: float = 0.025,
    pulse_gtc: float = 1.0,
) -> Dict[str, object]:
    """
    Compute 100-year discounted impulse response of a +1 GtC pulse at the end of
    the historical window across all estimators and compare against 'Ground Truth'.
    """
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

    # Extract regional geography and baseline adaptation from panel
    reg_df = panel_df.groupby("region").last().sort_index()
    beta_geo = reg_df["beta_geo"].values.astype(float) if "beta_geo" in reg_df else np.ones(len(reg_df))
    mu_clim = reg_df["mu_clim"].values.astype(float) if "mu_clim" in reg_df else np.zeros(len(reg_df))
    a_col = "A" if "A" in reg_df.columns else "Z"
    a_init = reg_df[a_col].values.astype(float)
    z_base = reg_df["Z"].values.astype(float) if "Z" in reg_df else a_init.copy()

    # Baseline future emissions scenario (100-year RCP-style mid-high path)
    emissions_base = np.linspace(15.0, 38.0, horizon_years)
    emissions_pulse = emissions_base.copy()
    # Note: simulate_trajectory initializes t=0 at (m_init, t_surf_init) and advances from t=1
    emissions_pulse[1] += pulse_gtc

    m_start = float(panel_df["m_co2_global"].max()) if "m_co2_global" in panel_df else 420.0
    t_s_start = float(panel_df["t_surf_global"].max()) if "t_surf_global" in panel_df else 1.4
    t_d_start = 0.45 * t_s_start

    traj_base = ebm.simulate_trajectory(emissions_base, m_init=m_start, t_surf_init=t_s_start, t_deep_init=t_d_start)
    traj_pulse = ebm.simulate_trajectory(emissions_pulse, m_init=m_start, t_surf_init=t_s_start, t_deep_init=t_d_start)

    # Propagate adaptation-decay stock along baseline & pulse climate paths
    w_base_mat = mu_clim[None, :] + np.outer(traj_base["t_surf"], beta_geo)
    w_pulse_mat = mu_clim[None, :] + np.outer(traj_pulse["t_surf"], beta_geo)

    a_base_mat = np.zeros_like(w_base_mat)
    a_pulse_mat = np.zeros_like(w_pulse_mat)
    a_base_mat[0] = a_init
    a_pulse_mat[0] = a_init
    for h in range(1, horizon_years):
        a_base_mat[h] = np.clip(
            (1.0 - cfg.rho_adapt) * z_base + cfg.rho_adapt * a_base_mat[h - 1]
            - cfg.kappa_decay * np.maximum(0.0, w_base_mat[h - 1] - cfg.w_star),
            0.05, 0.95,
        )
        a_pulse_mat[h] = np.clip(
            (1.0 - cfg.rho_adapt) * z_base + cfg.rho_adapt * a_pulse_mat[h - 1]
            - cfg.kappa_decay * np.maximum(0.0, w_pulse_mat[h - 1] - cfg.w_star),
            0.05, 0.95,
        )

    disc = np.exp(-discount_rate * np.arange(horizon_years))

    # Scale factor converting log-GDP percentage damage sum into $/tCO2 index
    # (Calibrated so baseline truth sits in realistic ~$150-$250/tCO2 range)
    dollar_scale = 200.0 / max(len(beta_geo), 1)

    scc_values: Dict[str, float] = {}
    irf_paths: Dict[str, List[float]] = {}

    for name, fn in evaluators.items():
        annual_loss = np.zeros(horizon_years, dtype=float)
        for h in range(horizon_years):
            dmg_base = fn(w_base_mat[h], a_base_mat[h])
            dmg_pulse = fn(w_pulse_mat[h], a_pulse_mat[h])
            # Economic loss = -(damage_pulse - damage_base) (positive = net harm)
            annual_loss[h] = -float(np.sum(dmg_pulse - dmg_base)) * dollar_scale

        scc_values[name] = float(np.sum(disc * annual_loss))
        irf_paths[name] = annual_loss.tolist()

    truth_scc = scc_values.get("Ground Truth", np.nan)
    scc_bias_pct: Dict[str, float] = {}
    for name, val in scc_values.items():
        if np.isfinite(truth_scc) and abs(truth_scc) > 1e-9:
            scc_bias_pct[name] = float(((val - truth_scc) / truth_scc) * 100.0)
        else:
            scc_bias_pct[name] = np.nan

    return {
        "scc_values": scc_values,
        "scc_bias_pct": scc_bias_pct,
        "irf_paths": irf_paths,
        "delta_t_surf": (traj_pulse["t_surf"] - traj_base["t_surf"]).tolist(),
        "horizon_years": horizon_years,
    }


def build_standard_evaluators(
    cfg: SimConfig,
    beta_twfe: np.ndarray | None = None,
    beta_twfe_hinge: np.ndarray | None = None,
    beta_dml: np.ndarray | None = None,
    beta_pice_dml: np.ndarray | None = None,
    beta_pice_iv: np.ndarray | None = None,
    beta_pice_fuller: np.ndarray | None = None,
    beta_pice_ispline: np.ndarray | None = None,
    w_star_discovered: float = 1.8,
    rf_model=None,
    x_cols: List[str] | None = None,
    x_means: np.ndarray | None = None,
) -> Dict[str, Callable[[np.ndarray, np.ndarray], np.ndarray]]:
    """Build standard evaluator dict for SCC comparison."""
    evals: Dict[str, Callable[[np.ndarray, np.ndarray], np.ndarray]] = {
        "Ground Truth": _make_damage_evaluator("truth", cfg=cfg)
    }
    if beta_twfe is not None:
        evals["Panel TWFE"] = _make_damage_evaluator("quad", beta=beta_twfe)
    if beta_twfe_hinge is not None:
        evals["Hinged TWFE"] = _make_damage_evaluator("hinge", beta=beta_twfe_hinge, w_star=w_star_discovered)
    if rf_model is not None:
        evals["Random Forest"] = _make_damage_evaluator("rf", rf_model=rf_model, x_cols=x_cols, x_means=x_means)
    if beta_dml is not None:
        evals["Unconstrained DML"] = _make_damage_evaluator("hinge", beta=beta_dml, w_star=w_star_discovered)
    if beta_pice_dml is not None:
        evals["PICE-DML"] = _make_damage_evaluator("hinge", beta=beta_pice_dml, w_star=w_star_discovered)
    if beta_pice_iv is not None:
        evals["PICE-IV-DML"] = _make_damage_evaluator("hinge", beta=beta_pice_iv, w_star=w_star_discovered)
    if beta_pice_fuller is not None:
        evals["PICE-Fuller-IV"] = _make_damage_evaluator("hinge", beta=beta_pice_fuller, w_star=w_star_discovered)
    if beta_pice_ispline is not None:
        evals["PICE-I-Spline"] = _make_damage_evaluator("ispline", beta=beta_pice_ispline, w_star=w_star_discovered)
    return evals


def compute_scc_uncertainty(
    panel_df: pd.DataFrame,
    beta_draws: np.ndarray,
    w_star: float,
    cfg: SimConfig,
    horizon_years: int = 100,
    discount_rate: float = 0.025,
    pulse_gtc: float = 1.0,
    n_ecs_draws: int = 80,
    seed: int = 42,
) -> Dict[str, object]:
    """
    Joint Physical (CMIP6 ECS & ocean heat-exchange) + Econometric (bootstrap beta)
    uncertainty propagation for 100-year SCC impulse-response fan charts and
    variance decomposition.
    """
    rng = np.random.default_rng(seed)
    reg_df = panel_df.groupby("region").last().sort_index()
    beta_geo = reg_df["beta_geo"].values.astype(float) if "beta_geo" in reg_df else np.ones(len(reg_df))
    mu_clim = reg_df["mu_clim"].values.astype(float) if "mu_clim" in reg_df else np.zeros(len(reg_df))
    a_col = "A" if "A" in reg_df.columns else "Z"
    a_init = reg_df[a_col].values.astype(float)
    z_base = reg_df["Z"].values.astype(float) if "Z" in reg_df else a_init.copy()

    emissions_base = np.linspace(15.0, 38.0, horizon_years)
    emissions_pulse = emissions_base.copy()
    emissions_pulse[1] += pulse_gtc

    m_start = float(panel_df["m_co2_global"].max()) if "m_co2_global" in panel_df else 420.0
    t_s_start = float(panel_df["t_surf_global"].max()) if "t_surf_global" in panel_df else 1.4
    t_d_start = 0.45 * t_s_start
    disc = np.exp(-discount_rate * np.arange(horizon_years))
    dollar_scale = 200.0 / max(len(beta_geo), 1)

    # Sample CMIP6 physical parameters: ECS ~ LogNormal(ln(3.0), 0.22) -> lam = 3.7 / ECS
    ecs_samples = np.clip(rng.lognormal(mean=np.log(3.0), sigma=0.22, size=n_ecs_draws), 1.8, 5.2)
    gamma_samples = np.clip(rng.normal(loc=0.70, scale=0.12, size=n_ecs_draws), 0.40, 1.10)

    n_beta = len(beta_draws)
    beta_idx = rng.integers(0, n_beta, size=n_ecs_draws)

    def _eval_irf(b_vec: np.ndarray, lam_val: float, gam_val: float) -> Tuple[float, np.ndarray]:
        ebm = TwoBoxEBM(
            c_surface=cfg.c_surface, c_deep=cfg.c_deep,
            lam_feedback=lam_val, gamma_exchange=gam_val,
            m0_co2=cfg.m0_co2, eta_forcing=cfg.eta_forcing,
            delta0_sink=cfg.delta0_sink, kappa_sink=cfg.kappa_sink, phi_airborne=cfg.phi_airborne,
        )
        tr_b = ebm.simulate_trajectory(emissions_base, m_init=m_start, t_surf_init=t_s_start, t_deep_init=t_d_start)
        tr_p = ebm.simulate_trajectory(emissions_pulse, m_init=m_start, t_surf_init=t_s_start, t_deep_init=t_d_start)

        wb = mu_clim[None, :] + np.outer(tr_b["t_surf"], beta_geo)
        wp = mu_clim[None, :] + np.outer(tr_p["t_surf"], beta_geo)
        ab = np.zeros_like(wb); ap = np.zeros_like(wp)
        ab[0] = a_init; ap[0] = a_init
        for h in range(1, horizon_years):
            ab[h] = np.clip((1.0 - cfg.rho_adapt) * z_base + cfg.rho_adapt * ab[h - 1] - cfg.kappa_decay * np.maximum(0.0, wb[h - 1] - cfg.w_star), 0.05, 0.95)
            ap[h] = np.clip((1.0 - cfg.rho_adapt) * z_base + cfg.rho_adapt * ap[h - 1] - cfg.kappa_decay * np.maximum(0.0, wp[h - 1] - cfg.w_star), 0.05, 0.95)

        hb = np.maximum(0.0, wb - w_star) ** 2
        hp = np.maximum(0.0, wp - w_star) ** 2
        db = b_vec[0] * wb + b_vec[1] * wb * ab + b_vec[2] * hb + b_vec[3] * hb * ab
        dp = b_vec[0] * wp + b_vec[1] * wp * ap + b_vec[2] * hp + b_vec[3] * hp * ap
        loss_h = -np.sum(dp - db, axis=1) * dollar_scale
        return float(np.sum(disc * loss_h)), loss_h

    joint_irfs = np.zeros((n_ecs_draws, horizon_years), dtype=float)
    joint_sccs = np.zeros(n_ecs_draws, dtype=float)
    phys_only_sccs = np.zeros(n_ecs_draws, dtype=float)
    econ_only_sccs = np.zeros(n_ecs_draws, dtype=float)

    b_mean = np.mean(beta_draws, axis=0)
    for m in range(n_ecs_draws):
        lam_m = 3.7 / float(ecs_samples[m])
        gam_m = float(gamma_samples[m])
        b_m = beta_draws[beta_idx[m]]
        joint_sccs[m], joint_irfs[m] = _eval_irf(b_m, lam_m, gam_m)
        phys_only_sccs[m], _ = _eval_irf(b_mean, lam_m, gam_m)
        econ_only_sccs[m], _ = _eval_irf(b_m, cfg.lam_feedback, cfg.gamma_exchange)

    var_phys = float(np.var(phys_only_sccs))
    var_econ = float(np.var(econ_only_sccs))
    var_tot = max(var_phys + var_econ, 1e-12)

    return {
        "scc_median": float(np.median(joint_sccs)),
        "scc_mean": float(np.mean(joint_sccs)),
        "scc_p05": float(np.percentile(joint_sccs, 5)),
        "scc_p95": float(np.percentile(joint_sccs, 95)),
        "phys_var_share_pct": float(100.0 * var_phys / var_tot),
        "econ_var_share_pct": float(100.0 * var_econ / var_tot),
        "irf_p05": np.percentile(joint_irfs, 5, axis=0).tolist(),
        "irf_p25": np.percentile(joint_irfs, 25, axis=0).tolist(),
        "irf_p50": np.percentile(joint_irfs, 50, axis=0).tolist(),
        "irf_p75": np.percentile(joint_irfs, 75, axis=0).tolist(),
        "irf_p95": np.percentile(joint_irfs, 95, axis=0).tolist(),
    }

