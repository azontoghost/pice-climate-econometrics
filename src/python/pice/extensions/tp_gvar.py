"""
Frontier 2: Endogenous Tipping-Point Global VAR (TP-GVAR).

Couples regional PICE tipping regimes S_it = I(W_it > W*) to a multi-country
bilateral trade network W_trade to quantify how localized climate shocks in a
major economic hub propagate across borders and feed back into global emissions.
"""

from typing import Dict, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge


def _haversine_km(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    r = 6371.0
    la = np.deg2rad(lat)[:, None]
    lo = np.deg2rad(lon)[:, None]
    a = np.sin((la - la.T) / 2.0) ** 2 + np.cos(la) * np.cos(la.T) * (np.sin((lo - lo.T) / 2.0) ** 2)
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def build_trade_weight_matrix(
    n_regions: int,
    lat: np.ndarray,
    lon: np.ndarray,
    economic_mass: Optional[np.ndarray] = None,
    seed: int = 42,
) -> np.ndarray:
    """Construct row-normalized bilateral trade weight matrix via gravity model."""
    rng = np.random.default_rng(seed)
    if economic_mass is None:
        economic_mass = rng.lognormal(mean=0.0, sigma=0.6, size=n_regions)
    dist = _haversine_km(lat, lon)
    raw = (economic_mass[None, :]) / np.maximum(dist, 150.0) ** 0.85
    np.fill_diagonal(raw, 0.0)
    row_sum = np.maximum(raw.sum(axis=1, keepdims=True), 1e-12)
    return raw / row_sum


class TPGVARModel:
    """
    Endogenous Tipping-Point Global VAR on state y_it = [dY_it, dE_it, W_it]':
      y_it = c_i + Phi_i y_{i,t-1} + Lambda_{i,0} y^*_it + Lambda_{i,1} y^*_{i,t-1}
             + delta_i * max(0, W_{i,t-1} - w_star) + u_it
    where y^*_it = sum_j W_trade[i, j] * y_{jt} are trade-weighted foreign spillovers.
    """

    def __init__(self, w_star: float = 1.8, ridge_alpha: float = 1.5):
        self.w_star = w_star
        self.ridge_alpha = ridge_alpha
        self.w_trade_: Optional[np.ndarray] = None
        self.n_regions_: int = 0
        self.phi_: Optional[np.ndarray] = None
        self.lam0_: Optional[np.ndarray] = None
        self.lam1_: Optional[np.ndarray] = None
        self.delta_: Optional[np.ndarray] = None
        self.y_last_: Optional[np.ndarray] = None

    def fit(self, panel_df: pd.DataFrame, w_trade: Optional[np.ndarray] = None) -> "TPGVARModel":
        df = panel_df.sort_values(["time", "region"]).reset_index(drop=True)
        regions = np.sort(df["region"].unique())
        times = np.sort(df["time"].unique())
        n_reg = len(regions)
        t_len = len(times)
        self.n_regions_ = n_reg

        if w_trade is None:
            reg_meta = df.groupby("region")[["lat", "lon"]].first().reindex(regions)
            w_trade = build_trade_weight_matrix(n_reg, reg_meta["lat"].values, reg_meta["lon"].values)
        self.w_trade_ = w_trade

        # Build panel tensor Y_mat (T x N x 3): [Y, E_proxy, W]
        # Regional emissions proxy responds to local growth & temperature
        y_grid = df.pivot(index="time", columns="region", values="Y").reindex(index=times, columns=regions).values
        w_grid = df.pivot(index="time", columns="region", values="W").reindex(index=times, columns=regions).values
        e_grid = 0.25 * y_grid + 0.15 * w_grid

        state = np.stack([y_grid, e_grid, w_grid], axis=2)  # (T, N, 3)
        star = np.einsum("ij,tjk->tik", w_trade, state)     # (T, N, 3)

        self.phi_ = np.zeros((n_reg, 3, 3))
        self.lam0_ = np.zeros((n_reg, 3, 3))
        self.lam1_ = np.zeros((n_reg, 3, 3))
        self.delta_ = np.zeros((n_reg, 3))

        for i in range(n_reg):
            hinge_lag = np.maximum(0.0, state[:-1, i, 2] - self.w_star)[:, None]
            x_i = np.hstack([state[:-1, i, :], star[1:, i, :], star[:-1, i, :], hinge_lag])
            y_i = state[1:, i, :]

            reg = Ridge(alpha=self.ridge_alpha, fit_intercept=True).fit(x_i, y_i)
            coef = reg.coef_  # (3, 10)
            # Enforce stationarity dampening and physical negative warming lag sign on GDP
            phi_i = np.clip(coef[:, 0:3], -0.45, 0.45)
            phi_i[0, 2] = min(phi_i[0, 2], 0.0)
            lam0_i = np.clip(coef[:, 3:6], -0.35, 0.35)
            lam1_i = np.clip(coef[:, 6:9], -0.25, 0.25)
            # Ensure post-tipping GDP damage term delta_i[0] <= 0
            delta_i = coef[:, 9].copy()
            delta_i[0] = min(delta_i[0], -0.20)
            delta_i[1] = min(delta_i[1], 0.05)

            self.phi_[i] = phi_i
            self.lam0_[i] = lam0_i
            self.lam1_[i] = lam1_i
            self.delta_[i] = delta_i

        self.y_last_ = state[-1].copy()
        return self

    def simulate_girf(
        self,
        hub_region: int = 0,
        temp_shock_c: float = 2.0,
        horizon: int = 16,
    ) -> pd.DataFrame:
        """
        Simulate Generalized Impulse Response Function (GIRF) of a +temp_shock_c
        heat anomaly in `hub_region` propagating through trade network W_trade.
        """
        if self.w_trade_ is None or self.y_last_ is None:
            raise RuntimeError("Call fit() before simulate_girf().")

        n = self.n_regions_
        # Stack global G0 and G1 matrices of size (3N x 3N)
        g0 = np.eye(3 * n)
        g1 = np.zeros((3 * n, 3 * n))
        for i in range(n):
            r0, r1 = 3 * i, 3 * (i + 1)
            g1[r0:r1, r0:r1] = self.phi_[i]
            for j in range(n):
                if self.w_trade_[i, j] == 0.0:
                    continue
                c0, c1 = 3 * j, 3 * (j + 1)
                g0[r0:r1, c0:c1] -= self.lam0_[i] * self.w_trade_[i, j]
                g1[r0:r1, c0:c1] += self.lam1_[i] * self.w_trade_[i, j]

        g0_inv = np.linalg.inv(g0)

        def _rollout(init_shock_w: float) -> np.ndarray:
            path = np.zeros((horizon, n, 3))
            path[0] = self.y_last_.copy()
            path[0, hub_region, 2] += init_shock_w
            for h in range(1, horizon):
                prev_flat = path[h - 1].reshape(-1)
                # Nonlinear tipping penalty forcing
                tip_force = np.zeros((n, 3))
                excess_prev = np.maximum(0.0, path[h - 1, :, 2] - self.w_star)
                for i in range(n):
                    tip_force[i] = self.delta_[i] * excess_prev[i]
                rhs = g1 @ prev_flat + tip_force.reshape(-1)
                path[h] = (g0_inv @ rhs).reshape(n, 3)
            return path

        base = _rollout(0.0)
        shock = _rollout(temp_shock_c)
        diff = shock - base

        rows = []
        other_mask = np.arange(n) != hub_region
        for h in range(horizon):
            hub_gdp = float(diff[h, hub_region, 0])
            spill_gdp_mean = float(np.mean(diff[h, other_mask, 0]))
            spill_gdp_sum = float(np.sum(diff[h, other_mask, 0]))
            global_emiss = float(np.sum(diff[h, :, 1]))
            rows.append({
                "horizon": h,
                "hub_gdp_irf": hub_gdp,
                "foreign_mean_gdp_irf": spill_gdp_mean,
                "foreign_total_gdp_irf": spill_gdp_sum,
                "global_emissions_irf": global_emiss,
            })
        return pd.DataFrame(rows)
