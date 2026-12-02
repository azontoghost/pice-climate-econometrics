"""
Block A: Two-Box Energy Balance Model (EBM) with temperature-sensitive carbon-cycle
feedback and physically realistic exogenous solar + volcanic forcing.
"""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import numpy as np


@dataclass
class TwoBoxEBM:
    """
    Discrete-time Two-Box Energy Balance Model (Geoffroy et al., 2013) coupled
    with a temperature-sensitive carbon sink decay rate:
      delta(T_s) = delta0 * exp(-kappa * T_s)
      M_t = M_0 + (1 - delta(T_{s,t-1})) * (M_{t-1} - M_0) + phi * E_t
      F_t = eta * ln(M_t / M_0) + F_exog_t
      C_s * dT_s = F_t - lam * T_{s,t-1} - gamma * (T_{s,t-1} - T_{d,t-1})
      C_d * dT_d = gamma * (T_{s,t-1} - T_{d,t-1})
    """

    c_surface: float = 8.0
    c_deep: float = 100.0
    lam_feedback: float = 1.13
    gamma_exchange: float = 0.70
    m0_co2: float = 280.0
    eta_forcing: float = 5.35
    delta0_sink: float = 0.015
    kappa_sink: float = 0.18
    phi_airborne: float = 0.48

    def carbon_sink_rate(self, t_surf_prev: float) -> float:
        """Positive carbon-cycle feedback: warmer surface slows natural sink decay."""
        return float(self.delta0_sink * np.exp(-self.kappa_sink * t_surf_prev))

    def step(
        self,
        m_prev: float,
        t_surf_prev: float,
        t_deep_prev: float,
        emissions_t: float,
        f_exog_t: float = 0.0,
    ) -> Tuple[float, float, float, float]:
        """Advance atmospheric CO2, radiative forcing, and two-box temperatures by 1 year."""
        delta_t = self.carbon_sink_rate(t_surf_prev)
        m_t = self.m0_co2 + (1.0 - delta_t) * (m_prev - self.m0_co2) + self.phi_airborne * emissions_t
        m_t = max(m_t, 100.0)

        forcing_t = self.eta_forcing * float(np.log(m_t / self.m0_co2)) + float(f_exog_t)
        dt_surf = (
            forcing_t
            - self.lam_feedback * t_surf_prev
            - self.gamma_exchange * (t_surf_prev - t_deep_prev)
        ) / self.c_surface
        dt_deep = (self.gamma_exchange * (t_surf_prev - t_deep_prev)) / self.c_deep

        t_surf = t_surf_prev + dt_surf
        t_deep = t_deep_prev + dt_deep
        return m_t, forcing_t, t_surf, t_deep

    def simulate_trajectory(
        self,
        emissions: np.ndarray,
        f_exog: Optional[np.ndarray] = None,
        m_init: float = 315.0,
        t_surf_init: float = 0.3,
        t_deep_init: float = 0.1,
    ) -> Dict[str, np.ndarray]:
        """Simulate a full physical climate trajectory given emissions and exogenous forcing."""
        t_len = len(emissions)
        if f_exog is None:
            f_exog = np.zeros(t_len, dtype=float)

        m_co2 = np.zeros(t_len, dtype=float)
        forcing = np.zeros(t_len, dtype=float)
        t_surf = np.zeros(t_len, dtype=float)
        t_deep = np.zeros(t_len, dtype=float)

        m_co2[0] = m_init
        t_surf[0] = t_surf_init
        t_deep[0] = t_deep_init
        forcing[0] = self.eta_forcing * float(np.log(m_init / self.m0_co2)) + float(f_exog[0])

        for t in range(1, t_len):
            m_co2[t], forcing[t], t_surf[t], t_deep[t] = self.step(
                m_prev=m_co2[t - 1],
                t_surf_prev=t_surf[t - 1],
                t_deep_prev=t_deep[t - 1],
                emissions_t=float(emissions[t]),
                f_exog_t=float(f_exog[t]),
            )

        return {
            "m_co2": m_co2,
            "forcing": forcing,
            "t_surf": t_surf,
            "t_deep": t_deep,
        }


def generate_realistic_exog_forcing(
    t_total: int,
    rng: np.random.Generator,
    solar_amp: float = 0.12,
    n_volcanoes: int = 3,
) -> np.ndarray:
    """
    Generate physically realistic exogenous radiative forcing (W m^-2):
      - 11-year Schwabe solar cycle
      - Episodic Pinatubo/El Chichon-scale stratospheric volcanic aerosol pulses
        (-1.8 to -2.6 W m^-2 with ~1.5-year exponential decay)
      - Small natural internal radiative noise (sigma = 0.05)
    """
    t = np.arange(t_total, dtype=float)
    f_solar = solar_amp * np.sin(2.0 * np.pi * t / 11.0)
    f_volc = np.zeros(t_total, dtype=float)

    # Place major volcanic eruptions across training and OOD periods
    if t_total >= 20 and n_volcanoes > 0:
        anchors = np.linspace(8, max(12, t_total - 6), n_volcanoes, dtype=int)
        for t_v in anchors:
            jitter = int(rng.integers(-2, 3))
            tv = int(np.clip(t_v + jitter, 2, t_total - 2))
            peak = float(rng.uniform(-2.6, -1.7))
            for k in range(tv, t_total):
                f_volc[k] += peak * np.exp(-(k - tv) / 1.5)

    f_noise = rng.normal(0.0, 0.05, size=t_total)
    return f_solar + f_volc + f_noise


def simulate_exogenous_ebm(
    ebm: TwoBoxEBM,
    f_exog: np.ndarray,
    e_predetermined: Optional[np.ndarray] = None,
    m_init: Optional[float] = None,
    t_surf_init: float = 0.0,
    t_deep_init: float = 0.0,
) -> np.ndarray:
    """
    Propagate exogenous radiative forcing (and optional predetermined historical
    emissions inertia) through a parallel Two-Box EBM strictly orthogonal to
    contemporaneous economic shocks. Returns exogenous surface warming trajectory.
    """
    t_len = len(f_exog)
    emissions = np.zeros(t_len, dtype=float) if e_predetermined is None else e_predetermined
    m0 = ebm.m0_co2 if m_init is None else m_init
    traj = ebm.simulate_trajectory(
        emissions=emissions,
        f_exog=f_exog,
        m_init=m0,
        t_surf_init=t_surf_init,
        t_deep_init=t_deep_init,
    )
    return traj["t_surf"]
