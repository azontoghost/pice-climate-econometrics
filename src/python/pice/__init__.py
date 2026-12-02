"""
PICE 2.0: Physics-Informed Causal Econometrics with Adaptation Decay & Tipping Discovery.
"""

import os

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

from .api import PICEFit, fit, parse_pice_formula
from .benchmark import load_benchmark
from .config import PICEConfig, load_config
from .dgp import SimConfig, get_scenario_config, simulate_coupled_dgp
from .ebm import TwoBoxEBM, generate_realistic_exog_forcing, simulate_exogenous_ebm
from .estimator import (
    PICEEstimator,
    compute_analytical_violation_rate,
    discover_threshold,
    estimate_dml_unconstrained,
    estimate_rf,
    estimate_twfe_hinge,
    estimate_twfe_quad,
    twoway_demean,
)
from .falsification import run_falsification_battery
from .scc import compute_scc_comparison, compute_scc_uncertainty
from .schema import validate_beta_schema, validate_panel_schema, validate_residuals_schema

__version__ = "2.0.0"

__all__ = [
    "__version__",
    "fit",
    "PICEFit",
    "parse_pice_formula",
    "load_benchmark",
    "load_config",
    "PICEConfig",
    "TwoBoxEBM",
    "generate_realistic_exog_forcing",
    "simulate_exogenous_ebm",
    "SimConfig",
    "simulate_coupled_dgp",
    "get_scenario_config",
    "PICEEstimator",
    "twoway_demean",
    "discover_threshold",
    "estimate_twfe_quad",
    "estimate_twfe_hinge",
    "estimate_rf",
    "estimate_dml_unconstrained",
    "compute_analytical_violation_rate",
    "run_falsification_battery",
    "compute_scc_comparison",
    "compute_scc_uncertainty",
    "validate_panel_schema",
    "validate_residuals_schema",
    "validate_beta_schema",
]
