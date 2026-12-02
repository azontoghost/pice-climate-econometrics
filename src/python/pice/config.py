"""
Configuration loader for PICE 2.0.
Reads config/params.json (stdlib) or config/params.yaml (if PyYAML is installed),
and applies PICE_SMOKE_TEST=1 overrides cleanly.
"""

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
from typing import Any, Dict


@dataclass
class PICEConfig:
    raw: Dict[str, Any] = field(default_factory=dict)

    @property
    def is_smoke_test(self) -> bool:
        return os.getenv("PICE_SMOKE_TEST", "0") == "1"


def load_config(config_path: str | Path | None = None) -> Dict[str, Any]:
    """Load shared configuration from JSON or YAML, with PICE_SMOKE_TEST overrides."""
    if config_path is None:
        # Resolve relative to repo root
        repo_root = Path(__file__).resolve().parents[3]
        json_candidate = repo_root / "config" / "params.json"
        yaml_candidate = repo_root / "config" / "params.yaml"
        path = json_candidate if json_candidate.exists() else yaml_candidate
    else:
        path = Path(config_path)

    if path.suffix.lower() in {".yaml", ".yml"}:
        try:
            import yaml  # type: ignore
            with open(path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
        except ImportError:
            # Automatic fallback to sibling params.json
            json_fallback = path.with_suffix(".json")
            if not json_fallback.exists():
                raise ImportError(
                    f"PyYAML is not installed and fallback {json_fallback} was not found."
                )
            with open(json_fallback, "r", encoding="utf-8") as f:
                cfg = json.load(f)
    else:
        with open(path, "r", encoding="utf-8") as f:
            cfg = json.load(f)

    if os.getenv("PICE_SMOKE_TEST", "0") == "1":
        cfg["regime"]["sim_n_regions"] = min(int(cfg["regime"]["sim_n_regions"]), 25)
        cfg["regime"]["sim_t_train"] = min(int(cfg["regime"]["sim_t_train"]), 25)
        cfg["regime"]["sim_t_ood"] = min(int(cfg["regime"]["sim_t_ood"]), 15)
        cfg["conley_inference"]["n_bootstrap"] = min(int(cfg["conley_inference"]["n_bootstrap"]), 60)

    return cfg
