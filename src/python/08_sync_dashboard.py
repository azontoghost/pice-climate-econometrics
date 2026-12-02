"""
src/python/08_sync_dashboard.py
Syncs live calibrated estimates from data/interim/pice_diagnostics.json into
dashboard/pice_data.js so dashboard/index.html stays synchronized with the pipeline.
"""

import argparse
import json
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from pice.config import load_config
from pice.io_handoff import load_json


def sync_dashboard(config_path: str = "config/params.json", out_js: str = "dashboard/pice_data.js") -> str:
    cfg = load_config(config_path)
    diag = load_json(cfg["paths"]["diagnostics_json"])

    payload = {
        "w_star": float(diag["w_star_discovered"]),
        "beta_pice": [float(x) for x in diag["betas"]["pice_iv_dml"]],
        "beta_twfe": [float(x) for x in diag["betas"]["twfe_quad"]],
        "ebm": cfg["physics_ebm"],
        "f_min": float(diag["first_stage_f"]["f_min"]),
        "ood_rmse_pice": float(diag["metrics"]["PICE-IV-DML"]["ood_rmse"]),
        "ood_rmse_twfe": float(diag["metrics"]["Panel TWFE"]["ood_rmse"]),
        "scc_bias_pice": float(diag["metrics"]["PICE-IV-DML"]["scc_bias_pct"]),
        "scc_bias_twfe": float(diag["metrics"]["Panel TWFE"]["scc_bias_pct"]),
    }

    js_str = (
        "// Auto-generated live calibration from data/interim/pice_diagnostics.json\n"
        f"window.PICE_CALIBRATION = {json.dumps(payload, indent=2)};\n"
    )
    out_p = Path(out_js)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(js_str, encoding="utf-8")
    return str(out_p)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sync PICE diagnostics into dashboard/pice_data.js.")
    parser.add_argument("--config", default="config/params.json")
    parser.add_argument("--out", default="dashboard/pice_data.js")
    args = parser.parse_args()
    out_path = sync_dashboard(args.config, args.out)
    print(f"[08_sync_dashboard] Synced live calibration -> {out_path}")
