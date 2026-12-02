"""
run_pipeline.py
Cross-platform 8-stage orchestrator for the PICE 2.0 Polyglot Pipeline:
  1. Python Panel Builder + Schema Validation
  2. Python PICE-IV-DML / Fuller-LIML / I-Spline Estimation + Falsification Battery
  3. R Spatiotemporal Conley HAC + Boundary Bootstrap (+ bootstrap draws export)
  4. Stata TWFE Benchmarks + Native pice.ado / pice_p.ado / pice_estat.ado Verification
  5. Unified Booktabs LaTeX Table Merger
  6. Parallel Multi-Scenario Monte Carlo Horse Race + Open Leaderboard
  7. Publication Figures (6 figures incl. Joint ECS/Bootstrap SCC Fan & World Map)
  8. Self-Contained HTML Diagnostic Report + Interactive Dashboard Sync
"""

import argparse
import glob
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys


REPO_ROOT = Path(__file__).resolve().parent


def find_rscript() -> str | None:
    found = shutil.which("Rscript")
    if found:
        return found
    candidates = sorted(glob.glob(r"C:\Program Files\R\R-*\bin\Rscript.exe"), reverse=True)
    return candidates[0] if candidates else None


def find_stata() -> str | None:
    for cmd in ["stata-mp", "stata-se", "stata", "StataMP-64", "StataSE-64"]:
        found = shutil.which(cmd)
        if found:
            return found
    for pattern in [
        r"C:\Program Files\Stata*\StataMP-64.exe",
        r"C:\Program Files\Stata*\StataSE-64.exe",
        r"C:\Program Files\Stata*\StataBE-64.exe",
    ]:
        candidates = sorted(glob.glob(pattern), reverse=True)
        if candidates:
            return candidates[0]
    return None


def run_step(cmd: list[str], label: str, env: dict | None = None) -> None:
    print(f"\n>>> [{label}] {' '.join(cmd)}")
    res = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Step '{label}' failed with exit code {res.returncode}.")


def run_stata_step(stata_bin: str, do_file: str) -> None:
    (REPO_ROOT / "output" / "logs").mkdir(parents=True, exist_ok=True)
    (REPO_ROOT / "output" / "tables").mkdir(parents=True, exist_ok=True)

    cmd = [stata_bin, "/e", "do", do_file] if os.name == "nt" else [stata_bin, "-b", "do", do_file]
    print(f"\n>>> [Stage 4: Stata] {' '.join(cmd)}")
    res = subprocess.run(cmd, cwd=str(REPO_ROOT), check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Stata execution exited with code {res.returncode}.")

    log_name = Path(do_file).with_suffix(".log").name
    root_log = REPO_ROOT / log_name
    dest_log = REPO_ROOT / "output" / "logs" / log_name
    if root_log.exists():
        shutil.move(str(root_log), str(dest_log))

    if not dest_log.exists():
        raise FileNotFoundError(f"Expected Stata log file not found at {dest_log}")

    log_text = dest_log.read_text(encoding="utf-8", errors="replace")
    err_matches = re.findall(r"^r\(\d+\);", log_text, flags=re.MULTILINE)
    if err_matches:
        tail = "\n".join(log_text.splitlines()[-30:])
        raise RuntimeError(f"Stata error(s) {err_matches} detected in {dest_log}:\n{tail}")
    print(f"[Stage 4: Stata] Verified clean log -> {dest_log}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full PICE 2.0 8-stage polyglot pipeline.")
    parser.add_argument("--config", default="config/params.json")
    parser.add_argument("--mc-reps", type=int, default=6, help="Monte Carlo replications per scenario")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1), help="Parallel MC workers")
    parser.add_argument("--skip-mc", action="store_true", help="Skip multi-scenario Monte Carlo")
    parser.add_argument("--skip-stata", action="store_true", help="Skip Stata stage")
    parser.add_argument("--smoke-test", action="store_true", help="Enable PICE_SMOKE_TEST=1")
    args = parser.parse_args()

    env = os.environ.copy()
    if args.smoke_test:
        env["PICE_SMOKE_TEST"] = "1"

    py = sys.executable
    rscript = find_rscript()
    stata_bin = None if args.skip_stata else find_stata()
    if rscript is None:
        raise RuntimeError("Rscript executable not found on PATH or C:\\Program Files\\R.")

    for d in ["data/raw", "data/interim", "output/tables", "output/logs", "output/figures"]:
        (REPO_ROOT / d).mkdir(parents=True, exist_ok=True)

    # Stage 1: Panel Builder + Schema Validation
    run_step([py, "src/python/01_build_panel.py", "--config", args.config], "Stage 1: Panel Builder (Python)", env=env)

    # Stage 2: PICE Estimation + Falsification Battery
    run_step([py, "src/python/02_estimate_pice.py", "--config", args.config], "Stage 2: PICE 2.0 Estimation (Python)", env=env)

    # Stage 3: R Spatiotemporal Conley HAC & Boundary Bootstrap
    run_step([
        rscript,
        "src/r/03_conley_inference.R",
        "data/interim/pice_dml_residuals",
        "data/interim/pice_beta_hat",
        "output/tables/pice_conley_inference.csv",
        args.config,
    ], "Stage 3: Conley ST-HAC & Bootstrap (R)", env=env)

    # Stage 4: Stata TWFE Benchmarks & pice.ado + Postestimation Verification
    if stata_bin is not None:
        run_stata_step(stata_bin, "src/stata/04_twfe_benchmarks.do")
        # Stage 5: Unified LaTeX Table Merger
        run_step([py, "src/python/05_merge_latex_table.py", "--config", args.config], "Stage 5: Unified LaTeX Merger (Python)", env=env)
    else:
        print("\n[Stage 4-5] Stata skipped or not found; skipping Stata benchmarks and unified LaTeX merge.")

    # Stage 6: Parallel Multi-Scenario Monte Carlo Horse Race + Leaderboard
    if not args.skip_mc:
        run_step([
            py, "src/python/pice_monte_carlo.py",
            "--reps", str(args.mc_reps),
            "--workers", str(args.workers),
            "--config", args.config,
        ], "Stage 6: Parallel Monte Carlo & Leaderboard (Python)", env=env)

    # Stage 7: 6 Publication Figures + Joint SCC Uncertainty
    run_step([py, "src/python/06_generate_figures.py", "--config", args.config], "Stage 7: Publication Figures & SCC Fan (Python)", env=env)

    # Stage 8: Self-Contained HTML Diagnostic Report & Interactive Dashboard Sync
    run_step([py, "src/python/07_build_report.py", "--config", args.config], "Stage 8a: HTML Diagnostic Report (Python)", env=env)
    run_step([py, "src/python/08_sync_dashboard.py", "--config", args.config], "Stage 8b: Interactive Dashboard Sync (Python)", env=env)

    print("\n=== PICE 2.0 Full 8-Stage Polyglot Pipeline Complete ===")


if __name__ == "__main__":
    main()
