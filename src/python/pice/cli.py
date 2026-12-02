"""
Command-line interface (`pice` / `python -m pice`) for PICE 2.0.
Subcommands: run, fit, scc, bench, fetch-data, report.
"""

import argparse
from pathlib import Path
import subprocess
import sys

from .api import fit
from .benchmark import load_benchmark
from .fetch_data import fetch_data
from .io_handoff import load_handoff


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="pice", description="PICE 2.0 Climate Econometrics CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run full polyglot pipeline via run_pipeline.py")
    p_run.add_argument("--mc-reps", type=int, default=6)
    p_run.add_argument("--workers", type=int, default=4)
    p_run.add_argument("--smoke-test", action="store_true")

    p_fit = sub.add_parser("fit", help="Fit PICE 2.0 on a CSV/Parquet panel using formula syntax")
    p_fit.add_argument("--data", required=True)
    p_fit.add_argument("--formula", default="Y ~ climate(W) * adapt(A) | region + time | X0..X7")
    p_fit.add_argument("--iv", default="iv_shift_share")
    p_fit.add_argument("--mu", default="mu_clim")
    p_fit.add_argument("--basis", choices=["hinge", "ispline"], default="hinge")
    p_fit.add_argument("--iv-method", choices=["fuller", "liml", "2sls"], default="fuller")

    p_bench = sub.add_parser("bench", help="Build/load PICE-Bench 1960-2022 dataset and run quick check")
    p_bench.add_argument("--rebuild", action="store_true")

    p_fetch = sub.add_parser("fetch-data", help="Inspect manifest or download empirical open datasets")
    p_fetch.add_argument("--raw-dir", default="data/raw")
    p_fetch.add_argument("--manifest-only", action="store_true", default=False)
    p_fetch.add_argument("--download", action="store_true", help="Attempt HTTP download + CDS template generation")

    args = parser.parse_args(argv)

    if args.command == "run":
        repo_root = Path(__file__).resolve().parents[3]
        cmd = [sys.executable, str(repo_root / "run_pipeline.py"), "--mc-reps", str(args.mc_reps), "--workers", str(args.workers)]
        if args.smoke_test:
            cmd.append("--smoke-test")
        subprocess.run(cmd, cwd=str(repo_root), check=True)
    elif args.command == "fit":
        df = load_handoff(args.data)
        if "is_train" in df.columns:
            df = df[df["is_train"] == 1].copy()
        res = fit(args.formula, data=df, iv=args.iv, mu=args.mu, basis=args.basis, iv_method=args.iv_method)
        print(res.summary())
    elif args.command == "bench":
        df = load_benchmark(rebuild=args.rebuild)
        print(f"Loaded PICE-Bench: {len(df):,} rows ({df['region'].nunique()} countries x {df['year'].nunique()} years)")
    elif args.command == "fetch-data":
        manifest_only = not args.download
        rows = fetch_data(raw_dir=args.raw_dir, manifest_only=manifest_only)
        print(f"{'Key':<16} {'License':<14} {'Status':<20} {'SHA256':<18} {'Filename'}")
        print("-" * 92)
        for r in rows:
            print(f"{r['key']:<16} {r['license']:<14} {r['status']:<20} {r['sha256']:<18} {r['filename']}")


if __name__ == "__main__":
    main()
