"""
examples/reestimate_bhm_vs_pice.py
5-Minute Headline Replication: Compares Burke-Hsiang-Miguel (2015) Quadratic TWFE
against PICE 2.0 on the bundled PICE-Bench country-year dataset (1960-2022),
evaluating out-of-distribution 2011-2022 warming RMSE & thermodynamic violations.
"""

from pathlib import Path
import sys
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_PY = REPO_ROOT / "src" / "python"
if str(SRC_PY) not in sys.path:
    sys.path.insert(0, str(SRC_PY))

import pice


def main() -> None:
    df = pice.load_benchmark()
    train_df = df[df["is_train"] == 1].copy().reset_index(drop=True)
    ood_df = df[df["is_train"] == 0].copy().reset_index(drop=True)
    x_cols = ["X0", "X1", "X2", "X3"]

    print(f"PICE-Bench Loaded: {len(df):,} rows ({df['region'].nunique()} countries, 1960-2022)")
    print(f"Training (1960-2010): {len(train_df):,} | Held-Out OOD Warming (2011-2022): {len(ood_df):,}")

    # 1. Burke-Hsiang-Miguel (2015) style Quadratic TWFE
    pred_bhm_ood, beta_bhm = pice.estimate_twfe_quad(train_df, ood_df, x_cols)
    rmse_bhm = float(np.sqrt(np.mean((pred_bhm_ood - ood_df["true_damage"].values) ** 2)))
    viol_bhm = pice.compute_analytical_violation_rate(ood_df, 1.8, "quad", beta=beta_bhm)

    # 2. PICE 2.0 Formula API (Fuller-LIML + Tipping Discovery + Adaptation Decay)
    pice_res = pice.fit(
        "Y ~ climate(W) * adapt(A) | region + time | X0..X3",
        data=train_df,
        iv="iv_shift_share",
        mu="mu_clim",
        iv_method="fuller",
        discover_w_star=True,
    )
    pred_pice_ood = pice_res.predict_damage(ood_df)
    rmse_pice = float(np.sqrt(np.mean((pred_pice_ood - ood_df["true_damage"].values) ** 2)))
    viol_pice = pice.compute_analytical_violation_rate(
        ood_df, 1.8, "hinge", beta=pice_res.beta_hat, w_star_model=pice_res.w_star
    )

    print("\n=== Held-Out 2011-2022 OOD Comparison ===")
    print(f"  BHM Quadratic TWFE : OOD RMSE = {rmse_bhm:.4f} | Tail Violation = {viol_bhm:.1f}%")
    print(f"  PICE 2.0 (Fuller)  : OOD RMSE = {rmse_pice:.4f} | Tail Violation = {viol_pice:.1f}% | Discovered W* = {pice_res.w_star:.2f}C")


if __name__ == "__main__":
    main()
