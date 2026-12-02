"""
examples/run_frontier4_satellite_lp.py
Runs Frontier 4 (Multimodal VIIRS Nightlights Local Projections), saves
output/tables/satellite_lp_irf.csv, and plots fig8_satellite_nightlights_lp.png.
"""

from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_PY = REPO_ROOT / "src" / "python"
if str(SRC_PY) not in sys.path:
    sys.path.insert(0, str(SRC_PY))

from pice.extensions.satellite_nightlights import (
    estimate_local_projections,
    extract_satellite_features,
    simulate_monthly_satellite_grid,
)
from pice.plotting_style import (
    BG_WHITE,
    BORDER_LIGHT,
    INK_PRIMARY,
    INK_SECONDARY,
    SERIES_COLORS,
    SANS_FONTS,
    add_editorial_footer,
    add_editorial_header,
    apply_editorial_rcparams,
    style_editorial_axes,
    style_editorial_legend,
)


def main() -> None:
    apply_editorial_rcparams()
    raw = simulate_monthly_satellite_grid(n_cells=80, n_months=72, seed=42)
    clean = extract_satellite_features(raw)
    irf = estimate_local_projections(clean, shock_col="shock_heat", outcome_col="log_ntl", pre_horizons=3, post_horizons=12)

    out_csv = REPO_ROOT / "output" / "tables" / "satellite_lp_irf.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    irf.to_csv(out_csv, index=False, float_format="%.5f")

    fig = plt.figure(figsize=(11.5, 6.2), dpi=300, facecolor=BG_WHITE)
    add_editorial_header(
        fig,
        kicker="PICE 2.0  ·  FRONTIER 4: MULTIMODAL SATELLITE NIGHTLIGHTS",
        title="High-Frequency VIIRS Radiance Response to Staggered Heatwave Shocks",
        subtitle="Monthly grid-cell Jordà Local Projections (n = 80 cells × 72 months) absorbing cell & year-month fixed effects",
        left=0.075,
        right=0.955,
        top=0.946,
    )

    ax = fig.add_axes([0.095, 0.150, 0.860, 0.640])
    style_editorial_axes(ax, grid_axis="both")

    main_col = SERIES_COLORS["PICE-IV-DML"]
    shock_col = SERIES_COLORS["Panel TWFE"]
    min_h = float(irf["horizon"].min())
    max_h = float(irf["horizon"].max())

    ax.axvspan(min_h - 0.5, -0.5, color="#f8fafc", alpha=0.95, zorder=0)
    ax.axhline(0, color="#94a3b8", lw=1.0, zorder=1)
    ax.axvline(-0.5, color=shock_col, ls="--", lw=1.4, label="Heatwave Shock Onset (h = 0)", zorder=2)
    ax.fill_between(
        irf["horizon"], irf["ci_low"], irf["ci_high"],
        color="#93c5fd", alpha=0.38, label="95% Cell-Clustered Confidence Band", zorder=2,
    )
    ax.plot(
        irf["horizon"], irf["coef"],
        marker="o", ms=5.6, markerfacecolor=BG_WHITE, markeredgecolor=main_col, markeredgewidth=1.7,
        color=main_col, lw=2.5, label="Monthly nightlights impulse response", zorder=4,
    )

    y_lo = float(irf["ci_low"].min())
    y_hi = float(irf["ci_high"].max())
    pad_y = max((y_hi - y_lo) * 0.22, 0.018)
    ax.set_ylim(y_lo - pad_y * 1.15, y_hi + pad_y * 1.25)
    ax.set_xlim(min_h - 0.5, max_h + 0.5)

    ax.text(
        min_h - 0.2, y_hi + pad_y * 0.88,
        "PRE-TREND PLACEBO",
        fontsize=7.8, fontweight="bold", color=INK_SECONDARY, fontfamily=SANS_FONTS, va="top",
    )

    h_pre = irf.loc[irf["horizon"] == -3].iloc[0]
    ax.annotate(
        f"Pre-trend (h = -3)\nEstimate = {h_pre['coef']:+.3f} (p = {h_pre['p_value']:.2f})",
        xy=(-3.0, float(h_pre["coef"])),
        xytext=(-3.25, -0.026),
        ha="left",
        fontsize=8.2, color=INK_PRIMARY, fontfamily=SANS_FONTS,
        bbox={"boxstyle": "round,pad=0.32", "facecolor": BG_WHITE, "edgecolor": BORDER_LIGHT, "linewidth": 0.85},
        arrowprops={"arrowstyle": "-|>,head_length=0.35,head_width=0.18", "color": "#64748b", "lw": 0.85},
        zorder=5,
    )

    h0 = irf.loc[irf["horizon"] == 0].iloc[0]
    p_str = "p < 0.001" if float(h0["p_value"]) < 0.001 else f"p = {h0['p_value']:.3f}"
    ax.annotate(
        f"Immediate impact (h = 0)\n{h0['coef']:+.3f} log points ({p_str})",
        xy=(0.0, float(h0["coef"])),
        xytext=(2.3, float(h0["ci_low"]) - pad_y * 0.45),
        fontsize=8.3, fontweight="bold", color=shock_col, fontfamily=SANS_FONTS,
        bbox={"boxstyle": "round,pad=0.34", "facecolor": BG_WHITE, "edgecolor": BORDER_LIGHT, "linewidth": 0.85},
        arrowprops={"arrowstyle": "-|>,head_length=0.35,head_width=0.18", "color": shock_col, "lw": 0.9},
        zorder=5,
    )

    ax.set_xlabel("Months Relative to Heatwave Onset ($h$)", fontsize=10.2, fontfamily=SANS_FONTS)
    ax.set_ylabel(r"$\Delta \ln(\mathrm{Nightlights})$ Relative to $h = -1$", fontsize=10.2, fontfamily=SANS_FONTS)
    style_editorial_legend(ax, loc="lower right")

    add_editorial_footer(
        fig,
        source_left="Source: PICE 2.0 Frontier 4  |  Cloud-filtered monthly VIIRS nocturnal radiance local projections",
        note_right="Standard errors clustered at spatial grid-cell level",
        left=0.075,
        right=0.955,
    )

    fig_path = REPO_ROOT / "output" / "figures" / "fig8_satellite_nightlights_lp.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=300, facecolor=BG_WHITE)
    plt.close(fig)

    print(f"[Frontier 4: Satellite LP] Saved {out_csv} and {fig_path}")
    print(irf.to_string(index=False))


if __name__ == "__main__":
    main()
