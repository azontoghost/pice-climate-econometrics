"""
examples/run_frontier2_tpgvar.py
Runs Frontier 2 (TP-GVAR Trade Spillovers) on the PICE panel, saves
output/tables/tpgvar_spillover_summary.csv, and plots fig7_tpgvar_spillover_girf.png.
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

from pice.config import load_config
from pice.extensions.tp_gvar import TPGVARModel
from pice.io_handoff import load_handoff
from pice.plotting_style import (
    BG_WHITE,
    GOLD_ACCENT,
    INK_MUTED,
    INK_PRIMARY,
    SERIES_COLORS,
    SERIF_FONTS,
    SANS_FONTS,
    add_editorial_footer,
    add_editorial_header,
    apply_editorial_rcparams,
    style_editorial_axes,
    style_editorial_legend,
)


def main() -> None:
    apply_editorial_rcparams()
    cfg = load_config(REPO_ROOT / "config" / "params.json")
    panel_df = load_handoff(REPO_ROOT / cfg["paths"]["panel_base"])
    w_star = float(cfg["pice_estimator"]["w_star_true"])

    model = TPGVARModel(w_star=w_star, ridge_alpha=1.5).fit(panel_df)
    girf = model.simulate_girf(hub_region=0, temp_shock_c=2.0, horizon=16)

    out_csv = REPO_ROOT / "output" / "tables" / "tpgvar_spillover_summary.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    girf.to_csv(out_csv, index=False, float_format="%.5f")

    fig = plt.figure(figsize=(13.0, 6.0), dpi=300, facecolor=BG_WHITE)
    add_editorial_header(
        fig,
        kicker="PICE 2.0  ·  FRONTIER 2: ENDOGENOUS TIPPING-POINT GLOBAL VAR",
        title="Cross-Border Trade-Network Spillovers from a +2.0°C Hub Shock",
        subtitle="Gravity-weighted bilateral VARX* Generalized Impulse Response (GIRF) propagating across 60 trade-linked regions",
        left=0.065,
        right=0.955,
        top=0.946,
    )

    ax1 = fig.add_axes([0.072, 0.155, 0.405, 0.585])
    ax2 = fig.add_axes([0.555, 0.155, 0.400, 0.585])
    style_editorial_axes(ax1, grid_axis="y")
    style_editorial_axes(ax2, grid_axis="y")

    hub_col = SERIES_COLORS["Panel TWFE"]
    partner_col = SERIES_COLORS["PICE-IV-DML"]
    peak_col = SERIES_COLORS["PICE-I-Spline"]

    ax1.axhline(0, color="#94a3b8", lw=1.0, zorder=1)
    ax1.plot(
        girf["horizon"], girf["hub_gdp_irf"],
        marker="o", ms=5.0, markerfacecolor=BG_WHITE, markeredgecolor=hub_col, markeredgewidth=1.6,
        color=hub_col, lw=2.3, label="Shocked Hub GDP", zorder=4,
    )
    ax1.plot(
        girf["horizon"], girf["foreign_mean_gdp_irf"],
        marker="s", ms=4.6, markerfacecolor=BG_WHITE, markeredgecolor=partner_col, markeredgewidth=1.6,
        color=partner_col, lw=2.3, label="Mean Partner Spillover", zorder=4,
    )
    ax1.set_title("A. Hub vs. Mean Trade-Partner GDP Response", loc="left", pad=12, fontsize=11.3, fontweight="bold", fontfamily=SERIF_FONTS, color=INK_PRIMARY)
    ax1.set_xlabel("Horizon After Tipping Shock (Years)", fontsize=9.8, fontfamily=SANS_FONTS)
    ax1.set_ylabel("Log GDP Response", fontsize=9.8, fontfamily=SANS_FONTS)
    style_editorial_legend(ax1, loc="lower right")

    ax2.axhline(0, color="#94a3b8", lw=1.0, zorder=1)
    vals = girf["foreign_total_gdp_irf"].values
    peak_idx = int(vals.argmin())
    bar_colors = [peak_col if i == peak_idx else partner_col for i in range(len(vals))]
    ax2.bar(girf["horizon"], vals, width=0.68, color=bar_colors, edgecolor=BG_WHITE, linewidth=0.6, alpha=0.90, zorder=3)
    peak_h = float(girf["horizon"].iloc[peak_idx])
    peak_v = float(vals[peak_idx])
    ax2.set_ylim(min(vals.min() * 1.24, -0.2), max(vals.max() * 1.15, 0.12))
    ax2.annotate(
        f"Peak spillover: {peak_v:.2f} (h = {int(peak_h)})",
        xy=(peak_h, peak_v),
        xytext=(min(peak_h + 3.2, float(girf["horizon"].max()) - 2.5), peak_v * 1.09),
        fontsize=8.4,
        fontweight="bold",
        color=GOLD_ACCENT,
        fontfamily=SANS_FONTS,
        bbox={"boxstyle": "round,pad=0.30", "facecolor": BG_WHITE, "edgecolor": "#d6d3cb", "linewidth": 0.85},
        arrowprops={"arrowstyle": "-|>,head_length=0.35,head_width=0.18", "color": GOLD_ACCENT, "lw": 0.9},
        zorder=5,
    )
    ax2.set_title("B. Aggregate Cross-Border Output Spillover", loc="left", pad=12, fontsize=11.3, fontweight="bold", fontfamily=SERIF_FONTS, color=INK_PRIMARY)
    ax2.set_xlabel("Horizon After Tipping Shock (Years)", fontsize=9.8, fontfamily=SANS_FONTS)
    ax2.set_ylabel("Cumulative Partner Log-GDP Loss", fontsize=9.8, fontfamily=SANS_FONTS)

    add_editorial_footer(
        fig,
        source_left="Source: PICE 2.0 TP-GVAR Extension  |  Gravity-weighted bilateral trade network (ridge α = 1.5)",
        note_right=f"Tipping trigger W* = {w_star:.2f}°C  ·  +2.0°C hub heatwave",
        left=0.065,
        right=0.955,
    )

    fig_path = REPO_ROOT / "output" / "figures" / "fig7_tpgvar_spillover_girf.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=300, facecolor=BG_WHITE)
    plt.close(fig)

    print(f"[Frontier 2: TP-GVAR] Saved {out_csv} and {fig_path}")
    print(girf.head(6).to_string(index=False))


if __name__ == "__main__":
    main()
