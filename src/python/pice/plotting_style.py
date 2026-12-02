"""
pice.plotting_style
Unified pure-white editorial design system for all PICE 2.0 publication figures.
Shared by src/python/06_generate_figures.py and Frontier extension scripts.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# Pure-white luxury canvas, warm alabaster cards, slate inks, and antique-gold accents
BG_WHITE = "#ffffff"
CARD_IVORY = "#f9f8f4"
INK_PRIMARY = "#0f172a"
INK_SECONDARY = "#475569"
INK_MUTED = "#64748b"
GOLD_ACCENT = "#9a7332"
GOLD_RIM = "#b08d57"
GRID_LIGHT = "#e2e8f0"
BORDER_LIGHT = "#d6d3cb"
OCEAN_LIGHT = "#eef4f8"

SERIF_FONTS = ["Georgia", "DejaVu Serif"]
SANS_FONTS = ["Segoe UI", "DejaVu Sans"]

# Harmonized publication series colors
SERIES_COLORS = {
    "Ground Truth": "#0f172a",
    "PICE-IV-DML": "#1d4e89",       # Prussian Blue
    "PICE-Fuller-IV": "#0f766e",    # Emerald Teal
    "PICE-I-Spline": "#b07d2b",     # Burnished Gold
    "Unconstrained DML": "#c86d2d", # Terracotta Amber
    "Panel TWFE": "#9f1d35",        # Imperial Claret
    "Random Forest": "#6b3fa0",     # Velvet Plum
}


def apply_editorial_rcparams() -> None:
    """Apply crisp pure-white baseline rcParams across Matplotlib figures."""
    plt.rcParams.update({
        "figure.facecolor": BG_WHITE,
        "axes.facecolor": BG_WHITE,
        "savefig.facecolor": BG_WHITE,
        "font.family": SANS_FONTS,
        "text.color": INK_PRIMARY,
        "axes.labelcolor": INK_PRIMARY,
        "xtick.color": INK_SECONDARY,
        "ytick.color": INK_SECONDARY,
        "axes.edgecolor": "#94a3b8",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def build_light_ember_cmap() -> LinearSegmentedColormap:
    """6-stop white-atlas sequential palette for climate risk severity."""
    stops = [
        (0.00, "#efeae0"),
        (0.20, "#e5cca3"),
        (0.42, "#d99252"),
        (0.65, "#b5383c"),
        (0.84, "#7a1632"),
        (1.00, "#3b0a1c"),
    ]
    return LinearSegmentedColormap.from_list("pice_light_ember", stops, N=256)


def add_editorial_header(
    fig: plt.Figure,
    kicker: str,
    title: str,
    subtitle: str,
    left: float = 0.055,
    right: float = 0.955,
    top: float = 0.948,
    title_size: float = 18.0,
) -> None:
    """Draw antique-gold kicker, Georgia serif headline, hairline divider, and muted subtitle."""
    fig.text(
        left, top, kicker,
        color=GOLD_ACCENT, fontsize=8.8, fontweight="bold", fontfamily=SANS_FONTS,
    )
    fig.text(
        left, top - 0.048, title,
        color=INK_PRIMARY, fontsize=title_size, fontweight="bold", fontfamily=SERIF_FONTS,
    )
    div_ax = fig.add_axes([left, top - 0.068, right - left, 0.002])
    div_ax.axis("off")
    div_ax.plot([0, 1], [0.5, 0.5], color=GOLD_RIM, alpha=0.65, linewidth=0.85)
    fig.text(
        left, top - 0.092, subtitle,
        color=INK_SECONDARY, fontsize=9.5, fontfamily=SANS_FONTS,
    )


def add_editorial_footer(
    fig: plt.Figure,
    source_left: str,
    note_right: str = "",
    left: float = 0.055,
    right: float = 0.955,
    y: float = 0.020,
) -> None:
    """Draw subtle publication micro-footer anchored cleanly on the bottom margin."""
    fig.text(left, y, source_left, color=INK_MUTED, fontsize=7.6, fontfamily=SANS_FONTS)
    if note_right:
        fig.text(right, y, note_right, color=INK_MUTED, fontsize=7.6, fontfamily=SANS_FONTS, ha="right")


def style_editorial_axes(ax: plt.Axes, grid_axis: str = "y") -> None:
    """Apply clean pure-white spines, subtle gridlines, and slate tick typography."""
    ax.set_facecolor(BG_WHITE)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94a3b8")
    ax.spines["left"].set_linewidth(0.85)
    ax.spines["bottom"].set_color("#94a3b8")
    ax.spines["bottom"].set_linewidth(0.85)
    ax.set_axisbelow(True)
    if grid_axis in ("x", "y", "both"):
        ax.grid(True, axis=grid_axis, color=GRID_LIGHT, linewidth=0.7, alpha=0.85)
    else:
        ax.grid(False)
    ax.tick_params(axis="both", colors=INK_SECONDARY, labelsize=9.2, length=3.5, pad=4)


def style_editorial_legend(ax: plt.Axes, **kwargs):
    """Create a white legend box framed with a crisp light hairline border."""
    defaults = {
        "frameon": True,
        "facecolor": BG_WHITE,
        "edgecolor": BORDER_LIGHT,
        "framealpha": 0.96,
        "fontsize": 8.8,
    }
    defaults.update(kwargs)
    leg = ax.legend(**defaults)
    if leg is not None:
        leg.get_frame().set_linewidth(0.85)
        for txt in leg.get_texts():
            txt.set_color(INK_PRIMARY)
            txt.set_fontfamily(SANS_FONTS)
    return leg
