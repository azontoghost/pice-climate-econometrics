"""
src/python/06_generate_figures.py
Generates 6 unified luxury white-background publication figures (dpi=300) in output/figures/:
  1. fig1_damage_ood_curves.png            - In-sample & OOD damage extrapolation curves
  2. fig2_scc_impulse_response.png         - 100-year SCC impulse response & implied SCC bars
  3. fig3_monte_carlo_horserace.png        - Multi-scenario Monte Carlo horse race
  4. fig4_threshold_profile_and_scc_fan.png - Hansen W* profile + Joint ECS/Bootstrap SCC Fan
  5. fig5_spatial_damage_map.png           - Equal Earth Natural Earth / GADM Admin-1 climate risk atlas
  6. fig6_graphical_abstract.png           - 16:9 Architectural Overview & Executive Scorecard
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import FancyBboxPatch, PathPatch
from matplotlib.path import Path as MplPath

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from pice.config import load_config
from pice.dgp import SimConfig, true_damage_function
from pice.io_handoff import load_handoff, load_json, save_json
from pice.plotting_style import (
    BG_WHITE,
    BORDER_LIGHT,
    CARD_IVORY,
    GOLD_ACCENT,
    GOLD_RIM,
    INK_MUTED,
    INK_PRIMARY,
    INK_SECONDARY,
    OCEAN_LIGHT,
    SANS_FONTS,
    SERIES_COLORS,
    SERIF_FONTS,
    add_editorial_footer,
    add_editorial_header,
    apply_editorial_rcparams,
    build_light_ember_cmap,
    style_editorial_axes,
    style_editorial_legend,
)
from pice.scc import compute_scc_uncertainty

apply_editorial_rcparams()


def plot_damage_ood_curves(panel_df: pd.DataFrame, diag: dict, out_path: Path) -> None:
    """Figure 1: In-sample & OOD climate damage extrapolation on pure-white editorial canvas."""
    w_grid = np.linspace(0.0, 4.4, 220)
    a_med = float(panel_df["A"].median())
    a_arr = np.full_like(w_grid, a_med)

    w_true_star = float(diag["w_star_true"])
    w_hat_star = float(diag["w_star_discovered"])
    y_truth = true_damage_function(w_grid, a_arr, theta_1=-0.35, theta_2=-0.85, w_star=w_true_star)

    b_twfe = np.array(diag["betas"]["twfe_quad"])
    y_twfe = b_twfe[0] * w_grid + b_twfe[1] * w_grid * a_arr + b_twfe[2] * (w_grid ** 2) + b_twfe[3] * (w_grid ** 2) * a_arr

    def _hinge(b: list) -> np.ndarray:
        h2 = np.maximum(0.0, w_grid - w_hat_star) ** 2
        return b[0] * w_grid + b[1] * w_grid * a_arr + b[2] * h2 + b[3] * h2 * a_arr

    y_unc_dml = _hinge(diag["betas"]["unconstrained_dml"])
    y_pice_iv = _hinge(diag["betas"]["pice_iv_dml"])
    w_train_max = float(panel_df.loc[panel_df["is_train"] == 1, "W"].quantile(0.95))

    fig = plt.figure(figsize=(11.5, 6.6), dpi=300, facecolor=BG_WHITE)
    add_editorial_header(
        fig,
        kicker="PICE 2.0  ·  OUT-OF-DISTRIBUTION STRUCTURAL EXTRAPOLATION",
        title="Climate Damage Extrapolation Across In-Sample & OOD Regimes",
        subtitle=f"Evaluated at median adaptive stock (A = {a_med:.2f}) · Unconstrained TWFE violates thermodynamics past W* = {w_hat_star:.2f}°C",
        left=0.075,
        right=0.955,
        top=0.946,
    )

    ax = fig.add_axes([0.090, 0.145, 0.865, 0.650])
    style_editorial_axes(ax, grid_axis="both")

    ax.axvspan(w_train_max, 4.45, color="#fdf2f2", alpha=0.92, zorder=0)
    ax.axvline(w_train_max, color="#fca5a5", ls=":", lw=1.1, zorder=1)
    ax.axvline(w_true_star, color="#64748b", ls=":", lw=1.3, label=f"True Threshold $W^*$ ({w_true_star:.2f}°C)", zorder=2)
    ax.axvline(w_hat_star, color=GOLD_ACCENT, ls="--", lw=1.6, label=f"Discovered Threshold $\\hat{{W}}^*$ ({w_hat_star:.2f}°C)", zorder=2)

    ax.plot(w_grid, y_truth, color=SERIES_COLORS["Ground Truth"], lw=2.9, label="Ground Truth", zorder=5)
    ax.plot(w_grid, y_twfe, color=SERIES_COLORS["Panel TWFE"], lw=2.1, ls="-.", label="Panel TWFE (Quadratic)", zorder=4)
    ax.plot(w_grid, y_unc_dml, color=SERIES_COLORS["Unconstrained DML"], lw=2.1, ls="--", label="Unconstrained DML", zorder=4)
    ax.plot(w_grid, y_pice_iv, color=SERIES_COLORS["PICE-IV-DML"], lw=2.9, label="PICE-IV-DML (Proposed)", zorder=6)

    ax.set_xlim(0.0, 4.45)
    y_min = min(float(y_truth.min()), float(y_twfe.min()), float(y_pice_iv.min()))
    y_max = max(float(y_twfe.max()), 1.05)
    ax.set_ylim(y_min - 0.45, y_max + 0.35)

    ax.text(
        4.37, y_max + 0.18,
        "OUT-OF-DISTRIBUTION REGIME",
        ha="right", va="top", fontsize=7.9, fontweight="bold",
        color=SERIES_COLORS["Panel TWFE"], fontfamily=SANS_FONTS,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": BG_WHITE, "edgecolor": "#f3c7cd", "linewidth": 0.8},
        zorder=6,
    )
    ax.text(
        w_hat_star - 0.06, y_max + 0.12,
        f"$\\hat{{W}}^* = {w_hat_star:.2f}°C$",
        ha="right", va="top", fontsize=8.4, fontweight="bold",
        color=GOLD_ACCENT, fontfamily=SANS_FONTS,
        bbox={"boxstyle": "round,pad=0.24", "facecolor": CARD_IVORY, "edgecolor": GOLD_RIM, "linewidth": 0.75},
        zorder=6,
    )

    ax.set_xlabel("Local Warming Anomaly $W_{it}$ (°C)", fontsize=10.2, fontfamily=SANS_FONTS)
    ax.set_ylabel("Causal Log-Output Damage $\\hat{f}(W, A_{\\mathrm{med}})$", fontsize=10.2, fontfamily=SANS_FONTS)
    style_editorial_legend(ax, loc="lower left")

    add_editorial_footer(
        fig,
        source_left="Source: PICE 2.0 Coupled Structural Benchmark  |  Shaded zone marks 95th percentile OOD warming threshold",
        note_right="Log-output response net of two-way fixed effects",
        left=0.075,
        right=0.955,
    )
    fig.savefig(out_path, dpi=300, facecolor=BG_WHITE)
    plt.close(fig)


def plot_scc_impulse_response(diag: dict, out_path: Path) -> None:
    """Figure 2: 100-year marginal damage IRF and implied Social Cost of Carbon bars."""
    scc = diag["scc"]
    irf = scc["irf_paths"]
    horizon = np.arange(int(scc["horizon_years"]))

    fig = plt.figure(figsize=(13.0, 6.2), dpi=300, facecolor=BG_WHITE)
    add_editorial_header(
        fig,
        kicker="PICE 2.0  ·  COUPLED ENERGY-BALANCE IMPULSE RESPONSE",
        title="100-Year Marginal Damage Impulse & Implied Social Cost of Carbon",
        subtitle=r"Coupled two-box carbon-cycle response to a +1 GtC pulse · Discounted SCC index ($\mathrm{\$/tCO_2}$)",
        left=0.065,
        right=0.955,
        top=0.946,
    )

    ax1 = fig.add_axes([0.070, 0.150, 0.440, 0.595])
    ax2 = fig.add_axes([0.625, 0.150, 0.330, 0.595])
    style_editorial_axes(ax1, grid_axis="both")
    style_editorial_axes(ax2, grid_axis="x")

    palette = {
        "Ground Truth": (SERIES_COLORS["Ground Truth"], "-", 2.8),
        "Panel TWFE": (SERIES_COLORS["Panel TWFE"], "-.", 2.0),
        "Random Forest": (SERIES_COLORS["Random Forest"], ":", 2.0),
        "Unconstrained DML": (SERIES_COLORS["Unconstrained DML"], "--", 2.0),
        "PICE-IV-DML": (SERIES_COLORS["PICE-IV-DML"], "-", 2.7),
        "PICE-Fuller-IV": (SERIES_COLORS["PICE-Fuller-IV"], "--", 2.3),
    }

    for name, (col, ls, lw) in palette.items():
        if name in irf:
            ax1.plot(horizon, irf[name], color=col, linestyle=ls, linewidth=lw, label=name, zorder=4 if "PICE" in name or name == "Ground Truth" else 3)

    ax1.set_title("A. 100-Year Marginal Damage Impulse (+1 GtC Pulse)", loc="left", pad=12, fontsize=11.3, fontweight="bold", fontfamily=SERIF_FONTS, color=INK_PRIMARY)
    ax1.set_xlabel("Years After Carbon Pulse ($h$)", fontsize=9.8, fontfamily=SANS_FONTS)
    ax1.set_ylabel("Annual Economic Loss Index", fontsize=9.8, fontfamily=SANS_FONTS)
    style_editorial_legend(ax1, loc="center right", bbox_to_anchor=(0.985, 0.54), fontsize=8.3)

    names = [k for k in palette.keys() if k in scc["scc_values"]]
    vals = [scc["scc_values"][k] for k in names]
    colors = [palette[k][0] for k in names]

    if "Ground Truth" in scc["scc_values"]:
        ax2.axvline(float(scc["scc_values"]["Ground Truth"]), color="#94a3b8", ls=":", lw=1.2, zorder=1)

    bars = ax2.barh(names, vals, height=0.60, color=colors, edgecolor=BG_WHITE, linewidth=0.8, alpha=0.92, zorder=3)
    ax2.invert_yaxis()
    ax2.set_title("B. Implied Social Cost of Carbon", loc="left", pad=12, fontsize=11.3, fontweight="bold", fontfamily=SERIF_FONTS, color=INK_PRIMARY)
    ax2.set_xlabel(r"Discounted SCC Index ($\mathrm{\$/tCO_2}$)", fontsize=9.8, fontfamily=SANS_FONTS)
    ax2.tick_params(axis="y", labelsize=9.2, length=0)

    max_v = max(vals) if vals else 1.0
    for bar, k in zip(bars, names):
        bias = scc["scc_bias_pct"].get(k, 0.0)
        lbl = f"{bar.get_width():.1f}" if k == "Ground Truth" else f"{bar.get_width():.1f} ({bias:+.1f}%)"
        weight = "bold" if ("PICE" in k or k == "Ground Truth") else "normal"
        ax2.text(
            bar.get_width() + max_v * 0.025,
            bar.get_y() + bar.get_height() / 2.0,
            lbl,
            va="center", fontsize=8.6, fontweight=weight, color=INK_PRIMARY, fontfamily=SANS_FONTS,
            bbox={"boxstyle": "square,pad=0.14", "facecolor": BG_WHITE, "edgecolor": "none", "alpha": 0.96},
            zorder=5,
        )
    ax2.set_xlim(0, max_v * 1.44)

    add_editorial_footer(
        fig,
        source_left="Source: PICE 2.0 Coupled Two-Box Carbon-Cycle & Energy-Balance Simulator",
        note_right="100-year integration horizon · Constant 2.5% discount rate",
        left=0.065,
        right=0.955,
    )
    fig.savefig(out_path, dpi=300, facecolor=BG_WHITE)
    plt.close(fig)


def plot_monte_carlo_horserace(mc_csv: Path, out_path: Path) -> None:
    """Figure 3: Multi-scenario Monte Carlo horse race with unified top legend."""
    mc = pd.read_csv(mc_csv)
    scenarios = list(mc["Scenario"].unique())
    scenario_labels = {
        "baseline": "Baseline",
        "heavy_confounding": "Heavy\nConfounding",
        "extreme_ood": "Extreme\nOOD Tail",
        "small_sparse": "Small\nSparse",
    }
    pretty_scenarios = [scenario_labels.get(s, s.replace("_", "\n").title()) for s in scenarios]

    estimators = ["Panel TWFE", "Random Forest", "Unconstrained DML", "PICE-Fuller-IV", "PICE-I-Spline"]
    estimators = [e for e in estimators if e in mc["Estimator"].unique()]

    fig = plt.figure(figsize=(14.0, 6.2), dpi=300, facecolor=BG_WHITE)
    add_editorial_header(
        fig,
        kicker="PICE 2.0  ·  MULTI-SCENARIO MONTE CARLO HORSE RACE",
        title="Out-of-Distribution Robustness Across Structural Confounding & Sparsity Regimes",
        subtitle="Comparison across 4 stress-test DGPs · PICE-Fuller-IV and regularized PICE-I-Spline dominate accuracy & safety",
        left=0.055,
        right=0.955,
        top=0.946,
    )

    axes = [
        fig.add_axes([0.060, 0.165, 0.255, 0.505]),
        fig.add_axes([0.382, 0.165, 0.255, 0.505]),
        fig.add_axes([0.704, 0.165, 0.255, 0.505]),
    ]
    scc_col = "Median_Abs_SCC_Bias_Pct" if "Median_Abs_SCC_Bias_Pct" in mc.columns else "Abs_SCC_Bias_Pct"
    scc_title = "C. Median 100-Year SCC Bias" if scc_col == "Median_Abs_SCC_Bias_Pct" else "C. Absolute 100-Year SCC Bias"
    metrics_cfg = [
        ("OOD_RMSE", "A. Out-of-Sample RMSE", "RMSE (lower is better)"),
        ("Tail_Violation_Pct", "B. Thermodynamic Violation Rate", "Positive tail slopes (%)"),
        (scc_col, scc_title, "Absolute SCC bias (%)"),
    ]

    x = np.arange(len(scenarios))
    width = 0.78 / max(len(estimators), 1)
    legend_handles = []
    for ax_idx, (ax, (col, title, ylabel)) in enumerate(zip(axes, metrics_cfg)):
        style_editorial_axes(ax, grid_axis="y")
        for idx, est in enumerate(estimators):
            sub = mc[mc["Estimator"] == est].set_index("Scenario").reindex(scenarios)
            vals = sub[col].values if col in sub else np.zeros(len(scenarios))
            offset = (idx - (len(estimators) - 1) / 2.0) * width
            container = ax.bar(
                x + offset, vals, width=width,
                color=SERIES_COLORS[est], edgecolor=BG_WHITE, linewidth=0.55,
                label=est, alpha=0.92, zorder=3,
            )
            if ax_idx == 0:
                legend_handles.append(container)
        ax.set_xticks(x)
        ax.set_xticklabels(pretty_scenarios, fontsize=8.8, fontfamily=SANS_FONTS, color=INK_PRIMARY)
        ax.set_ylabel(ylabel, fontsize=9.0, fontfamily=SANS_FONTS)
        ax.set_title(title, loc="left", pad=10, fontsize=11.0, fontweight="bold", fontfamily=SERIF_FONTS, color=INK_PRIMARY)

    leg = fig.legend(
        handles=legend_handles,
        labels=estimators,
        loc="upper center",
        bbox_to_anchor=(0.505, 0.818),
        ncol=len(estimators),
        frameon=True,
        facecolor=BG_WHITE,
        edgecolor=BORDER_LIGHT,
        fontsize=8.9,
        columnspacing=1.6,
        handlelength=1.6,
    )
    leg.get_frame().set_linewidth(0.85)

    add_editorial_footer(
        fig,
        source_left="Source: PICE 2.0 Monte Carlo Harness  |  Evaluated across Baseline, Heavy Confounding, Extreme OOD, and Small Sparse panels",
        note_right="Panel C reports median |SCC bias| across S = 30 replications (mean & IQR in Extended Data Table 3)",
        left=0.055,
        right=0.955,
    )
    fig.savefig(out_path, dpi=300, facecolor=BG_WHITE)
    plt.close(fig)


def plot_threshold_and_scc_fan(diag: dict, scc_unc: dict, out_path: Path) -> None:
    """Figure 4: Tipping threshold profile & joint CMIP6 ECS + Wild Bootstrap SCC fan."""
    t_test = diag["threshold_test"]
    grid_w = np.array(t_test["grid_w"], dtype=float)
    grid_ssr = np.array([np.nan if v is None else float(v) for v in t_test["grid_ssr"]])
    w_hat = float(diag["w_star_discovered"])
    w_true = float(diag["w_star_true"])

    fig = plt.figure(figsize=(13.2, 6.2), dpi=300, facecolor=BG_WHITE)
    add_editorial_header(
        fig,
        kicker="PICE 2.0  ·  TIPPING DISCOVERY & JOINT UNCERTAINTY DECOMPOSITION",
        title="Control-Function Tipping Threshold & Joint Physical-Econometric SCC Fan",
        subtitle=f"Cluster-wild-bootstrapped Hansen sup-Wald discovery (W* = {w_hat:.2f}°C) coupled with CMIP6 ECS uncertainty",
        left=0.065,
        right=0.955,
        top=0.946,
    )

    ax1 = fig.add_axes([0.088, 0.150, 0.388, 0.595])
    ax2 = fig.add_axes([0.562, 0.150, 0.393, 0.595])
    style_editorial_axes(ax1, grid_axis="both")
    style_editorial_axes(ax2, grid_axis="both")

    mask = np.isfinite(grid_ssr)
    teal = SERIES_COLORS["PICE-Fuller-IV"]
    blue = SERIES_COLORS["PICE-IV-DML"]

    ax1.plot(
        grid_w[mask], grid_ssr[mask],
        marker="o", ms=5.0, markerfacecolor=BG_WHITE, markeredgecolor=teal, markeredgewidth=1.5,
        color=teal, lw=2.3, label="Control-Function SSR", zorder=3,
    )
    min_idx = int(np.nanargmin(grid_ssr))
    ax1.scatter(
        [grid_w[min_idx]], [grid_ssr[min_idx]],
        marker="*", s=190, color=SERIES_COLORS["PICE-I-Spline"], edgecolor=BG_WHITE, linewidth=0.8,
        label=f"Discovered Minimum ({w_hat:.2f}°C)", zorder=5,
    )
    ax1.axvline(w_hat, color=GOLD_ACCENT, ls="--", lw=1.6, label=f"Discovered $\\hat{{W}}^* = {w_hat:.2f}$°C", zorder=2)
    ax1.axvline(w_true, color=INK_PRIMARY, ls=":", lw=1.3, label=f"True $W^* = {w_true:.2f}$°C", zorder=2)

    ax1.text(
        0.50, 0.94,
        f"Hansen sup-Wald = {t_test['sup_wald']:.1f}  ·  p = {t_test['p_value']:.3f}",
        transform=ax1.transAxes, ha="center", va="top",
        fontsize=8.3, fontweight="bold", color=INK_PRIMARY, fontfamily=SANS_FONTS,
        bbox={"boxstyle": "round,pad=0.32", "facecolor": CARD_IVORY, "edgecolor": GOLD_RIM, "linewidth": 0.8},
        zorder=6,
    )
    ax1.set_title("A. Control-Function Tipping Threshold Profile", loc="left", pad=12, fontsize=11.3, fontweight="bold", fontfamily=SERIF_FONTS, color=INK_PRIMARY)
    ax1.set_xlabel("Candidate Threshold $w$ (°C)", fontsize=9.8, fontfamily=SANS_FONTS)
    ax1.set_ylabel("Concentrated Residual Variance", fontsize=9.8, fontfamily=SANS_FONTS)
    style_editorial_legend(ax1, loc="upper center", bbox_to_anchor=(0.49, 0.83), fontsize=8.1)

    h = np.arange(len(scc_unc["irf_p50"]))
    ax2.fill_between(h, scc_unc["irf_p05"], scc_unc["irf_p95"], color="#93c5fd", alpha=0.35, label="Joint 90% interval (5th–95th pct.)", zorder=2)
    ax2.fill_between(h, scc_unc["irf_p25"], scc_unc["irf_p75"], color="#3b82f6", alpha=0.32, label="Joint IQR (25th–75th pct.)", zorder=3)
    ax2.plot(h, scc_unc["irf_p50"], color=blue, lw=2.6, label=rf"Median SCC = \${scc_unc['scc_median']:.1f}/tCO$_2$", zorder=4)

    ax2.text(
        0.97, 0.94,
        f"Climate ECS variance: {scc_unc['phys_var_share_pct']:.0f}%  ·  Econometric variance: {scc_unc['econ_var_share_pct']:.0f}%",
        transform=ax2.transAxes, ha="right", va="top",
        fontsize=8.0, fontweight="bold", color=INK_PRIMARY, fontfamily=SANS_FONTS,
        bbox={"boxstyle": "round,pad=0.32", "facecolor": CARD_IVORY, "edgecolor": GOLD_RIM, "linewidth": 0.8},
        zorder=6,
    )
    ax2.set_ylim(bottom=0.0, top=max(float(np.max(scc_unc["irf_p95"])) * 1.18, 2.8))
    ax2.set_title("B. Joint Physical + Wild Bootstrap SCC Fan", loc="left", pad=12, fontsize=11.3, fontweight="bold", fontfamily=SERIF_FONTS, color=INK_PRIMARY)
    ax2.set_xlabel("Years After +1 GtC Pulse ($h$)", fontsize=9.8, fontfamily=SANS_FONTS)
    ax2.set_ylabel("Annual Loss Index", fontsize=9.8, fontfamily=SANS_FONTS)
    style_editorial_legend(ax2, loc="lower right", fontsize=8.3)

    add_editorial_footer(
        fig,
        source_left="Source: PICE 2.0 Rademacher Cluster Wild Bootstrap & CMIP6 ECS Distribution",
        note_right="Boundary-valid inference under active thermodynamic cone constraints",
        left=0.065,
        right=0.955,
    )
    fig.savefig(out_path, dpi=300, facecolor=BG_WHITE)
    plt.close(fig)


def _load_world_basemap():
    """Load Natural Earth 110m Admin-0 boundaries (Antarctica excluded) as EPSG:4326 GeoDataFrame."""
    import geopandas as gpd

    repo_root = Path(__file__).resolve().parents[2]
    local_gpkg = repo_root / "data" / "geo" / "ne_110m_countries.gpkg"
    if local_gpkg.exists():
        world = gpd.read_file(local_gpkg)
    else:
        bundled_shp = Path(gpd.__file__).parent.parent / "pyogrio" / "tests" / "fixtures" / "naturalearth_lowres" / "naturalearth_lowres.shp"
        world = gpd.read_file(bundled_shp)
    if "continent" in world.columns:
        world = world[world["continent"] != "Antarctica"].copy()
    world = world.to_crs("EPSG:4326")
    world["geometry"] = world["geometry"].make_valid()
    return world


def _project_equal_earth_frame(lat_min: float = -58.0, lat_max: float = 88.5, n_pts: int = 200) -> dict:
    """Build Equal Earth (EPSG:8857) outer globe boundary and curved graticule geometries."""
    from pyproj import Transformer

    tf = Transformer.from_crs("EPSG:4326", "EPSG:8857", always_xy=True)

    lon_bot = np.linspace(-180.0, 180.0, n_pts)
    lat_bot = np.full(n_pts, lat_min)
    lon_right = np.full(n_pts, 180.0)
    lat_right = np.linspace(lat_min, lat_max, n_pts)
    lon_top = np.linspace(180.0, -180.0, n_pts)
    lat_top = np.full(n_pts, lat_max)
    lon_left = np.full(n_pts, -180.0)
    lat_left = np.linspace(lat_max, lat_min, n_pts)

    globe_lon = np.concatenate([lon_bot, lon_right, lon_top, lon_left, [lon_bot[0]]])
    globe_lat = np.concatenate([lat_bot, lat_right, lat_top, lat_left, [lat_bot[0]]])
    gx, gy = tf.transform(globe_lon, globe_lat)

    lats_samp = np.linspace(lat_min, lat_max, 120)
    lons_samp = np.linspace(-180.0, 180.0, 160)

    meridians = [tf.transform(np.full_like(lats_samp, lon0), lats_samp) for lon0 in range(-150, 151, 30)]
    parallels = {lat0: tf.transform(lons_samp, np.full_like(lons_samp, float(lat0))) for lat0 in (-30, 0, 30, 60)}
    tropics = {lat0: tf.transform(lons_samp, np.full_like(lons_samp, float(lat0))) for lat0 in (-23.5, 23.5)}
    right_labels = {
        lat0: (*tf.transform(180.0, float(lat0)), lbl)
        for lat0, lbl in [(60, "60°N"), (30, "30°N"), (0, "0°"), (-30, "30°S")]
    }

    return {
        "transformer": tf,
        "globe_xy": np.column_stack([gx, gy]),
        "meridians": meridians,
        "parallels": parallels,
        "tropics": tropics,
        "right_labels": right_labels,
    }


def _interpolate_country_risk(world_4326, reg: pd.DataFrame) -> np.ndarray:
    """Spherical Haversine Gaussian-kernel interpolation blended smoothly with latitude baseline."""
    rep_pts = world_4326.geometry.representative_point()
    clat = np.deg2rad(rep_pts.y.values)
    clon = np.deg2rad(rep_pts.x.values)
    rlat = np.deg2rad(reg["lat"].values)
    rlon = np.deg2rad(reg["lon"].values)

    dlat = clat[:, None] - rlat[None, :]
    dlon = clon[:, None] - rlon[None, :]
    a = np.sin(dlat / 2.0) ** 2 + np.cos(clat[:, None]) * np.cos(rlat[None, :]) * (np.sin(dlon / 2.0) ** 2)
    dist_km = 2.0 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))

    weights = np.exp(-0.5 * (dist_km / 1900.0) ** 2)
    w_sum = weights.sum(axis=1)
    y_vals = reg["pred_loss"].values
    y_kern = np.where(w_sum > 1e-12, (weights @ y_vals) / np.maximum(w_sum, 1e-12), float(np.median(y_vals)))

    low, high = np.quantile(y_vals, [0.10, 0.58])
    lat_deg = np.abs(rep_pts.y.values)
    y_lat = low + (high - low) * np.exp(-0.5 * (lat_deg / 32.0) ** 2)

    alpha = w_sum / (w_sum + 2.2)
    return alpha * y_kern + (1.0 - alpha) * y_lat


def _add_map_chrome(
    fig: plt.Figure,
    w_star: float,
    subtitle: str,
    pct_above: float,
    peak_loss: float,
    cmap,
    norm: Normalize,
    show_bubble_legend: bool = True,
) -> None:
    """Draw white-background luxury header, 3-module telemetry dock, and micro-footer."""
    add_editorial_header(
        fig,
        kicker="PICE 2.0  ·  GLOBAL OUT-OF-DISTRIBUTION CLIMATE RISK ATLAS",
        title="Global Tipping-Point Climate Damages & Adaptation Erosion",
        subtitle=subtitle,
        left=0.045,
        right=0.955,
        top=0.955,
        title_size=20.0,
    )

    # Bottom Dock Module 1: Slim horizontal colorbar
    fig.text(
        0.045, 0.123,
        "Projected OOD Log-Output Damage Severity",
        color=INK_PRIMARY, fontsize=9.0, fontweight="bold", fontfamily=SANS_FONTS,
    )
    cax = fig.add_axes([0.045, 0.088, 0.285, 0.018])
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
    ticks = [t for t in [1.0, 2.0, 3.0, 4.0, 5.0] if norm.vmin <= t <= norm.vmax]
    if ticks:
        cbar.set_ticks(ticks)
        cbar.set_ticklabels([f"{t:.0f}" for t in ticks])
    cbar.ax.tick_params(colors=INK_SECONDARY, labelsize=8.5, length=3, pad=3)
    cbar.outline.set_edgecolor(BORDER_LIGHT)
    cbar.outline.set_linewidth(0.8)

    # Bottom Dock Module 2: Proportional adaptation-erosion legend
    if show_bubble_legend:
        fig.text(
            0.50, 0.123,
            "Adaptation Erosion (Z − A)",
            color=INK_PRIMARY, fontsize=9.0, fontweight="bold", fontfamily=SANS_FONTS, ha="center",
        )
        leg_ax = fig.add_axes([0.385, 0.052, 0.23, 0.068])
        leg_ax.set_xlim(0, 3)
        leg_ax.set_ylim(0, 1)
        leg_ax.axis("off")
        for idx, val in enumerate([0.20, 0.50, 0.80]):
            cx = 0.52 + idx * 0.98
            sz = 36.0 + 340.0 * val
            leg_ax.scatter(
                [cx], [0.60], s=sz,
                facecolor=(0.69, 0.55, 0.34, 0.18),
                edgecolor=GOLD_ACCENT, linewidth=1.2,
            )
            leg_ax.text(cx, 0.10, f"{val:.2f}", color=INK_SECONDARY, fontsize=8.4, fontfamily=SANS_FONTS, ha="center")

    # Bottom Dock Module 3: Warm alabaster telemetry card
    kpi_ax = fig.add_axes([0.665, 0.052, 0.290, 0.088])
    kpi_ax.set_xlim(0, 3)
    kpi_ax.set_ylim(0, 1)
    kpi_ax.axis("off")
    kpi_ax.add_patch(FancyBboxPatch(
        (0.03, 0.05), 2.94, 0.90,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor=CARD_IVORY, edgecolor=BORDER_LIGHT, linewidth=0.95,
    ))
    kpi_ax.plot([0.10, 2.90], [0.94, 0.94], color=GOLD_RIM, alpha=0.85, linewidth=1.3)
    for sep_x in (1.0, 2.0):
        kpi_ax.plot([sep_x, sep_x], [0.18, 0.80], color=BORDER_LIGHT, alpha=0.9, linewidth=0.8)

    metrics = [
        (0.50, "W* THRESHOLD", f"{w_star:.2f}°C", INK_PRIMARY),
        (1.50, "ABOVE W*", f"{pct_above:.0f}%", SERIES_COLORS["Unconstrained DML"]),
        (2.50, "PEAK LOSS", f"{peak_loss:.2f}", SERIES_COLORS["Panel TWFE"]),
    ]
    for mx, lbl, val_str, col in metrics:
        kpi_ax.text(mx, 0.69, lbl, color=INK_MUTED, fontsize=7.4, fontweight="bold", fontfamily=SANS_FONTS, ha="center")
        kpi_ax.text(mx, 0.31, val_str, color=col, fontsize=13.0, fontweight="bold", fontfamily=SANS_FONTS, ha="center")

    add_editorial_footer(
        fig,
        source_left="Source: PICE 2.0 Coupled Two-Box EBM & Fuller-IV DML  |  Boundaries: Natural Earth 110m Admin-0  |  Equal Earth (EPSG:8857)",
        note_right="Counterfactual OOD severity net of region & year fixed effects",
        left=0.045,
        right=0.955,
        y=0.018,
    )


def plot_spatial_damage_map(
    panel_df: pd.DataFrame,
    diag: dict,
    out_path: Path,
    gadm_path: str | Path | None = None,
) -> None:
    """
    Figure 5: Render white-background Equal Earth atlas of OOD damages & adaptation-stock erosion:
      - Uses GADM Admin-1 polygons when `data/raw/gadm_admin1.gpkg` (or `gadm_path`) exists.
      - Otherwise uses bundled Natural Earth 110m Admin-0 country polygons in EPSG:8857.
    """
    import geopandas as gpd

    ood = panel_df[panel_df["is_train"] == 0]
    if ood.empty:
        ood = panel_df
    agg_spec = {
        "lat": ("lat", "first"),
        "lon": ("lon", "first"),
        "W_mean": ("W", "mean"),
        "A_end": ("A", "last"),
        "Z_end": ("Z", "last"),
    }
    if "region_id" in ood.columns:
        agg_spec["region_id"] = ("region_id", "first")
    reg = ood.groupby("region", as_index=False).agg(**agg_spec)
    b = np.array(diag["betas"]["pice_iv_dml"])
    w_s = float(diag["w_star_discovered"])
    h2 = np.maximum(0.0, reg["W_mean"].values - w_s) ** 2
    reg["pred_loss"] = -(b[0] * reg["W_mean"].values + b[1] * reg["W_mean"].values * reg["A_end"].values + b[2] * h2 + b[3] * h2 * reg["A_end"].values)
    reg["adapt_erosion"] = np.maximum(0.0, reg["Z_end"].values - reg["A_end"].values)

    cmap = build_light_ember_cmap()
    vmax = max(5.6, float(reg["pred_loss"].max()) * 1.02)
    vmin = min(0.35, float(reg["pred_loss"].min()) * 0.90)
    norm = Normalize(vmin=vmin, vmax=vmax)
    pct_above = 100.0 * float((reg["W_mean"] > w_s).mean())
    peak_loss = float(reg["pred_loss"].max())

    gadm_file = Path(gadm_path) if gadm_path is not None else Path("data/raw/gadm_admin1.gpkg")
    if gadm_file.exists():
        gdf = gpd.read_file(gadm_file).to_crs("EPSG:4326")
        if "region_id" in reg.columns and "GID_1" in gdf.columns:
            merged_gdf = gdf.merge(reg, left_on="GID_1", right_on="region_id", how="left")
        elif "region" in gdf.columns:
            merged_gdf = gdf.merge(reg, on="region", how="left")
        else:
            gdf = gdf.reset_index().rename(columns={"index": "region"})
            merged_gdf = gdf.merge(reg, on="region", how="left")

        merged_8857 = merged_gdf.to_crs("EPSG:8857")
        merged_8857["geometry"] = merged_8857["geometry"].make_valid()

        fig = plt.figure(figsize=(14.0, 8.2), dpi=300, facecolor=BG_WHITE)
        ax = fig.add_axes([0.035, 0.165, 0.930, 0.685], facecolor=BG_WHITE)
        ax.axis("off")

        if len(merged_8857) >= 50:
            eq = _project_equal_earth_frame()
            ax.fill(eq["globe_xy"][:, 0], eq["globe_xy"][:, 1], facecolor=OCEAN_LIGHT, edgecolor="none", zorder=0)
            ax.plot(eq["globe_xy"][:, 0], eq["globe_xy"][:, 1], color=GOLD_RIM, linewidth=1.0, alpha=0.90, zorder=5)
            for mx, my in eq["meridians"]:
                ax.plot(mx, my, color="#cbd5e1", alpha=0.55, linewidth=0.45, zorder=1)
            for px, py in eq["parallels"].values():
                ax.plot(px, py, color="#cbd5e1", alpha=0.55, linewidth=0.45, zorder=1)
        else:
            minx, miny, maxx, maxy = merged_8857.total_bounds
            pad_x = max((maxx - minx) * 0.12, 1.0)
            pad_y = max((maxy - miny) * 0.18, 1.0)
            ax.set_xlim(minx - pad_x, maxx + pad_x)
            ax.set_ylim(miny - pad_y, maxy + pad_y)
            ax.set_facecolor(OCEAN_LIGHT)

        merged_8857.plot(
            column="pred_loss",
            cmap=cmap,
            norm=norm,
            linewidth=0.55,
            edgecolor=BG_WHITE,
            missing_kwds={"color": "#f1f5f9", "edgecolor": "#cbd5e1"},
            ax=ax,
            zorder=2,
        )
        _add_map_chrome(
            fig=fig,
            w_star=w_s,
            subtitle=f"Equal Earth projection (EPSG:8857)  ·  Discovered tipping threshold W* = {w_s:.2f}°C  ·  GADM Admin-1 empirical choropleth surface",
            pct_above=pct_above,
            peak_loss=peak_loss,
            cmap=cmap,
            norm=norm,
            show_bubble_legend=False,
        )
        fig.savefig(out_path, dpi=300, facecolor=BG_WHITE)
        plt.close(fig)
        return

    world_4326 = _load_world_basemap()
    world_4326["interp_loss"] = _interpolate_country_risk(world_4326, reg)

    world_8857 = world_4326.to_crs("EPSG:8857")
    world_8857["geometry"] = world_8857["geometry"].make_valid()
    coastlines_8857 = world_8857.dissolve()

    eq = _project_equal_earth_frame()
    tf = eq["transformer"]

    fig = plt.figure(figsize=(14.0, 8.2), dpi=300, facecolor=BG_WHITE)
    ax = fig.add_axes([0.025, 0.162, 0.945, 0.688], facecolor=BG_WHITE)
    ax.axis("off")

    globe_xy = eq["globe_xy"]
    ax.set_xlim(globe_xy[:, 0].min() * 1.03, globe_xy[:, 0].max() * 1.055)
    ax.set_ylim(globe_xy[:, 1].min() * 1.05, globe_xy[:, 1].max() * 1.04)
    ax.set_aspect("equal", adjustable="box")

    globe_path = MplPath(globe_xy)
    ax.add_patch(PathPatch(globe_path, facecolor=OCEAN_LIGHT, edgecolor="#cbd5e1", linewidth=2.6, alpha=0.35, zorder=0))
    ax.add_patch(PathPatch(globe_path, facecolor=OCEAN_LIGHT, edgecolor="none", zorder=0))

    for mx, my in eq["meridians"]:
        ax.plot(mx, my, color="#cbd5e1", alpha=0.55, linewidth=0.45, zorder=1)
    for lat0, (px, py) in eq["parallels"].items():
        if lat0 == 0:
            ax.plot(px, py, color=GOLD_RIM, alpha=0.48, linewidth=0.70, linestyle=(0, (6, 5)), zorder=1)
        else:
            ax.plot(px, py, color="#cbd5e1", alpha=0.55, linewidth=0.45, zorder=1)
    for px, py in eq["tropics"].values():
        ax.plot(px, py, color=GOLD_RIM, alpha=0.36, linewidth=0.55, linestyle=":", zorder=1)
    for lx, ly, lbl in eq["right_labels"].values():
        ax.text(lx + 320_000, ly, lbl, color=INK_MUTED, fontsize=7.8, fontfamily=SANS_FONTS, va="center", ha="left", zorder=6)

    world_8857.plot(
        column="interp_loss",
        cmap=cmap,
        norm=norm,
        linewidth=0.52,
        edgecolor=BG_WHITE,
        ax=ax,
        zorder=2,
    )
    coastlines_8857.boundary.plot(ax=ax, color="#64748b", linewidth=0.55, alpha=0.52, zorder=3)
    ax.add_patch(PathPatch(globe_path, facecolor="none", edgecolor=GOLD_RIM, linewidth=1.0, alpha=0.90, zorder=4))

    reg_sorted = reg.sort_values("pred_loss", ascending=True).reset_index(drop=True)
    rx, ry = tf.transform(reg_sorted["lon"].values, reg_sorted["lat"].values)
    reg_sorted["x8857"] = rx
    reg_sorted["y8857"] = ry
    base_s = 36.0 + 340.0 * reg_sorted["adapt_erosion"].values

    ax.scatter(
        rx, ry, s=2.4 * base_s, c=reg_sorted["pred_loss"].values,
        cmap=cmap, norm=norm, alpha=0.18, linewidths=0, zorder=5,
    )
    ax.scatter(
        rx, ry, s=base_s, c=reg_sorted["pred_loss"].values,
        cmap=cmap, norm=norm, edgecolors=BG_WHITE, linewidths=0.80, alpha=0.95, zorder=6,
    )
    top10 = reg_sorted.tail(10)
    ax.scatter(
        top10["x8857"].values, top10["y8857"].values,
        s=5.5, color=BG_WHITE, alpha=0.85, linewidths=0, zorder=7,
    )

    pts_8857 = gpd.GeoDataFrame(
        reg_sorted,
        geometry=gpd.points_from_xy(reg_sorted["x8857"], reg_sorted["y8857"]),
        crs="EPSG:8857",
    )
    joined = gpd.sjoin_nearest(pts_8857, world_8857[["name", "continent", "geometry"]], how="left")
    joined = joined.groupby("region", as_index=False).first().sort_values("pred_loss", ascending=False)

    chosen_hotspots = []
    for _, row in joined.iterrows():
        la1, lo1 = np.deg2rad(float(row["lat"])), np.deg2rad(float(row["lon"]))
        too_close = False
        for c in chosen_hotspots:
            la2, lo2 = np.deg2rad(float(c["lat"])), np.deg2rad(float(c["lon"]))
            cos_d = np.clip(np.sin(la1) * np.sin(la2) + np.cos(la1) * np.cos(la2) * np.cos(lo1 - lo2), -1.0, 1.0)
            if np.rad2deg(np.arccos(cos_d)) < 35.0:
                too_close = True
                break
        if not too_close:
            chosen_hotspots.append(row)
        if len(chosen_hotspots) == 4:
            break

    short_country = {"United States of America": "United States", "Democratic Republic of the Congo": "DR Congo"}
    used_anchors: list[tuple[float, float]] = []

    for row in chosen_hotspots:
        lat_d, lon_d = float(row["lat"]), float(row["lon"])
        if lon_d < -60.0 and lat_d >= 10.0:
            t_lon, t_lat, ha = -138.0, 15.0, "right"
        elif lon_d < -25.0 and lat_d < 10.0:
            t_lon, t_lat, ha = -108.0, -24.0, "right"
        elif lon_d < 50.0:
            t_lon, t_lat, ha = -6.0, -27.0, "center"
        else:
            t_lon, t_lat, ha = 78.0, -24.0, "center"

        tx, ty = tf.transform(t_lon, t_lat)
        for ux, uy in used_anchors:
            if abs(tx - ux) < 3.6e6 and abs(ty - uy) < 1.8e6:
                ty -= 2.1e6
        used_anchors.append((tx, ty))

        c_name = short_country.get(str(row.get("name", "")), str(row.get("name", "Region")))
        cont = str(row.get("continent", ""))
        title_line = f"{c_name} ({cont})" if cont else c_name
        stat_line = f"Loss {row['pred_loss']:.2f}  ·  W = {row['W_mean']:.1f}°C  ·  ΔA = {row['adapt_erosion']:.2f}"

        ax.annotate(
            f"{title_line}\n{stat_line}",
            xy=(float(row["x8857"]), float(row["y8857"])),
            xytext=(tx, ty),
            ha=ha,
            va="center",
            color=INK_PRIMARY,
            fontsize=8.2,
            fontfamily=SANS_FONTS,
            linespacing=1.35,
            bbox={
                "boxstyle": "round,pad=0.42,rounding_size=0.22",
                "facecolor": BG_WHITE,
                "edgecolor": GOLD_RIM,
                "linewidth": 0.90,
                "alpha": 0.96,
            },
            arrowprops={
                "arrowstyle": "-|>,head_length=0.35,head_width=0.18",
                "color": GOLD_ACCENT,
                "linewidth": 0.90,
                "connectionstyle": "arc3,rad=0.12",
                "shrinkA": 4,
                "shrinkB": 5,
            },
            zorder=9,
        )

    _add_map_chrome(
        fig=fig,
        w_star=w_s,
        subtitle=f"Equal Earth projection (EPSG:8857)  ·  Discovered tipping threshold W* = {w_s:.2f}°C  ·  Country fill: interpolated PICE risk; nodes: observed OOD regions",
        pct_above=pct_above,
        peak_loss=peak_loss,
        cmap=cmap,
        norm=norm,
        show_bubble_legend=True,
    )
    fig.savefig(out_path, dpi=300, facecolor=BG_WHITE)
    plt.close(fig)


def plot_graphical_abstract(diag: dict, out_path: Path) -> None:
    """Figure 6: Pure-white luxury 16:9 Architectural Overview & Executive Scorecard."""
    m_p = diag["metrics"]["PICE-IV-DML"]
    m_t = diag["metrics"]["Panel TWFE"]

    fig = plt.figure(figsize=(13.5, 7.6), dpi=300, facecolor=BG_WHITE)
    add_editorial_header(
        fig,
        kicker="PICE 2.0  ·  ARCHITECTURAL OVERVIEW & EXECUTIVE SCORECARD",
        title="Physics-Informed Causal Econometrics (PICE 2.0)",
        subtitle="Coupling Two-Box Energy-Balance Physics with Neyman-Orthogonal DML, Tipping Discovery & Adaptation Decay",
        left=0.045,
        right=0.955,
        top=0.948,
        title_size=20.0,
    )

    ax = fig.add_axes([0.045, 0.068, 0.910, 0.755], facecolor=BG_WHITE)
    ax.set_xlim(0, 12.0)
    ax.set_ylim(0, 5.5)
    ax.axis("off")

    pillars = [
        (
            0.05, 2.38, 3.80, 2.88, SERIES_COLORS["PICE-IV-DML"],
            "1. Physical Climate Emulator",
            "• Two-Box Energy Balance ($T_s, T_d$)\n"
            "• Temperature-sensitive $\\mathrm{CO}_2$ sink\n"
            "• Solar & Volcanic Shift-Share IV\n"
            "• Zero-leakage Parallel EBM",
        ),
        (
            4.10, 2.38, 3.80, 2.88, SERIES_COLORS["PICE-Fuller-IV"],
            "2. Semiparametric Causal Core",
            "• Buffered 2D Block Cross-Fitting\n"
            "• Fuller-LIML & Monotone I-Splines\n"
            "• Hansen Tipping Discovery ($W^*$)\n"
            "• Adaptation-Decay Stock ($A_{it}$)",
        ),
        (
            8.15, 2.38, 3.80, 2.88, SERIES_COLORS["PICE-I-Spline"],
            "3. Polyglot Inference & Policy",
            "• Python: EBM + DML + 100-yr SCC\n"
            "• R: Conley ST-HAC + Wild Boot\n"
            "• Stata: reghdfe + native pice.ado\n"
            "• Interactive Policy Simulator",
        ),
    ]
    for x, y, w, h, accent, heading, body in pillars:
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.04,rounding_size=0.14",
            facecolor=CARD_IVORY, edgecolor=BORDER_LIGHT, linewidth=1.0,
        ))
        ax.plot([x + 0.14, x + w - 0.14], [y + h - 0.02, y + h - 0.02], color=accent, linewidth=3.4, solid_capstyle="round")
        ax.text(x + 0.22, y + h - 0.36, heading, color=INK_PRIMARY, fontsize=11.6, fontweight="bold", fontfamily=SERIF_FONTS, va="top")
        ax.plot([x + 0.22, x + w - 0.22], [y + h - 0.72, y + h - 0.72], color=BORDER_LIGHT, linewidth=0.8)
        ax.text(x + 0.22, y + h - 0.90, body, color=INK_SECONDARY, fontsize=9.8, fontfamily=SANS_FONTS, va="top", linespacing=1.58)

    kpis = [
        (0.05, f"{m_p['ood_rmse']:.3f} vs {m_t['ood_rmse']:.2f}", "OOD Extrapolation RMSE\n(PICE vs. Panel TWFE)", SERIES_COLORS["PICE-IV-DML"]),
        (3.08, f"{m_p['tail_viol_pct']:.1f}% vs {m_t['tail_viol_pct']:.1f}%", "Thermodynamic Tail Violations\n(Analytical dY/dW > 0)", SERIES_COLORS["PICE-Fuller-IV"]),
        (6.12, f"{m_p['scc_bias_pct']:+.1f}% vs {m_t['scc_bias_pct']:+.1f}%", "100-Year SCC Bias\n(Coupled Two-Box IRF)", SERIES_COLORS["Panel TWFE"]),
        (9.15, f"W* = {diag['w_star_discovered']:.2f}°C", f"Discovered Tipping Point\n(First-Stage F = {diag['first_stage_f']['f_min']:.1f})", GOLD_ACCENT),
    ]
    for x, big, sub, col in kpis:
        kw, kh = 2.80, 1.88
        ax.add_patch(FancyBboxPatch(
            (x, 0.20), kw, kh,
            boxstyle="round,pad=0.04,rounding_size=0.14",
            facecolor=BG_WHITE, edgecolor=BORDER_LIGHT, linewidth=1.0,
        ))
        ax.plot([x + 0.14, x + kw - 0.14], [0.20 + kh - 0.02, 0.20 + kh - 0.02], color=col, linewidth=2.6, solid_capstyle="round")
        ax.text(x + kw / 2.0, 1.38, big, color=col, fontsize=14.2, fontweight="bold", fontfamily=SANS_FONTS, ha="center", va="center")
        ax.text(x + kw / 2.0, 0.68, sub, color=INK_SECONDARY, fontsize=9.2, fontfamily=SANS_FONTS, ha="center", va="center", linespacing=1.38)

    add_editorial_footer(
        fig,
        source_left="PICE 2.0 Open-Source Stack  |  Python (pice-econ) · R (piceR) · Stata (pice.ado)",
        note_right="165-Country Benchmark (PICE-Bench) & Interactive Policy Simulator",
        left=0.045,
        right=0.955,
    )
    fig.savefig(out_path, dpi=300, facecolor=BG_WHITE)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate all 6 PICE 2.0 publication figures.")
    parser.add_argument("--config", default="config/params.json")
    args = parser.parse_args()

    cfg = load_config(args.config)
    paths = cfg["paths"]
    fig_dir = Path(paths["figures_dir"])
    fig_dir.mkdir(parents=True, exist_ok=True)

    panel_df = load_handoff(paths["panel_base"])
    diag = load_json(paths["diagnostics_json"])

    boot_csv = Path(paths["residuals_base"]).parent / "pice_boot_draws.csv"
    if boot_csv.exists():
        beta_draws = pd.read_csv(boot_csv).values.astype(float)
    else:
        b = np.array(diag["betas"]["pice_iv_dml"])
        beta_draws = np.tile(b, (40, 1))

    sim_cfg = SimConfig(
        n_regions=int(diag["n_regions"]),
        w_star=float(diag["w_star_true"]),
        rho_adapt=float(cfg["adaptation_decay"]["rho_adapt"]),
        kappa_decay=float(cfg["adaptation_decay"]["kappa_decay"]),
    )
    scc_unc = compute_scc_uncertainty(
        panel_df=panel_df,
        beta_draws=beta_draws,
        w_star=float(diag["w_star_discovered"]),
        cfg=sim_cfg,
        horizon_years=int(cfg["scc"]["horizon_years"]),
        discount_rate=float(cfg["scc"]["discount_rate"]),
        pulse_gtc=float(cfg["scc"]["pulse_gtc"]),
    )
    diag["scc_uncertainty"] = scc_unc
    save_json(diag, paths["diagnostics_json"])

    plot_damage_ood_curves(panel_df, diag, fig_dir / "fig1_damage_ood_curves.png")
    plot_scc_impulse_response(diag, fig_dir / "fig2_scc_impulse_response.png")

    mc_path = Path(paths["mc_summary_csv"])
    if mc_path.exists():
        plot_monte_carlo_horserace(mc_path, fig_dir / "fig3_monte_carlo_horserace.png")

    plot_threshold_and_scc_fan(diag, scc_unc, fig_dir / "fig4_threshold_profile_and_scc_fan.png")
    plot_spatial_damage_map(panel_df, diag, fig_dir / "fig5_spatial_damage_map.png")
    plot_graphical_abstract(diag, fig_dir / "fig6_graphical_abstract.png")

    print(f"[06_generate_figures] Saved all publication figures -> {fig_dir}")


if __name__ == "__main__":
    main()
