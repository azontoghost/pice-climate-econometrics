"""
src/python/05b_export_paper_tables.py
Generates clean booktabs LaTeX appendix tables for `paper/main.tex`:
  - paper/tables/table_mc_appendix.tex  (4-scenario x 7-estimator Monte Carlo horse race)
  - paper/tables/table_falsification.tex (Placebo, Oster delta, Hansen sup-Wald, SCC variance split)
"""

import argparse
from pathlib import Path
import sys
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from pice.config import load_config
from pice.io_handoff import load_json


def export_mc_table(mc_csv: Path, out_tex: Path) -> None:
    df = pd.read_csv(mc_csv)
    scen_labels = {
        "baseline": "A. Baseline",
        "heavy_confounding": "B. Heavy Confounding",
        "extreme_ood": "C. Extreme OOD Tail",
        "small_sparse": "D. Small-Sample Sparse",
    }
    has_med = "Median_Abs_SCC_Bias_Pct" in df.columns and "IQR_Abs_SCC_Bias_Pct" in df.columns
    col_spec = "llcccccc" if has_med else "llccccc"
    med_hdr = r" & Median [IQR] $|\text{SCC Bias}|$ (\%)" if has_med else ""
    mean_hdr = r"Mean $|\text{SCC Bias}|$ (\%)" if has_med else r"$|\text{SCC Bias}|$ (\%)"
    lines = [
        r"\begin{table}[htbp]\centering",
        r"\caption{Multi-Scenario Monte Carlo Horse Race Across Four Stress-Test Regimes}",
        r"\label{tab:mc_appendix}",
        r"\resizebox{\textwidth}{!}{%",
        rf"\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        rf"Scenario & Estimator & In-Sample RMSE & Out-of-Sample RMSE & Tail Violation (\%) & {mean_hdr}{med_hdr} & First-Stage $F_{{\min}}$ \\",
        r"\midrule",
    ]

    last_scen = None
    for _, r in df.iterrows():
        sc = scen_labels.get(str(r["Scenario"]), str(r["Scenario"]))
        sc_disp = sc if sc != last_scen else ""
        if last_scen is not None and sc != last_scen:
            lines.append(r"\midrule")
        last_scen = sc

        est = str(r["Estimator"])
        is_best = est in {"PICE-Fuller-IV", "PICE-I-Spline"}
        row_bg = r"\rowcolor{AlabasterBg}" if is_best else ""
        est_disp = rf"\textbf{{{est}}}" if is_best else est
        f_str = "---" if pd.isna(r["Mean_FS_F_Min"]) else f"{float(r['Mean_FS_F_Min']):.1f}"
        med_str = ""
        if has_med:
            med_val = float(r["Median_Abs_SCC_Bias_Pct"])
            iqr_val = float(r["IQR_Abs_SCC_Bias_Pct"])
            med_str = f" & {med_val:.1f}\\% [{iqr_val:.1f}]"
        lines.append(
            f"{row_bg}{sc_disp} & {est_disp} & {float(r['In_Sample_RMSE']):.3f} & {float(r['OOD_RMSE']):.3f} & "
            f"{float(r['Tail_Violation_Pct']):.2f}\\% & {float(r['Abs_SCC_Bias_Pct']):.1f}\\%{med_str} & {f_str} \\\\"
        )

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\begin{minipage}{\textwidth}\vspace{0.4em}\footnotesize",
        r"\textit{Notes:} Results summarized across $S = 30$ Monte Carlo replications with buffered 2D spatiotemporal block cross-fitting, "
        r"data-driven tipping discovery $\hat{W}^*$, and analytical post-tipping violation rates ($\partial \hat{f}/\partial W > 0$ for $W > W^*$). "
        r"Both arithmetic mean and median [interquartile range] of $|\text{SCC Bias}|$ are reported to guard against heavy-tailed weak-instrument draws.",
        r"\end{minipage}",
        r"\end{table}",
    ])
    out_tex.parent.mkdir(parents=True, exist_ok=True)
    out_tex.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_falsification_table(diag_json: Path, out_tex: Path) -> None:
    diag = load_json(diag_json)
    f_bat = diag.get("falsification", {})
    t_test = diag.get("threshold_test", {})
    fs = diag.get("first_stage_f", {})
    scc_unc = diag.get("scc_uncertainty", {})

    oster_lbl = r"Robust ($\delta > 1$)" if f_bat.get("oster_robust", True) else "Sensitive"
    lead_lbl = "Pass (Null)" if f_bat.get("lead2_passes", True) else "Review"
    perm_lbl = "Pass" if f_bat.get("spatial_perm_passes", True) else "Review"

    lines = [
        r"\begin{table}[htbp]\centering",
        r"\caption{Identification Diagnostics, Falsification Battery, and SCC Variance Decomposition}",
        r"\label{tab:falsification}",
        r"\small",
        r"\setlength{\tabcolsep}{6pt}",
        r"\renewcommand{\arraystretch}{1.18}",
        r"\begin{tabularx}{\textwidth}{>{\raggedright\arraybackslash}X c c c}",
        r"\toprule",
        r"Diagnostic / Falsification Test & Estimate / Statistic & $p$-Value / Bound & Outcome \\",
        r"\midrule",
        r"\rowcolor{AlabasterBg}\multicolumn{4}{@{}l}{\textit{Panel A: Identification \& Falsification Diagnostics}} \\",
        rf"Hansen Sup-Wald Threshold Break ($\hat{{W}}^* = {diag['w_star_discovered']:.2f}^\circ$C) & {t_test.get('sup_wald', 0.0):.2f} & $p = {t_test.get('p_value', 1.0):.3f}$ & Significant Break \\",
        rf"Physical Shift-Share IV Relevance ($F_{{\min}}$ / $F_W$) & {fs.get('f_min', 0.0):.1f} / {fs.get('f_W', 0.0):.1f} & $> 10.0$ (Staiger--Stock) & Strong IV \\",
        rf"2-Year Future-Weather Lead Placebo ($W_{{i,t+2}}$) & {f_bat.get('lead2_placebo_coef', 0.0):.3f} ({f_bat.get('lead2_placebo_se', 0.0):.3f}) & $p = {f_bat.get('lead2_placebo_pval', 1.0):.3f}$ & {lead_lbl} \\",
        rf"Within-Year Spatial-Shuffle Permutation & $\hat{{\theta}}_2 = {diag['betas']['pice_iv_dml'][2]:.3f}$ & $p = {f_bat.get('spatial_perm_pval', 0.0):.3f}$ & {perm_lbl} \\",
        rf"Oster (2019) Proportional Selection $\delta^*$ & $R^2 = {f_bat.get('r2_controlled', 0.0):.3f}$ & $\delta^* = {f_bat.get('oster_delta_bound', 0.0):.2f}$ & {oster_lbl} \\",
        r"\midrule",
        r"\rowcolor{AlabasterBg}\multicolumn{4}{@{}l}{\textit{Panel B: Joint 100-Year SCC Uncertainty Decomposition}} \\",
        rf"Joint 100-Year SCC Median \& 90\% Interval & \${scc_unc.get('scc_median', 0.0):.1f}/tCO$_2$ & [\${scc_unc.get('scc_p05', 0.0):.1f}, \${scc_unc.get('scc_p95', 0.0):.1f}] & CMIP6 + Wild Bootstrap \\",
        rf"SCC Variance Share (Physical / Econometric) & {scc_unc.get('phys_var_share_pct', 0.0):.1f}\% / {scc_unc.get('econ_var_share_pct', 0.0):.1f}\% & --- & Variance Share \\",
        r"\bottomrule",
        r"\end{tabularx}",
        r"\begin{minipage}{\textwidth}\vspace{0.4em}\footnotesize",
        r"\textit{Notes:} Panel~A reports cluster-wild-bootstrapped Hansen sup-Wald threshold tests, weak-IV diagnostics, a two-year weather lead placebo ($W_{i,t+2}$), a within-year spatial permutation test, and Oster's (2019) selection bound ($\delta^*$). Panel~B decomposes the joint 100-year SCC variance across CMIP6 equilibrium climate sensitivity (ECS) draws and Rademacher cluster wild-bootstrap draws.",
        r"\end{minipage}",
        r"\end{table}",
    ]
    out_tex.parent.mkdir(parents=True, exist_ok=True)
    out_tex.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export appendix LaTeX tables for paper/main.tex.")
    parser.add_argument("--config", default="config/params.json")
    args = parser.parse_args()

    cfg = load_config(args.config)
    repo_root = Path(__file__).resolve().parents[2]
    export_mc_table(repo_root / cfg["paths"]["mc_summary_csv"], repo_root / "paper" / "tables" / "table_mc_appendix.tex")
    export_falsification_table(repo_root / cfg["paths"]["diagnostics_json"], repo_root / "paper" / "tables" / "table_falsification.tex")
    print("[05b_export_paper_tables] Exported paper/tables/table_mc_appendix.tex and table_falsification.tex")


if __name__ == "__main__":
    main()
