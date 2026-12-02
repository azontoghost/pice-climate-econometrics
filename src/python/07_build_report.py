"""
src/python/07_build_report.py
Compiles a self-contained HTML diagnostic report (`output/pice_report.html`)
embedding KPI cards, R Conley/Bootstrap table, Stata TWFE benchmarks, falsification
battery, Monte Carlo leaderboard, Stata log health check, and all 6 figures (base64).
"""

import argparse
import base64
from pathlib import Path
import re
import sys
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from pice.config import load_config
from pice.io_handoff import load_json


def _img_b64(path: Path) -> str:
    if not path.exists():
        return ""
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{data}"


def build_html_report(config_path: str = "config/params.json", out_html: str = "output/pice_report.html") -> str:
    cfg = load_config(config_path)
    paths = cfg["paths"]
    diag = load_json(paths["diagnostics_json"])

    conley_df = pd.read_csv(paths["r_conley_csv"]) if Path(paths["r_conley_csv"]).exists() else pd.DataFrame()
    mc_df = pd.read_csv(paths["mc_summary_csv"]) if Path(paths["mc_summary_csv"]).exists() else pd.DataFrame()

    stata_log = Path("output/logs/04_twfe_benchmarks.log")
    if stata_log.exists():
        txt = stata_log.read_text(encoding="utf-8", errors="replace")
        errs = re.findall(r"^r\(\d+\);", txt, flags=re.MULTILINE)
        stata_status = f"PASS (0 errors)" if not errs else f"ERRORS: {errs}"
    else:
        stata_status = "Not run"

    m_pice = diag["metrics"]["PICE-IV-DML"]
    m_fuller = diag["metrics"].get("PICE-Fuller-IV", m_pice)
    m_twfe = diag["metrics"]["Panel TWFE"]
    falsif = diag.get("falsification", {})
    scc_unc = diag.get("scc_uncertainty", {})

    fig_dir = Path(paths["figures_dir"])
    fig_names = [
        ("fig1_damage_ood_curves.png", "Figure 1: OOD Damage Extrapolation"),
        ("fig2_scc_impulse_response.png", "Figure 2: 100-Year SCC Impulse Response"),
        ("fig3_monte_carlo_horserace.png", "Figure 3: Multi-Scenario Monte Carlo Horse Race"),
        ("fig4_threshold_profile_and_scc_fan.png", "Figure 4: Tipping Threshold Discovery & Joint SCC Uncertainty Fan"),
        ("fig5_spatial_damage_map.png", "Figure 5: Global Regional 2050 OOD Damages & Adaptation Erosion"),
        ("fig6_graphical_abstract.png", "Figure 6: PICE 2.0 Graphical Abstract"),
    ]
    fig_cards = []
    for fname, caption in fig_names:
        b64 = _img_b64(fig_dir / fname)
        if b64:
            fig_cards.append(f'<div class="fig-card"><h3>{caption}</h3><img src="{b64}" alt="{caption}"/></div>')

    phys_share = scc_unc.get("phys_var_share_pct", 0.0)
    econ_share = scc_unc.get("econ_var_share_pct", 0.0)
    scc_ci = f"[{scc_unc.get('scc_p05', 0):.1f}, {scc_unc.get('scc_p95', 0):.1f}]" if scc_unc else "---"

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>PICE 2.0 Automated Diagnostic Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; padding: 28px; background: #f8fafc; color: #0f172a; }}
  .wrap {{ max-width: 1220px; margin: 0 auto; }}
  h1 {{ margin-bottom: 4px; color: #0f172a; }}
  .sub {{ color: #475569; margin-bottom: 24px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 14px; margin-bottom: 26px; }}
  .kpi {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 16px; box-shadow: 0 1px 3px rgba(0,0,0,0.04); }}
  .kpi .lbl {{ font-size: 12px; text-transform: uppercase; letter-spacing: 0.05em; color: #64748b; }}
  .kpi .val {{ font-size: 24px; font-weight: 700; color: #0284c7; margin-top: 6px; }}
  .kpi .note {{ font-size: 12px; color: #475569; margin-top: 4px; }}
  .card {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 20px; margin-bottom: 22px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid #e2e8f0; text-align: right; }}
  th:first-child, td:first-child {{ text-align: left; }}
  th {{ background: #f1f5f9; font-weight: 600; }}
  .grid-figs {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(520px, 1fr)); gap: 18px; }}
  .fig-card {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 14px; }}
  .fig-card h3 {{ margin: 0 0 10px 0; font-size: 15px; }}
  .fig-card img {{ width: 100%; height: auto; border-radius: 6px; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>PICE 2.0 — Physics-Informed Causal Econometrics Diagnostic Report</h1>
  <div class="sub">Polyglot Verification (Python + R + Stata 17) | Stata Log Status: <strong>{stata_status}</strong></div>

  <div class="kpis">
    <div class="kpi"><div class="lbl">Discovered Tipping W*</div><div class="val">{diag['w_star_discovered']:.2f} °C</div><div class="note">True: {diag['w_star_true']:.2f} °C | Hansen p = {diag['threshold_test']['p_value']:.3f}</div></div>
    <div class="kpi"><div class="lbl">PICE OOD RMSE</div><div class="val">{m_pice['ood_rmse']:.3f}</div><div class="note">Fuller: {m_fuller['ood_rmse']:.3f} | TWFE: {m_twfe['ood_rmse']:.3f}</div></div>
    <div class="kpi"><div class="lbl">Tail Violation Rate</div><div class="val">{m_pice['tail_viol_pct']:.1f}%</div><div class="note">TWFE Violation: {m_twfe['tail_viol_pct']:.1f}%</div></div>
    <div class="kpi"><div class="lbl">100-Yr SCC Bias</div><div class="val">{m_pice['scc_bias_pct']:+.1f}%</div><div class="note">90% Joint CI: {scc_ci} (Phys {phys_share:.0f}% / Econ {econ_share:.0f}%)</div></div>
    <div class="kpi"><div class="lbl">First-Stage F_min</div><div class="val">{diag['first_stage_f']['f_min']:.1f}</div><div class="note">Lead-2 Placebo p = {falsif.get('lead2_placebo_pval', 1.0):.3f} | Oster δ = {falsif.get('oster_delta_bound', 0.0):.2f}</div></div>
  </div>

  <div class="card">
    <h2>R Spatiotemporal Conley HAC &amp; Boundary-Valid Bootstrap Inference</h2>
    {conley_df.round(4).to_html(index=False) if not conley_df.empty else '<p>Not available.</p>'}
  </div>

  <div class="card">
    <h2>Multi-Scenario Monte Carlo Horse Race</h2>
    {mc_df.round(4).to_html(index=False) if not mc_df.empty else '<p>Not available.</p>'}
  </div>

  <div class="grid-figs">
    {''.join(fig_cards)}
  </div>
</div>
</body>
</html>
"""
    out_p = Path(out_html)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(html, encoding="utf-8")
    return str(out_p)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build self-contained HTML diagnostic report.")
    parser.add_argument("--config", default="config/params.json")
    parser.add_argument("--out", default="output/pice_report.html")
    args = parser.parse_args()
    out_file = build_html_report(args.config, args.out)
    print(f"[07_build_report] Written self-contained report -> {out_file}")
