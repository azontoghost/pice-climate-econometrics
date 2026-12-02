# ==============================================================================
# PICE 2.0 Climate Econometrics — End-to-End Polyglot Pipeline Orchestrator
# ==============================================================================

PYTHON  ?= python3
RSCRIPT ?= Rscript
STATA   ?= stata-mp -b do

CONFIG  := config/params.json

PANEL_CSV := data/interim/pice_panel.csv
RESID_CSV := data/interim/pice_dml_residuals.csv
BETA_CSV  := data/interim/pice_beta_hat.csv

CONLEY_CSV := output/tables/pice_conley_inference.csv
TWFE_CSV   := output/tables/twfe_benchmarks.csv
MC_CSV     := output/tables/monte_carlo_summary.csv
FINAL_TEX  := output/tables/table_main_comparison.tex
REPORT_HTML := output/pice_report.html

.PHONY: all opensource dirs panel estimate inference benchmarks table montecarlo figures report dashboard test clean

all: dirs $(FINAL_TEX) $(MC_CSV) figures report dashboard
	@echo "=== Full PICE 2.0 Pipeline Complete ==="

opensource: dirs $(CONLEY_CSV)
	@echo "=== Open-Source PICE 2.0 Pipeline Complete (Python + R) ==="

dirs:
	@mkdir -p data/raw data/interim output/tables output/logs output/figures

$(PANEL_CSV): src/python/01_build_panel.py $(CONFIG) | dirs
	$(PYTHON) src/python/01_build_panel.py --config $(CONFIG)

$(RESID_CSV) $(BETA_CSV): src/python/02_estimate_pice.py $(PANEL_CSV) $(CONFIG)
	$(PYTHON) src/python/02_estimate_pice.py --config $(CONFIG)

$(CONLEY_CSV): src/r/03_conley_inference.R src/r/pice_r_pkg.R $(RESID_CSV) $(BETA_CSV) $(CONFIG)
	$(RSCRIPT) src/r/03_conley_inference.R data/interim/pice_dml_residuals data/interim/pice_beta_hat $(CONLEY_CSV) $(CONFIG)

$(TWFE_CSV): src/stata/04_twfe_benchmarks.do src/stata/pice.ado $(PANEL_CSV)
	$(STATA) src/stata/04_twfe_benchmarks.do
	@mv -f 04_twfe_benchmarks.log output/logs/ 2>/dev/null || true

$(FINAL_TEX): src/python/05_merge_latex_table.py $(CONLEY_CSV) $(TWFE_CSV) $(CONFIG)
	$(PYTHON) src/python/05_merge_latex_table.py --config $(CONFIG)

$(MC_CSV): src/python/pice_monte_carlo.py $(CONFIG) | dirs
	$(PYTHON) src/python/pice_monte_carlo.py --reps 6 --workers 4 --config $(CONFIG)

figures: src/python/06_generate_figures.py $(RESID_CSV)
	$(PYTHON) src/python/06_generate_figures.py --config $(CONFIG)

report: $(REPORT_HTML)
$(REPORT_HTML): src/python/07_build_report.py $(CONLEY_CSV) $(MC_CSV)
	$(PYTHON) src/python/07_build_report.py --config $(CONFIG)

dashboard: src/python/08_sync_dashboard.py $(RESID_CSV)
	$(PYTHON) src/python/08_sync_dashboard.py --config $(CONFIG)

test:
	$(PYTHON) -m unittest discover -s tests -v

panel: $(PANEL_CSV)
estimate: $(RESID_CSV) $(BETA_CSV)
inference: $(CONLEY_CSV)
benchmarks: $(TWFE_CSV)
table: $(FINAL_TEX)
montecarlo: $(MC_CSV)

clean:
	rm -rf data/interim/*.parquet data/interim/*.csv data/interim/*.dta data/interim/*.json output/tables/* output/logs/* output/figures/* output/pice_report.html
