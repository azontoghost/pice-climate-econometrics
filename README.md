# PICE 2.0: Physics-Informed Causal Econometrics

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25138387.svg)](https://doi.org/10.5281/zenodo.25138387)

**PICE 2.0** couples a discrete **Two-Box Energy Balance Model (Block A)** with a **Neyman-orthogonal Double Machine Learning IV estimator (Block B)**, featuring:
1. **Data-Driven Tipping Discovery ($\hat{W}^*$)** + cluster-wild-bootstrapped Hansen sup-Wald test.
2. **Fuller-Modified LIML & Shape-Constrained I-Splines** eliminating finite-sample weak-IV tail spikes.
3. **Dynamic Adaptation-Decay Stock ($A_{it}$)** capturing coping erosion under compounding extremes.
4. **Buffered 2D Spatiotemporal Block Cross-Fitting** + exact Two-Way FE absorption (`twoway_demean`).
5. **Joint Physical (CMIP6 ECS) + Econometric (R Boundary-Bootstrap) SCC Uncertainty**.
6. **Empirical Falsification Battery** (Lead-2 placebo, spatial permutation test, Oster $\delta$-bound).
7. **Zero-Install Interactive Policy Simulator** (`dashboard/index.html`), **Bundled `PICE-Bench`** (1960–2022), and **Synchronized Python / R / Stata Packages**.

---

## 1. Installable Cross-Language Companion Packages

### Python (`pip install -e .` via `pyproject.toml`)
```python
import pice

fit = pice.fit(
    "Y ~ climate(W) * adapt(A) | region + time | X0..X7",
    data=train_df,
    iv="iv_shift_share",
    mu="mu_clim",
    basis="hinge",       # or "ispline"
    iv_method="fuller",  # "fuller", "liml", or "2sls"
)
print(fit.summary())
scc = fit.scc(pulse=1.0)
```
CLI entry points: `python -m pice run`, `python -m pice fit`, `python -m pice bench`, `python -m pice fetch-data --manifest-only`.

### R (`packages/piceR/`)
```r
source("packages/piceR/R/pice.R")
fit <- pice_fit(train_df, x_cols = paste0("X", 0:7), w_star = 1.8, lambda_phys = 2.5)
summary(fit)
confint(fit, method = "bootstrap")
predict(fit, newdata = ood_df, type = "marginal")
```

### Stata (`packages/pice-stata/` & `src/stata/`)
```stata
adopath ++ "src/stata"
pice Y if is_train == 1, climate(W) adapt(A) iv(iv_shift_share) mu(mu_clim) controls(X0-X7) id(region) time(time) wstar(1.85)
predict double dmg_pice, damage
predict double me_pice, marginal
estat threshold
estat scc
```

---

## 2. Quickstart: Run Everything

* **Run Unit & Cross-Language Parity Tests:**
  ```bash
  python -m unittest discover -s tests -v
  Rscript packages/piceR/tests/test_piceR.R
  ```
* **Run Full 8-Stage Polyglot Pipeline (Python → R → Stata → LaTeX → Parallel MC → 6 Figures → HTML Report → Dashboard):**
  ```bash
  python run_pipeline.py --mc-reps 6 --workers 4
  ```
* **Run 5-Minute Headline BHM (2015) vs. PICE 2.0 Comparison (`PICE-Bench`):**
  ```bash
  python examples/reestimate_bhm_vs_pice.py
  ```
* **Open Interactive Policy Simulator & Diagnostic Report:**
  Explore live online at https://azontoghost.github.io/pice-climate-econometrics/ or open `dashboard/index.html` and `output/pice_report.html` directly in any browser (zero server required).

---

## 3. Citation & License

This codebase is released under the [Apache-2.0 License](LICENSE). See [CITATION.cff](CITATION.cff) or cite:

```bibtex
@software{sarkodie2026pice,
  author  = {Sarkodie, Samuel Asumadu},
  title   = {{PICE 2.0: Physics-Informed Causal Econometrics}},
  version = {2.0.0},
  year    = {2026},
  doi     = {10.5281/zenodo.25138387},
  url     = {https://github.com/azontoghost/pice-climate-econometrics}
}
```
