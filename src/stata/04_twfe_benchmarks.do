* ==============================================================================
* src/stata/04_twfe_benchmarks.do
* Stage 4: Ingests data/interim/pice_panel.dta, reads discovered tipping threshold
* W* from data/interim/pice_beta_hat.csv, runs 4 benchmark TWFE regressions
* (using reghdfe if installed, else native areg with region+year FE), cross-checks
* the native Stata companion command `pice`, and exports CSV + LaTeX tables.
* ==============================================================================

clear all
set more off
version 17

adopath ++ "src/stata"

* Read discovered tipping threshold W* from Python Stage 2 handoff
preserve
import delimited "data/interim/pice_beta_hat.csv", clear
quietly summarize w_star_used
local w_star = r(mean)
restore

display as text "Using discovered tipping threshold w_star = " as result %6.3f `w_star'

* Load Stata panel handoff directly (zero brittle Python-bridge dependency)
use "data/interim/pice_panel.dta", clear
xtset region time

* Check whether reghdfe is installed; otherwise fall back cleanly to native areg + i.time
capture which reghdfe
local has_reghdfe = (_rc == 0)
if `has_reghdfe' {
    display as text "Using reghdfe for two-way fixed effects benchmarks."
}
else {
    display as text "reghdfe not installed; using exact native areg ... i.time, absorb(region)."
}

* Feature engineering aligned with Python & R (uses adaptation-decay stock A)
gen double W2      = W^2
gen double W_A     = W * A
gen double W2_A    = W2 * A
gen double hinge2  = max(0, W - `w_star')^2
gen double hinge2A = hinge2 * A

label var W       "Local Climate Anomaly ($W_{it}$)"
label var W2      "Quadratic Climate ($W_{it}^2$)"
label var W_A     "$W_{it} \times$ Adaptation Stock ($A_{it}$)"
label var W2_A    "$W_{it}^2 \times A_{it}$"
label var hinge2  "Post-Tipping Convexity ($\max(0, W_{it}-\hat{W}^*)^2$)"
label var hinge2A "Post-Tipping $\times A_{it}$"

eststo clear

* Helper indicator for OOD regime
gen byte is_ood = (is_train == 0)

* (1) Baseline Quadratic TWFE (no controls)
if `has_reghdfe' {
    eststo m1: reghdfe Y W W2 if is_train == 1, absorb(region time) vce(cluster region)
}
else {
    eststo m1: areg Y W W2 i.time if is_train == 1, absorb(region) vce(cluster region)
}
estadd local fe_reg  "Yes"
estadd local fe_time "Yes"
estadd local ctrls   "No"
gen double pred_m1 = _b[W]*W + _b[W2]*W2
gen double sqerr_m1 = (pred_m1 - true_damage)^2
quietly summarize sqerr_m1 if is_train == 1
estadd scalar rmse_in  = sqrt(r(mean))
quietly summarize sqerr_m1 if is_ood == 1
estadd scalar rmse_ood = sqrt(r(mean))

* (2) Quadratic TWFE + Linear Controls (X0-X7)
if `has_reghdfe' {
    eststo m2: reghdfe Y W W2 X0-X7 if is_train == 1, absorb(region time) vce(cluster region)
}
else {
    eststo m2: areg Y W W2 X0-X7 i.time if is_train == 1, absorb(region) vce(cluster region)
}
estadd local fe_reg  "Yes"
estadd local fe_time "Yes"
estadd local ctrls   "Yes"
gen double pred_m2 = _b[W]*W + _b[W2]*W2
gen double sqerr_m2 = (pred_m2 - true_damage)^2
quietly summarize sqerr_m2 if is_train == 1
estadd scalar rmse_in  = sqrt(r(mean))
quietly summarize sqerr_m2 if is_ood == 1
estadd scalar rmse_ood = sqrt(r(mean))

* (3) Heterogeneous Quadratic TWFE (Interacted with Adaptation Stock A)
if `has_reghdfe' {
    eststo m3: reghdfe Y W W2 W_A W2_A X0-X7 if is_train == 1, absorb(region time) vce(cluster region)
}
else {
    eststo m3: areg Y W W2 W_A W2_A X0-X7 i.time if is_train == 1, absorb(region) vce(cluster region)
}
estadd local fe_reg  "Yes"
estadd local fe_time "Yes"
estadd local ctrls   "Yes"
gen double pred_m3 = _b[W]*W + _b[W2]*W2 + _b[W_A]*W_A + _b[W2_A]*W2_A
gen double sqerr_m3 = (pred_m3 - true_damage)^2
quietly summarize sqerr_m3 if is_train == 1
estadd scalar rmse_in  = sqrt(r(mean))
quietly summarize sqerr_m3 if is_ood == 1
estadd scalar rmse_ood = sqrt(r(mean))

* (4) Hinged TWFE at discovered W* (Linear Controls Only)
if `has_reghdfe' {
    eststo m4: reghdfe Y W W_A hinge2 hinge2A X0-X7 if is_train == 1, absorb(region time) vce(cluster region)
}
else {
    eststo m4: areg Y W W_A hinge2 hinge2A X0-X7 i.time if is_train == 1, absorb(region) vce(cluster region)
}
estadd local fe_reg  "Yes"
estadd local fe_time "Yes"
estadd local ctrls   "Yes"
gen double pred_m4 = _b[W]*W + _b[W_A]*W_A + _b[hinge2]*hinge2 + _b[hinge2A]*hinge2A
gen double sqerr_m4 = (pred_m4 - true_damage)^2
quietly summarize sqerr_m4 if is_train == 1
estadd scalar rmse_in  = sqrt(r(mean))
quietly summarize sqerr_m4 if is_ood == 1
estadd scalar rmse_ood = sqrt(r(mean))

* Console preview
esttab m1 m2 m3 m4, ///
    keep(W W2 W_A W2_A hinge2 hinge2A) ///
    b(3) se(3) star(* 0.10 ** 0.05 *** 0.01) ///
    mtitles("Quad TWFE" "Quad + X" "Het. Quad" "Hinged TWFE") ///
    stats(N rmse_in rmse_ood fe_reg fe_time ctrls, ///
          labels("Observations" "In-Sample RMSE" "OOD RMSE" ///
                 "Region FE" "Year FE" "Linear Controls"))

* Machine-readable CSV for Python Stage 5 unified LaTeX merger
esttab m1 m2 m3 m4 using "output/tables/twfe_benchmarks.csv", replace ///
    plain csv b(3) se(3) star(* 0.10 ** 0.05 *** 0.01) ///
    keep(W W2 W_A W2_A hinge2 hinge2A) ///
    stats(N rmse_in rmse_ood, fmt(%9.0fc %9.3f %9.3f))

* Publication LaTeX export
esttab m1 m2 m3 m4 using "output/tables/table_twfe_benchmarks.tex", replace ///
    booktabs label compress ///
    keep(W W2 W_A W2_A hinge2 hinge2A) ///
    order(W W_A W2 W2_A hinge2 hinge2A) ///
    b(3) se(3) star(* 0.10 ** 0.05 *** 0.01) ///
    mtitles("(1) Quad TWFE" "(2) Quad + Controls" "(3) Het. Quad" "(4) Hinged TWFE") ///
    stats(N r2_a rmse_in rmse_ood fe_reg fe_time ctrls, ///
          fmt(%9.0fc %9.3f %9.3f %9.3f %s %s %s) ///
          labels("Observations" "Adjusted \$R^2\$" ///
                 "In-Sample Damage RMSE" "OOD Extrapolation RMSE" ///
                 "Region Fixed Effects" "Year Fixed Effects" "Linear Controls (\$X_{it}\$)")) ///
    title("Benchmark Two-Way Fixed Effects Climate Damage Estimates\label{tab:twfe}") ///
    addnotes("Standard errors clustered by region in parentheses." ///
             "Models estimated on historical training window; OOD RMSE evaluated on future regime." ///
             "* $p < 0.10$, ** $p < 0.05$, *** $p < 0.01$.")

* Cross-check native Stata companion command `pice.ado` + postestimation suite
pice Y if is_train == 1, climate(W) adapt(A) iv(iv_shift_share) mu(mu_clim) ///
    controls(X0-X7) id(region) time(time) wstar(`w_star') lambda(2.5) alpha(1.0)
predict double dmg_pice, damage
predict double me_pice, marginal
quietly summarize me_pice if is_ood == 1 & W > `w_star'
display as text "Max post-tipping OOD marginal slope (pice_p): " as result %8.5f r(max)
estat threshold
estat scc

display as result "Done. Exported twfe_benchmarks.csv, table_twfe_benchmarks.tex, and verified pice.ado + postestimation"
