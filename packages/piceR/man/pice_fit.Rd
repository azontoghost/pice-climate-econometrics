\name{pice_fit}
\alias{pice_fit}
\title{Fit Physics-Informed Causal Econometrics (PICE 2.0) Model}
\description{Estimates heterogeneous climate damage functions with physical shift-share IVs, thermodynamic monotonicity penalties, spatiotemporal Conley HAC SEs, and boundary-valid Rademacher cluster bootstrap intervals.}
\usage{
pice_fit(data, y_col = "Y", w_col = "W", a_col = "A", iv_col = "iv_shift_share",
         mu_col = "mu_clim", x_cols = NULL, id_col = "region", time_col = "time",
         w_star = 1.8, lambda_phys = 2.5, alpha_conv = 1.0,
         dist_cutoff_km = 500, max_lag = 5, n_boot = 100)
}
\value{An object of class \code{pice_fit} supporting \code{print}, \code{summary}, \code{predict}, \code{confint}, and \code{plot}.}
