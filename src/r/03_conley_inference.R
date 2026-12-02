# src/r/03_conley_inference.R
# Stage 3: Computes Spatiotemporal Conley HAC SEs + Boundary-Valid Rademacher
# Cluster Bootstrap 95% CIs from PICE-IV-DML orthogonalized residuals exported by Python.
# Works purely on base+recommended R, and optionally leverages arrow & fixest if installed.

args <- commandArgs(trailingOnly = TRUE)

resid_path <- if (length(args) >= 1) args[1] else "data/interim/pice_dml_residuals"
beta_path  <- if (length(args) >= 2) args[2] else "data/interim/pice_beta_hat"
out_csv    <- if (length(args) >= 3) args[3] else "output/tables/pice_conley_inference.csv"
cfg_json   <- if (length(args) >= 4) args[4] else "config/params.json"

# Source companion toolkit relative to script path or repo root
pkg_path <- if (file.exists("src/r/pice_r_pkg.R")) "src/r/pice_r_pkg.R" else "pice_r_pkg.R"
source(pkg_path)

read_handoff_r <- function(path_or_base) {
  base <- sub("\\.(parquet|csv)$", "", path_or_base, ignore.case = TRUE)
  pq <- paste0(base, ".parquet")
  cs <- paste0(base, ".csv")
  if (file.exists(pq) && requireNamespace("arrow", quietly = TRUE)) {
    return(as.data.frame(arrow::read_parquet(pq)))
  }
  if (file.exists(cs)) {
    return(read.csv(cs, stringsAsFactors = FALSE))
  }
  if (file.exists(path_or_base)) {
    return(read.csv(path_or_base, stringsAsFactors = FALSE))
  }
  stop(paste("Could not locate handoff file:", path_or_base))
}

extract_json_num <- function(txt, key, default_val) {
  pat <- paste0('"', key, '"\\s*:\\s*([0-9eE.+\\-]+)')
  m <- regexpr(pat, txt, perl = TRUE)
  if (m[1] == -1) return(default_val)
  sub_str <- regmatches(txt, m)
  val_str <- sub(paste0('"', key, '"\\s*:\\s*'), "", sub_str)
  as.numeric(val_str)
}

dist_cutoff_km <- 500
max_lag <- 5
n_boot <- 300
lambda_phys <- 2.5
alpha_conv <- 1.0
seed <- 42

if (file.exists(cfg_json)) {
  cfg_txt <- paste(readLines(cfg_json, warn = FALSE), collapse = "\n")
  dist_cutoff_km <- extract_json_num(cfg_txt, "dist_cutoff_km", dist_cutoff_km)
  max_lag        <- extract_json_num(cfg_txt, "max_lag", max_lag)
  n_boot         <- extract_json_num(cfg_txt, "n_bootstrap", n_boot)
  lambda_phys    <- extract_json_num(cfg_txt, "lambda_phys", lambda_phys)
  alpha_conv     <- extract_json_num(cfg_txt, "alpha_convexity", alpha_conv)
  seed           <- extract_json_num(cfg_txt, "seed", seed)
}

if (Sys.getenv("PICE_SMOKE_TEST") == "1") {
  n_boot <- min(n_boot, 60)
}

df <- read_handoff_r(resid_path)
df <- df[order(df$region, df$time), ]
beta_df <- read_handoff_r(beta_path)

param_names <- as.character(beta_df$param_name)
beta_pice <- as.numeric(beta_df$beta_pice)
w_star_used <- if ("w_star_used" %in% names(beta_df)) as.numeric(beta_df$w_star_used[1]) else 1.8

# Optional native fixest check if installed
if (requireNamespace("fixest", quietly = TRUE)) {
  cat("=== Cross-checking Unconstrained IV-DML with fixest::vcov_conley ===\n")
  iv_fit <- fixest::feols(
    y_res ~ 0 | 0 | d_res_0 + d_res_1 + d_res_2 + d_res_3 ~
      z_res_0 + z_res_1 + z_res_2 + z_res_3,
    data = df,
    vcov = fixest::vcov_conley(lat = "lat", lon = "lon", cutoff = dist_cutoff_km, distance = "spherical")
  )
  print(summary(iv_fit))
}

# Exact Spatiotemporal Conley HAC on PICE orthogonalized influence functions
conley_res <- conley_st_hac(
  data = df,
  beta_hat = beta_pice,
  dist_cutoff_km = dist_cutoff_km,
  max_lag = max_lag
)

# Boundary-valid Rademacher spatial-cluster wild bootstrap
boot_res <- pice_block_bootstrap(
  data = df,
  beta_hat = beta_pice,
  w_star = w_star_used,
  lambda_phys = lambda_phys,
  alpha_conv = alpha_conv,
  n_boot = n_boot,
  seed = seed
)

se_st <- conley_res$se
t_stat <- beta_pice / se_st

out_table <- data.frame(
  Parameter    = param_names,
  Estimate     = beta_pice,
  Conley_SE    = se_st,
  Boot_SE      = boot_res$boot_se,
  t_stat       = t_stat,
  CI_95_Low    = beta_pice - 1.96 * se_st,
  CI_95_High   = beta_pice + 1.96 * se_st,
  Boot_CI_Low  = boot_res$ci_low,
  Boot_CI_High = boot_res$ci_high,
  stringsAsFactors = FALSE
)

dir.create(dirname(out_csv), recursive = TRUE, showWarnings = FALSE)
write.csv(out_table, out_csv, row.names = FALSE)

# Export B x 4 bootstrap parameter draws for Python joint CMIP6 ECS + Econometric SCC uncertainty
boot_draws_df <- as.data.frame(boot_res$draws)
colnames(boot_draws_df) <- param_names
boot_draws_path <- file.path(dirname(resid_path), "pice_boot_draws.csv")
write.csv(boot_draws_df, boot_draws_path, row.names = FALSE)

cat("\n=== PICE-IV-DML Spatiotemporal Conley HAC & Boundary Bootstrap Inference ===\n")
print(out_table, digits = 4)
cat(sprintf("[03_conley_inference.R] Written -> %s and %s\n", out_csv, boot_draws_path))
