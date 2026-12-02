# src/r/pice_r_pkg.R
# PICE 2.0 R Companion Package:
#   - haversine_dist_km(): Pure base-R vectorized great-circle distance matrix
#   - conley_st_hac(): Exact Spatial Bartlett x Newey-West Temporal HAC covariance
#   - pice_physics_penalty() & pice_solve_gmm(): Physics-constrained IV-GMM solver
#   - pice_block_bootstrap(): Boundary-valid Rademacher cluster wild bootstrap
#   - pice_fit(): User-facing R API mirroring Python (PICEEstimator) and Stata (pice.ado)

haversine_dist_km <- function(lon, lat) {
  r_earth <- 6371.0
  lon_r <- lon * pi / 180.0
  lat_r <- lat * pi / 180.0
  n <- length(lat_r)
  dlat <- outer(lat_r, lat_r, "-")
  dlon <- outer(lon_r, lon_r, "-")
  cos_lat <- outer(cos(lat_r), cos(lat_r), "*")
  a <- sin(dlat / 2.0)^2 + cos_lat * (sin(dlon / 2.0)^2)
  a <- pmin(pmax(a, 0.0), 1.0)
  2.0 * r_earth * asin(sqrt(a))
}

pice_physics_penalty_and_grad <- function(beta, w_star = 1.8, alpha_conv = 1.0, w_max = 4.5) {
  w_grid <- seq(w_star + 0.05, w_max, length.out = 18)
  a_grid <- seq(0.05, 0.95, length.out = 7)
  grid <- expand.grid(w = w_grid, a = a_grid)
  ww <- grid$w
  aa <- grid$a
  dw <- ww - w_star
  d_dw <- (beta[1] + beta[2] * aa) + 2.0 * (beta[3] + beta[4] * aa) * dw
  d2_dw2 <- 2.0 * (beta[3] + beta[4] * aa)
  p1 <- pmax(0.0, d_dw)
  p2 <- pmax(0.0, d2_dw2)
  val <- mean(p1^2) + alpha_conv * mean(p2^2)
  g1 <- 2.0 * c(mean(p1), mean(p1 * aa), mean(p1 * 2.0 * dw), mean(p1 * 2.0 * aa * dw))
  g2 <- 2.0 * c(0.0, 0.0, mean(2.0 * p2), mean(2.0 * aa * p2))
  list(val = val, grad = g1 + alpha_conv * g2)
}

pice_physics_penalty <- function(beta, w_star = 1.8, alpha_conv = 1.0, w_max = 4.5) {
  pice_physics_penalty_and_grad(beta, w_star, alpha_conv, w_max)$val
}

pice_solve_gmm <- function(y_res, D_mat, Z_mat = NULL, w_star = 1.8, lambda_phys = 2.5, alpha_conv = 1.0) {
  n_obs <- length(y_res)
  if (is.null(Z_mat)) {
    beta_unc <- as.vector(qr.solve(D_mat, y_res))
    if (lambda_phys <= 0.0) {
      return(list(beta_hat = beta_unc, beta_unc = beta_unc, active = FALSE))
    }
    obj_fn <- function(b) {
      mean((y_res - as.vector(D_mat %*% b))^2) + lambda_phys * pice_physics_penalty(b, w_star, alpha_conv)
    }
    grad_fn <- function(b) {
      resid <- y_res - as.vector(D_mat %*% b)
      g_mse <- -2.0 * as.vector(crossprod(D_mat, resid)) / n_obs
      g_mse + lambda_phys * pice_physics_penalty_and_grad(b, w_star, alpha_conv)$grad
    }
  } else {
    ZD <- crossprod(Z_mat, D_mat)
    Zy <- crossprod(Z_mat, y_res)
    beta_unc <- as.vector(qr.solve(ZD, Zy))
    if (lambda_phys <= 0.0) {
      return(list(beta_hat = beta_unc, beta_unc = beta_unc, active = FALSE))
    }
    ZZ_inv <- solve(crossprod(Z_mat) / n_obs + diag(1e-10, ncol(Z_mat)))
    obj_fn <- function(b) {
      resid <- y_res - as.vector(D_mat %*% b)
      g_vec <- as.vector(crossprod(Z_mat, resid)) / n_obs
      as.numeric(crossprod(g_vec, ZZ_inv %*% g_vec)) + lambda_phys * pice_physics_penalty(b, w_star, alpha_conv)
    }
    grad_fn <- function(b) {
      resid <- y_res - as.vector(D_mat %*% b)
      g_vec <- as.vector(crossprod(Z_mat, resid)) / n_obs
      g_gmm <- -2.0 * as.vector(crossprod(ZD, ZZ_inv %*% g_vec)) / n_obs
      g_gmm + lambda_phys * pice_physics_penalty_and_grad(b, w_star, alpha_conv)$grad
    }
  }

  pen0 <- pice_physics_penalty(beta_unc, w_star, alpha_conv)
  if (pen0 <= 1e-10) {
    return(list(beta_hat = beta_unc, beta_unc = beta_unc, active = FALSE))
  }
  opt <- optim(par = beta_unc, fn = obj_fn, gr = grad_fn, method = "BFGS",
               control = list(reltol = 1e-12, maxit = 500))
  list(beta_hat = opt$par, beta_unc = beta_unc, active = TRUE)
}

conley_st_hac <- function(data, beta_hat, dist_cutoff_km = 500, max_lag = 5) {
  d_cols <- c("d_res_0", "d_res_1", "d_res_2", "d_res_3")
  z_cols <- c("z_res_0", "z_res_1", "z_res_2", "z_res_3")
  D_mat <- as.matrix(data[, d_cols])
  Z_mat <- as.matrix(data[, z_cols])
  y_vec <- as.numeric(data$y_res)
  n_obs <- nrow(data)
  k <- ncol(D_mat)

  u_hat <- as.vector(y_vec - D_mat %*% beta_hat)
  scores <- Z_mat * u_hat

  J <- crossprod(Z_mat, D_mat) / n_obs
  W_gmm <- solve(crossprod(Z_mat) / n_obs + diag(1e-10, k))
  bread <- solve(t(J) %*% W_gmm %*% J + diag(1e-10, k)) %*% t(J) %*% W_gmm

  # Region-level spatial Bartlett kernel
  reg_unique <- sort(unique(data$region))
  first_idx <- match(reg_unique, data$region)
  reg_lon <- data$lon[first_idx]
  reg_lat <- data$lat[first_idx]
  dist_km <- haversine_dist_km(reg_lon, reg_lat)
  W_spatial <- matrix(
    pmax(0.0, 1.0 - dist_km / dist_cutoff_km),
    nrow = nrow(dist_km),
    ncol = ncol(dist_km)
  )

  reg_idx <- match(data$region, reg_unique)
  times <- sort(unique(data$time))
  time_indices <- lapply(times, function(tval) which(data$time == tval))
  names(time_indices) <- as.character(times)

  meat <- matrix(0.0, nrow = k, ncol = k)
  for (lag in 0:max_lag) {
    w_time <- 1.0 - lag / (max_lag + 1.0)
    for (t_curr in times) {
      t_prev <- t_curr - lag
      key_prev <- as.character(t_prev)
      if (is.null(time_indices[[key_prev]])) next

      idx_curr <- time_indices[[as.character(t_curr)]]
      idx_prev <- time_indices[[key_prev]]

      S_curr <- scores[idx_curr, , drop = FALSE]
      S_prev <- scores[idx_prev, , drop = FALSE]
      W_sub <- W_spatial[reg_idx[idx_curr], reg_idx[idx_prev], drop = FALSE]

      cov_lag <- crossprod(S_curr, W_sub %*% S_prev)
      if (lag == 0) {
        meat <- meat + cov_lag
      } else {
        meat <- meat + w_time * (cov_lag + t(cov_lag))
      }
    }
  }
  meat <- meat / n_obs

  vcov_st <- (bread %*% meat %*% t(bread)) / n_obs
  se_st <- sqrt(pmax(diag(vcov_st), 0.0))

  list(se = se_st, vcov = vcov_st)
}

pice_block_bootstrap <- function(
  data,
  beta_hat,
  w_star = 1.8,
  lambda_phys = 2.5,
  alpha_conv = 1.0,
  n_boot = 250,
  seed = 42
) {
  # Boundary-valid spatial-cluster Rademacher wild multiplier bootstrap:
  # Re-solves the inequality-constrained PICE-IV-GMM objective on each draw so
  # 95% confidence intervals remain valid even when physics constraints bind.
  d_cols <- c("d_res_0", "d_res_1", "d_res_2", "d_res_3")
  z_cols <- c("z_res_0", "z_res_1", "z_res_2", "z_res_3")
  D_mat <- as.matrix(data[, d_cols])
  Z_mat <- as.matrix(data[, z_cols])
  y_vec <- as.numeric(data$y_res)
  n_obs <- length(y_vec)
  k <- ncol(D_mat)

  u_hat <- as.vector(y_vec - D_mat %*% beta_hat)
  y_fitted <- as.vector(D_mat %*% beta_hat)
  ZZ_inv <- solve(crossprod(Z_mat) / n_obs + diag(1e-10, k))

  reg_unique <- sort(unique(data$region))
  n_reg <- length(reg_unique)
  reg_idx <- match(data$region, reg_unique)

  set.seed(seed)
  boot_mat <- matrix(NA_real_, nrow = n_boot, ncol = k)

  for (b in seq_len(n_boot)) {
    signs <- sample(c(-1.0, 1.0), size = n_reg, replace = TRUE)
    y_boot <- y_fitted + u_hat * signs[reg_idx]

    ZD <- crossprod(Z_mat, D_mat)
    Zy_b <- crossprod(Z_mat, y_boot)
    b_unc_b <- as.vector(qr.solve(ZD, Zy_b))

    if (lambda_phys <= 0.0 || pice_physics_penalty(b_unc_b, w_star, alpha_conv) <= 1e-10) {
      boot_mat[b, ] <- b_unc_b
    } else {
      obj_b <- function(par) {
        resid <- y_boot - as.vector(D_mat %*% par)
        g_vec <- as.vector(crossprod(Z_mat, resid)) / n_obs
        as.numeric(crossprod(g_vec, ZZ_inv %*% g_vec)) +
          lambda_phys * pice_physics_penalty(par, w_star, alpha_conv)
      }
      grad_b <- function(par) {
        resid <- y_boot - as.vector(D_mat %*% par)
        g_vec <- as.vector(crossprod(Z_mat, resid)) / n_obs
        g_gmm <- -2.0 * as.vector(crossprod(ZD, ZZ_inv %*% g_vec)) / n_obs
        g_gmm + lambda_phys * pice_physics_penalty_and_grad(par, w_star, alpha_conv)$grad
      }
      opt_b <- optim(par = b_unc_b, fn = obj_b, gr = grad_b, method = "BFGS",
                     control = list(reltol = 1e-12, maxit = 500))
      boot_mat[b, ] <- opt_b$par
    }
  }

  ci_low <- apply(boot_mat, 2, quantile, probs = 0.025, names = FALSE)
  ci_high <- apply(boot_mat, 2, quantile, probs = 0.975, names = FALSE)
  boot_se <- apply(boot_mat, 2, sd)
  list(boot_se = boot_se, ci_low = ci_low, ci_high = ci_high, draws = boot_mat)
}

twoway_demean_r <- function(mat, regions, times, tol = 1e-10, max_iter = 150) {
  M <- as.matrix(mat)
  r_fac <- as.factor(regions)
  t_fac <- as.factor(times)
  for (it in seq_len(max_iter)) {
    prev <- M
    for (j in seq_len(ncol(M))) {
      r_means <- tapply(M[, j], r_fac, mean)
      M[, j] <- M[, j] - as.numeric(r_means[r_fac])
      t_means <- tapply(M[, j], t_fac, mean)
      M[, j] <- M[, j] - as.numeric(t_means[t_fac])
    }
    if (max(abs(M - prev)) < tol) break
  }
  M
}

pice_fit <- function(
  data,
  y_col = "Y",
  w_col = "W",
  a_col = "A",
  iv_col = "iv_shift_share",
  mu_col = "mu_clim",
  x_cols = NULL,
  id_col = "region",
  time_col = "time",
  w_star = 1.8,
  lambda_phys = 2.5,
  alpha_conv = 1.0,
  dist_cutoff_km = 500,
  max_lag = 5
) {
  # User-facing R companion API for PICE 2.0
  y <- as.numeric(data[[y_col]])
  w <- as.numeric(data[[w_col]])
  a <- as.numeric(data[[a_col]])
  mu <- if (!is.null(mu_col) && mu_col %in% names(data)) as.numeric(data[[mu_col]]) else rep(0.0, length(w))
  hinge <- pmax(0.0, w - w_star)^2
  D_raw <- cbind(w, w * a, hinge, hinge * a)

  if (!is.null(iv_col) && iv_col %in% names(data)) {
    iv_raw <- as.numeric(data[[iv_col]])
    h_iv <- pmax(0.0, mu + iv_raw - w_star)^2
    Z_raw <- cbind(iv_raw, iv_raw * a, h_iv, h_iv * a)
  } else {
    Z_raw <- NULL
  }

  reg <- data[[id_col]]
  tim <- data[[time_col]]
  y_dm <- twoway_demean_r(y, reg, tim)
  D_dm <- twoway_demean_r(D_raw, reg, tim)
  Z_dm <- if (!is.null(Z_raw)) twoway_demean_r(Z_raw, reg, tim) else NULL

  if (!is.null(x_cols) && length(x_cols) > 0) {
    X_dm <- twoway_demean_r(as.matrix(data[, x_cols, drop = FALSE]), reg, tim)
    Q_proj <- function(M) M - X_dm %*% qr.solve(crossprod(X_dm) + diag(1e-8, ncol(X_dm)), crossprod(X_dm, M))
    y_res <- as.vector(Q_proj(y_dm))
    D_res <- Q_proj(D_dm)
    Z_res <- if (!is.null(Z_dm)) Q_proj(Z_dm) else NULL
  } else {
    y_res <- as.vector(y_dm)
    D_res <- D_dm
    Z_res <- Z_dm
  }

  sol <- pice_solve_gmm(y_res, D_res, Z_res, w_star = w_star, lambda_phys = lambda_phys, alpha_conv = alpha_conv)
  list(
    beta_hat = sol$beta_hat,
    beta_unc = sol$beta_unc,
    constraint_active = sol$active,
    w_star = w_star,
    y_res = y_res,
    D_res = D_res,
    Z_res = Z_res
  )
}
