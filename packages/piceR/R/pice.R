# packages/piceR/R/pice.R
# CRAN-ready R companion package for Physics-Informed Causal Econometrics (PICE 2.0)

haversine_dist_km <- function(lon, lat) {
  r_earth <- 6371.0
  lon_r <- lon * pi / 180.0
  lat_r <- lat * pi / 180.0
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
      g_pen <- pice_physics_penalty_and_grad(b, w_star, alpha_conv)$grad
      g_mse + lambda_phys * g_pen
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
      g_pen <- pice_physics_penalty_and_grad(b, w_star, alpha_conv)$grad
      g_gmm + lambda_phys * g_pen
    }
  }

  if (pice_physics_penalty(beta_unc, w_star, alpha_conv) <= 1e-10) {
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

  reg_unique <- sort(unique(data$region))
  first_idx <- match(reg_unique, data$region)
  dist_km <- haversine_dist_km(data$lon[first_idx], data$lat[first_idx])
  W_spatial <- matrix(pmax(0.0, 1.0 - dist_km / dist_cutoff_km), nrow = nrow(dist_km), ncol = ncol(dist_km))

  reg_idx <- match(data$region, reg_unique)
  times <- sort(unique(data$time))
  time_indices <- lapply(times, function(tval) which(data$time == tval))
  names(time_indices) <- as.character(times)

  meat <- matrix(0.0, nrow = k, ncol = k)
  for (lag in 0:max_lag) {
    w_time <- 1.0 - lag / (max_lag + 1.0)
    for (t_curr in times) {
      key_prev <- as.character(t_curr - lag)
      if (is.null(time_indices[[key_prev]])) next
      idx_curr <- time_indices[[as.character(t_curr)]]
      idx_prev <- time_indices[[key_prev]]
      S_curr <- scores[idx_curr, , drop = FALSE]
      S_prev <- scores[idx_prev, , drop = FALSE]
      W_sub <- W_spatial[reg_idx[idx_curr], reg_idx[idx_prev], drop = FALSE]
      cov_lag <- crossprod(S_curr, W_sub %*% S_prev)
      meat <- if (lag == 0) meat + cov_lag else meat + w_time * (cov_lag + t(cov_lag))
    }
  }
  meat <- meat / n_obs
  vcov_st <- (bread %*% meat %*% t(bread)) / n_obs
  list(se = sqrt(pmax(diag(vcov_st), 0.0)), vcov = vcov_st)
}

pice_block_bootstrap <- function(data, beta_hat, w_star = 1.8, lambda_phys = 2.5, alpha_conv = 1.0, n_boot = 200, seed = 42) {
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
  reg_idx <- match(data$region, reg_unique)

  set.seed(seed)
  boot_mat <- matrix(NA_real_, nrow = n_boot, ncol = k)
  for (b in seq_len(n_boot)) {
    signs <- sample(c(-1.0, 1.0), size = length(reg_unique), replace = TRUE)
    y_boot <- y_fitted + u_hat * signs[reg_idx]
    b_unc_b <- as.vector(qr.solve(crossprod(Z_mat, D_mat), crossprod(Z_mat, y_boot)))
    if (lambda_phys <= 0.0 || pice_physics_penalty(b_unc_b, w_star, alpha_conv) <= 1e-10) {
      boot_mat[b, ] <- b_unc_b
    } else {
      ZD_b <- crossprod(Z_mat, D_mat)
      obj_b <- function(par) {
        resid <- y_boot - as.vector(D_mat %*% par)
        g_vec <- as.vector(crossprod(Z_mat, resid)) / n_obs
        as.numeric(crossprod(g_vec, ZZ_inv %*% g_vec)) + lambda_phys * pice_physics_penalty(par, w_star, alpha_conv)
      }
      grad_b <- function(par) {
        resid <- y_boot - as.vector(D_mat %*% par)
        g_vec <- as.vector(crossprod(Z_mat, resid)) / n_obs
        g_gmm <- -2.0 * as.vector(crossprod(ZD_b, ZZ_inv %*% g_vec)) / n_obs
        g_gmm + lambda_phys * pice_physics_penalty_and_grad(par, w_star, alpha_conv)$grad
      }
      boot_mat[b, ] <- optim(par = b_unc_b, fn = obj_b, gr = grad_b, method = "BFGS",
                             control = list(reltol = 1e-12, maxit = 500))$par
    }
  }
  list(
    boot_se = apply(boot_mat, 2, sd),
    ci_low = apply(boot_mat, 2, quantile, probs = 0.025, names = FALSE),
    ci_high = apply(boot_mat, 2, quantile, probs = 0.975, names = FALSE),
    draws = boot_mat
  )
}

.twoway_demean <- function(mat, regions, times, tol = 1e-10, max_iter = 150) {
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
  max_lag = 5,
  n_boot = 100
) {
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
  y_dm <- .twoway_demean(y, reg, tim)
  D_dm <- .twoway_demean(D_raw, reg, tim)
  Z_dm <- if (!is.null(Z_raw)) .twoway_demean(Z_raw, reg, tim) else NULL

  if (!is.null(x_cols) && length(x_cols) > 0) {
    X_dm <- .twoway_demean(as.matrix(data[, x_cols, drop = FALSE]), reg, tim)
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
  param_names <- c("W", "W_x_A", "Hinge2", "Hinge2_x_A")
  names(sol$beta_hat) <- param_names
  names(sol$beta_unc) <- param_names

  resid_df <- data.frame(
    region = reg, time = tim,
    lat = if ("lat" %in% names(data)) as.numeric(data$lat) else 0.0,
    lon = if ("lon" %in% names(data)) as.numeric(data$lon) else 0.0,
    y_res = y_res,
    d_res_0 = D_res[, 1], d_res_1 = D_res[, 2], d_res_2 = D_res[, 3], d_res_3 = D_res[, 4]
  )
  Z_use <- if (is.null(Z_res)) D_res else Z_res
  resid_df$z_res_0 <- Z_use[, 1]; resid_df$z_res_1 <- Z_use[, 2]
  resid_df$z_res_2 <- Z_use[, 3]; resid_df$z_res_3 <- Z_use[, 4]

  conley <- conley_st_hac(resid_df, sol$beta_hat, dist_cutoff_km = dist_cutoff_km, max_lag = max_lag)
  boot <- if (n_boot > 0) pice_block_bootstrap(resid_df, sol$beta_hat, w_star, lambda_phys, alpha_conv, n_boot = n_boot) else NULL

  obj <- list(
    coefficients = sol$beta_hat,
    beta_unc = sol$beta_unc,
    se_conley = conley$se,
    vcov_conley = conley$vcov,
    boot = boot,
    constraint_active = sol$active,
    w_star = w_star,
    lambda_phys = lambda_phys,
    nobs = nrow(data),
    w_col = w_col,
    a_col = a_col,
    a_median = median(a, na.rm = TRUE)
  )
  class(obj) <- "pice_fit"
  obj
}

print.pice_fit <- function(x, ...) {
  cat(sprintf("PICE 2.0 Fit (N = %d, W* = %.3f, lambda = %.2f, active = %s)\n",
              x$nobs, x$w_star, x$lambda_phys, x$constraint_active))
  print(round(x$coefficients, 4))
  invisible(x)
}

summary.pice_fit <- function(object, ...) {
  tval <- object$coefficients / object$se_conley
  pval <- 2 * (1 - pnorm(abs(tval)))
  tab <- data.frame(
    Estimate = object$coefficients,
    Conley_SE = object$se_conley,
    t_value = tval,
    p_value = pval
  )
  if (!is.null(object$boot)) {
    tab$Boot_CI_Low <- object$boot$ci_low
    tab$Boot_CI_High <- object$boot$ci_high
  }
  cat("=== PICE 2.0 Summary ===\n")
  print(round(tab, 4))
  invisible(tab)
}

predict.pice_fit <- function(object, newdata, type = c("damage", "marginal"), ...) {
  type <- match.arg(type)
  w <- as.numeric(newdata[[object$w_col]])
  a <- if (object$a_col %in% names(newdata)) as.numeric(newdata[[object$a_col]]) else rep(object$a_median, length(w))
  b <- object$coefficients
  if (type == "damage") {
    h2 <- pmax(0.0, w - object$w_star)^2
    return(b[1] * w + b[2] * w * a + b[3] * h2 + b[4] * h2 * a)
  }
  h1 <- pmax(0.0, w - object$w_star)
  (b[1] + b[2] * a) + 2.0 * (b[3] + b[4] * a) * h1
}

confint.pice_fit <- function(object, parm, level = 0.95, method = c("bootstrap", "conley"), ...) {
  method <- match.arg(method)
  if (method == "bootstrap" && !is.null(object$boot)) {
    mat <- cbind(object$boot$ci_low, object$boot$ci_high)
  } else {
    z <- qnorm(1 - (1 - level) / 2)
    mat <- cbind(object$coefficients - z * object$se_conley, object$coefficients + z * object$se_conley)
  }
  rownames(mat) <- names(object$coefficients)
  colnames(mat) <- c("2.5 %", "97.5 %")
  mat
}

plot.pice_fit <- function(x, w_range = c(0, 4.2), ...) {
  w_grid <- seq(w_range[1], w_range[2], length.out = 150)
  nd <- data.frame(W = w_grid, A = rep(x$a_median, length(w_grid)))
  names(nd) <- c(x$w_col, x$a_col)
  dmg <- predict(x, newdata = nd, type = "damage")
  plot(w_grid, dmg, type = "l", lwd = 2.5, col = "#0284c7",
       xlab = "Climate Anomaly (W)", ylab = "Causal Damage",
       main = sprintf("PICE 2.0 Damage Curve (W* = %.2f)", x$w_star), ...)
  abline(v = x$w_star, lty = 2, col = "gray40")
}
