# packages/piceR/tests/test_piceR.R
# Verifies piceR S3 methods, Conley HAC SEs, and Rademacher bootstrap end-to-end.

pkg_file <- if (file.exists("packages/piceR/R/pice.R")) "packages/piceR/R/pice.R" else "../R/pice.R"
source(pkg_file)

panel_csv <- if (file.exists("data/interim/pice_panel.csv")) "data/interim/pice_panel.csv" else "../../data/interim/pice_panel.csv"
stopifnot(file.exists(panel_csv))

df <- read.csv(panel_csv)
train_df <- df[df$is_train == 1, ]
ood_df <- df[df$is_train == 0, ]

fit <- pice_fit(
  train_df,
  x_cols = paste0("X", 0:7),
  w_star = 1.8,
  lambda_phys = 2.5,
  n_boot = 40
)

print(fit)
tab <- summary(fit)
stopifnot(nrow(tab) == 4)
stopifnot(all(is.finite(fit$coefficients)))
stopifnot(all(is.finite(fit$se_conley)))

dmg_ood <- predict(fit, newdata = ood_df, type = "damage")
me_ood <- predict(fit, newdata = ood_df, type = "marginal")
stopifnot(length(dmg_ood) == nrow(ood_df))
stopifnot(all(me_ood[ood_df$W > 1.85] <= 1e-4))

ci_boot <- confint(fit, method = "bootstrap")
ci_conley <- confint(fit, method = "conley")
stopifnot(all(ci_boot[, 1] <= ci_boot[, 2]))
stopifnot(all(ci_conley[, 1] <= ci_conley[, 2]))

tmp_png <- tempfile(fileext = ".png")
png(tmp_png)
plot(fit)
dev.off()
stopifnot(file.exists(tmp_png))
unlink(tmp_png)

cat("ALL piceR TESTS PASSED!\n")
