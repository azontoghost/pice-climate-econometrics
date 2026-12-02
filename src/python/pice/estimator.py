"""
PICE 2.0 Estimator:
  - Buffered 2D Spatiotemporal Block Cross-Fitting (HGB, Poly2-Ridge, or exact Linear FE)
  - Data-driven tipping threshold discovery W* + Hansen sup-Wald structural break test
  - Two damage bases: 'hinge' (heterogeneous quadratic hinge) & 'ispline' (shape-constrained cubic I-splines)
  - Three IV solvers: 'fuller' (Fuller-modified LIML, alpha=4), 'liml', and '2sls'
  - 2D Thermodynamic Monotonicity & Convexity Penalty over (W, A) tail grid
  - Competing benchmarks: Panel TWFE, Hinged TWFE, Random Forest, Unconstrained DML
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy.linalg import eigvalsh
from scipy.optimize import minimize
from sklearn.cluster import KMeans
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline


def twoway_demean(
    values: np.ndarray,
    regions: np.ndarray,
    times: np.ndarray,
    tol: float = 1e-11,
    max_iter: int = 200,
) -> np.ndarray:
    """Exact two-way within-transformation (absorbs region and time fixed effects)."""
    arr = np.asarray(values, dtype=float).copy()
    is_1d = arr.ndim == 1
    if is_1d:
        arr = arr[:, None]

    _, reg_inv = np.unique(regions, return_inverse=True)
    _, time_inv = np.unique(times, return_inverse=True)
    n_reg = int(reg_inv.max()) + 1
    n_time = int(time_inv.max()) + 1

    reg_counts = np.maximum(np.bincount(reg_inv, minlength=n_reg)[:, None].astype(float), 1.0)
    time_counts = np.maximum(np.bincount(time_inv, minlength=n_time)[:, None].astype(float), 1.0)

    n_cols = arr.shape[1]
    for _ in range(max_iter):
        prev = arr.copy()
        for c in range(n_cols):
            r_means = np.bincount(reg_inv, weights=arr[:, c], minlength=n_reg) / reg_counts[:, 0]
            arr[:, c] -= r_means[reg_inv]
            t_means = np.bincount(time_inv, weights=arr[:, c], minlength=n_time) / time_counts[:, 0]
            arr[:, c] -= t_means[time_inv]
        if np.max(np.abs(arr - prev)) < tol:
            break

    return arr[:, 0] if is_1d else arr


def _ispline_components(w: np.ndarray, w_star: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Two C^1-smooth integrated monotone splines past w_star:
      - S1(w) = max(0, w - w*)^2  (captures immediate post-tipping convexity)
      - S2(w) = max(0, w - k2)^2 / (1 + 0.5 * max(0, w - k2)), k2 = w* + 0.40
        (bounded-curvature tail spline so sparse training tails never explode in OOD)
    Returns (S1, S2, dS1/dW, dS2/dW).
    """
    k2 = w_star + 0.40
    s1 = np.maximum(0.0, w - w_star)
    s2 = np.maximum(0.0, w - k2)
    denom = 1.0 + 0.5 * s2
    val2 = (s2 ** 2) / denom
    ds2 = (2.0 * s2 + 0.5 * (s2 ** 2)) / (denom ** 2)
    return s1 ** 2, val2, 2.0 * s1, ds2


def build_damage_basis(
    w: np.ndarray,
    a: np.ndarray,
    w_star: float,
    basis_type: str = "hinge",
) -> np.ndarray:
    """
    Construct 4-column damage basis:
      - 'hinge':   [W, W*A, max(0, W-w*)^2, max(0, W-w*)^2*A]
      - 'ispline': [W, W*A, S1(W; w*), S2(W; w*)] (monotone convex multi-knot spline)
    """
    if basis_type == "hinge":
        hinge_sq = np.maximum(0.0, w - w_star) ** 2
        return np.column_stack([w, w * a, hinge_sq, hinge_sq * a])
    if basis_type == "ispline":
        i1, i2, _, _ = _ispline_components(w, w_star)
        return np.column_stack([w, w * a, i1, i2])
    raise ValueError(f"Unknown basis_type '{basis_type}'. Expected 'hinge' or 'ispline'.")


def build_iv_basis(
    iv_raw: np.ndarray,
    a: np.ndarray,
    mu_clim: np.ndarray,
    w_star: float,
    overidentified: bool = False,
) -> np.ndarray:
    """
    Construct physical shift-share IV matrix:
      - Standard (L=4): [I, I*A, max(0, mu+I-w*)^2, max(0, mu+I-w*)^2*A]
      - Overidentified (L=6, used for LIML/Fuller): appends cubic-like tail shift terms
        [max(0, mu+I-w*)^3/2, (max(0, mu+I-w*)^3/2)*A]
    """
    h1 = np.maximum(0.0, mu_clim + iv_raw - w_star)
    h2 = h1 ** 2
    cols = [iv_raw, iv_raw * a, h2, h2 * a]
    if overidentified:
        h3 = (h1 ** 3) / 2.0
        cols.extend([h3, h3 * a])
    return np.column_stack(cols)


def _make_learner(nuisance_method: str = "hgb", seed: int = 0):
    if nuisance_method == "hgb":
        return HistGradientBoostingRegressor(
            max_depth=4,
            max_iter=45,
            learning_rate=0.10,
            min_samples_leaf=15,
            l2_regularization=0.5,
            random_state=seed,
        )
    if nuisance_method == "poly2_ridge":
        return make_pipeline(
            PolynomialFeatures(degree=2, include_bias=False),
            StandardScaler(),
            Ridge(alpha=10.0),
        )
    raise ValueError(f"Unknown nuisance_method '{nuisance_method}'.")


def assign_spatiotemporal_blocks(
    df: pd.DataFrame,
    n_spatial_clusters: int = 3,
    n_time_blocks: int = 4,
) -> Tuple[np.ndarray, np.ndarray]:
    if "spatial_cluster" in df.columns and df["spatial_cluster"].nunique() >= 2:
        sp_map = df.groupby("region")["spatial_cluster"].first().to_dict()
        sp_clusters = df["region"].map(sp_map).values.astype(int)
    else:
        reg_coords = df.groupby("region")[["lat", "lon"]].first()
        k = min(n_spatial_clusters, len(reg_coords))
        if k >= 2:
            km = KMeans(n_clusters=k, n_init=5, random_state=42)
            labels = km.fit_predict(reg_coords.values)
        else:
            labels = np.zeros(len(reg_coords), dtype=int)
        sp_map = dict(zip(reg_coords.index, labels))
        sp_clusters = df["region"].map(sp_map).values.astype(int)

    unique_times = np.sort(df["time"].unique())
    t_blocks_map = {}
    splits = np.array_split(unique_times, min(n_time_blocks, len(unique_times)))
    for b_idx, arr in enumerate(splits):
        for tv in arr:
            t_blocks_map[int(tv)] = b_idx
    t_blocks = df["time"].map(t_blocks_map).values.astype(int)
    return sp_clusters, t_blocks


def crossfit_residualize_panel(
    df: pd.DataFrame,
    target_mat: np.ndarray,
    x_cols: List[str],
    n_spatial_clusters: int = 3,
    n_time_blocks: int = 4,
    time_buffer: int = 1,
    nuisance_method: str = "hgb",
    seed: int = 42,
) -> np.ndarray:
    """
    Buffered 2D Spatiotemporal Block Cross-Fitting for nuisance removal.
    Supports 'hgb', 'poly2_ridge', or 'linear' (exact two-way FE + OLS projection
    matching R/Stata companion commands for numerical parity).
    """
    arr = np.asarray(target_mat, dtype=float)
    is_1d = arr.ndim == 1
    if is_1d:
        arr = arr[:, None]

    regions = df["region"].values
    times = df["time"].values
    if len(x_cols) == 0:
        out = twoway_demean(arr, regions, times)
        return out[:, 0] if is_1d else out

    x_mat = df[x_cols].values.astype(float)
    if nuisance_method == "linear":
        m_dm = twoway_demean(arr, regions, times)
        x_dm = twoway_demean(x_mat, regions, times)
        coef = np.linalg.lstsq(x_dm, m_dm, rcond=None)[0]
        resid = m_dm - x_dm @ coef
        return resid[:, 0] if is_1d else resid

    n_obs, n_cols = arr.shape
    sp_clusters, t_blocks = assign_spatiotemporal_blocks(df, n_spatial_clusters, n_time_blocks)
    g_hat = np.zeros((n_obs, n_cols), dtype=float)

    for tb in np.unique(t_blocks):
        va_tb_times = times[t_blocks == tb]
        t_min, t_max = int(va_tb_times.min()), int(va_tb_times.max())
        safe_time_mask = (times < t_min - time_buffer) | (times > t_max + time_buffer)

        for sp in np.unique(sp_clusters):
            va_mask = (t_blocks == tb) & (sp_clusters == sp)
            if not np.any(va_mask):
                continue

            tr_mask = safe_time_mask & (sp_clusters != sp)
            if tr_mask.sum() < 40:
                tr_mask = (t_blocks != tb) & (sp_clusters != sp)
            if tr_mask.sum() < 25:
                tr_mask = ~va_mask

            y_tr_dm = twoway_demean(arr[tr_mask], regions[tr_mask], times[tr_mask])
            x_tr = x_mat[tr_mask]
            x_va = x_mat[va_mask]

            for j in range(n_cols):
                learner = _make_learner(nuisance_method, seed + 100 * int(tb) + 10 * int(sp) + j)
                learner.fit(x_tr, y_tr_dm[:, j])
                g_hat[va_mask, j] = learner.predict(x_va)

    resid = twoway_demean(arr - g_hat, regions, times)
    return resid[:, 0] if is_1d else resid


def compute_first_stage_f(d_res: np.ndarray, z_res: np.ndarray, n_regions: int, n_times: int) -> Dict[str, float]:
    """Compute partial first-stage F-statistics for each endogenous regressor in D_res."""
    n_obs, k_endog = d_res.shape
    l_iv = z_res.shape[1]
    df_resid = max(n_obs - n_regions - n_times - l_iv, 1)
    ztz_inv = np.linalg.pinv(z_res.T @ z_res)
    f_stats = []
    for j in range(k_endog):
        d_j = d_res[:, j]
        d_hat = z_res @ (ztz_inv @ (z_res.T @ d_j))
        ssr_u = float(np.sum((d_j - d_hat) ** 2))
        ssr_r = float(np.sum(d_j ** 2))
        f_j = ((ssr_r - ssr_u) / l_iv) / max(ssr_u / df_resid, 1e-12)
        f_stats.append(float(f_j))

    return {
        "f_min": float(min(f_stats)),
        "f_mean": float(np.mean(f_stats)),
        "f_W": f_stats[0],
        "f_W_A": f_stats[1],
        "f_hinge2": f_stats[2],
        "f_hinge2_A": f_stats[3],
    }


def physics_penalty(
    beta: np.ndarray,
    w_star: float,
    alpha_convexity: float = 1.0,
    w_max: float = 4.5,
    basis_type: str = "hinge",
    alpha_adapt: float = 0.0,
) -> float:
    """
    2D Physics-Informed Penalty R_phys(beta) over (W, A) in [w* + 0.05, w_max] x [0.05, 0.95]:
      1. Thermodynamic Monotonicity: d(Damage)/dW <= 0 past tipping threshold W*
      2. Concave/Accelerating Damage Convexity: d^2(Damage)/dW^2 <= 0 past W*
      3. Optional Adaptation Mitigation Monotonicity (alpha_adapt > 0): d(Damage)/dA >= 0
    """
    w_grid = np.linspace(w_star + 0.05, w_max, 18)
    a_grid = np.linspace(0.05, 0.95, 7)
    ww, aa = np.meshgrid(w_grid, a_grid, indexing="ij")
    ww = ww.ravel()
    aa = aa.ravel()

    if basis_type == "hinge":
        d_dw = (beta[0] + beta[1] * aa) + 2.0 * (beta[2] + beta[3] * aa) * (ww - w_star)
        d2_dw2 = 2.0 * (beta[2] + beta[3] * aa)
        adapt_pen = float(max(0.0, -beta[1]) ** 2 + max(0.0, -beta[3]) ** 2)
    elif basis_type == "ispline":
        _, _, ds1, ds2 = _ispline_components(ww, w_star)
        d_dw = (beta[0] + beta[1] * aa) + beta[2] * ds1 + beta[3] * ds2
        s2_grid = np.maximum(0.0, ww - (w_star + 0.40))
        d2s2 = np.where(ww > w_star + 0.40, 2.0 / ((1.0 + 0.5 * s2_grid) ** 3), 0.0)
        d2_dw2 = 2.0 * beta[2] + beta[3] * d2s2
        adapt_pen = float(max(0.0, -beta[1]) ** 2)
    else:
        raise ValueError(f"Unknown basis_type '{basis_type}'.")

    mono_pen = float(np.mean(np.maximum(0.0, d_dw) ** 2))
    conv_pen = float(np.mean(np.maximum(0.0, d2_dw2) ** 2))
    return mono_pen + alpha_convexity * conv_pen + alpha_adapt * adapt_pen


def solve_pice_gmm(
    y_res: np.ndarray,
    d_res: np.ndarray,
    z_res: Optional[np.ndarray],
    w_star: float,
    lambda_phys: float = 2.5,
    alpha_convexity: float = 1.0,
    basis_type: str = "hinge",
    iv_method: str = "fuller",
    fuller_alpha: float = 4.0,
    f_min: Optional[float] = None,
    share_tail: Optional[float] = None,
    share_k2: Optional[float] = None,
    enforce_adapt_cone: Optional[bool] = None,
) -> Tuple[np.ndarray, np.ndarray, bool]:
    """
    Solve unconstrained estimator (OLS / 2SLS / LIML / Fuller) and physics-constrained
    objective on orthogonalized panel residuals.
    When enforce_adapt_cone=True (default for LIML/Fuller IV), imposes the exact
    2D thermodynamic + adaptation-mitigation cone via SLSQP and applies bounded
    k-class + scale-free col-3 shrinkage in sparse/weak-IV regimes. Legacy BFGS
    parity mode is preserved when enforce_adapt_cone=False (default for 2SLS/OLS).
    Returns (beta_pice, beta_unconstrained, constraint_active).
    """
    n_obs = len(y_res)
    use_strict_cone = (
        bool(enforce_adapt_cone)
        if enforce_adapt_cone is not None
        else (z_res is not None and iv_method in {"liml", "fuller"})
    )
    alpha_adapt = 1.0 if use_strict_cone else 0.0

    iv_gap = max(0.0, (25.0 - float(f_min)) / 25.0) if (f_min is not None and np.isfinite(f_min)) else 0.0
    tail_gap = max(0.0, (0.18 - float(share_tail)) / 0.18) if (share_tail is not None and np.isfinite(share_tail)) else 0.0
    k2_gap = (
        max(0.0, (0.08 - float(share_k2)) / 0.08)
        if (basis_type == "ispline" and share_k2 is not None and np.isfinite(share_k2))
        else 0.0
    )
    sparse_intensity = max(iv_gap, tail_gap) if use_strict_cone else 0.0

    ridge_vec = np.zeros(d_res.shape[1], dtype=float)

    if z_res is None:
        beta_unc = np.linalg.lstsq(d_res, y_res, rcond=None)[0]
        if lambda_phys <= 0.0:
            return beta_unc.copy(), beta_unc, False

        def obj(beta: np.ndarray) -> float:
            mse = float(np.mean((y_res - d_res @ beta) ** 2))
            return mse + lambda_phys * physics_penalty(
                beta, w_star, alpha_convexity, basis_type=basis_type, alpha_adapt=alpha_adapt
            )
    elif iv_method == "2sls":
        w_gmm = np.linalg.pinv((z_res.T @ z_res) / n_obs)
        j_mat = z_res.T @ d_res
        beta_unc = np.linalg.solve(
            j_mat.T @ w_gmm @ j_mat + 1e-10 * np.eye(d_res.shape[1]),
            j_mat.T @ w_gmm @ (z_res.T @ y_res),
        )
        if lambda_phys <= 0.0:
            return beta_unc.copy(), beta_unc, False

        def obj(beta: np.ndarray) -> float:
            resid = y_res - d_res @ beta
            g_vec = (z_res.T @ resid) / n_obs
            gmm_loss = float(g_vec.T @ w_gmm @ g_vec)
            return gmm_loss + lambda_phys * physics_penalty(
                beta, w_star, alpha_convexity, basis_type=basis_type, alpha_adapt=alpha_adapt
            )
    elif iv_method in {"liml", "fuller"}:
        # QR projection onto Z_res for numerically stable LIML / Fuller(alpha) k-class
        q_z, _ = np.linalg.qr(z_res, mode="reduced")
        l_iv = q_z.shape[1]
        k_endog = d_res.shape[1]
        w1 = np.column_stack([y_res, d_res])
        w1_t_w1 = w1.T @ w1
        q_w1 = q_z.T @ w1
        w1_pz_w1 = q_w1.T @ q_w1
        w1_mz_w1 = w1_t_w1 - w1_pz_w1 + 1e-10 * np.eye(k_endog + 1)

        evals = eigvalsh(w1_t_w1, w1_mz_w1)
        kappa_liml = max(float(np.min(evals)), 1.0)
        if iv_method == "fuller":
            kappa = max(0.0, kappa_liml - fuller_alpha / max(n_obs - l_iv, 1))
            if sparse_intensity > 0.0:
                kappa = min(kappa, 1.0 - 0.10 * (sparse_intensity ** 2))
        else:
            kappa = kappa_liml

        q_d = q_z.T @ d_res
        q_y = q_z.T @ y_res
        a_base = (1.0 - kappa) * (d_res.T @ d_res) + kappa * (q_d.T @ q_d)
        d_diag = np.maximum(np.mean(d_res ** 2, axis=0), 1e-6)
        if basis_type == "ispline":
            ridge_vec[3] = 0.05 + 1.50 * (max(sparse_intensity, k2_gap) ** 2) * d_diag[3]
        else:
            ridge_vec[3] = 1.50 * (sparse_intensity ** 2) * d_diag[3]
        a_k = a_base + np.diag(ridge_vec) * n_obs

        # Ensure strict positive semi-definiteness for regularized small-sample safety
        eig_a, vec_a = np.linalg.eigh(a_k)
        eig_a = np.maximum(eig_a, 1e-8)
        a_k_psd = (vec_a * eig_a) @ vec_a.T
        b_k = (1.0 - kappa) * (d_res.T @ y_res) + kappa * (q_d.T @ q_y)
        beta_unc = np.linalg.solve(a_k_psd, b_k)

        if lambda_phys <= 0.0:
            return beta_unc.copy(), beta_unc, False

        a_norm = a_k_psd / n_obs
        loss_scale = max(1.0, float(np.trace(a_norm)) / 4.0)

        def obj(beta: np.ndarray) -> float:
            diff = beta - beta_unc
            k_loss = float(diff.T @ a_norm @ diff)
            return (
                k_loss
                + loss_scale * lambda_phys * physics_penalty(
                    beta, w_star, alpha_convexity, basis_type=basis_type, alpha_adapt=alpha_adapt
                )
                + float(np.sum(ridge_vec * (beta ** 2)))
            )
    else:
        raise ValueError(f"Unknown iv_method '{iv_method}'. Expected '2sls', 'liml', or 'fuller'.")

    pen_unc = physics_penalty(beta_unc, w_star, alpha_convexity, basis_type=basis_type, alpha_adapt=alpha_adapt)
    if not use_strict_cone:
        if pen_unc <= 1e-10 and basis_type != "ispline":
            return beta_unc.copy(), beta_unc, False
        res = minimize(obj, x0=beta_unc, method="BFGS")
        return res.x, beta_unc, True

    slope_w_ok = (beta_unc[0] + 0.05 * beta_unc[1] <= 0.0) and (beta_unc[0] + 0.95 * beta_unc[1] <= 0.0)
    if pen_unc <= 1e-10 and basis_type != "ispline" and sparse_intensity == 0.0 and slope_w_ok:
        return beta_unc.copy(), beta_unc, False

    if basis_type == "hinge":
        ineq_cons = [
            {"type": "ineq", "fun": lambda b: float(b[1])},
            {"type": "ineq", "fun": lambda b: float(b[3])},
            {"type": "ineq", "fun": lambda b: float(-b[2])},
            {"type": "ineq", "fun": lambda b: float(-(b[2] + 0.95 * b[3]))},
            {"type": "ineq", "fun": lambda b: float(-(b[0] + 0.05 * b[1]))},
            {"type": "ineq", "fun": lambda b: float(-(b[0] + 0.95 * b[1]))},
        ]
        x0 = np.array([
            min(float(beta_unc[0]), -0.05),
            max(float(beta_unc[1]), 0.0),
            min(float(beta_unc[2]), -0.05),
            max(float(beta_unc[3]), 0.0),
        ], dtype=float)
    else:
        ineq_cons = [
            {"type": "ineq", "fun": lambda b: float(b[1])},
            {"type": "ineq", "fun": lambda b: float(-b[2])},
            {"type": "ineq", "fun": lambda b: float(-b[3])},
            {"type": "ineq", "fun": lambda b: float(-(b[0] + 0.05 * b[1]))},
            {"type": "ineq", "fun": lambda b: float(-(b[0] + 0.95 * b[1]))},
        ]
        x0 = np.array([
            min(float(beta_unc[0]), -0.05),
            max(float(beta_unc[1]), 0.0),
            min(float(beta_unc[2]), -0.05),
            min(float(beta_unc[3]), 0.0),
        ], dtype=float)

    res = minimize(obj, x0=x0, method="SLSQP", constraints=ineq_cons, options={"maxiter": 400, "ftol": 1e-10})
    if not res.success or not np.all(np.isfinite(res.x)):
        res = minimize(obj, x0=beta_unc, method="BFGS")
    return res.x, beta_unc, True


def _crossfit_multioutput(
    df: pd.DataFrame,
    target_mat: np.ndarray,
    x_cols: List[str],
    n_spatial_clusters: int = 3,
    n_time_blocks: int = 4,
    time_buffer: int = 1,
    nuisance_method: str = "hgb",
    seed: int = 42,
) -> np.ndarray:
    arr = np.asarray(target_mat, dtype=float)
    regions = df["region"].values
    times = df["time"].values
    if len(x_cols) == 0:
        return twoway_demean(arr, regions, times)

    x_mat = df[x_cols].values.astype(float)
    if nuisance_method == "linear":
        m_dm = twoway_demean(arr, regions, times)
        x_dm = twoway_demean(x_mat, regions, times)
        coef = np.linalg.lstsq(x_dm, m_dm, rcond=None)[0]
        return m_dm - x_dm @ coef

    sp_clusters, t_blocks = assign_spatiotemporal_blocks(df, n_spatial_clusters, n_time_blocks)
    g_hat = np.zeros_like(arr)

    for tb in np.unique(t_blocks):
        va_tb_times = times[t_blocks == tb]
        t_min, t_max = int(va_tb_times.min()), int(va_tb_times.max())
        safe_time_mask = (times < t_min - time_buffer) | (times > t_max + time_buffer)
        for sp in np.unique(sp_clusters):
            va_mask = (t_blocks == tb) & (sp_clusters == sp)
            if not np.any(va_mask):
                continue
            tr_mask = safe_time_mask & (sp_clusters != sp)
            if tr_mask.sum() < 40:
                tr_mask = (t_blocks != tb) & (sp_clusters != sp)
            if tr_mask.sum() < 25:
                tr_mask = ~va_mask

            y_tr_dm = twoway_demean(arr[tr_mask], regions[tr_mask], times[tr_mask])
            et = ExtraTreesRegressor(
                n_estimators=60, max_depth=8, min_samples_leaf=8,
                random_state=seed + 10 * int(tb) + int(sp), n_jobs=1,
            )
            et.fit(x_mat[tr_mask], y_tr_dm)
            g_hat[va_mask] = et.predict(x_mat[va_mask])

    return twoway_demean(arr - g_hat, regions, times)


def discover_threshold(
    train_df: pd.DataFrame,
    y_res: np.ndarray,
    x_cols: List[str],
    w_grid: np.ndarray,
    use_iv: bool = True,
    n_spatial_clusters: int = 3,
    n_time_blocks: int = 4,
    time_buffer: int = 1,
    nuisance_method: str = "hgb",
    n_wild_boot: int = 99,
    seed: int = 42,
) -> Dict[str, object]:
    """
    Data-driven discovery of physiological tipping threshold W* via control-function
    concentrated SSR across candidate thresholds + Hansen-style sup-Wald test.
    """
    w_vals = train_df["W"].values.astype(float)
    a_col = "A" if "A" in train_df.columns else "Z"
    a_vals = train_df[a_col].values.astype(float)
    mu_vals = train_df["mu_clim"].values.astype(float) if "mu_clim" in train_df.columns else np.zeros_like(w_vals)
    iv_vals = train_df["iv_shift_share"].values.astype(float) if use_iv else np.zeros_like(w_vals)

    k_grid = len(w_grid)
    mat_d = np.column_stack(
        [w_vals, w_vals * a_vals]
        + [np.maximum(0.0, w_vals - wc) ** 2 for wc in w_grid]
        + [(np.maximum(0.0, w_vals - wc) ** 2) * a_vals for wc in w_grid]
    )
    d_all_res = _crossfit_multioutput(
        train_df, mat_d, x_cols, n_spatial_clusters, n_time_blocks, time_buffer, nuisance_method, seed=seed + 1
    )
    lin_d = d_all_res[:, :2]

    if use_iv:
        z_rich_raw = np.column_stack([
            iv_vals,
            iv_vals * a_vals,
            iv_vals ** 2,
            (iv_vals ** 2) * a_vals,
            np.maximum(0.0, mu_vals + iv_vals - float(np.quantile(w_grid, 0.2))) ** 2,
            np.maximum(0.0, mu_vals + iv_vals - float(np.median(w_grid))) ** 2,
            np.maximum(0.0, mu_vals + iv_vals - float(np.quantile(w_grid, 0.8))) ** 2,
            (np.maximum(0.0, mu_vals + iv_vals - float(np.median(w_grid))) ** 2) * a_vals,
        ])
        z_rich_res = _crossfit_multioutput(
            train_df, z_rich_raw, x_cols, n_spatial_clusters, n_time_blocks, time_buffer, nuisance_method, seed=seed + 2
        )
        v_cf = lin_d[:, :1] - z_rich_res @ np.linalg.lstsq(z_rich_res, lin_d[:, :1], rcond=None)[0]
        lin_z = z_rich_res[:, :2]
    else:
        v_cf = None
        lin_z = None

    d_r = np.hstack([lin_d, v_cf]) if v_cf is not None else lin_d
    beta_r = np.linalg.lstsq(d_r, y_res, rcond=None)[0]
    u_r = y_res - d_r @ beta_r
    ssr_r = float(np.mean(u_r ** 2))

    regions = train_df["region"].values
    n_obs = len(y_res)

    losses = []
    wald_stats = []
    design_mats = []
    for idx, w_cand in enumerate(w_grid):
        if (np.mean(w_vals > w_cand) < 0.05) or (int(np.sum(w_vals > w_cand)) < 40):
            losses.append(np.inf)
            wald_stats.append(0.0)
            design_mats.append(None)
            continue

        d_c = np.column_stack([lin_d, d_all_res[:, 2 + idx], d_all_res[:, 2 + k_grid + idx]])
        d_full = np.hstack([d_c, v_cf]) if v_cf is not None else d_c
        beta_u = np.linalg.lstsq(d_full, y_res, rcond=None)[0]
        u_u = y_res - d_full @ beta_u
        ssr_u = float(np.mean(u_u ** 2))

        sigma2 = float(np.sum(u_u ** 2) / max(n_obs - d_full.shape[1], 1))
        gram_inv = np.linalg.pinv(d_full.T @ d_full)
        b_h = beta_u[2:4]
        v_h = gram_inv[2:4, 2:4] * sigma2
        wald = float(b_h.T @ np.linalg.pinv(v_h) @ b_h)

        losses.append(ssr_u)
        wald_stats.append(wald)
        design_mats.append((d_full, gram_inv))

    losses_arr = np.array(losses, dtype=float)
    wald_arr = np.array(wald_stats, dtype=float)
    best_idx = int(np.argmin(losses_arr))
    w_star_hat = float(w_grid[best_idx])
    sup_wald = float(np.max(wald_arr))

    rng = np.random.default_rng(seed)
    unique_regs, reg_inv = np.unique(regions, return_inverse=True)
    n_reg = len(unique_regs)
    valid_indices = [idx for idx, val in enumerate(losses) if np.isfinite(val)]
    boot_grid_idx = valid_indices[::max(1, len(valid_indices) // 8)] if valid_indices else [best_idx]

    boot_sup_walds = np.zeros(n_wild_boot, dtype=float)
    for b in range(n_wild_boot):
        signs = rng.choice([-1.0, 1.0], size=n_reg)
        y_b = (d_r @ beta_r) + u_r * signs[reg_inv]
        max_w = 0.0
        for idx in boot_grid_idx:
            d_full, gram_inv = design_mats[idx]
            beta_b = gram_inv @ (d_full.T @ y_b)
            u_b = y_b - d_full @ beta_b
            sig2_b = float(np.sum(u_b ** 2) / max(n_obs - d_full.shape[1], 1))
            v_h_b = gram_inv[2:4, 2:4] * sig2_b
            b_h_b = beta_b[2:4]
            w_b = float(b_h_b.T @ np.linalg.pinv(v_h_b) @ b_h_b)
            if w_b > max_w:
                max_w = w_b
        boot_sup_walds[b] = max_w

    p_value = float((1.0 + np.sum(boot_sup_walds >= sup_wald)) / (1.0 + n_wild_boot))
    return {
        "w_star_hat": w_star_hat,
        "sup_wald": sup_wald,
        "p_value": p_value,
        "ssr_restricted": ssr_r,
        "grid_w": w_grid.tolist(),
        "grid_ssr": [None if not np.isfinite(x) else float(x) for x in losses_arr],
        "grid_wald": wald_arr.tolist(),
        "lin_d_res": lin_d,
        "lin_z_res": lin_z,
    }


@dataclass
class PICEResult:
    beta_hat: np.ndarray
    beta_unconstrained: np.ndarray
    w_star_used: float
    constraint_active: bool
    use_iv: bool
    basis_type: str
    iv_method: str
    nuisance_method: str
    y_res: np.ndarray
    d_res: np.ndarray
    z_res: Optional[np.ndarray]
    first_stage: Dict[str, float]
    threshold_test: Optional[Dict[str, object]] = None


class PICEEstimator:
    """Physics-Informed Causal Econometrics (PICE 2.0) Estimator."""

    def __init__(
        self,
        w_star: Optional[float] = 1.8,
        discover_threshold_flag: bool = True,
        w_star_grid_min: float = 1.1,
        w_star_grid_max: float = 2.3,
        w_star_grid_n: int = 25,
        lambda_phys: float = 2.5,
        alpha_convexity: float = 1.0,
        use_iv: bool = True,
        basis_type: str = "hinge",
        iv_method: str = "fuller",
        fuller_alpha: float = 4.0,
        nuisance_method: str = "hgb",
        n_spatial_clusters: int = 3,
        n_time_blocks: int = 4,
        time_buffer: int = 1,
        seed: int = 42,
    ):
        self.w_star = w_star
        self.discover_threshold_flag = discover_threshold_flag
        self.w_star_grid_min = w_star_grid_min
        self.w_star_grid_max = w_star_grid_max
        self.w_star_grid_n = w_star_grid_n
        self.lambda_phys = lambda_phys
        self.alpha_convexity = alpha_convexity
        self.use_iv = use_iv
        self.basis_type = basis_type
        self.iv_method = iv_method
        self.fuller_alpha = fuller_alpha
        self.nuisance_method = nuisance_method
        self.n_spatial_clusters = n_spatial_clusters
        self.n_time_blocks = n_time_blocks
        self.time_buffer = time_buffer
        self.seed = seed
        self.result_: Optional[PICEResult] = None

    def fit(
        self,
        train_df: pd.DataFrame,
        x_cols: List[str],
        extra_covars: Optional[List[str]] = None,
    ) -> "PICEEstimator":
        all_controls = list(x_cols) + (list(extra_covars) if extra_covars else [])
        y_vals = train_df["Y"].values.astype(float)
        w_vals = train_df["W"].values.astype(float)
        a_col = "A" if "A" in train_df.columns else "Z"
        a_vals = train_df[a_col].values.astype(float)
        mu_vals = train_df["mu_clim"].values.astype(float) if "mu_clim" in train_df.columns else np.zeros_like(w_vals)

        y_res = crossfit_residualize_panel(
            train_df, y_vals, all_controls,
            self.n_spatial_clusters, self.n_time_blocks, self.time_buffer,
            nuisance_method=self.nuisance_method, seed=self.seed,
        )

        threshold_info = None
        if self.discover_threshold_flag:
            w_grid = np.linspace(self.w_star_grid_min, self.w_star_grid_max, self.w_star_grid_n)
            threshold_info = discover_threshold(
                train_df=train_df,
                y_res=y_res,
                x_cols=all_controls,
                w_grid=w_grid,
                use_iv=self.use_iv,
                n_spatial_clusters=self.n_spatial_clusters,
                n_time_blocks=self.n_time_blocks,
                time_buffer=self.time_buffer,
                nuisance_method=self.nuisance_method,
                seed=self.seed,
            )
            w_star_used = float(threshold_info["w_star_hat"])
        else:
            if self.w_star is None:
                raise ValueError("w_star must be set when discover_threshold_flag=False.")
            w_star_used = float(self.w_star)

        if threshold_info is not None and self.basis_type == "hinge":
            lin_d = threshold_info.pop("lin_d_res")
            lin_z = threshold_info.pop("lin_z_res")
            h_d = np.column_stack([
                np.maximum(0.0, w_vals - w_star_used) ** 2,
                (np.maximum(0.0, w_vals - w_star_used) ** 2) * a_vals,
            ])
            h_d_res = crossfit_residualize_panel(
                train_df, h_d, all_controls,
                self.n_spatial_clusters, self.n_time_blocks, self.time_buffer,
                nuisance_method=self.nuisance_method, seed=self.seed + 50,
            )
            d_res = np.hstack([lin_d, h_d_res])
        else:
            if threshold_info is not None:
                threshold_info.pop("lin_d_res", None)
                threshold_info.pop("lin_z_res", None)
            d_raw = build_damage_basis(w_vals, a_vals, w_star_used, basis_type=self.basis_type)
            d_res = crossfit_residualize_panel(
                train_df, d_raw, all_controls,
                self.n_spatial_clusters, self.n_time_blocks, self.time_buffer,
                nuisance_method=self.nuisance_method, seed=self.seed + 50,
            )
            lin_z = None

        overid = self.iv_method in {"liml", "fuller"}
        if self.use_iv:
            iv_raw = train_df["iv_shift_share"].values.astype(float)
            if lin_z is not None and not overid:
                h_z = np.column_stack([
                    np.maximum(0.0, mu_vals + iv_raw - w_star_used) ** 2,
                    (np.maximum(0.0, mu_vals + iv_raw - w_star_used) ** 2) * a_vals,
                ])
                h_z_res = crossfit_residualize_panel(
                    train_df, h_z, all_controls,
                    self.n_spatial_clusters, self.n_time_blocks, self.time_buffer,
                    nuisance_method=self.nuisance_method, seed=self.seed + 100,
                )
                z_res = np.hstack([lin_z, h_z_res])
            else:
                z_raw = build_iv_basis(iv_raw, a_vals, mu_vals, w_star_used, overidentified=overid)
                z_res = crossfit_residualize_panel(
                    train_df, z_raw, all_controls,
                    self.n_spatial_clusters, self.n_time_blocks, self.time_buffer,
                    nuisance_method=self.nuisance_method, seed=self.seed + 100,
                )
            fs_stats = compute_first_stage_f(
                d_res, z_res,
                n_regions=int(train_df["region"].nunique()),
                n_times=int(train_df["time"].nunique()),
            )
        else:
            z_res = None
            fs_stats = {"f_min": np.nan, "f_mean": np.nan, "f_W": np.nan, "f_W_A": np.nan, "f_hinge2": np.nan, "f_hinge2_A": np.nan}

        share_tail = float(np.mean(w_vals > w_star_used))
        share_k2 = float(np.mean(w_vals > (w_star_used + 0.40)))
        beta_hat, beta_unc, active = solve_pice_gmm(
            y_res=y_res,
            d_res=d_res,
            z_res=z_res,
            w_star=w_star_used,
            lambda_phys=self.lambda_phys,
            alpha_convexity=self.alpha_convexity,
            basis_type=self.basis_type,
            iv_method=self.iv_method,
            fuller_alpha=self.fuller_alpha,
            f_min=fs_stats.get("f_min"),
            share_tail=share_tail,
            share_k2=share_k2,
        )

        self.result_ = PICEResult(
            beta_hat=beta_hat,
            beta_unconstrained=beta_unc,
            w_star_used=w_star_used,
            constraint_active=active,
            use_iv=self.use_iv,
            basis_type=self.basis_type,
            iv_method=self.iv_method,
            nuisance_method=self.nuisance_method,
            y_res=y_res,
            d_res=d_res,
            z_res=z_res,
            first_stage=fs_stats,
            threshold_test=threshold_info,
        )
        return self

    def predict_damage(self, eval_df: pd.DataFrame) -> np.ndarray:
        if self.result_ is None:
            raise RuntimeError("Call fit() before predict_damage().")
        a_col = "A" if "A" in eval_df.columns else "Z"
        d_eval = build_damage_basis(
            eval_df["W"].values.astype(float),
            eval_df[a_col].values.astype(float),
            self.result_.w_star_used,
            basis_type=self.basis_type,
        )
        return d_eval @ self.result_.beta_hat

    def marginal_effect(self, w: np.ndarray, a: np.ndarray) -> np.ndarray:
        if self.result_ is None:
            raise RuntimeError("Call fit() before marginal_effect().")
        b = self.result_.beta_hat
        w_s = self.result_.w_star_used
        if self.basis_type == "hinge":
            hinge = np.maximum(0.0, w - w_s)
            return (b[0] + b[1] * a) + 2.0 * (b[2] + b[3] * a) * hinge
        _, _, ds1, ds2 = _ispline_components(w, w_s)
        return (b[0] + b[1] * a) + b[2] * ds1 + b[3] * ds2


# ------------------------------------------------------------------------------
# Competing Benchmark Estimators
# ------------------------------------------------------------------------------

def estimate_twfe_quad(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    x_cols: List[str],
) -> Tuple[np.ndarray, np.ndarray]:
    a_col = "A" if "A" in train_df.columns else "Z"
    w_tr = train_df["W"].values.astype(float)
    a_tr = train_df[a_col].values.astype(float)

    d_tr = np.column_stack([w_tr, w_tr * a_tr, w_tr ** 2, (w_tr ** 2) * a_tr])
    design_tr = np.hstack([d_tr, train_df[x_cols].values.astype(float)]) if x_cols else d_tr

    y_dm = twoway_demean(train_df["Y"].values.astype(float), train_df["region"].values, train_df["time"].values)
    design_dm = twoway_demean(design_tr, train_df["region"].values, train_df["time"].values)

    model = Ridge(alpha=1e-6, fit_intercept=False).fit(design_dm, y_dm)
    beta_4 = model.coef_[:4]

    w_ev = eval_df["W"].values.astype(float)
    a_ev = eval_df[a_col].values.astype(float)
    d_ev = np.column_stack([w_ev, w_ev * a_ev, w_ev ** 2, (w_ev ** 2) * a_ev])
    return d_ev @ beta_4, beta_4


def estimate_twfe_hinge(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    x_cols: List[str],
    w_star: float,
) -> Tuple[np.ndarray, np.ndarray]:
    a_col = "A" if "A" in train_df.columns else "Z"
    d_tr = build_damage_basis(train_df["W"].values.astype(float), train_df[a_col].values.astype(float), w_star)
    design_tr = np.hstack([d_tr, train_df[x_cols].values.astype(float)]) if x_cols else d_tr

    y_dm = twoway_demean(train_df["Y"].values.astype(float), train_df["region"].values, train_df["time"].values)
    design_dm = twoway_demean(design_tr, train_df["region"].values, train_df["time"].values)

    model = Ridge(alpha=1e-6, fit_intercept=False).fit(design_dm, y_dm)
    beta_4 = model.coef_[:4]

    d_ev = build_damage_basis(eval_df["W"].values.astype(float), eval_df[a_col].values.astype(float), w_star)
    return d_ev @ beta_4, beta_4


def estimate_rf(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    x_cols: List[str],
    seed: int = 42,
) -> Tuple[np.ndarray, RandomForestRegressor, np.ndarray]:
    a_col = "A" if "A" in train_df.columns else "Z"
    feat_cols = ["W", a_col] + x_cols
    rf = RandomForestRegressor(n_estimators=80, max_depth=10, min_samples_leaf=5, random_state=seed, n_jobs=1)
    rf.fit(train_df[feat_cols].values, train_df["Y"].values)

    x_means = train_df[x_cols].mean().values if x_cols else np.array([])
    eval_cf = eval_df[feat_cols].copy()
    eval_zero = eval_df[feat_cols].copy()
    for idx, col in enumerate(x_cols):
        eval_cf[col] = x_means[idx]
        eval_zero[col] = x_means[idx]
    eval_zero["W"] = 0.0

    preds = rf.predict(eval_cf.values) - rf.predict(eval_zero.values)
    return preds, rf, x_means


def estimate_dml_unconstrained(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    x_cols: List[str],
    w_star: float,
    use_iv: bool = False,
    iv_method: str = "2sls",
    n_spatial_clusters: int = 3,
    n_time_blocks: int = 4,
    time_buffer: int = 1,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    est = PICEEstimator(
        w_star=w_star,
        discover_threshold_flag=False,
        lambda_phys=0.0,
        use_iv=use_iv,
        iv_method=iv_method,
        n_spatial_clusters=n_spatial_clusters,
        n_time_blocks=n_time_blocks,
        time_buffer=time_buffer,
        seed=seed,
    ).fit(train_df, x_cols)
    return est.predict_damage(eval_df), est.result_.beta_hat


def compute_analytical_violation_rate(
    eval_df: pd.DataFrame,
    w_star_true: float,
    model_type: str,
    beta: Optional[np.ndarray] = None,
    w_star_model: float = 1.8,
    rf_model: Optional[RandomForestRegressor] = None,
    x_cols: Optional[List[str]] = None,
    x_means: Optional[np.ndarray] = None,
) -> float:
    tail_df = eval_df[eval_df["W"] > w_star_true]
    if len(tail_df) == 0:
        return 0.0

    w = tail_df["W"].values.astype(float)
    a_col = "A" if "A" in tail_df.columns else "Z"
    a = tail_df[a_col].values.astype(float)

    if model_type == "quad":
        assert beta is not None
        d_dw = (beta[0] + beta[1] * a) + 2.0 * (beta[2] + beta[3] * a) * w
    elif model_type == "hinge":
        assert beta is not None
        hinge = np.maximum(0.0, w - w_star_model)
        d_dw = (beta[0] + beta[1] * a) + 2.0 * (beta[2] + beta[3] * a) * hinge
    elif model_type == "ispline":
        assert beta is not None
        _, _, ds1, ds2 = _ispline_components(w, w_star_model)
        d_dw = (beta[0] + beta[1] * a) + beta[2] * ds1 + beta[3] * ds2
    elif model_type == "rf":
        assert rf_model is not None and x_cols is not None and x_means is not None
        eps = 1e-2
        feat_cols = ["W", a_col] + x_cols
        base = tail_df[feat_cols].copy()
        for idx, col in enumerate(x_cols):
            base[col] = x_means[idx]
        plus = base.copy()
        minus = base.copy()
        plus["W"] = w + eps
        minus["W"] = w - eps
        d_dw = (rf_model.predict(plus.values) - rf_model.predict(minus.values)) / (2.0 * eps)
    else:
        raise ValueError(f"Unknown model_type '{model_type}'.")

    return float(np.mean(d_dw > 1e-6) * 100.0)
