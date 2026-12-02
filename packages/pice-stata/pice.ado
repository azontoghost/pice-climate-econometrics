*! pice.ado — Native Stata 17 Companion Command for Physics-Informed Causal Econometrics (PICE 2.0)
*! Syntax: pice depvar [if] [in], CLimate(varname) ADapt(varname)
*!              [IV(varname) MU(varname) COntrols(varlist) ID(varname) Time(varname)
*!               WStar(real 1.8) LAmbda(real 2.5) ALpha(real 1.0)]

program define pice, eclass
    version 17.0
    syntax varlist(min=1 max=1 numeric) [if] [in], ///
        CLimate(varname numeric) ADapt(varname numeric) ///
        [IV(varname numeric) MU(varname numeric) COntrols(varlist numeric) ///
         ID(varname numeric) Time(varname numeric) ///
         WStar(real 1.8) LAmbda(real 2.5) ALpha(real 1.0)]

    marksample touse
    markout `touse' `climate' `adapt' `iv' `mu' `controls' `id' `time'

    local depvar "`varlist'"
    if "`id'" == "" {
        tempvar id_tmp
        gen long `id_tmp' = _n if `touse'
        local id "`id_tmp'"
    }
    if "`time'" == "" {
        tempvar time_tmp
        gen long `time_tmp' = 1 if `touse'
        local time "`time_tmp'"
    }

    local has_iv = ("`iv'" != "")
    local has_mu = ("`mu'" != "")
    local has_ctrl = ("`controls'" != "")

    tempname b_mat V_mat f_min_sca active_sca n_sca

    mata: pice_mata_estimate( ///
        "`depvar'", "`climate'", "`adapt'", "`iv'", "`mu'", "`controls'", ///
        "`id'", "`time'", "`touse'", ///
        `wstar', `lambda', `alpha', `has_iv', `has_mu', `has_ctrl', ///
        "`b_mat'", "`V_mat'", "`f_min_sca'", "`active_sca'", "`n_sca'")

    local cnames "W W_A Hinge2 Hinge2_A"
    matrix colnames `b_mat' = `cnames'
    matrix colnames `V_mat' = `cnames'
    matrix rownames `V_mat' = `cnames'

    local n_obs = scalar(`n_sca')
    ereturn post `b_mat' `V_mat', obs(`n_obs') esample(`touse') depname("`depvar'")
    ereturn scalar wstar = `wstar'
    ereturn scalar lambda = `lambda'
    ereturn scalar alpha = `alpha'
    ereturn scalar F_min = scalar(`f_min_sca')
    ereturn scalar constraint_active = scalar(`active_sca')
    ereturn local cmd "pice"
    ereturn local climate "`climate'"
    ereturn local adapt "`adapt'"
    ereturn local predict "pice_p"
    ereturn local estat_cmd "pice_estat"

    display as text _n "Physics-Informed Causal Econometrics (PICE 2.0) — Stata Companion"
    display as text "Tipping threshold W* = " as result %6.3f `wstar' ///
            as text " | Physics penalty lambda = " as result %6.3f `lambda' ///
            as text " | First-stage F_min = " as result %8.2f e(F_min)
    ereturn display
end

mata:
mata set matastrict off

real matrix pice_twoway_demean(real matrix M, real colvector id, real colvector tim)
{
    real matrix A, prev
    real colvector uid, utim, ridx, tidx, rcnt, tcnt, rsum, tsum
    real scalar n, nc, nr, nt, i, c, iter

    n = rows(M)
    nc = cols(M)
    A = M

    uid = uniqrows(id)
    utim = uniqrows(tim)
    nr = rows(uid)
    nt = rows(utim)

    ridx = J(n, 1, 0)
    tidx = J(n, 1, 0)
    for (i = 1; i <= n; i++) {
        ridx[i] = selectindex(uid :== id[i])[1]
        tidx[i] = selectindex(utim :== tim[i])[1]
    }

    rcnt = J(nr, 1, 0)
    tcnt = J(nt, 1, 0)
    for (i = 1; i <= n; i++) {
        rcnt[ridx[i]] = rcnt[ridx[i]] + 1
        tcnt[tidx[i]] = tcnt[tidx[i]] + 1
    }
    rcnt = rowmax((rcnt, J(nr, 1, 1)))
    tcnt = rowmax((tcnt, J(nt, 1, 1)))

    for (iter = 1; iter <= 150; iter++) {
        prev = A
        for (c = 1; c <= nc; c++) {
            rsum = J(nr, 1, 0)
            for (i = 1; i <= n; i++) rsum[ridx[i]] = rsum[ridx[i]] + A[i, c]
            rsum = rsum :/ rcnt
            for (i = 1; i <= n; i++) A[i, c] = A[i, c] - rsum[ridx[i]]

            tsum = J(nt, 1, 0)
            for (i = 1; i <= n; i++) tsum[tidx[i]] = tsum[tidx[i]] + A[i, c]
            tsum = tsum :/ tcnt
            for (i = 1; i <= n; i++) A[i, c] = A[i, c] - tsum[tidx[i]]
        }
        if (max(abs(A - prev)) < 1e-10) break
    }
    return(A)
}

real scalar pice_phys_penalty_mata(real rowvector b, real scalar wstar, real scalar alpha_conv)
{
    real colvector w_g, a_g, d_dw, d2_dw2
    real scalar nw, na, i, j, idx, mono, conv

    nw = 18
    na = 7
    w_g = rangen(wstar + 0.05, 4.5, nw)
    a_g = rangen(0.05, 0.95, na)

    d_dw = J(nw * na, 1, 0)
    d2_dw2 = J(nw * na, 1, 0)
    idx = 1
    for (i = 1; i <= nw; i++) {
        for (j = 1; j <= na; j++) {
            d_dw[idx] = (b[1] + b[2] * a_g[j]) + 2 * (b[3] + b[4] * a_g[j]) * (w_g[i] - wstar)
            d2_dw2[idx] = 2 * (b[3] + b[4] * a_g[j])
            idx++
        }
    }
    mono = mean(rowmax((d_dw, J(nw * na, 1, 0))) :^ 2)
    conv = mean(rowmax((d2_dw2, J(nw * na, 1, 0))) :^ 2)
    return(mono + alpha_conv * conv)
}

void pice_gmm_obj(todo, b, y, D, Z, Wg, wstar, lam, alpha_conv, val, g, H)
{
    real colvector resid, gvec
    real scalar loss, pen

    resid = y - D * b'
    gvec = (Z' * resid) :/ rows(y)
    loss = gvec' * Wg * gvec
    pen = pice_phys_penalty_mata(b, wstar, alpha_conv)
    val = loss + lam * pen
}

void pice_mata_estimate(
    string scalar depvar, string scalar climvar, string scalar adaptvar,
    string scalar ivvar, string scalar muvar, string scalar ctrlvars,
    string scalar idvar, string scalar timevar, string scalar touse,
    real scalar wstar, real scalar lam, real scalar alpha_conv,
    real scalar has_iv, real scalar has_mu, real scalar has_ctrl,
    string scalar bname, string scalar Vname,
    string scalar fmin_name, string scalar active_name, string scalar n_name)
{
    real colvector y, W, A, iv_v, mu_v, id_v, t_v, hinge, h_iv, b_unc, b_hat
    real matrix X, D, Z, M_all, M_dm, X_dm, M_res, D_res, Z_res, Wg, J, bread, meat, V
    real matrix ztz_inv, d_hat, r_j
    real rowvector s_i
    real colvector y_res, u_hat, uid, fstats, idx
    real scalar n, nr, k, i, active, S, ssr_u, ssr_r, df_r, f_min

    y = st_data(., depvar, touse)
    W = st_data(., climvar, touse)
    A = st_data(., adaptvar, touse)
    id_v = st_data(., idvar, touse)
    t_v = st_data(., timevar, touse)
    n = rows(y)
    k = 4

    hinge = rowmax((W :- wstar, J(n, 1, 0))) :^ 2
    D = (W, W :* A, hinge, hinge :* A)

    if (has_iv) {
        iv_v = st_data(., ivvar, touse)
        mu_v = has_mu ? st_data(., muvar, touse) : J(n, 1, 0)
        h_iv = rowmax((mu_v + iv_v :- wstar, J(n, 1, 0))) :^ 2
        Z = (iv_v, iv_v :* A, h_iv, h_iv :* A)
    } else {
        Z = D
    }

    if (has_ctrl) {
        X = st_data(., tokens(ctrlvars), touse)
        M_all = pice_twoway_demean((y, D, Z, X), id_v, t_v)
        M_dm = M_all[., 1..(1 + 2*k)]
        X_dm = M_all[., (2 + 2*k)..cols(M_all)]
        M_res = M_dm - X_dm * qrsolve(X_dm' * X_dm + I(cols(X_dm)) * 1e-8, X_dm' * M_dm)
    } else {
        M_res = pice_twoway_demean((y, D, Z), id_v, t_v)
    }

    y_res = M_res[., 1]
    D_res = M_res[., 2..(1 + k)]
    Z_res = M_res[., (2 + k)..(1 + 2*k)]

    b_unc = qrsolve(Z_res' * D_res, Z_res' * y_res)
    Wg = invsym((Z_res' * Z_res) :/ n + I(k) * 1e-10)

    if (lam > 0 & pice_phys_penalty_mata(b_unc', wstar, alpha_conv) > 1e-10) {
        S = optimize_init()
        optimize_init_which(S, "min")
        optimize_init_evaluator(S, &pice_gmm_obj())
        optimize_init_evaluatortype(S, "d0")
        optimize_init_technique(S, "bfgs")
        optimize_init_tracelevel(S, "none")
        optimize_init_argument(S, 1, y_res)
        optimize_init_argument(S, 2, D_res)
        optimize_init_argument(S, 3, Z_res)
        optimize_init_argument(S, 4, Wg)
        optimize_init_argument(S, 5, wstar)
        optimize_init_argument(S, 6, lam)
        optimize_init_argument(S, 7, alpha_conv)
        optimize_init_params(S, b_unc')
        b_hat = optimize(S)'
        active = 1
    } else {
        b_hat = b_unc
        active = 0
    }

    // Cluster-robust sandwich covariance by id_v
    u_hat = y_res - D_res * b_hat
    J = (Z_res' * D_res) :/ n
    bread = invsym(J' * Wg * J + I(k) * 1e-10) * J' * Wg

    uid = uniqrows(id_v)
    nr = rows(uid)
    meat = J(k, k, 0)
    for (i = 1; i <= nr; i++) {
        idx = selectindex(id_v :== uid[i])
        s_i = colsum(Z_res[idx, .] :* u_hat[idx])
        meat = meat + (s_i' * s_i)
    }
    meat = meat :/ n
    V = (bread * meat * bread') :/ n

    // Partial first-stage F_min
    if (has_iv) {
        df_r = max((n - nr - rows(uniqrows(t_v)) - k, 1))
        ztz_inv = invsym(Z_res' * Z_res + I(k) * 1e-10)
        fstats = J(k, 1, 0)
        for (i = 1; i <= k; i++) {
            d_hat = Z_res * (ztz_inv * (Z_res' * D_res[., i]))
            r_j = D_res[., i] - d_hat
            ssr_u = sum(r_j :^ 2)
            ssr_r = sum(D_res[., i] :^ 2)
            fstats[i] = ((ssr_r - ssr_u) / k) / max((ssr_u / df_r, 1e-12))
        }
        f_min = min(fstats)
    } else {
        f_min = .
    }

    st_matrix(bname, b_hat')
    st_matrix(Vname, V)
    st_numscalar(fmin_name, f_min)
    st_numscalar(active_name, active)
    st_numscalar(n_name, n)
}
end
