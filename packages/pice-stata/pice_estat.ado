*! pice_estat.ado — Postestimation estat (threshold, scc) for PICE 2.0
program define pice_estat, rclass
    version 17.0
    if "`e(cmd)'" != "pice" {
        display as error "pice_estat requires previous estimation by pice"
        exit 301
    }

    gettoken subcmd rest : 0, parse(" ,")
    local subcmd = lower(trim("`subcmd'"))

    if "`subcmd'" == "threshold" {
        display as text _n "PICE 2.0 Tipping & Physical Constraint Summary"
        display as text "  Tipping Threshold W*     : " as result %8.3f e(wstar)
        display as text "  First-Stage F_min        : " as result %8.2f e(F_min)
        display as text "  Physics Constraint Active: " as result %8.0f e(constraint_active)
        return scalar wstar = e(wstar)
        return scalar F_min = e(F_min)
        return scalar constraint_active = e(constraint_active)
    }
    else if "`subcmd'" == "scc" {
        tempname b_est scc_sca
        matrix `b_est' = e(b)
        local wstar = e(wstar)
        mata: pice_estat_scc("`b_est'", `wstar', "`scc_sca'")
        display as text _n "PICE 2.0 Coupled Two-Box EBM Social Cost of Carbon (100-yr, r=2.5%)"
        display as text "  Implied SCC Index ($/tCO2): " as result %9.2f scalar(`scc_sca')
        return scalar scc_index = scalar(`scc_sca')
    }
    else {
        display as error "Unknown estat subcommand '`subcmd''. Use: estat threshold | estat scc"
        exit 198
    }
end

mata:
mata set matastrict off
void pice_estat_scc(string scalar bname, real scalar wstar, string scalar outname)
{
    real rowvector b
    real scalar H, h, m_b, ts_b, td_b, m_p, ts_p, td_p
    real scalar eb, ep, fb, fp, db, dp, scc, disc, a_med, hb, hp, d_b, d_p

    b = st_matrix(bname)
    H = 100
    a_med = 0.50
    m_b = 420; ts_b = 1.4; td_b = 0.63
    m_p = 420; ts_p = 1.4; td_p = 0.63
    scc = 0

    for (h = 1; h <= H; h++) {
        eb = 15 + (23 * (h - 1) / (H - 1))
        ep = eb + (h == 2 ? 1.0 : 0.0)

        db = 0.015 * exp(-0.18 * ts_b)
        m_b = 280 + (1 - db) * (m_b - 280) + 0.48 * eb
        fb = 5.35 * ln(m_b / 280)
        ts_b = ts_b + (fb - 1.13 * ts_b - 0.70 * (ts_b - td_b)) / 8.0
        td_b = td_b + (0.70 * (ts_b - td_b)) / 100.0

        dp = 0.015 * exp(-0.18 * ts_p)
        m_p = 280 + (1 - dp) * (m_p - 280) + 0.48 * ep
        fp = 5.35 * ln(m_p / 280)
        ts_p = ts_p + (fp - 1.13 * ts_p - 0.70 * (ts_p - td_p)) / 8.0
        td_p = td_p + (0.70 * (ts_p - td_p)) / 100.0

        hb = max((0, ts_b - wstar))^2
        hp = max((0, ts_p - wstar))^2
        d_b = b[1]*ts_b + b[2]*ts_b*a_med + b[3]*hb + b[4]*hb*a_med
        d_p = b[1]*ts_p + b[2]*ts_p*a_med + b[3]*hp + b[4]*hp*a_med
        disc = exp(-0.025 * (h - 1))
        scc = scc - disc * (d_p - d_b) * 200.0
    }
    st_numscalar(outname, scc)
}
end
