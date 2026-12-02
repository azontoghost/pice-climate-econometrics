*! pice_p.ado — Postestimation predict command for PICE 2.0
program define pice_p
    version 17.0
    syntax newvarname [if] [in], [Damage Marginal]

    if "`e(cmd)'" != "pice" {
        display as error "pice_p requires previous estimation by pice"
        exit 301
    }

    marksample touse, novarlist
    local clim "`e(climate)'"
    local adpt "`e(adapt)'"
    local wstar = e(wstar)

    if "`marginal'" != "" {
        gen double `varlist' = _b[W] + _b[W_A] * `adpt' ///
            + 2 * (_b[Hinge2] + _b[Hinge2_A] * `adpt') * max(0, `clim' - `wstar') if `touse'
        label var `varlist' "PICE marginal climate effect (dDamage/dW)"
    }
    else {
        gen double `varlist' = _b[W] * `clim' + _b[W_A] * `clim' * `adpt' ///
            + _b[Hinge2] * (max(0, `clim' - `wstar')^2) ///
            + _b[Hinge2_A] * (max(0, `clim' - `wstar')^2) * `adpt' if `touse'
        label var `varlist' "PICE predicted causal climate damage"
    }
end
