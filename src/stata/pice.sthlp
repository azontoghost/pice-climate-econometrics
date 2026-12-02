{smcl}
{* *! version 2.0.0  25nov2026}{...}
{vieweralsosee "reghdfe" "help reghdfe"}{...}
{title:Title}

{p2colset 5 14 16 2}{...}
{p2col :{bf:pice} {hline 2}}Physics-Informed Causal Econometrics (PICE 2.0){p_end}
{p2colreset}{...}

{title:Syntax}

{p 8 16 2}
{cmd:pice} {depvar} {ifin}{cmd:,}
{opt cl:imate(varname)}
{opt ad:apt(varname)}
[{opt iv(varname)} {opt mu(varname)} {opt co:ntrols(varlist)} {opt id(varname)} {opt t:ime(varname)} {opt ws:tar(real 1.8)} {opt la:mbda(real 2.5)} {opt al:pha(real 1.0)}]

{title:Description}

{pstd}
{cmd:pice} estimates a heterogeneous climate damage curve with a physiological tipping
threshold ({it:wstar}), two-way fixed effects absorption, physical shift-share instrumental
variables ({it:iv}), and a thermodynamic monotonicity & convexity penalty ({it:lambda}).

{title:Postestimation}

{phang}{cmd:predict} {newvar}, {opt d:amage} | {opt m:arginal}{p_end}
{phang}{cmd:estat threshold} — report tipping threshold, first-stage F, and constraint status{p_end}
{phang}{cmd:estat scc} — compute 100-year coupled Two-Box EBM Social Cost of Carbon index{p_end}
