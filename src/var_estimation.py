
# var_estimation.py
# Reduced-form VAR estimation and diagnostics.
# The reduced-form VAR is:
#   Y_t = c + A_1*Y_{t-1} + A_2*Y_{t-2} + ... + A_p*Y_{t-p} + u_t
# where Y_t = [oil_ret, inflation, unemp, ffr]' is a 4x1 vector,
# A_i are 4x4 coefficient matrices, and u_t is white noise.
# The reduced-form residuals u_t are CORRELATED across equations.
# Structural identification (next file) will orthogonalise them.

import pandas as pd
import numpy as np
from statsmodels.tsa.vector_ar.var_model import VAR
import logging

from src.config import (
    VAR_VARIABLES, MAX_LAGS, OUTPUT_TAB, OUTPUT_LOG
)

log = logging.getLogger(__name__)


def select_lag_order(df: pd.DataFrame) -> dict:

    log.info("Selecting VAR lag order...")
    data   = df[VAR_VARIABLES].dropna()
    model  = VAR(data)
    result = model.select_order(maxlags=MAX_LAGS)

    log.info("\n" + str(result.summary()))

    # Extract recommended lags from each criterion
    lags = {
        "aic":  result.aic,
        "bic":  result.bic,
        "hqic": result.hqic,
        "fpe":  result.fpe,
    }

    log.info(f"AIC selects: {lags['aic']} lags")
    log.info(f"BIC selects: {lags['bic']} lags")
    log.info(f"HQIC selects: {lags['hqic']} lags")

    # Save IC table
    ic_df = pd.DataFrame({
        "lags": range(1, MAX_LAGS + 1),
        "AIC":  [result.ics["aic"][i] for i in range(MAX_LAGS)],
        "BIC":  [result.ics["bic"][i] for i in range(MAX_LAGS)],
        "HQIC": [result.ics["hqic"][i] for i in range(MAX_LAGS)],
    }).set_index("lags")
    ic_df.to_csv(OUTPUT_TAB / "lag_selection.csv")

    return lags


def fit_var(
    df: pd.DataFrame,
    n_lags: int
):
    """
    Estimate the reduced-form VAR with the chosen lag order.
    Returns the fitted VARResults object from statsmodels.
    """
    log.info(f"Fitting VAR({n_lags})...")
    data   = df[VAR_VARIABLES].dropna()
    model  = VAR(data)
    result = model.fit(maxlags=n_lags, ic=None, trend="c")

    log.info(f"\n{result.summary()}")
    log.info(f"AIC: {result.aic:.4f} | BIC: {result.bic:.4f}")

    # Save coefficient summary to log file
    with open(OUTPUT_LOG / "var_summary.txt", "w") as f:
        f.write(str(result.summary()))

    return result


def run_var_diagnostics(var_result) -> dict:
    """
    Post-estimation diagnostic tests. All of these should pass
    before you trust your IRFs. If they fail, increase lag order.

    Tests:
    1. Portmanteau (Ljung-Box): H0 = no residual autocorrelation
    2. Normality (Jarque-Bera): H0 = residuals are normally distributed
    3. Stability:               all eigenvalues inside the unit circle
    4. Whiteness:               no remaining structure in residuals
    """
    diagnostics = {}

    # ── 1. Residual autocorrelation ───────────────────────────
    # If rejected: increase lag order
    portmanteau = var_result.test_whiteness(nlags=16, signif=0.05)
    diagnostics["portmanteau_pval"] = portmanteau.pvalue
    log.info(
        f"Portmanteau test p-value: {portmanteau.pvalue:.4f} "
        f"({'PASS — no autocorrelation' if portmanteau.pvalue > 0.05 else 'FAIL — add lags'})"
    )

    # ── 2. Normality ──────────────────────────────────────────
    # VAR inference is asymptotically valid even without normality,
    # but severe non-normality (heavy tails) warrants bootstrap CIs
    normality = var_result.test_normality()
    diagnostics["normality_pval"] = normality.pvalue
    log.info(
        f"Normality test p-value: {normality.pvalue:.4f} "
        f"({'PASS' if normality.pvalue > 0.05 else 'Non-normal — use bootstrap CIs'})"
    )

    # ── 3. Stability ──────────────────────────────────────────
    # All eigenvalues of the companion matrix must be < 1 in modulus.
    # If not: VAR is explosive — results are meaningless.
    is_stable = var_result.is_stable(verbose=True)
    diagnostics["is_stable"] = is_stable
    log.info(
        f"VAR stability: "
        f"{'STABLE ✓' if is_stable else '⚠ UNSTABLE — check data or reduce lags'}"
    )

    # ── 4. Granger causality ──────────────────────────────────
    # Does oil Granger-cause inflation? Does FFR Granger-cause inflation?
    # This is substantively interesting for your research question.
    log.info("\nGranger causality tests (H0: variable does NOT Granger-cause):")
    granger_results = {}
    for cause in VAR_VARIABLES:
        for effect in VAR_VARIABLES:
            if cause != effect:
                gc = var_result.test_causality(
                    caused=effect,
                    causing=cause,
                    kind="f"
                )
                granger_results[f"{cause}→{effect}"] = gc.pvalue
                if gc.pvalue < 0.10:
                    log.info(
                        f"  {cause} → {effect}: p = {gc.pvalue:.4f} *** "
                        f"(Granger-causes at 10% level)"
                    )

    diagnostics["granger"] = granger_results
    pd.Series(granger_results).to_csv(OUTPUT_TAB / "granger_causality.csv")

    return diagnostics