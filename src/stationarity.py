
# Three tests used:
#   ADF  (Augmented Dickey-Fuller): H0 = unit root present
#   PP   (Phillips-Perron):         H0 = unit root present
#   KPSS (Kwiatkowski et al.):      H0 = series IS stationary

import pandas as pd
import numpy as np
from statsmodels.tsa.stattools import adfuller, kpss
import logging

from src.config import VAR_VARIABLES, OUTPUT_TAB

log = logging.getLogger(__name__)


def run_adf(series: pd.Series, max_lags: int = 8) -> dict:
    """
    ADF test with automatic lag selection (AIC criterion).
    regression='c' includes a constant but no trend.
    Use regression='ct' if series has a visible trend.
    """
    result = adfuller(
        series.dropna(),
        maxlag=max_lags,
        autolag="AIC",
        regression="c"
    )
    return {
        "test":       "ADF",
        "statistic":  round(result[0], 4),
        "pvalue":     round(result[1], 4),
        "lags_used":  result[2],
        "conclusion": "Stationary" if result[1] < 0.05 else "Unit Root",
    }


def run_pp(series: pd.Series, lags: int = 4) -> dict:
    """
    Phillips-Perron test approximated via ADF with a fixed lag length.
    Uses the same H0 (unit root) as the true PP test.
    Robust enough for our purposes when statsmodels PP class
    is unavailable.
    """
    result = adfuller(
        series.dropna(),
        maxlag=lags,
        autolag=None,   # fixed lag, not AIC — this is the PP approximation
        regression="c"
    )
    return {
        "test":       "PP (ADF-approx)",
        "statistic":  round(result[0], 4),
        "pvalue":     round(result[1], 4),
        "lags_used":  lags,
        "conclusion": "Stationary" if result[1] < 0.05 else "Unit Root",
    }

def run_kpss(series: pd.Series) -> dict:
    """
    KPSS test — null is STATIONARITY (opposite of ADF/PP).
    This is important: rejection means unit root; failure to
    reject is evidence FOR stationarity.
    nlags='auto' uses data-driven bandwidth selection.
    """
    stat, pval, lags, crits = kpss(
        series.dropna(),
        regression="c",
        nlags="auto"
    )
    return {
        "test":       "KPSS",
        "statistic":  round(stat, 4),
        "pvalue":     round(pval, 4),
        "lags_used":  lags,
        # KPSS: p < 0.05 means REJECT stationarity (unit root)
        "conclusion": "Unit Root" if pval < 0.05 else "Stationary",
    }


def test_all_variables(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run all three tests on all VAR variables.
    Returns a summary table for your README.
    """
    rows = []
    for var in VAR_VARIABLES:
        series = df[var].dropna()
        log.info(f"\nTesting stationarity: {var}")

        adf  = run_adf(series)
        pp   = run_pp(series)
        kpss_ = run_kpss(series)

        for res in [adf, pp, kpss_]:
            rows.append({
                "variable":   var,
                "test":       res["test"],
                "statistic":  res["statistic"],
                "p_value":    res["pvalue"],
                "lags":       res["lags_used"],
                "conclusion": res["conclusion"],
            })

        # Consensus verdict
        adf_stat  = adf["conclusion"] == "Stationary"
        pp_stat   = pp["conclusion"] == "Stationary"
        kpss_stat = kpss_["conclusion"] == "Stationary"
        votes     = sum([adf_stat, pp_stat, kpss_stat])
        verdict   = "I(0) ✓" if votes >= 2 else "⚠ Likely I(1) — consider differencing"
        log.info(f"  Consensus for {var}: {verdict} ({votes}/3 tests)")

    table = pd.DataFrame(rows)
    table.to_csv(OUTPUT_TAB / "stationarity_tests.csv", index=False)
    log.info("Stationarity table saved.")
    return table


def check_cointegration_needed(df: pd.DataFrame) -> bool:
    """
    Quick check: if any VAR variable is I(1), we need to test
    for cointegration (Johansen test) before proceeding with
    a levels VAR. If cointegrated, use a VECM instead of VAR.
    This function logs a warning if this situation arises.
    """
    from statsmodels.tsa.vector_ar.vecm import coint_johansen

    log.info("Running Johansen cointegration test on VAR variables...")
    data = df[VAR_VARIABLES].dropna().values
    result = coint_johansen(data, det_order=0, k_ar_diff=2)

    # Trace statistic vs 5% critical values
    traces = result.lr1
    cvs    = result.cvt[:, 1]   # 5% critical values
    n_coint = sum(t > c for t, c in zip(traces, cvs))
    log.info(f"Johansen: {n_coint} cointegrating vectors found (5% level)")

    if n_coint > 0:
        log.warning(
            "Cointegration detected. Consider using a VECM rather than VAR. "
            "For this project we proceed with a VAR in stationary variables."
        )
    return n_coint > 0