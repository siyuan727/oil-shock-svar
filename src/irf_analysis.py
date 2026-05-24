
import numpy as np
import pandas as pd
from statsmodels.tsa.vector_ar.var_model import VARResults
import logging

from src.config import (
    VAR_VARIABLES, HORIZON, N_BOOTSTRAP,
    RANDOM_SEED, OUTPUT_TAB
)

log = logging.getLogger(__name__)


def compute_irfs(
    var_result: VARResults,
    horizon: int = None,
    n_bootstrap: int = None
) -> dict:

    h = horizon    or HORIZON
    B = n_bootstrap or N_BOOTSTRAP

    log.info(f"Computing IRFs: horizon={h}Q, bootstrap={B} reps...")

    irf_result = var_result.irf(periods=h)

    # Orthogonalised IRFs (OIRF) — the main output
    # Shape: (horizon+1, n_vars, n_vars)
    # irf_result.orth_irfs[t, i, j] = response of variable i
    # to a 1-SD shock in variable j at horizon t
    oirfs = irf_result.orth_irfs

    # Bootstrap confidence intervals
    # This resamples residuals and re-estimates IRFs B times
    log.info("Computing bootstrap confidence intervals (this takes a minute)...")
    irf_ci = irf_result.errband_mc(
        orth=True,
        svar=False,
        repl=B,
        signif=0.05,
        seed=RANDOM_SEED
    )

    log.info("IRFs computed successfully.")

    return {
        "irf_result": irf_result,
        "oirfs":      oirfs,
        "ci_lower":   irf_ci[0],  # 2.5th percentile across bootstrap draws
        "ci_upper":   irf_ci[1],  # 97.5th percentile across bootstrap draws
        "horizon":    h,
    }


def extract_oil_shock_irfs(irf_dict: dict) -> pd.DataFrame:
    oirfs    = irf_dict["oirfs"]
    ci_lower = irf_dict["ci_lower"]
    ci_upper = irf_dict["ci_upper"]
    horizon  = irf_dict["horizon"]

    # Check sign of oil shock on oil itself (must be positive)
    # If oil's own response at h=0 is negative, flip all signs
    oil_own_response = oirfs[0, 0, 0]
    log.info(f"Oil own-response at h=0: {oil_own_response:.4f}")

    sign_correction = 1.0
    if oil_own_response < 0:
        log.warning(

        )
        sign_correction = -1.0

    rows = []
    for t in range(horizon + 1):
        for i, var in enumerate(VAR_VARIABLES):
            rows.append({
                "horizon":  t,
                "response": var,
                "irf":      oirfs[t, i, 0]    * sign_correction,
                "ci_lower": ci_lower[t, i, 0] * sign_correction,
                "ci_upper": ci_upper[t, i, 0] * sign_correction,
            })

    irf_df = pd.DataFrame(rows)
    irf_df.to_csv(OUTPUT_TAB / "oil_shock_irfs.csv", index=False)

    # Verify signs make economic sense
    infl_peak = irf_df[irf_df["response"] == "inflation"]["irf"].max()
    unemp_peak = irf_df[irf_df["response"] == "unemp"]["irf"].max()
    log.info(f"Inflation peak response: {infl_peak:.4f} (should be > 0)")
    log.info(f"Unemployment peak response: {unemp_peak:.4f} (should be > 0)")

    if infl_peak < 0:
        log.warning("Inflation response is negative after sign correction — check ordering")
    if unemp_peak < 0:
        log.warning("Unemployment response still negative — economic sign issue present")

    return irf_df

def compute_fevd(var_result: VARResults, horizon: int = None) -> pd.DataFrame:

    h = horizon or HORIZON
    log.info(f"Computing FEVD manually at horizon {h}Q...")

    # Get orthogonalised IRF matrices
    irf_result = var_result.irf(periods=h)
    oirfs      = irf_result.orth_irfs    # shape: (h+1, n_vars, n_vars)

    log.info(f"OIRF shape: {oirfs.shape}")   # should be (21, 4, 4)

    n_horizons = oirfs.shape[0]
    n_vars     = oirfs.shape[1]

    log.info(f"Building FEVD over {n_horizons} horizons...")

    # mse[h, i, j] = cumulative squared IRF of variable i to shock j up to h
    mse = np.zeros((n_horizons, n_vars, n_vars))
    for t in range(n_horizons):
        mse[t] = oirfs[t] ** 2
        if t > 0:
            mse[t] += mse[t - 1]   # cumulative sum over horizons

    # Total MSE for each variable at each horizon
    # total_mse[h, i] = sum over all shocks j of mse[h, i, j]
    total_mse = mse.sum(axis=2)    # shape: (h+1, n_vars)

    # FEVD share: mse[h,i,j] / total_mse[h,i]
    # Add small epsilon to avoid division by zero at h=0
    epsilon = 1e-12
    fevd_shares = mse / (total_mse[:, :, np.newaxis] + epsilon)

    log.info(f"FEVD shares shape: {fevd_shares.shape}")
    log.info(f"FEVD shares sum check (should all be ~1.0):")
    log.info(fevd_shares.sum(axis=2).round(4))

    # Build long-form DataFrame
    rows = []
    for t in range(n_horizons):
        for i, response_var in enumerate(VAR_VARIABLES):
            for j, shock_var in enumerate(VAR_VARIABLES):
                rows.append({
                    "horizon":   t,
                    "response":  response_var,
                    "shock":     shock_var,
                    "share":     float(fevd_shares[t, i, j]),
                    "share_pct": float(fevd_shares[t, i, j] * 100),
                })

    fevd_df = pd.DataFrame(rows)
    fevd_df.to_csv(OUTPUT_TAB / "fevd.csv", index=False)

    infl_fevd = fevd_df[
        fevd_df["response"] == "inflation"
    ].pivot(index="horizon", columns="shock", values="share_pct")

    log.info(f"\nFEVD for inflation across {len(infl_fevd)} horizons:")
    log.info(infl_fevd.round(1).to_string())

    # Verify we have full horizon
    assert len(infl_fevd) == n_horizons, \
        f"FEVD has {len(infl_fevd)} rows, expected {n_horizons}"

    return fevd_df



