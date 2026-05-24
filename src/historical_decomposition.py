
import numpy as np
import pandas as pd
from statsmodels.tsa.vector_ar.var_model import VARResults
import logging

from src.config import VAR_VARIABLES, OUTPUT_TAB, OIL_EPISODES

log = logging.getLogger(__name__)


def compute_historical_decomposition(
    var_result: VARResults,
    structural_shocks: pd.DataFrame
) -> pd.DataFrame:
    log.info("Computing historical decomposition...")

    n_vars = len(VAR_VARIABLES)
    shocks = structural_shocks.values   # shape: (T, n_vars)
    index  = structural_shocks.index
    T      = len(shocks)

    # Get IRF matrices up to T periods
    irf_result = var_result.irf(periods=T)
    MA         = irf_result.orth_irfs   # shape: (T+1, n_vars, n_vars)
                                        # MA[h, i, j] = response of variable i
                                        # to shock j at horizon h

    # contribution[t, i, j] = sum_{s=0}^{t} MA[t-s, i, j] * shocks[s, j]
    # In matrix form per time step:
    # contribution[t] += MA[lag] * shocks[s][np.newaxis, :]
    # where shocks[s][np.newaxis,:] broadcasts across rows (response variables)
    contribution = np.zeros((T, n_vars, n_vars))

    for t in range(T):
        for s in range(t + 1):
            lag = t - s
            if lag < MA.shape[0]:
                # MA[lag] is (n_vars, n_vars)
                # shocks[s] is (n_vars,)
                # shocks[s][np.newaxis,:] is (1, n_vars)
                # result is (n_vars, n_vars) where [i,j] = MA[lag,i,j]*shocks[s,j]
                contribution[t] += MA[lag] * shocks[s][np.newaxis, :]

    # Build long-form DataFrame
    rows = []
    for t in range(T):
        for i, response_var in enumerate(VAR_VARIABLES):
            for j, shock_var in enumerate(VAR_VARIABLES):
                rows.append({
                    "date":         index[t],
                    "response":     response_var,
                    "shock":        shock_var,
                    "contribution": float(contribution[t, i, j]),
                })

    hd_df = pd.DataFrame(rows)
    hd_df.to_csv(OUTPUT_TAB / "historical_decomposition.csv", index=False)
    log.info(f"Historical decomposition saved. Sample contributions:")
    log.info(hd_df[hd_df["response"] == "inflation"].head(8).to_string())
    return hd_df


def summarise_oil_contribution(
    hd_df: pd.DataFrame,
    variable: str = "inflation"
) -> pd.DataFrame:

    oil_contrib = hd_df[
        (hd_df["response"] == variable) &
        (hd_df["shock"]    == "oil_ret")
    ].set_index("date")["contribution"]

    summary_rows = []
    for episode, (start, end) in OIL_EPISODES.items():
        mask     = (oil_contrib.index >= start) & (oil_contrib.index <= end)
        avg_cont = oil_contrib[mask].mean()
        max_cont = oil_contrib[mask].max()
        summary_rows.append({
            "episode":           episode,
            "avg_contribution":  round(avg_cont, 3),
            "peak_contribution": round(max_cont, 3),
        })
        log.info(
            f"{episode}: avg oil contribution to {variable} = "
            f"{avg_cont:.2f} pp | peak = {max_cont:.2f} pp"
        )

    summary = pd.DataFrame(summary_rows).set_index("episode")
    summary.to_csv(OUTPUT_TAB / f"oil_contribution_{variable}.csv")
    return summary