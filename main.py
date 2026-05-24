# ============================================================
# main.py
# Master pipeline — run this to reproduce all results.
# ============================================================

import logging
import pandas as pd
from pathlib import Path

from src.config import (
    CLEAN_PKL, OUTPUT_LOG, VAR_VARIABLES
)
from src.data_acquisition  import get_raw_data
from src.data_prep         import build_clean_data, descriptive_statistics
from src.stationarity      import test_all_variables, check_cointegration_needed
from src.var_estimation    import select_lag_order, fit_var, run_var_diagnostics
from src.structural_identification import (
    get_cholesky_matrix, get_structural_shocks, validate_identification
)
from src.irf_analysis      import compute_irfs, extract_oil_shock_irfs, compute_fevd
from src.historical_decomposition import (
    compute_historical_decomposition, summarise_oil_contribution
)
from src.scenario_analysis import run_all_scenarios
from src.visualizations    import (
    plot_raw_series,
    plot_oil_shock_irfs,
    plot_fevd,
    plot_historical_decomposition,
    plot_scenario_analysis,
)

# ── Logging setup ────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(OUTPUT_LOG / "pipeline.log"),
        logging.StreamHandler()
    ]
)
log = logging.getLogger("main")


def run_pipeline(
    refresh_data:    bool = False,
    n_lags_override: int  = None,
) -> None:

    # ══════════════════════════════════════════════════════════
    # PHASE 1 — Data
    # ══════════════════════════════════════════════════════════
    log.info("=== PHASE 1: Data acquisition and preparation ===")

    if refresh_data or not CLEAN_PKL.exists():
        df_raw   = get_raw_data(force_refresh=refresh_data)
        df_clean = build_clean_data(df_raw, save=True)
    else:
        log.info("Loading cached clean data...")
        df_clean = pd.read_pickle(CLEAN_PKL)

    desc = descriptive_statistics(df_clean)
    print("\n── Descriptive Statistics ──")
    print(desc.round(3).to_string())

    # ── Plot raw series (always do this first) ────────────────
    plot_raw_series(df_clean)

    # ══════════════════════════════════════════════════════════
    # PHASE 2 — Stationarity
    # ══════════════════════════════════════════════════════════
    log.info("\n=== PHASE 2: Stationarity testing ===")
    stationarity_table = test_all_variables(df_clean)
    print("\n── Stationarity Tests ──")
    print(stationarity_table.to_string())

    # Check if cointegration testing is needed
    # (if variables are I(1), use VECM not VAR)
    check_cointegration_needed(df_clean)

    # ══════════════════════════════════════════════════════════
    # PHASE 3 — Reduced-Form VAR
    # ══════════════════════════════════════════════════════════
    log.info("\n=== PHASE 3: VAR estimation ===")

    #lag selection block
    lag_choices = select_lag_order(df_clean)
    print("\n── Lag Selection ──")
    print(f"  AIC: {lag_choices['aic']} lags")
    print(f"  BIC: {lag_choices['bic']} lags")

    bic_lags = lag_choices["bic"]
    aic_lags = lag_choices["aic"]
    n_lags = n_lags_override or max(bic_lags, aic_lags, 6)
    log.info(f"Using {n_lags} lags (BIC={bic_lags}, AIC={aic_lags}, enforced min=4)")

    # Fit VAR
    var_result  = fit_var(df_clean, n_lags=n_lags)
    diagnostics = run_var_diagnostics(var_result)

    print("\n── VAR Diagnostics ──")
    print(f"  Stable:             {diagnostics['is_stable']}")
    print(f"  Portmanteau p-val:  {diagnostics['portmanteau_pval']:.4f}")
    print(f"  Normality p-val:    {diagnostics['normality_pval']:.4f}")

    # ══════════════════════════════════════════════════════════
    # PHASE 4 — Structural Identification
    # ══════════════════════════════════════════════════════════
    log.info("\n=== PHASE 4: Cholesky identification ===")

    cholesky_P       = get_cholesky_matrix(var_result)
    structural_shocks = get_structural_shocks(var_result, cholesky_P)
    validate_identification(structural_shocks)

    # ══════════════════════════════════════════════════════════
    # PHASE 5 — Impulse Response Functions
    # ══════════════════════════════════════════════════════════
    log.info("\n=== PHASE 5: Impulse response functions ===")

    irf_dict   = compute_irfs(var_result)
    irf_df     = extract_oil_shock_irfs(irf_dict)
    fevd_df    = compute_fevd(var_result)

    plot_oil_shock_irfs(irf_df)
    plot_fevd(fevd_df)

    print("\n── Peak IRF Responses to 1-SD Oil Shock ──")
    for var in VAR_VARIABLES:
        sub  = irf_df[irf_df["response"] == var]
        peak = sub["irf"].abs().max()
        qpeak = sub.loc[sub["irf"].abs().idxmax(), "horizon"]
        print(f"  {var}: peak {peak:+.3f}pp at Q{qpeak}")

    # ══════════════════════════════════════════════════════════
    # PHASE 6 — Historical Decomposition
    # ══════════════════════════════════════════════════════════
    log.info("\n=== PHASE 6: Historical decomposition ===")

    hd_df  = compute_historical_decomposition(var_result, structural_shocks)
    ep_summary = summarise_oil_contribution(hd_df, variable="inflation")

    plot_historical_decomposition(hd_df, df_clean)

    print("\n── Oil Shock Contribution to Inflation by Episode ──")
    print(ep_summary.to_string())

    # ══════════════════════════════════════════════════════════
    # PHASE 7 — Scenario Analysis
    # ══════════════════════════════════════════════════════════
    log.info("\n=== PHASE 7: Scenario analysis ===")

    scenario_df = run_all_scenarios(irf_dict)
    plot_scenario_analysis(scenario_df)

    log.info("\n=== Pipeline complete. All output in /output/ ===")
    log.info("Figures: /output/figures/")
    log.info("Tables:  /output/tables/")
    log.info("Logs:    /output/logs/")


if __name__ == "__main__":
    run_pipeline(refresh_data=True)