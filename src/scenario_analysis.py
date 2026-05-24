# ============================================================
# scenario_analysis.py
# Simulate macroeconomic impact of a hypothetical Middle East
# oil supply disruption using the estimated SVAR IRFs.
#
# Scenarios:
#   Mild:     -10% oil supply shock (localised conflict)
#   Moderate: -20% oil supply shock (Strait of Hormuz partial closure)
#   Severe:   -35% oil supply shock (comparable to 1973 OPEC embargo)

import numpy as np
import pandas as pd
import logging

from src.config import VAR_VARIABLES, HORIZON, OUTPUT_TAB

log = logging.getLogger(__name__)

# Oil supply disruption scenarios
# Expressed as % decline in oil supply → approximate oil price increase
# Based on IMF/EIA estimates of price elasticity of oil demand (~0.25)
# A 10% supply reduction → approximately +40% oil price increase
SCENARIOS = {
    "Mild (−10% supply)":     40,    # annualised log return equivalent
    "Moderate (−20% supply)": 80,
    "Severe (−35% supply)":   140,   # comparable to 1973 OPEC embargo
}


def run_scenario(
    irf_dict: dict,
    shock_size_annualised: float,
    scenario_name: str
) -> pd.DataFrame:

    oirfs = irf_dict["oirfs"]       # horizon+1 x 4 x 4
    ci_lo = irf_dict["ci_lower"]
    ci_hi = irf_dict["ci_upper"]

    # Scale factor: scenario shock / baseline 1SD shock
    # oil_ret shock column is index 0
    baseline_1sd = 1.0               # IRFs are per 1 SD by construction
    scale        = shock_size_annualised / 50.0   # 50pp ≈ 1SD of oil returns

    rows = []
    for t in range(HORIZON + 1):
        for i, var in enumerate(VAR_VARIABLES):
            rows.append({
                "scenario":  scenario_name,
                "quarter":   t,
                "variable":  var,
                "response":  oirfs[t, i, 0] * scale,
                "ci_lower":  ci_lo[t, i, 0] * scale,
                "ci_upper":  ci_hi[t, i, 0] * scale,
            })

    return pd.DataFrame(rows)


def run_all_scenarios(irf_dict: dict) -> pd.DataFrame:
    """Run all three scenarios and concatenate results."""
    all_scenarios = []
    for scenario_name, shock_size in SCENARIOS.items():
        log.info(f"Running scenario: {scenario_name} (+{shock_size}pp oil)")
        df_scenario = run_scenario(irf_dict, shock_size, scenario_name)
        all_scenarios.append(df_scenario)

    combined = pd.concat(all_scenarios, ignore_index=True)

    # Print peak inflation responses
    log.info("\nPeak inflation responses by scenario:")
    inflation_paths = combined[combined["variable"] == "inflation"]
    for scenario in SCENARIOS:
        sub  = inflation_paths[inflation_paths["scenario"] == scenario]
        peak = sub["response"].max()
        qpeak = sub.loc[sub["response"].idxmax(), "quarter"]
        log.info(f"  {scenario}: peak +{peak:.2f}pp at quarter {qpeak}")

    combined.to_csv(OUTPUT_TAB / "scenario_analysis.csv", index=False)
    log.info("Scenario analysis saved.")
    return combined