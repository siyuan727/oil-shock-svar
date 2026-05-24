from pathlib import Path

#paths
ROOT_DIR    = Path(__file__).resolve().parent.parent
DATA_RAW    = ROOT_DIR / "data" / "raw"
DATA_CLEAN  = ROOT_DIR / "data" / "clean"
OUTPUT_FIG  = ROOT_DIR / "output" / "figures"
OUTPUT_TAB  = ROOT_DIR / "output" / "tables"
OUTPUT_LOG  = ROOT_DIR / "output" / "logs"

CLEAN_PKL   = DATA_CLEAN / "var_data_quarterly.pkl"

FRED_API_KEY = "YOUR_FRED_API_KEY_HERE"

FRED_SERIES = {
    "DCOILWTICO": "oil_price",     # WTI crude oil price (monthly → quarterly)
    "CPIAUCSL":   "cpi",           # CPI all urban consumers
    "UNRATE":     "unemp",         # civilian unemployment rate
    "FEDFUNDS":   "ffr",           # federal funds effective rate
    "INDPRO":     "indpro",        # industrial production index
    "GDPDEF":     "gdp_deflator",  # GDP deflator (alternative price measure)
}

#sample period
# Start 1970 Q1: captures all major oil shock episodes
# End   2023 Q4: includes COVID and Ukraine war episodes
START_DATE = "1970-01-01"
END_DATE   = "2023-12-31"

VAR_VARIABLES = ["oil_ret", "indpro_growth", "inflation", "ffr"]

# ── Model Settings ───────────────────────────────────────────
MAX_LAGS     = 8      # maximum lags to consider in lag selection
HORIZON      = 20     # IRF horizon in quarters (5 years)
N_BOOTSTRAP  = 1000   # bootstrap replications for IRF confidence bands
RANDOM_SEED  = 12345

# ── Historical Oil Shock Episodes ────────────────────────────
OIL_EPISODES = {
    "1973 OPEC Embargo":      ("1973-10-01", "1974-03-01"),
    "1979 Iranian Revolution": ("1979-01-01", "1980-06-01"),
    "1990 Gulf War":           ("1990-08-01", "1991-03-01"),
    "2008 Price Spike":        ("2007-10-01", "2008-09-01"),
    "2014 Price Collapse":     ("2014-07-01", "2016-01-01"),
    "COVID Collapse":          ("2020-01-01", "2020-09-01"),
    "2022 Ukraine War":        ("2022-02-01", "2022-12-01"),
}

# ── Plot Style ───────────────────────────────────────────────
PLOT_STYLE  = "seaborn-v0_8-whitegrid"
FIGURE_DPI  = 150
NAVY        = "#1f3a5f"
MAROON      = "#8b1a1a"
FOREST      = "#2d6a2d"
AMBER       = "#b8860b"
GREY        = "#888888"