
# data_acquisition.py
# Downloads macroeconomic series from FRED via API.
# Caches raw downloads so you don't hit the API repeatedly.
# Collapses monthly data to quarterly frequency.

import pandas as pd
import numpy as np
from fredapi import Fred
from pathlib import Path
import logging

from src.config import (
    FRED_API_KEY, FRED_SERIES, START_DATE, END_DATE,
    DATA_RAW, CLEAN_PKL
)

log = logging.getLogger(__name__)


def download_fred_series(force_refresh: bool = False) -> pd.DataFrame:
    """
    Download each FRED series and merge into a single monthly DataFrame.
    If cached CSVs exist, load them instead of hitting the API again.
    force_refresh=True re-downloads everything.
    """
    fred = Fred(api_key=FRED_API_KEY)
    frames = {}

    for fred_code, var_name in FRED_SERIES.items():
        cache_path = DATA_RAW / f"{fred_code}.csv"

        if cache_path.exists() and not force_refresh:
            log.info(f"Loading cached {fred_code} from disk...")
            series = pd.read_csv(
                cache_path, index_col=0, parse_dates=True
            ).squeeze()
        else:
            log.info(f"Downloading {fred_code} from FRED...")
            series = fred.get_series(
                fred_code,
                observation_start=START_DATE,
                observation_end=END_DATE
            )
            series.to_csv(cache_path, header=["value"])
            log.info(f"  → {len(series)} observations downloaded")

        frames[var_name] = series

    # Merge all series on date index
    df_monthly = pd.DataFrame(frames)
    df_monthly.index = pd.to_datetime(df_monthly.index)
    df_monthly.index.name = "date"

    log.info(f"Monthly data shape: {df_monthly.shape}")
    return df_monthly


def collapse_to_quarterly(df_monthly: pd.DataFrame) -> pd.DataFrame:
    # Resample to quarter-end frequency using mean
    df_quarterly = df_monthly.resample("QE").mean()

    # Create a clean quarter label (1970Q1, 1970Q2, etc.)
    df_quarterly.index = pd.PeriodIndex(
        df_quarterly.index, freq="Q"
    )
    df_quarterly.index.name = "quarter"

    log.info(f"Quarterly data: {len(df_quarterly)} quarters "
             f"({df_quarterly.index[0]} to {df_quarterly.index[-1]})")
    return df_quarterly


def get_raw_data(force_refresh: bool = False) -> pd.DataFrame:
    df_monthly   = download_fred_series(force_refresh=force_refresh)
    df_quarterly = collapse_to_quarterly(df_monthly)
    return df_quarterly