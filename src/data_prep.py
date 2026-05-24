
import pandas as pd
import numpy as np
import logging

from src.config import CLEAN_PKL, VAR_VARIABLES, OIL_EPISODES

log = logging.getLogger(__name__)


def construct_variables(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # Oil return — annualised log return
    out["oil_ret"] = (
        np.log(df["oil_price"]) - np.log(df["oil_price"].shift(1))
    ) * 400

    # Inflation — annualised QoQ log growth
    # Values should range roughly from -5 to +15 across 1970-2023
    out["inflation"] = (
        np.log(df["cpi"]) - np.log(df["cpi"].shift(1))
    ) * 400

    out["indpro_growth"] = (
                                   np.log(df["indpro"]) - np.log(df["indpro"].shift(1))
                           ) * 400

    out["unemp"] = df["unemp"]
    out["ffr"]   = df["ffr"]

    out["oil_price_level"] = df["oil_price"]
    out["cpi_level"]       = df["cpi"]

    out = out.dropna()

    # Verify values are sensible before returning
    print(f"\nData construction check:")
    print(f"  inflation range: {out['inflation'].min():.2f} to {out['inflation'].max():.2f}")
    print(f"  oil_ret range:   {out['oil_ret'].min():.2f} to {out['oil_ret'].max():.2f}")
    print(f"  unemp range:     {out['unemp'].min():.2f} to {out['unemp'].max():.2f}")

    return out

def add_episode_flags(df: pd.DataFrame) -> pd.DataFrame:

    for episode_name, (start, end) in OIL_EPISODES.items():
        col_name = episode_name.replace(" ", "_").lower()
        start_q  = pd.Period(start, freq="Q")
        end_q    = pd.Period(end, freq="Q")
        df[f"ep_{col_name}"] = (
            (df.index >= start_q) & (df.index <= end_q)
        ).astype(int)
    return df


def descriptive_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Summary statistics for the VAR variables.
    """
    stats = df[VAR_VARIABLES].describe().T
    stats["skew"] = df[VAR_VARIABLES].skew()
    stats["kurt"] = df[VAR_VARIABLES].kurtosis()
    log.info("\n" + stats.round(3).to_string())
    return stats


def build_clean_data(df_raw: pd.DataFrame, save: bool = True) -> pd.DataFrame:
    """Master function: transform → flag episodes → save."""
    df = construct_variables(df_raw)
    df = add_episode_flags(df)

    if save:
        df.to_pickle(CLEAN_PKL)
        log.info(f"Clean data saved to {CLEAN_PKL}")

    return df