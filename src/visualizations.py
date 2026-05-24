
# visualizations.py
# All plots for the oil shock VAR project.

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
import seaborn as sns
import logging

from src.config import (
    VAR_VARIABLES, HORIZON, OIL_EPISODES,
    PLOT_STYLE, FIGURE_DPI, NAVY, MAROON, FOREST, AMBER, GREY,
    OUTPUT_FIG
)

log = logging.getLogger(__name__)
plt.style.use(PLOT_STYLE)


def plot_raw_series(df: pd.DataFrame) -> None:
    """
    Four-panel plot of the raw transformed series.
    Always include this — it shows the reader the data
    and lets them visually identify the oil shock episodes.
    """
    fig, axes = plt.subplots(4, 1, figsize=(12, 12), sharex=True)

    series_meta = [
        ("oil_ret",   "Oil Price Return (Ann. %)",  MAROON),
        ("inflation", "CPI Inflation (Ann. %)",      NAVY),
        ("unemp",     "Unemployment Rate (%)",       FOREST),
        ("ffr",       "Federal Funds Rate (%)",      AMBER),
    ]

    for ax, (var, label, color) in zip(axes, series_meta):
        # Convert PeriodIndex to timestamps for matplotlib
        x = df.index.to_timestamp()
        ax.plot(x, df[var], color=color, linewidth=1.2)
        ax.axhline(0, color="black", linewidth=0.5, linestyle="--")
        ax.set_ylabel(label, fontsize=10)

        # Shade each oil shock episode
        for episode, (start, end) in OIL_EPISODES.items():
            ax.axvspan(
                pd.Timestamp(start), pd.Timestamp(end),
                alpha=0.12, color=AMBER, zorder=0
            )

    axes[0].set_title(
        "U.S. Macroeconomic Variables, 1970Q1–2023Q4\n"
        "(Amber shading = major oil shock episodes)",
        fontsize=13
    )
    axes[-1].set_xlabel("Quarter", fontsize=10)
    plt.tight_layout()
    _save("raw_series.png")


def plot_oil_shock_irfs(irf_df: pd.DataFrame) -> None:
    """
    The central result of the paper.
    Four panels — one per variable — showing the response
    to a 1-standard-deviation oil price shock over 20 quarters.

    How to read this:
    - Horizontal axis: quarters after the shock
    - Vertical axis: deviation from baseline (in %)
    - Shaded band: 95% bootstrap confidence interval
    - If band does not cross zero: response is statistically significant
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()

    var_labels = {
        "oil_ret":   "Oil Price Return (Ann. %)",
        "inflation": "CPI Inflation (Ann. %)",
        "unemp":     "Unemployment Rate (pp)",
        "ffr":       "Federal Funds Rate (pp)",
    }
    colors = [MAROON, NAVY, FOREST, AMBER]

    for ax, var, color in zip(axes, VAR_VARIABLES, colors):
        sub = irf_df[irf_df["response"] == var]

        ax.plot(sub["horizon"], sub["irf"],
                color=color, linewidth=2.0, label="IRF")
        ax.fill_between(
            sub["horizon"], sub["ci_lower"], sub["ci_upper"],
            alpha=0.2, color=color, label="95% CI"
        )
        ax.axhline(0, color="black", linewidth=0.8, linestyle="--")

        # Mark where the response becomes insignificant
        insignificant = sub[
            (sub["ci_lower"] <= 0) & (sub["ci_upper"] >= 0)
        ]["horizon"]
        if not insignificant.empty:
            first_insig = insignificant.iloc[0]
            ax.axvline(
                first_insig, color=GREY, linewidth=1.0,
                linestyle=":", alpha=0.7,
                label=f"Insig. from Q{first_insig}"
            )

        ax.set_title(f"Response: {var_labels[var]}", fontsize=11)
        ax.set_xlabel("Quarters after shock", fontsize=9)
        ax.set_ylabel("% / pp deviation", fontsize=9)
        ax.legend(fontsize=8)
        ax.xaxis.set_major_locator(mticker.MultipleLocator(4))

    plt.suptitle(
        "Impulse Response to a 1-SD Oil Price Shock\n"
        "Structural VAR, Cholesky Identification — 95% Bootstrap CI",
        fontsize=13, y=1.01
    )
    plt.tight_layout()
    _save("oil_shock_irfs.png")


def plot_fevd(fevd_df: pd.DataFrame) -> None:

    infl_fevd = fevd_df[
        fevd_df["response"] == "inflation"
    ].pivot_table(
        index="horizon", columns="shock", values="share_pct"
    )

    # Diagnostic — log before plotting
    print(f"\nFEVD horizons: {infl_fevd.index.tolist()}")
    print(f"FEVD shape: {infl_fevd.shape}")
    # Should print: FEVD horizons: [0, 1, 2, 3, ... 20]
    # Should print: FEVD shape: (21, 4)

    # Rename columns for clean legend labels
    rename_map = {
        "oil_ret":   "Oil Shock",
        "inflation": "Inflation Shock",
        "unemp":     "Unemployment Shock",
        "ffr":       "FFR Shock",
    }
    infl_fevd = infl_fevd.rename(columns=rename_map)
    color_list = [MAROON, NAVY, FOREST, AMBER]

    fig, ax = plt.subplots(figsize=(10, 5))

    infl_fevd.plot.area(
        ax=ax,
        color=color_list,
        alpha=0.82
    )

    # Force x-axis to show full horizon as integers
    ax.set_xlim(0, infl_fevd.index.max())
    ax.set_xticks(range(0, infl_fevd.index.max() + 1, 4))
    ax.set_xticklabels(range(0, infl_fevd.index.max() + 1, 4))
    ax.set_ylim(0, 100)

    ax.set_xlabel("Quarters ahead", fontsize=11)
    ax.set_ylabel("% of forecast error variance", fontsize=11)
    ax.set_title(
        "Forecast Error Variance Decomposition: Inflation\n"
        "Structural VAR — contribution of each shock",
        fontsize=12
    )
    ax.legend(title="Shock source", loc="upper right", fontsize=9)
    plt.tight_layout()
    _save("fevd_inflation.png")

def plot_historical_decomposition(
    hd_df: pd.DataFrame,
    df_clean: pd.DataFrame,
    variable: str = "inflation"
) -> None:

    # ── Get raw inflation series directly ─────────────────────
    # Use the series exactly as stored — no index matching
    raw_series = df_clean[variable].dropna().reset_index(drop=False)
    raw_series.columns = ["period", variable]

    # Convert period to timestamp explicitly
    if hasattr(raw_series["period"].iloc[0], "to_timestamp"):
        raw_series["ts"] = raw_series["period"].apply(lambda p: p.to_timestamp())
    else:
        raw_series["ts"] = pd.to_datetime(raw_series["period"].astype(str))

    print(f"\nPlot diagnostic — inflation range: "
          f"{raw_series[variable].min():.3f} to {raw_series[variable].max():.3f}")
    print(f"First 5 values: {raw_series[variable].head().tolist()}")

    # ── Pivot decomposition ───────────────────────────────────
    hd_sub   = hd_df[hd_df["response"] == variable].copy()

    # Convert date column to timestamp
    def to_ts(d):
        if hasattr(d, "to_timestamp"):
            return d.to_timestamp()
        return pd.Timestamp(str(d))

    hd_sub["ts"] = hd_sub["date"].apply(to_ts)
    hd_pivot = hd_sub.pivot_table(
        index="ts", columns="shock", values="contribution"
    )

    print(f"hd_pivot shape: {hd_pivot.shape}")
    print(f"hd_pivot index range: {hd_pivot.index[0]} to {hd_pivot.index[-1]}")
    for col in hd_pivot.columns:
        print(f"  {col} contribution range: "
              f"{hd_pivot[col].min():.4f} to {hd_pivot[col].max():.4f}")

    # ── Build figure ──────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 9), sharex=False)

    # ── Panel 1: Actual inflation — plotted independently ─────
    ax1.plot(
        raw_series["ts"],
        raw_series[variable],
        color=NAVY,
        linewidth=1.5,
        label="Actual Inflation"
    )
    ax1.axhline(0, color="black", linewidth=0.6, linestyle="--")
    ax1.set_ylabel("Annualised Inflation (%)", fontsize=10)
    ax1.set_title(
        "Historical Shock Decomposition of U.S. Inflation\n"
        "Amber shading = major oil shock episodes",
        fontsize=12
    )
    ax1.legend(fontsize=9)

    # Shade episodes on panel 1
    for episode, (start, end) in OIL_EPISODES.items():
        ax1.axvspan(
            pd.Timestamp(start),
            pd.Timestamp(end),
            alpha=0.13, color=AMBER, zorder=0
        )

    # ── Panel 2: Stacked shock contributions ──────────────────
    colors_map = dict(zip(VAR_VARIABLES, [MAROON, NAVY, FOREST, AMBER]))
    bar_width  = pd.Timedelta(days=55)
    bottom_pos = np.zeros(len(hd_pivot))
    bottom_neg = np.zeros(len(hd_pivot))

    for shock in VAR_VARIABLES:
        if shock not in hd_pivot.columns:
            continue
        vals  = hd_pivot[shock].fillna(0).values.astype(float)
        pos   = np.where(vals > 0, vals, 0.0)
        neg   = np.where(vals < 0, vals, 0.0)
        color = colors_map.get(shock, GREY)

        ax2.bar(hd_pivot.index, pos,
                bottom=bottom_pos,
                color=color, alpha=0.85,
                label=f"{shock} shock",
                width=bar_width)
        ax2.bar(hd_pivot.index, neg,
                bottom=bottom_neg,
                color=color, alpha=0.85,
                width=bar_width)
        bottom_pos = bottom_pos + pos
        bottom_neg = bottom_neg + neg

    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.set_ylabel("Contribution to Inflation (pp)", fontsize=10)
    ax2.set_xlabel("Quarter", fontsize=10)
    ax2.legend(fontsize=9, loc="upper left", ncol=2)

    # Shade episodes on panel 2
    for episode, (start, end) in OIL_EPISODES.items():
        ax2.axvspan(
            pd.Timestamp(start),
            pd.Timestamp(end),
            alpha=0.13, color=AMBER, zorder=0
        )

    plt.tight_layout()
    _save("historical_decomposition.png")

def plot_scenario_analysis(scenario_df: pd.DataFrame) -> None:
    """
    Three-panel plot: mild / moderate / severe disruption scenario.
    Each panel shows the inflation and unemployment response paths.
    This is the 'Iranian war' scenario in defensible form.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=False)
    scenarios  = list(scenario_df["scenario"].unique())

    for ax, scenario in zip(axes, scenarios):
        sub_infl = scenario_df[
            (scenario_df["scenario"] == scenario) &
            (scenario_df["variable"] == "inflation")
        ]
        sub_unemp = scenario_df[
            (scenario_df["scenario"] == scenario) &
            (scenario_df["variable"] == "unemp")
        ]

        ax.plot(sub_infl["quarter"],  sub_infl["response"],
                color=MAROON, linewidth=2, label="Inflation")
        ax.fill_between(
            sub_infl["quarter"],
            sub_infl["ci_lower"], sub_infl["ci_upper"],
            alpha=0.2, color=MAROON
        )
        ax.plot(sub_unemp["quarter"], sub_unemp["response"],
                color=NAVY, linewidth=2, label="Unemployment")
        ax.fill_between(
            sub_unemp["quarter"],
            sub_unemp["ci_lower"], sub_unemp["ci_upper"],
            alpha=0.2, color=NAVY
        )
        ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
        ax.set_title(scenario, fontsize=10, wrap=True)
        ax.set_xlabel("Quarters after shock")
        ax.set_ylabel("% / pp deviation from baseline")
        ax.legend(fontsize=9)

    plt.suptitle(
        "Macroeconomic Impact of Hypothetical Middle East Oil Supply Disruption\n"
        "Based on SVAR IRFs — 95% bootstrap confidence bands",
        fontsize=12
    )
    plt.tight_layout()
    _save("scenario_analysis.png")


def _save(filename: str) -> None:
    path = OUTPUT_FIG / filename
    plt.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close()
    log.info(f"Saved: {path}")