"""
transformation/aggregations.py
--------------------------------
Produces aggregated views: weekly, monthly summaries and cross-ticker comparisons.
Output is analytics-ready for KPI and reporting layers.
"""

import logging
import pandas as pd

logger = logging.getLogger("transformation.aggregations")


def aggregate_weekly(df: pd.DataFrame) -> pd.DataFrame:
    """OHLCV weekly aggregation per ticker."""
    agg_rules = {
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Volume": "sum",
    }
    optional_cols = {
        "DailyReturn_Pct": "sum",
        "Volatility_7d": "mean",
    }
    for col, func in optional_cols.items():
        if col in df.columns:
            agg_rules[col] = func

    weekly = (
        df.groupby("Ticker")
        .resample("W")
        .agg(agg_rules)
        .reset_index()
    )
    weekly.rename(columns={"DailyReturn_Pct": "WeeklyReturn_Pct"}, errors="ignore")
    logger.info(f"Weekly aggregation | rows={len(weekly)}")
    return weekly


def aggregate_monthly(df: pd.DataFrame) -> pd.DataFrame:
    """OHLCV monthly aggregation per ticker."""
    agg_rules = {
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Volume": "sum",
    }
    optional_cols = {
        "DailyReturn_Pct": "sum",
        "Volatility_30d": "mean",
    }
    for col, func in optional_cols.items():
        if col in df.columns:
            agg_rules[col] = func

    monthly = (
        df.groupby("Ticker")
        .resample("ME")
        .agg(agg_rules)
        .reset_index()
    )
    logger.info(f"Monthly aggregation | rows={len(monthly)}")
    return monthly


def compute_correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute rolling close-price correlation matrix across tickers.
    Returns a wide-format pivot of Close prices, then correlation matrix.
    """
    pivot = df.pivot_table(index="Date", columns="Ticker", values="Close")
    corr = pivot.pct_change().corr().round(4)
    logger.info(f"Correlation matrix computed | shape={corr.shape}")
    return corr


def compute_sector_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Summary stats per ticker: total return, max drawdown, avg volume, volatility.
    """
    records = []
    for ticker, group in df.groupby("Ticker"):
        group = group.sort_index()
        close = group["Close"]
        total_return = ((close.iloc[-1] - close.iloc[0]) / close.iloc[0] * 100).round(2) if len(close) > 1 else None

        # Max Drawdown
        rolling_max = close.cummax()
        drawdown = (close - rolling_max) / rolling_max * 100
        max_drawdown = drawdown.min().round(2)

        records.append({
            "Ticker": ticker,
            "StartPrice": round(close.iloc[0], 2),
            "EndPrice": round(close.iloc[-1], 2),
            "TotalReturn_Pct": total_return,
            "MaxDrawdown_Pct": max_drawdown,
            "AvgVolume": int(group["Volume"].mean()),
            "AvgDailyReturn_Pct": round(group["DailyReturn_Pct"].mean(), 4) if "DailyReturn_Pct" in group else None,
            "Volatility_30d_Avg": round(group["Volatility_30d"].mean(), 4) if "Volatility_30d" in group.columns else None,
            "DataPoints": len(group),
        })

    summary_df = pd.DataFrame(records).set_index("Ticker")
    logger.info(f"Sector summary computed | tickers={len(summary_df)}")
    return summary_df
