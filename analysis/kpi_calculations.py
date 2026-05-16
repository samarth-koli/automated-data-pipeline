"""
analysis/kpi_calculations.py
------------------------------
Computes financial KPIs per ticker: returns, drawdown, Sharpe, volatility metrics.
All values are ready for dashboard and report consumption.
"""

import logging
import numpy as np
import pandas as pd
from typing import Dict

logger = logging.getLogger("analysis.kpi_calculations")

RISK_FREE_RATE = 0.05  # 5% annualized (adjust for your region)
TRADING_DAYS = 252


def compute_total_return(series: pd.Series) -> float:
    if len(series) < 2:
        return 0.0
    return round((series.iloc[-1] - series.iloc[0]) / series.iloc[0] * 100, 2)


def compute_cagr(series: pd.Series) -> float:
    if len(series) < 2:
        return 0.0
    years = len(series) / TRADING_DAYS
    if years == 0:
        return 0.0
    return round(((series.iloc[-1] / series.iloc[0]) ** (1 / years) - 1) * 100, 2)


def compute_max_drawdown(series: pd.Series) -> float:
    rolling_max = series.cummax()
    drawdown = (series - rolling_max) / rolling_max * 100
    return round(drawdown.min(), 2)


def compute_sharpe_ratio(returns: pd.Series, risk_free: float = RISK_FREE_RATE) -> float:
    daily_rf = risk_free / TRADING_DAYS
    excess = returns - daily_rf
    if excess.std() == 0:
        return 0.0
    return round((excess.mean() / excess.std()) * np.sqrt(TRADING_DAYS), 4)


def compute_sortino_ratio(returns: pd.Series, risk_free: float = RISK_FREE_RATE) -> float:
    daily_rf = risk_free / TRADING_DAYS
    excess = returns - daily_rf
    downside_std = excess[excess < 0].std()
    if downside_std == 0:
        return 0.0
    return round((excess.mean() / downside_std) * np.sqrt(TRADING_DAYS), 4)


def compute_win_rate(returns: pd.Series) -> float:
    if returns.empty:
        return 0.0
    return round((returns > 0).sum() / len(returns) * 100, 2)


def compute_kpis_for_ticker(group: pd.DataFrame) -> Dict:
    group = group.sort_index()
    close = group["Close"].dropna()
    if close.empty:
        return {}

    daily_returns = close.pct_change().dropna()

    return {
        "StartPrice": round(float(close.iloc[0]), 2),
        "EndPrice": round(float(close.iloc[-1]), 2),
        "TotalReturn_Pct": compute_total_return(close),
        "CAGR_Pct": compute_cagr(close),
        "MaxDrawdown_Pct": compute_max_drawdown(close),
        "SharpeRatio": compute_sharpe_ratio(daily_returns),
        "SortinoRatio": compute_sortino_ratio(daily_returns),
        "WinRate_Pct": compute_win_rate(daily_returns),
        "AvgDailyReturn_Pct": round(float(daily_returns.mean() * 100), 4),
        "Volatility_Ann_Pct": round(float(daily_returns.std() * np.sqrt(TRADING_DAYS) * 100), 2),
        "AvgVolume": int(group["Volume"].mean()) if "Volume" in group else 0,
        "DataPoints": len(close),
        "DateFrom": str(close.index.min().date()),
        "DateTo": str(close.index.max().date()),
    }


def run_kpi_calculations(df: pd.DataFrame, run_date: str = None) -> pd.DataFrame:
    """
    Compute KPIs for all tickers in the DataFrame.
    Returns a KPI summary DataFrame indexed by Ticker.
    """
    from datetime import datetime
    run_date = run_date or datetime.utcnow().strftime("%Y-%m-%d")

    logger.info("KPI calculation started")
    records = []
    for ticker, group in df.groupby("Ticker"):
        kpis = compute_kpis_for_ticker(group)
        if kpis:
            kpis["Ticker"] = ticker
            kpis["RunDate"] = run_date
            records.append(kpis)

    kpi_df = pd.DataFrame(records).set_index("Ticker")
    logger.info(f"KPI calculation complete | tickers={len(kpi_df)}")
    return kpi_df
