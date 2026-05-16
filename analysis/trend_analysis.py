"""
analysis/trend_analysis.py
---------------------------
Detects price trends, momentum signals, and support/resistance levels.
Outputs human-readable signal labels used by the AI insight layer.
"""

import logging
import numpy as np
import pandas as pd
from typing import Dict, List

logger = logging.getLogger("analysis.trend_analysis")


def classify_trend(series: pd.Series, short_window: int = 20, long_window: int = 50) -> str:
    """
    Simple trend classification based on SMA crossover.
    Returns: BULLISH | BEARISH | NEUTRAL
    """
    if len(series) < long_window:
        return "NEUTRAL"
    sma_short = series.rolling(short_window).mean().iloc[-1]
    sma_long = series.rolling(long_window).mean().iloc[-1]
    if sma_short > sma_long * 1.01:
        return "BULLISH"
    elif sma_short < sma_long * 0.99:
        return "BEARISH"
    return "NEUTRAL"


def rsi_signal(rsi_value: float) -> str:
    """Map RSI to signal label."""
    if pd.isna(rsi_value):
        return "UNKNOWN"
    if rsi_value >= 70:
        return "OVERBOUGHT"
    elif rsi_value <= 30:
        return "OVERSOLD"
    return "NEUTRAL"


def macd_signal(macd: float, signal: float) -> str:
    """MACD crossover signal."""
    if pd.isna(macd) or pd.isna(signal):
        return "UNKNOWN"
    if macd > signal:
        return "BULLISH"
    elif macd < signal:
        return "BEARISH"
    return "NEUTRAL"


def compute_support_resistance(series: pd.Series, window: int = 20) -> Dict:
    """Compute recent support and resistance levels."""
    recent = series.tail(window)
    return {
        "support": round(float(recent.min()), 2),
        "resistance": round(float(recent.max()), 2),
        "current": round(float(series.iloc[-1]), 2),
    }


def analyze_ticker(group: pd.DataFrame) -> Dict:
    """Full trend analysis for a single ticker."""
    group = group.sort_index()
    close = group["Close"].dropna()

    rsi_latest = group["RSI_14"].iloc[-1] if "RSI_14" in group.columns else float("nan")
    macd_latest = group["MACD"].iloc[-1] if "MACD" in group.columns else float("nan")
    macd_sig_latest = group["MACD_Signal"].iloc[-1] if "MACD_Signal" in group.columns else float("nan")

    return {
        "Trend": classify_trend(close),
        "RSI_Signal": rsi_signal(rsi_latest),
        "MACD_Signal": macd_signal(macd_latest, macd_sig_latest),
        "RSI_Value": round(float(rsi_latest), 2) if not pd.isna(rsi_latest) else None,
        **compute_support_resistance(close),
    }


def run_trend_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run trend analysis across all tickers.
    Returns a summary DataFrame with signal columns per ticker.
    """
    logger.info("Trend analysis started")
    records = []
    for ticker, group in df.groupby("Ticker"):
        analysis = analyze_ticker(group)
        analysis["Ticker"] = ticker
        records.append(analysis)

    result = pd.DataFrame(records).set_index("Ticker")
    logger.info(f"Trend analysis complete | tickers={len(result)}")
    return result
