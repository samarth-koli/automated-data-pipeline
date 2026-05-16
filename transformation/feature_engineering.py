"""
transformation/feature_engineering.py
--------------------------------------
Computes technical indicators and derived features for financial analysis.
All calculations are vectorized using pandas/numpy.
"""

import logging
import numpy as np
import pandas as pd
from typing import List

logger = logging.getLogger("transformation.feature_engineering")


def add_moving_averages(df: pd.DataFrame, periods: List[int] = [20, 50, 200]) -> pd.DataFrame:
    """Simple and Exponential Moving Averages per Ticker."""
    for ticker, group in df.groupby("Ticker"):
        idx = group.index
        for p in periods:
            if len(group) >= p:
                df.loc[idx, f"SMA_{p}"] = group["Close"].rolling(window=p).mean()
                df.loc[idx, f"EMA_{p}"] = group["Close"].ewm(span=p, adjust=False).mean()
    logger.debug(f"Added MAs for periods: {periods}")
    return df


def add_rsi(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """Relative Strength Index (RSI)."""
    for ticker, group in df.groupby("Ticker"):
        idx = group.index
        delta = group["Close"].diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        avg_gain = gain.rolling(window=period, min_periods=period).mean()
        avg_loss = loss.rolling(window=period, min_periods=period).mean()
        rs = avg_gain / avg_loss.replace(0, np.nan)
        rsi = 100 - (100 / (1 + rs))
        df.loc[idx, "RSI_14"] = rsi
    logger.debug("Added RSI_14")
    return df


def add_macd(df: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    """MACD line, Signal line, and Histogram."""
    for ticker, group in df.groupby("Ticker"):
        idx = group.index
        ema_fast = group["Close"].ewm(span=fast, adjust=False).mean()
        ema_slow = group["Close"].ewm(span=slow, adjust=False).mean()
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=signal, adjust=False).mean()
        df.loc[idx, "MACD"] = macd_line
        df.loc[idx, "MACD_Signal"] = signal_line
        df.loc[idx, "MACD_Hist"] = macd_line - signal_line
    logger.debug("Added MACD indicators")
    return df


def add_bollinger_bands(df: pd.DataFrame, period: int = 20, std_dev: float = 2.0) -> pd.DataFrame:
    """Bollinger Bands: upper, middle (SMA), lower."""
    for ticker, group in df.groupby("Ticker"):
        idx = group.index
        sma = group["Close"].rolling(window=period).mean()
        std = group["Close"].rolling(window=period).std()
        df.loc[idx, "BB_Upper"] = sma + std_dev * std
        df.loc[idx, "BB_Middle"] = sma
        df.loc[idx, "BB_Lower"] = sma - std_dev * std
        df.loc[idx, "BB_Width"] = (df.loc[idx, "BB_Upper"] - df.loc[idx, "BB_Lower"]) / sma
    logger.debug("Added Bollinger Bands")
    return df


def add_volatility(df: pd.DataFrame, windows: List[int] = [7, 14, 30]) -> pd.DataFrame:
    """Rolling annualized volatility (standard deviation of log returns)."""
    for ticker, group in df.groupby("Ticker"):
        idx = group.index
        log_returns = np.log(group["Close"] / group["Close"].shift(1))
        for w in windows:
            df.loc[idx, f"Volatility_{w}d"] = log_returns.rolling(w).std() * np.sqrt(252)
    logger.debug(f"Added volatility for windows: {windows}")
    return df


def add_daily_returns(df: pd.DataFrame) -> pd.DataFrame:
    """Daily percentage and log returns."""
    for ticker, group in df.groupby("Ticker"):
        idx = group.index
        df.loc[idx, "DailyReturn_Pct"] = group["Close"].pct_change() * 100
        df.loc[idx, "DailyReturn_Log"] = np.log(group["Close"] / group["Close"].shift(1))
    logger.debug("Added daily returns")
    return df


def add_price_position(df: pd.DataFrame, window: int = 52) -> pd.DataFrame:
    """52-week high/low and price position within that range."""
    for ticker, group in df.groupby("Ticker"):
        idx = group.index
        rolling_high = group["High"].rolling(window=window * 5, min_periods=1).max()
        rolling_low = group["Low"].rolling(window=window * 5, min_periods=1).min()
        df.loc[idx, f"High_{window}W"] = rolling_high
        df.loc[idx, f"Low_{window}W"] = rolling_low
        range_ = rolling_high - rolling_low
        df.loc[idx, "PricePosition"] = ((group["Close"] - rolling_low) / range_.replace(0, np.nan)).round(4)
    logger.debug("Added price position features")
    return df


def run_feature_engineering(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """
    Execute full feature engineering pipeline.
    """
    logger.info(f"Feature engineering started | shape={df.shape}")
    ma_periods = config.get("transformation", {}).get("ma_periods", [20, 50, 200])
    vol_windows = config.get("transformation", {}).get("rolling_windows", [7, 14, 30])

    df = add_daily_returns(df)
    df = add_moving_averages(df, periods=ma_periods)
    df = add_rsi(df)
    df = add_macd(df)
    df = add_bollinger_bands(df)
    df = add_volatility(df, windows=vol_windows)
    df = add_price_position(df)

    logger.info(f"Feature engineering complete | shape={df.shape} | new_cols={df.shape[1]}")
    return df
