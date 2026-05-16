"""
prediction/feature_builder.py
-------------------------------
Builds ML-ready feature matrices from transformed stock data.
Handles lagged features, technical indicators, temporal features,
and train/test splitting with no data leakage.
"""

import logging
import numpy as np
import pandas as pd
from typing import Tuple, List, Optional

logger = logging.getLogger("prediction.feature_builder")

# ── Default feature configuration ────────────────────────
DEFAULT_LAG_DAYS = [1, 2, 3, 5, 7, 14, 21, 30]
DEFAULT_ROLLING_WINDOWS = [5, 10, 20, 50]


def build_lag_features(group: pd.DataFrame, lag_days: List[int] = None) -> pd.DataFrame:
    """
    Create lagged close price and return features for a single ticker.
    """
    lag_days = lag_days or DEFAULT_LAG_DAYS
    df = group.copy()

    for lag in lag_days:
        df[f"Close_Lag_{lag}"] = df["Close"].shift(lag)
        df[f"Return_Lag_{lag}"] = df["Close"].pct_change(lag)

    return df


def build_rolling_features(group: pd.DataFrame, windows: List[int] = None) -> pd.DataFrame:
    """
    Create rolling statistical features: mean, std, min, max of close price.
    """
    windows = windows or DEFAULT_ROLLING_WINDOWS
    df = group.copy()

    for w in windows:
        df[f"RollingMean_{w}"] = df["Close"].rolling(w).mean()
        df[f"RollingStd_{w}"] = df["Close"].rolling(w).std()
        df[f"RollingMin_{w}"] = df["Close"].rolling(w).min()
        df[f"RollingMax_{w}"] = df["Close"].rolling(w).max()
        # Price position within rolling range
        range_ = df[f"RollingMax_{w}"] - df[f"RollingMin_{w}"]
        df[f"RollingPosition_{w}"] = (df["Close"] - df[f"RollingMin_{w}"]) / range_.replace(0, np.nan)

    return df


def build_volume_features(group: pd.DataFrame) -> pd.DataFrame:
    """Volume-based features: relative volume, volume momentum."""
    df = group.copy()

    if "Volume" in df.columns:
        df["Volume_SMA_10"] = df["Volume"].rolling(10).mean()
        df["Volume_SMA_20"] = df["Volume"].rolling(20).mean()
        vol_sma = df["Volume_SMA_10"].replace(0, np.nan)
        df["RelativeVolume"] = df["Volume"] / vol_sma
        df["VolumeChange"] = df["Volume"].pct_change()

    return df


def build_temporal_features(group: pd.DataFrame) -> pd.DataFrame:
    """Calendar/temporal features: day of week, month, quarter."""
    df = group.copy()

    if isinstance(df.index, pd.DatetimeIndex):
        idx = df.index
    elif "Date" in df.columns:
        idx = pd.to_datetime(df["Date"])
    else:
        return df

    df["DayOfWeek"] = idx.dayofweek
    df["Month"] = idx.month
    df["Quarter"] = idx.quarter
    df["DayOfMonth"] = idx.day
    df["WeekOfYear"] = idx.isocalendar().week.astype(int).values

    return df


def build_target(group: pd.DataFrame, horizon: int = 7) -> pd.DataFrame:
    """
    Create the prediction target: future N-day return.
    Positive return → potential BUY, negative → potential SELL.
    """
    df = group.copy()
    df[f"Target_Return_{horizon}d"] = (
        df["Close"].shift(-horizon) / df["Close"] - 1
    ) * 100  # percentage
    # Binary classification target
    df[f"Target_Direction_{horizon}d"] = (df[f"Target_Return_{horizon}d"] > 0).astype(int)
    return df


def build_feature_matrix(
    df: pd.DataFrame,
    horizon: int = 7,
    lag_days: List[int] = None,
    rolling_windows: List[int] = None,
) -> pd.DataFrame:
    """
    Build the complete ML feature matrix for all tickers.
    Applies all feature engineering per-ticker to avoid cross-contamination.

    Args:
        df: DataFrame with columns [Close, High, Low, Open, Volume, Ticker, ...]
            and technical indicators (RSI_14, MACD, SMA_*, etc.)
        horizon: Number of days ahead to predict
        lag_days: List of lag periods for price features
        rolling_windows: List of rolling window sizes

    Returns:
        DataFrame with all features and target columns, NaN rows from
        lagging/shifting NOT yet dropped.
    """
    logger.info(f"Building feature matrix | horizon={horizon}d | tickers={df['Ticker'].nunique() if 'Ticker' in df.columns else 'unknown'}")

    result_frames = []
    ticker_col = "Ticker" if "Ticker" in df.columns else None

    groups = df.groupby(ticker_col) if ticker_col else [(None, df)]

    for ticker, group in groups:
        g = group.copy()
        g = build_lag_features(g, lag_days)
        g = build_rolling_features(g, rolling_windows)
        g = build_volume_features(g)
        g = build_temporal_features(g)
        g = build_target(g, horizon)
        result_frames.append(g)

    result = pd.concat(result_frames)
    logger.info(f"Feature matrix built | shape={result.shape}")
    return result


def get_feature_columns(df: pd.DataFrame, horizon: int = 7) -> List[str]:
    """
    Return the list of feature column names (excluding targets, metadata, and raw price cols).
    """
    exclude_prefixes = ("Target_",)
    exclude_cols = {"Date", "Ticker", "FetchedAt", "IsOutlier"}

    feature_cols = []
    for col in df.columns:
        if col in exclude_cols:
            continue
        if any(col.startswith(p) for p in exclude_prefixes):
            continue
        # Keep numeric columns only
        if df[col].dtype in [np.float64, np.float32, np.int64, np.int32, float, int]:
            feature_cols.append(col)

    return feature_cols


def prepare_train_test(
    df: pd.DataFrame,
    ticker: str,
    horizon: int = 7,
    train_ratio: float = 0.8,
    feature_cols: Optional[List[str]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.DatetimeIndex, pd.DatetimeIndex]:
    """
    Prepare train/test splits for a single ticker.
    Splits chronologically (no shuffle) to avoid data leakage.

    Returns:
        X_train, X_test, y_train, y_test, train_dates, test_dates
    """
    ticker_df = df[df["Ticker"] == ticker].copy() if "Ticker" in df.columns else df.copy()
    ticker_df = ticker_df.sort_index()

    target_col = f"Target_Return_{horizon}d"
    if target_col not in ticker_df.columns:
        raise ValueError(f"Target column '{target_col}' not found. Run build_feature_matrix first.")

    if feature_cols is None:
        feature_cols = get_feature_columns(ticker_df, horizon)

    # Drop rows with NaN in features or target
    valid_mask = ticker_df[feature_cols + [target_col]].notna().all(axis=1)
    clean_df = ticker_df[valid_mask]

    if len(clean_df) < 30:
        logger.warning(f"Insufficient data for {ticker}: {len(clean_df)} rows after cleaning")
        return None, None, None, None, None, None

    split_idx = int(len(clean_df) * train_ratio)

    X_train = clean_df.iloc[:split_idx][feature_cols].values
    X_test = clean_df.iloc[split_idx:][feature_cols].values
    y_train = clean_df.iloc[:split_idx][target_col].values
    y_test = clean_df.iloc[split_idx:][target_col].values

    train_dates = clean_df.index[:split_idx]
    test_dates = clean_df.index[split_idx:]

    logger.debug(f"{ticker} | train={len(X_train)} | test={len(X_test)} | features={len(feature_cols)}")

    return X_train, X_test, y_train, y_test, train_dates, test_dates


def prepare_lstm_sequences(
    X: np.ndarray,
    y: np.ndarray,
    sequence_length: int = 30,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Reshape flat feature arrays into LSTM-compatible 3D sequences.
    Input shape: (samples, features) → Output shape: (samples - seq_len, seq_len, features)
    """
    if X is None or len(X) < sequence_length + 1:
        return None, None

    X_seq, y_seq = [], []
    for i in range(sequence_length, len(X)):
        X_seq.append(X[i - sequence_length:i])
        y_seq.append(y[i])

    return np.array(X_seq), np.array(y_seq)
