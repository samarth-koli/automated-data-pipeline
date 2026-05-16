"""
cleaning/outliers.py
--------------------
Detects and handles outliers in OHLCV financial data.
Supports IQR and Z-score methods. Outliers are flagged, not silently dropped.
"""

import logging
import numpy as np
import pandas as pd
from typing import Tuple, List

logger = logging.getLogger("cleaning.outliers")

PRICE_COLS = ["Open", "High", "Low", "Close"]


def detect_outliers_iqr(series: pd.Series, threshold: float = 1.5) -> pd.Series:
    """
    Returns a boolean mask where True = outlier (IQR method).
    """
    Q1 = series.quantile(0.25)
    Q3 = series.quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - threshold * IQR
    upper = Q3 + threshold * IQR
    return (series < lower) | (series > upper)


def detect_outliers_zscore(series: pd.Series, threshold: float = 3.0) -> pd.Series:
    """
    Returns a boolean mask where True = outlier (Z-score method).
    """
    z_scores = np.abs((series - series.mean()) / series.std())
    return z_scores > threshold


def flag_outliers(
    df: pd.DataFrame,
    cols: List[str] = None,
    method: str = "iqr",
    threshold: float = 1.5,
) -> pd.DataFrame:
    """
    Adds an 'IsOutlier' boolean column to the DataFrame.
    An outlier row is one where ANY of the specified columns is an outlier.
    """
    cols = cols or PRICE_COLS
    outlier_mask = pd.Series(False, index=df.index)

    for col in cols:
        if col not in df.columns:
            continue
        if method == "iqr":
            mask = detect_outliers_iqr(df[col], threshold)
        elif method == "zscore":
            mask = detect_outliers_zscore(df[col], threshold)
        else:
            logger.warning(f"Unknown outlier method: {method}")
            continue
        count = mask.sum()
        if count > 0:
            logger.warning(f"Outliers in '{col}' ({method}): {count} rows")
        outlier_mask |= mask

    df["IsOutlier"] = outlier_mask
    total = outlier_mask.sum()
    logger.info(f"Total outlier rows flagged: {total} / {len(df)}")
    return df


def handle_outliers(
    df: pd.DataFrame,
    strategy: str = "flag",
    method: str = "iqr",
    threshold: float = 1.5,
) -> Tuple[pd.DataFrame, dict]:
    """
    Apply outlier handling strategy.

    Strategies:
        flag  → add IsOutlier column (non-destructive, recommended)
        cap   → winsorize to IQR bounds
        drop  → remove outlier rows
    """
    df = flag_outliers(df, method=method, threshold=threshold)
    outlier_count = int(df["IsOutlier"].sum())

    if strategy == "flag":
        logger.info("Outlier strategy: FLAG only (non-destructive)")

    elif strategy == "cap":
        for col in PRICE_COLS:
            if col not in df.columns:
                continue
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - threshold * IQR
            upper = Q3 + threshold * IQR
            df[col] = df[col].clip(lower=lower, upper=upper)
        logger.info("Outlier strategy: CAP (winsorized to IQR bounds)")

    elif strategy == "drop":
        before = len(df)
        df = df[~df["IsOutlier"]]
        logger.info(f"Outlier strategy: DROP | removed {before - len(df)} rows")

    metadata = {
        "method": method,
        "strategy": strategy,
        "threshold": threshold,
        "outliers_detected": outlier_count,
    }
    return df, metadata
