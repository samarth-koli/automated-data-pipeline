"""
cleaning/missing_values.py
--------------------------
Handles missing value detection and imputation for financial OHLCV data.
Strategy is config-driven: forward-fill, backward-fill, mean, or drop.
"""

import logging
import pandas as pd
from typing import Tuple

logger = logging.getLogger("cleaning.missing_values")


def audit_missing(df: pd.DataFrame) -> pd.DataFrame:
    """
    Returns a DataFrame summarizing missing value counts and percentages per column.
    """
    total = len(df)
    summary = pd.DataFrame({
        "missing_count": df.isnull().sum(),
        "missing_pct": (df.isnull().sum() / total * 100).round(2),
    })
    summary = summary[summary["missing_count"] > 0]
    if summary.empty:
        logger.info("No missing values detected.")
    else:
        logger.warning(f"Missing values found:\n{summary}")
    return summary


def handle_missing(df: pd.DataFrame, strategy: str = "ffill", numeric_cols: list = None) -> Tuple[pd.DataFrame, dict]:
    """
    Apply missing value strategy to the DataFrame.

    Strategies:
        ffill  → forward fill (suitable for time series)
        bfill  → backward fill
        mean   → replace with column mean (numeric only)
        drop   → drop rows with any NaN

    Returns:
        cleaned DataFrame + audit metadata dict
    """
    before = df.isnull().sum().sum()
    numeric_cols = numeric_cols or df.select_dtypes(include="number").columns.tolist()

    if strategy == "ffill":
        df = df.sort_index().ffill()
        logger.debug("Applied forward-fill imputation")

    elif strategy == "bfill":
        df = df.sort_index().bfill()
        logger.debug("Applied backward-fill imputation")

    elif strategy == "mean":
        for col in numeric_cols:
            if df[col].isnull().any():
                col_mean = df[col].mean()
                df[col] = df[col].fillna(col_mean)
                logger.debug(f"Mean-filled column '{col}' with {col_mean:.4f}")

    elif strategy == "drop":
        df = df.dropna()
        logger.debug("Dropped rows with NaN values")

    else:
        logger.warning(f"Unknown strategy '{strategy}', no imputation applied")

    after = df.isnull().sum().sum()
    metadata = {
        "strategy": strategy,
        "missing_before": int(before),
        "missing_after": int(after),
        "imputed": int(before - after),
    }
    logger.info(f"Missing value handling complete | {metadata}")
    return df, metadata
