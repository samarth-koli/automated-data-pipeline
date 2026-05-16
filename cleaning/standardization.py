"""
cleaning/standardization.py
----------------------------
Standardizes schema, data types, column names, and date formats
across all financial data sources.
"""

import logging
import pandas as pd
from typing import Dict

logger = logging.getLogger("cleaning.standardization")

EXPECTED_COLUMNS = ["Open", "High", "Low", "Close", "Volume", "Ticker"]
NUMERIC_COLS = ["Open", "High", "Low", "Close", "Volume"]


def standardize_schema(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure all expected columns exist. Fill missing with NaN.
    """
    for col in EXPECTED_COLUMNS:
        if col not in df.columns:
            logger.warning(f"Expected column '{col}' missing — filling with NaN")
            df[col] = float("nan")
    return df


def standardize_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Enforce correct data types for financial columns.
    """
    for col in NUMERIC_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "Ticker" in df.columns:
        df["Ticker"] = df["Ticker"].astype(str).str.upper().str.strip()

    return df


def standardize_index(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure the DataFrame index is a DatetimeIndex with UTC timezone stripped.
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index, errors="coerce")

    # Strip timezone info for SQLite compatibility
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)

    df.index.name = "Date"
    df = df.sort_index()
    return df


def add_metadata_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add pipeline metadata columns for traceability.
    """
    df["DayOfWeek"] = df.index.day_name()
    df["Month"] = df.index.month
    df["Year"] = df.index.year
    df["Quarter"] = df.index.quarter
    return df


def run_standardization(df: pd.DataFrame) -> pd.DataFrame:
    """
    Full standardization pipeline. Returns a clean, typed, indexed DataFrame.
    """
    logger.info(f"Standardizing DataFrame | shape={df.shape}")
    df = standardize_schema(df)
    df = standardize_dtypes(df)
    df = standardize_index(df)
    df = add_metadata_columns(df)
    logger.info(f"Standardization complete | shape={df.shape}")
    return df
