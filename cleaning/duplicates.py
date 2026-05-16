"""
cleaning/duplicates.py
----------------------
Detects and removes duplicate records in financial datasets.
Subset-based deduplication to handle ticker + date combinations.
"""

import logging
import pandas as pd
from typing import Tuple, List, Optional

logger = logging.getLogger("cleaning.duplicates")


def audit_duplicates(df: pd.DataFrame, subset: Optional[List[str]] = None) -> int:
    """
    Returns the count of duplicate rows based on specified subset columns.
    """
    count = df.duplicated(subset=subset).sum()
    if count > 0:
        logger.warning(f"Found {count} duplicate rows (subset={subset})")
    else:
        logger.info("No duplicates found")
    return int(count)


def remove_duplicates(
    df: pd.DataFrame,
    subset: Optional[List[str]] = None,
    keep: str = "last",
) -> Tuple[pd.DataFrame, dict]:
    """
    Remove duplicate rows.

    Args:
        subset: Columns to consider for identifying duplicates.
                For stock data, typically ["Date", "Ticker"]
        keep:   'first' | 'last' | False (drop all)

    Returns:
        Deduplicated DataFrame + metadata dict
    """
    before = len(df)

    # Handle case where subset columns are in the index (e.g., "Date" as DatetimeIndex)
    reset_needed = False
    if subset:
        index_name = df.index.name
        missing_cols = [c for c in subset if c not in df.columns]
        if missing_cols and index_name in missing_cols:
            df = df.reset_index()
            reset_needed = True
        # Filter subset to only columns that exist
        subset = [c for c in subset if c in df.columns]
        if not subset:
            subset = None

    df = df[~df.duplicated(subset=subset, keep=keep)]

    # Restore index if we reset it
    if reset_needed and "Date" in df.columns:
        df = df.set_index("Date")

    after = len(df)
    removed = before - after

    metadata = {
        "rows_before": before,
        "rows_after": after,
        "duplicates_removed": removed,
        "subset": subset,
        "keep_strategy": keep,
    }
    logger.info(f"Deduplication complete | removed={removed} rows | {metadata}")
    return df, metadata
