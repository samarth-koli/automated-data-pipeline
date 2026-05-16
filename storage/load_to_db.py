"""
storage/load_to_db.py
---------------------
Handles loading of DataFrames into SQLite tables via SQLAlchemy.
Supports upsert-style (INSERT OR REPLACE on conflict) and append modes.
"""

import logging
from datetime import datetime
from typing import Optional

import pandas as pd
from sqlalchemy.engine import Engine

logger = logging.getLogger("storage.load_to_db")


def _sqlite_upsert(table, conn, keys, data_iter):
    """
    Custom insert method for pandas to_sql that uses
    INSERT OR REPLACE to handle UNIQUE constraint conflicts in SQLite.
    """
    from sqlalchemy import text

    data = [dict(zip(keys, row)) for row in data_iter]
    if not data:
        return

    columns = ", ".join(f'"{k}"' for k in keys)
    placeholders = ", ".join(f":{k}" for k in keys)
    stmt = text(f'INSERT OR REPLACE INTO "{table.name}" ({columns}) VALUES ({placeholders})')
    conn.execute(stmt, data)


def load_dataframe(
    df: pd.DataFrame,
    table_name: str,
    engine: Engine,
    if_exists: str = "append",
    index: bool = True,
    index_label: str = "Date",
    chunksize: int = 200,
) -> int:
    """
    Load a DataFrame into the specified database table.

    Args:
        df:           DataFrame to persist
        table_name:   Target table name
        engine:       SQLAlchemy engine
        if_exists:    'append' | 'replace' | 'fail'
        index:        Whether to write the index as a column
        index_label:  Name for the index column
        chunksize:    Rows per batch insert

    Returns:
        Number of rows written
    """
    if df.empty:
        logger.warning(f"Empty DataFrame — skipping load to '{table_name}'")
        return 0

    # Convert DatetimeIndex to string for SQLite compatibility
    df_copy = df.copy()
    if isinstance(df_copy.index, pd.DatetimeIndex):
        df_copy.index = df_copy.index.astype(str)

    # Convert boolean columns to int for SQLite
    for col in df_copy.select_dtypes(include="bool").columns:
        df_copy[col] = df_copy[col].astype(int)

    # Use upsert for append mode to handle UNIQUE constraint conflicts,
    # use standard method for replace mode (which drops & recreates table).
    insert_method = _sqlite_upsert if if_exists == "append" else "multi"

    try:
        df_copy.to_sql(
            name=table_name,
            con=engine,
            if_exists=if_exists,
            index=index,
            index_label=index_label,
            chunksize=chunksize,
            method=insert_method,
        )
        rows = len(df_copy)
        logger.info(f"Loaded {rows} rows → '{table_name}'")
        return rows
    except Exception as e:
        logger.error(f"Failed to load data to '{table_name}': {e}")
        raise


def log_pipeline_run(
    engine: Engine,
    stage: str,
    status: str,
    duration_s: float = 0.0,
    message: str = "",
    run_date: Optional[str] = None,
) -> None:
    """
    Record a pipeline stage execution in the pipeline_runs audit table.
    """
    run_date = run_date or datetime.utcnow().strftime("%Y-%m-%d")
    record = pd.DataFrame([{
        "RunDate": run_date,
        "Stage": stage,
        "Status": status,
        "Duration_s": round(duration_s, 3),
        "Message": message,
    }])
    try:
        record.to_sql("pipeline_runs", con=engine, if_exists="append", index=False)
        logger.debug(f"Pipeline run logged | stage={stage} | status={status}")
    except Exception as e:
        logger.error(f"Failed to log pipeline run: {e}")
