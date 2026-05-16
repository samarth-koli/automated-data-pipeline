"""
ingestion/file_loader.py
------------------------
Loads data from local files (CSV, Excel, Parquet, JSON).
Used for manual data drops or supplementary datasets.
"""

import logging
import pandas as pd
from pathlib import Path
from typing import Optional

logger = logging.getLogger("ingestion.file_loader")

SUPPORTED_FORMATS = {
    ".csv": pd.read_csv,
    ".xlsx": pd.read_excel,
    ".xls": pd.read_excel,
    ".parquet": pd.read_parquet,
    ".json": pd.read_json,
}


def load_file(file_path: str, **kwargs) -> Optional[pd.DataFrame]:
    """
    Load a local file into a DataFrame based on its extension.
    """
    path = Path(file_path)
    if not path.exists():
        logger.error(f"File not found: {file_path}")
        return None

    ext = path.suffix.lower()
    reader = SUPPORTED_FORMATS.get(ext)
    if reader is None:
        logger.error(f"Unsupported file format: {ext}")
        return None

    try:
        df = reader(file_path, **kwargs)
        logger.info(f"Loaded file: {file_path} | rows={len(df)} | cols={list(df.columns)}")
        return df
    except Exception as e:
        logger.error(f"Failed to load {file_path}: {e}")
        return None


def load_all_raw(raw_dir: str, source: str, run_date: str) -> pd.DataFrame:
    """
    Load and concatenate all Parquet files for a given source and run date.
    """
    base = Path(raw_dir) / source / run_date
    files = list(base.glob("*.parquet"))

    if not files:
        logger.warning(f"No parquet files found at {base}")
        return pd.DataFrame()

    frames = []
    for f in files:
        df = pd.read_parquet(f)
        frames.append(df)
        logger.debug(f"Loaded {f.name} | rows={len(df)}")

    combined = pd.concat(frames, ignore_index=False)
    logger.info(f"Combined {len(files)} files | total rows={len(combined)}")
    return combined
