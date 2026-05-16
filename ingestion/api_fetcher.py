"""
ingestion/api_fetcher.py
------------------------
Fetches financial data from yfinance (stocks, crypto, macro indices).
Supports batch fetching with retry logic and raw data persistence.
"""

import os
import time
import logging
import pandas as pd
import yfinance as yf
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional

logger = logging.getLogger("ingestion.api_fetcher")


class FinancialDataFetcher:
    """
    Fetches OHLCV data from Yahoo Finance for stocks, crypto, and macro indicators.
    Saves raw data as Parquet files partitioned by ticker and run date.
    """

    def __init__(self, config: dict):
        self.config = config
        self.raw_base = Path(config["paths"]["raw_data"])
        self.run_date = datetime.utcnow().strftime("%Y-%m-%d")

    def _save_raw(self, df: pd.DataFrame, source: str, ticker: str) -> Path:
        """Persist raw DataFrame to Parquet."""
        out_dir = self.raw_base / source / self.run_date
        out_dir.mkdir(parents=True, exist_ok=True)
        safe_ticker = ticker.replace("^", "IDX_").replace("=", "_").replace("-", "_")
        out_path = out_dir / f"{safe_ticker}.parquet"
        df.to_parquet(out_path, index=True)
        logger.info(f"Raw data saved → {out_path} | rows={len(df)}")
        return out_path

    def fetch_ticker(
        self,
        ticker: str,
        period: str = "3mo",
        interval: str = "1d",
        retries: int = 3,
        backoff: float = 2.0,
    ) -> Optional[pd.DataFrame]:
        """
        Fetch OHLCV + metadata for a single ticker.
        Returns None on failure after all retries.
        """
        for attempt in range(1, retries + 1):
            try:
                logger.debug(f"Fetching {ticker} | attempt={attempt}")
                tkr = yf.Ticker(ticker)
                df = tkr.history(period=period, interval=interval, auto_adjust=True)

                if df.empty:
                    logger.warning(f"Empty response for {ticker}")
                    return None

                df.index = pd.to_datetime(df.index)
                df.index.name = "Date"
                df["Ticker"] = ticker
                df["FetchedAt"] = datetime.utcnow()
                df = df[["Open", "High", "Low", "Close", "Volume", "Ticker", "FetchedAt"]]
                logger.info(f"Fetched {ticker} | rows={len(df)} | period={period}")
                return df

            except Exception as e:
                logger.error(f"Error fetching {ticker} attempt {attempt}: {e}")
                if attempt < retries:
                    time.sleep(backoff * attempt)

        logger.critical(f"All retries exhausted for {ticker}")
        return None

    def fetch_group(self, tickers: List[str], source: str, period: str, interval: str) -> Dict[str, Path]:
        """
        Fetch and save a group of tickers. Returns dict of {ticker: saved_path}.
        """
        saved = {}
        for ticker in tickers:
            df = self.fetch_ticker(ticker, period=period, interval=interval)
            if df is not None:
                path = self._save_raw(df, source, ticker)
                saved[ticker] = path
            else:
                logger.warning(f"Skipping {ticker} — no data retrieved")
        return saved

    def run(self) -> Dict[str, Dict[str, Path]]:
        """
        Execute full ingestion run for all configured sources.
        Returns nested dict: {source_name: {ticker: path}}
        """
        logger.info("=" * 60)
        logger.info("INGESTION PHASE STARTED")
        logger.info("=" * 60)

        results = {}
        sources = self.config.get("data_sources", {})

        for source_name, source_cfg in sources.items():
            logger.info(f"Processing source: {source_name}")
            saved = self.fetch_group(
                tickers=source_cfg["tickers"],
                source=source_name,
                period=source_cfg.get("period", "3mo"),
                interval=source_cfg.get("interval", "1d"),
            )
            results[source_name] = saved
            logger.info(f"Source '{source_name}' complete | fetched={len(saved)}/{len(source_cfg['tickers'])}")

        logger.info("INGESTION PHASE COMPLETE")
        return results
