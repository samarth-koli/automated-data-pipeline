"""
ingestion/scraper.py
--------------------
Web scraper for supplementary financial data.
Currently targets Yahoo Finance news headlines and fear/greed index.
Designed to be extended with additional scrapers.
"""

import logging
import requests
import pandas as pd
from bs4 import BeautifulSoup
from datetime import datetime
from typing import List, Dict, Optional

logger = logging.getLogger("ingestion.scraper")

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}


class FinancialNewsScraper:
    """
    Scrapes financial headlines from Yahoo Finance RSS feed.
    Returns structured DataFrame with title, link, published timestamp.
    """

    RSS_URL = "https://feeds.finance.yahoo.com/rss/2.0/headline?s={ticker}&region=US&lang=en-US"

    def __init__(self, tickers: List[str]):
        self.tickers = tickers

    def _fetch_rss(self, ticker: str) -> List[Dict]:
        url = self.RSS_URL.format(ticker=ticker)
        try:
            resp = requests.get(url, headers=HEADERS, timeout=10)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.content, "xml")
            items = soup.find_all("item")
            headlines = []
            for item in items[:10]:  # cap at 10 per ticker
                headlines.append({
                    "Ticker": ticker,
                    "Title": item.find("title").text if item.find("title") else "",
                    "Link": item.find("link").text if item.find("link") else "",
                    "Published": item.find("pubDate").text if item.find("pubDate") else "",
                    "ScrapedAt": datetime.utcnow().isoformat(),
                })
            logger.info(f"Scraped {len(headlines)} headlines for {ticker}")
            return headlines
        except Exception as e:
            logger.error(f"Scraping failed for {ticker}: {e}")
            return []

    def run(self) -> pd.DataFrame:
        all_headlines = []
        for ticker in self.tickers:
            all_headlines.extend(self._fetch_rss(ticker))
        df = pd.DataFrame(all_headlines)
        logger.info(f"Total headlines scraped: {len(df)}")
        return df


class FearGreedScraper:
    """
    Fetches CNN Fear & Greed index via their public API endpoint.
    """

    API_URL = "https://production.dataviz.cnn.io/index/fearandgreed/graphdata"

    def fetch(self) -> Optional[Dict]:
        try:
            resp = requests.get(self.API_URL, headers=HEADERS, timeout=10)
            resp.raise_for_status()
            data = resp.json()
            score = data.get("fear_and_greed", {})
            result = {
                "score": score.get("score"),
                "rating": score.get("rating"),
                "timestamp": score.get("timestamp"),
                "fetched_at": datetime.utcnow().isoformat(),
            }
            logger.info(f"Fear & Greed Index: {result['score']} ({result['rating']})")
            return result
        except Exception as e:
            logger.error(f"Failed to fetch Fear & Greed index: {e}")
            return None
