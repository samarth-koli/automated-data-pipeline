"""
ai_layer/insight_generator.py
-------------------------------
Generates natural language analytical insights from KPI and trend analysis results.
Powers the "AI Insights" section of the automated financial report.
"""

import os
import logging
import json
from typing import Dict, Optional

import pandas as pd

logger = logging.getLogger("ai_layer.insight_generator")


def _kpi_to_dict(kpi_df: pd.DataFrame, trend_df: pd.DataFrame) -> Dict:
    """Combine KPI and trend data into a JSON-serializable dict for the prompt."""
    combined = {}
    for ticker in kpi_df.index:
        combined[ticker] = {}
        if ticker in kpi_df.index:
            combined[ticker]["kpis"] = {
                k: v for k, v in kpi_df.loc[ticker].items()
                if pd.notna(v) and k not in ["RunDate", "DateFrom", "DateTo"]
            }
        if trend_df is not None and ticker in trend_df.index:
            combined[ticker]["trend"] = {
                k: v for k, v in trend_df.loc[ticker].items()
                if pd.notna(v)
            }
    return combined


def _build_insight_prompt(data: Dict, run_date: str) -> str:
    top_n = dict(list(data.items())[:8])  # limit to 8 tickers for token efficiency
    return f"""
You are a senior financial analyst reviewing an automated portfolio data pipeline report for {run_date}.

Here is the KPI and technical analysis data for tracked assets:
{json.dumps(top_n, indent=2, default=str)}

Generate a professional financial insights report (300-400 words) with these sections:
1. **Executive Summary** — Overall market snapshot in 2-3 sentences
2. **Top Performers** — Best performing assets by total return with context
3. **Risk Alerts** — Assets with high drawdown, volatility, or overbought/oversold RSI signals
4. **Technical Signals** — Notable BULLISH/BEARISH trend signals across assets
5. **Recommendation** — 2-3 actionable data-driven observations for a portfolio manager

Use actual numbers from the data. Be analytical, not generic.
Format with markdown headers. Do not fabricate data.
""".strip()


def generate_insights(
    kpi_df: pd.DataFrame,
    trend_df: Optional[pd.DataFrame] = None,
    run_date: str = "",
    model: str = "gemini-1.5-flash",
    api_key: Optional[str] = None,
) -> str:
    """
    Generate AI-powered financial insights from KPI and trend analysis data.
    Falls back to a structured rule-based report if Gemini is unavailable.
    """
    from datetime import datetime
    run_date = run_date or datetime.utcnow().strftime("%Y-%m-%d")

    api_key = api_key or os.getenv("GEMINI_API_KEY", "")
    if not api_key or api_key == "your_gemini_api_key_here":
        logger.warning("GEMINI_API_KEY not set — generating rule-based insights")
        return _fallback_insights(kpi_df, run_date)

    try:
        import google.generativeai as genai
        genai.configure(api_key=api_key)
        data = _kpi_to_dict(kpi_df, trend_df)
        prompt = _build_insight_prompt(data, run_date)
        model_obj = genai.GenerativeModel(model)
        response = model_obj.generate_content(prompt)
        insights = response.text.strip()
        logger.info("AI insights generated successfully")
        return insights
    except Exception as e:
        logger.error(f"Gemini API error: {e} — using rule-based fallback")
        return _fallback_insights(kpi_df, run_date)


def _fallback_insights(kpi_df: pd.DataFrame, run_date: str) -> str:
    """Rule-based insights when AI is unavailable."""
    if kpi_df.empty:
        return "No data available for insight generation."

    lines = [f"## Financial Pipeline Insights — {run_date}\n"]

    if "TotalReturn_Pct" in kpi_df.columns:
        best = kpi_df["TotalReturn_Pct"].idxmax()
        worst = kpi_df["TotalReturn_Pct"].idxmin()
        best_val = kpi_df.loc[best, "TotalReturn_Pct"]
        worst_val = kpi_df.loc[worst, "TotalReturn_Pct"]
        lines.append(f"### Top Performer\n{best} with {best_val:.2f}% total return over the period.")
        lines.append(f"\n### Worst Performer\n{worst} with {worst_val:.2f}% total return.")

    if "MaxDrawdown_Pct" in kpi_df.columns:
        highest_dd = kpi_df["MaxDrawdown_Pct"].idxmin()
        dd_val = kpi_df.loc[highest_dd, "MaxDrawdown_Pct"]
        lines.append(f"\n### Risk Alert\n{highest_dd} experienced the largest drawdown at {dd_val:.2f}%.")

    if "SharpeRatio" in kpi_df.columns:
        best_sharpe = kpi_df["SharpeRatio"].idxmax()
        sharpe_val = kpi_df.loc[best_sharpe, "SharpeRatio"]
        lines.append(f"\n### Risk-Adjusted Performance\n{best_sharpe} has the best Sharpe Ratio at {sharpe_val:.4f}.")

    lines.append("\n*Note: Enable GEMINI_API_KEY in .env for AI-generated narrative insights.*")
    return "\n".join(lines)
