"""
ai_layer/data_quality_summary.py
----------------------------------
Uses Gemini to generate a plain-English data quality report
from structured cleaning metadata collected during the pipeline run.
Falls back gracefully if no API key is set.
"""

import os
import logging
import json
from typing import Dict, Optional

logger = logging.getLogger("ai_layer.data_quality_summary")


def _build_prompt(quality_metadata: Dict) -> str:
    return f"""
You are a senior data engineer reviewing a financial data pipeline run.

Below is the data quality report from this pipeline execution:
{json.dumps(quality_metadata, indent=2)}

Write a concise professional data quality summary (max 200 words) that includes:
1. Overall data health status (GOOD / WARNING / CRITICAL)
2. Key issues found (missing values, duplicates, outliers)
3. Which tickers or sources had the most problems
4. A brief recommendation for the data engineering team

Be specific. Use numbers from the report. Write in paragraph form.
""".strip()


def generate_quality_summary(
    quality_metadata: Dict,
    model: str = "gemini-1.5-flash",
    api_key: Optional[str] = None,
) -> str:
    """
    Generate a plain-English data quality summary using Gemini.
    Returns a fallback text string if AI is unavailable.
    """
    api_key = api_key or os.getenv("GEMINI_API_KEY", "")
    if not api_key or api_key == "your_gemini_api_key_here":
        logger.warning("GEMINI_API_KEY not configured — returning rule-based summary")
        return _fallback_summary(quality_metadata)

    try:
        import google.generativeai as genai
        genai.configure(api_key=api_key)
        model_obj = genai.GenerativeModel(model)
        prompt = _build_prompt(quality_metadata)
        response = model_obj.generate_content(prompt)
        summary = response.text.strip()
        logger.info("AI data quality summary generated successfully")
        return summary
    except Exception as e:
        logger.error(f"Gemini API error: {e} — falling back to rule-based summary")
        return _fallback_summary(quality_metadata)


def _fallback_summary(metadata: Dict) -> str:
    """Rule-based fallback summary when AI is unavailable."""
    total_missing = sum(v.get("missing_before", 0) for v in metadata.values() if isinstance(v, dict))
    total_dupes = sum(v.get("duplicates_removed", 0) for v in metadata.values() if isinstance(v, dict))
    total_outliers = sum(v.get("outliers_detected", 0) for v in metadata.values() if isinstance(v, dict))

    status = "GOOD"
    if total_missing > 100 or total_outliers > 50:
        status = "WARNING"
    if total_missing > 500 or total_dupes > 100:
        status = "CRITICAL"

    return (
        f"Data Quality Status: {status}. "
        f"Pipeline processed data with {total_missing} missing values detected (rule-based imputation applied), "
        f"{total_dupes} duplicate records removed, and {total_outliers} outlier rows flagged. "
        f"All anomalies have been handled per pipeline configuration. "
        f"Review the cleaned dataset before downstream reporting."
    )
