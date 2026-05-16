"""
ai_agents/portfolio_agent.py
-------------------------------
Portfolio-level AI advisor that aggregates per-ticker recommendations
into portfolio allocation advice, risk diversification, and overall market view.
"""

import os
import json
import logging
from typing import Dict, List, Optional
from dataclasses import dataclass, asdict

import pandas as pd
import numpy as np

from ai_agents.stock_agent import AgentRecommendation

logger = logging.getLogger("ai_agents.portfolio_agent")


@dataclass
class PortfolioAdvice:
    """Structured portfolio-level recommendation."""
    market_outlook: str         # BULLISH / BEARISH / NEUTRAL
    risk_assessment: str        # LOW / MEDIUM / HIGH
    summary: str                # Portfolio summary narrative
    allocation_advice: str      # Allocation guidance
    top_picks: List[str]        # Top BUY recommendations
    avoid_list: List[str]       # Stocks to avoid
    diversification_score: float  # 0–100
    recommendations: List[Dict]   # Per-ticker recommendation summaries

    def to_dict(self) -> Dict:
        return asdict(self)


class PortfolioAdvisorAgent:
    """
    Aggregates individual stock recommendations into portfolio-level advice.
    Uses Gemini for narrative generation, falls back to rule-based.
    """

    def __init__(
        self,
        model: str = "gemini-1.5-flash",
        api_key: Optional[str] = None,
    ):
        self.model_name = model
        self.api_key = api_key or os.getenv("GEMINI_API_KEY", "")
        self.ai_available = bool(self.api_key) and self.api_key != "your_gemini_api_key_here"

    def _compute_portfolio_metrics(
        self,
        recommendations: List[AgentRecommendation],
    ) -> Dict:
        """Compute aggregate portfolio metrics from individual recommendations."""
        if not recommendations:
            return {}

        signals = [r.signal for r in recommendations]
        confidences = [r.confidence for r in recommendations]
        risk_levels = [r.risk_level for r in recommendations]

        buy_count = signals.count("BUY")
        sell_count = signals.count("SELL")
        hold_count = signals.count("HOLD")
        total = len(signals)

        avg_confidence = np.mean(confidences)

        # Market outlook from signal distribution
        if buy_count > sell_count * 2:
            outlook = "BULLISH"
        elif sell_count > buy_count * 2:
            outlook = "BEARISH"
        else:
            outlook = "NEUTRAL"

        # Portfolio risk from individual risk levels
        high_risk_count = risk_levels.count("HIGH")
        if high_risk_count > total * 0.5:
            portfolio_risk = "HIGH"
        elif high_risk_count > total * 0.2:
            portfolio_risk = "MEDIUM"
        else:
            portfolio_risk = "LOW"

        # Diversification score (penalize if all signals are the same)
        signal_diversity = len(set(signals)) / 3.0  # max 3 unique signals
        risk_diversity = len(set(risk_levels)) / 3.0
        diversification = (signal_diversity + risk_diversity) / 2 * 100

        return {
            "buy_count": buy_count,
            "sell_count": sell_count,
            "hold_count": hold_count,
            "total": total,
            "avg_confidence": round(avg_confidence, 2),
            "outlook": outlook,
            "portfolio_risk": portfolio_risk,
            "diversification_score": round(diversification, 2),
        }

    def _build_portfolio_prompt(
        self,
        recommendations: List[AgentRecommendation],
        metrics: Dict,
    ) -> str:
        """Build Gemini prompt for portfolio-level advice."""
        rec_summaries = []
        for r in recommendations:
            rec_summaries.append({
                "ticker": r.ticker,
                "signal": r.signal,
                "confidence": r.confidence,
                "risk_level": r.risk_level,
                "key_factors": r.key_factors,
                "ml_agreement": r.ml_agreement,
            })

        return f"""
You are a portfolio advisor AI agent. Based on the individual stock analyses below,
provide portfolio-level investment guidance.

## Individual Recommendations:
{json.dumps(rec_summaries, indent=2, default=str)}

## Portfolio Metrics:
{json.dumps(metrics, indent=2, default=str)}

Provide portfolio advice in this JSON format:
{{
    "market_outlook": "BULLISH" or "BEARISH" or "NEUTRAL",
    "summary": "2-3 paragraph portfolio overview with specific data points",
    "allocation_advice": "Specific allocation guidance based on the signals",
    "top_picks": ["TICKER1", "TICKER2"],
    "avoid_list": ["TICKER3"],
    "risk_assessment": "Overall risk narrative"
}}
""".strip()

    def _rule_based_portfolio(
        self,
        recommendations: List[AgentRecommendation],
        metrics: Dict,
    ) -> PortfolioAdvice:
        """Rule-based portfolio advice when AI is unavailable."""
        buy_recs = [r for r in recommendations if r.signal == "BUY"]
        sell_recs = [r for r in recommendations if r.signal == "SELL"]
        hold_recs = [r for r in recommendations if r.signal == "HOLD"]

        # Top picks: BUY signals sorted by confidence
        top_picks = sorted(buy_recs, key=lambda r: r.confidence, reverse=True)
        top_pick_tickers = [r.ticker for r in top_picks[:3]]

        # Avoid list: SELL signals with high confidence
        avoid_tickers = [r.ticker for r in sell_recs if r.confidence > 60]

        outlook = metrics.get("outlook", "NEUTRAL")
        risk = metrics.get("portfolio_risk", "MEDIUM")
        avg_conf = metrics.get("avg_confidence", 50)
        div_score = metrics.get("diversification_score", 50)

        # Build summary
        summary = (
            f"Portfolio Analysis: {metrics.get('total', 0)} assets analyzed. "
            f"Market outlook is {outlook} with {metrics.get('buy_count', 0)} BUY, "
            f"{metrics.get('hold_count', 0)} HOLD, and {metrics.get('sell_count', 0)} SELL signals. "
            f"Average agent confidence: {avg_conf:.0f}%. "
        )

        if top_pick_tickers:
            summary += f"Top picks: {', '.join(top_pick_tickers)}. "
        if avoid_tickers:
            summary += f"Assets to watch/avoid: {', '.join(avoid_tickers)}. "

        summary += f"Portfolio risk level: {risk}. Diversification score: {div_score:.0f}/100."

        # Allocation advice
        if outlook == "BULLISH":
            allocation = (
                "Consider increasing equity exposure. Focus on BUY-signal assets with "
                "high ML agreement. Maintain 20-30% in defensive positions."
            )
        elif outlook == "BEARISH":
            allocation = (
                "Consider reducing exposure to high-risk assets. Increase cash/defensive positions. "
                "Only hold BUY-signal assets with STRONG ML agreement and LOW risk."
            )
        else:
            allocation = (
                "Maintain balanced allocation. Focus on HOLD signals with strong fundamentals. "
                "Selectively add BUY-signal assets with high confidence."
            )

        rec_dicts = [r.to_dict() for r in recommendations]

        return PortfolioAdvice(
            market_outlook=outlook,
            risk_assessment=risk,
            summary=summary,
            allocation_advice=allocation,
            top_picks=top_pick_tickers,
            avoid_list=avoid_tickers,
            diversification_score=div_score,
            recommendations=rec_dicts,
        )

    def advise(
        self,
        recommendations: List[AgentRecommendation],
    ) -> PortfolioAdvice:
        """
        Generate portfolio-level advice from individual stock recommendations.
        """
        logger.info(f"Portfolio agent analyzing {len(recommendations)} recommendations...")

        metrics = self._compute_portfolio_metrics(recommendations)

        if self.ai_available:
            try:
                import google.generativeai as genai
                genai.configure(api_key=self.api_key)

                prompt = self._build_portfolio_prompt(recommendations, metrics)
                model_obj = genai.GenerativeModel(self.model_name)
                response = model_obj.generate_content(prompt)

                text = response.text.strip()
                if "```json" in text:
                    text = text.split("```json")[1].split("```")[0].strip()
                elif "```" in text:
                    text = text.split("```")[1].split("```")[0].strip()

                data = json.loads(text)

                advice = PortfolioAdvice(
                    market_outlook=data.get("market_outlook", metrics.get("outlook", "NEUTRAL")),
                    risk_assessment=data.get("risk_assessment", metrics.get("portfolio_risk", "MEDIUM")),
                    summary=data.get("summary", ""),
                    allocation_advice=data.get("allocation_advice", ""),
                    top_picks=data.get("top_picks", []),
                    avoid_list=data.get("avoid_list", []),
                    diversification_score=metrics.get("diversification_score", 50),
                    recommendations=[r.to_dict() for r in recommendations],
                )
                logger.info(f"Portfolio agent: outlook={advice.market_outlook} | risk={advice.risk_assessment}")
                return advice

            except Exception as e:
                logger.error(f"Portfolio agent Gemini error: {e} — using rule-based fallback")

        return self._rule_based_portfolio(recommendations, metrics)
