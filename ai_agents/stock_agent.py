"""
ai_agents/stock_agent.py
--------------------------
AI Agent for per-ticker stock analysis using Gemini.
Performs multi-step reasoning: data interpretation → signal confluence →
risk assessment → final recommendation.
Falls back to rule-based reasoning if Gemini is unavailable.
"""

import os
import json
import logging
from typing import Dict, Optional, List
from dataclasses import dataclass, asdict
from datetime import datetime

import pandas as pd
import numpy as np

logger = logging.getLogger("ai_agents.stock_agent")


@dataclass
class AgentRecommendation:
    """Structured output from the stock analysis agent."""
    ticker: str
    signal: str           # BUY / SELL / HOLD
    confidence: float     # 0–100
    reasoning: str        # Multi-paragraph analysis
    risk_level: str       # LOW / MEDIUM / HIGH
    target_price: Optional[float] = None
    stop_loss: Optional[float] = None
    time_horizon: str = "7-30 days"
    key_factors: Optional[List[str]] = None
    ml_agreement: Optional[str] = None

    def to_dict(self) -> Dict:
        return asdict(self)


class StockAnalysisAgent:
    """
    AI Agent that performs autonomous multi-step analysis on stock data.
    Combines KPIs, technical indicators, ML predictions, and market context
    to produce a structured recommendation.
    """

    def __init__(
        self,
        model: str = "gemini-1.5-flash",
        api_key: Optional[str] = None,
        confidence_threshold: float = 60.0,
    ):
        self.model_name = model
        self.api_key = api_key or os.getenv("GEMINI_API_KEY", "")
        self.confidence_threshold = confidence_threshold
        self.ai_available = bool(self.api_key) and self.api_key != "your_gemini_api_key_here"

    def _build_analysis_prompt(
        self,
        ticker: str,
        kpi_data: Dict,
        trend_data: Dict,
        prediction_data: Dict,
        price_data: Dict,
    ) -> str:
        """Build a structured prompt for multi-step reasoning."""
        return f"""
You are a senior quantitative analyst AI agent. Analyze the following data for {ticker} and produce a structured investment recommendation.

## STEP 1: DATA INTERPRETATION
Analyze the raw numbers below and identify the key patterns.

### KPI Metrics:
{json.dumps(kpi_data, indent=2, default=str)}

### Technical Analysis Signals:
{json.dumps(trend_data, indent=2, default=str)}

### ML Model Predictions:
{json.dumps(prediction_data, indent=2, default=str)}

### Recent Price Action:
{json.dumps(price_data, indent=2, default=str)}

## STEP 2: SIGNAL CONFLUENCE
Check if the ML predictions agree with the technical indicators. Identify confirmations and contradictions.

## STEP 3: RISK ASSESSMENT
Evaluate the risk level based on:
- Max drawdown history
- Current volatility
- RSI extremes
- Price position relative to moving averages

## STEP 4: FINAL RECOMMENDATION
Based on your analysis, provide your recommendation.

RESPOND IN THIS EXACT JSON FORMAT (no markdown, just raw JSON):
{{
    "signal": "BUY" or "SELL" or "HOLD",
    "confidence": 0-100,
    "reasoning": "2-3 paragraph analysis explaining your recommendation",
    "risk_level": "LOW" or "MEDIUM" or "HIGH",
    "target_price": null or a price number,
    "stop_loss": null or a price number,
    "time_horizon": "7-30 days",
    "key_factors": ["factor1", "factor2", "factor3"],
    "ml_agreement": "STRONG" or "MODERATE" or "WEAK" or "CONFLICTING"
}}
""".strip()

    def _parse_gemini_response(self, response_text: str, ticker: str) -> AgentRecommendation:
        """Parse the Gemini response into a structured recommendation."""
        try:
            # Try to extract JSON from the response
            text = response_text.strip()
            # Handle markdown code blocks
            if "```json" in text:
                text = text.split("```json")[1].split("```")[0].strip()
            elif "```" in text:
                text = text.split("```")[1].split("```")[0].strip()

            data = json.loads(text)

            return AgentRecommendation(
                ticker=ticker,
                signal=data.get("signal", "HOLD"),
                confidence=float(data.get("confidence", 50)),
                reasoning=data.get("reasoning", "No reasoning provided"),
                risk_level=data.get("risk_level", "MEDIUM"),
                target_price=data.get("target_price"),
                stop_loss=data.get("stop_loss"),
                time_horizon=data.get("time_horizon", "7-30 days"),
                key_factors=data.get("key_factors", []),
                ml_agreement=data.get("ml_agreement", "MODERATE"),
            )
        except (json.JSONDecodeError, KeyError, ValueError) as e:
            logger.warning(f"Failed to parse Gemini response for {ticker}: {e}")
            # Return a basic recommendation from whatever text we got
            return AgentRecommendation(
                ticker=ticker,
                signal="HOLD",
                confidence=50,
                reasoning=response_text[:500] if response_text else "Analysis failed",
                risk_level="MEDIUM",
                key_factors=["Parsing error — defaulting to HOLD"],
            )

    def _rule_based_analysis(
        self,
        ticker: str,
        kpi_data: Dict,
        trend_data: Dict,
        prediction_data: Dict,
        price_data: Dict,
    ) -> AgentRecommendation:
        """
        Deterministic rule-based analysis when Gemini is unavailable.
        Uses a scoring system similar to the dashboard but more comprehensive.
        """
        score = 0
        max_score = 0
        factors = []
        risk_indicators = []

        # ── ML Prediction Signal ──────────────────────────
        pred_7d = prediction_data.get("PredictedReturn_7d")
        pred_30d = prediction_data.get("PredictedReturn_30d")
        ml_confidence = prediction_data.get("Confidence_7d", 50)
        ml_agreement = prediction_data.get("ModelAgreement_7d", 50)

        if pred_7d is not None:
            max_score += 30
            if pred_7d > 2:
                score += 30
                factors.append(f"ML predicts +{pred_7d:.2f}% in 7d")
            elif pred_7d > 0:
                score += 15
                factors.append(f"ML predicts mild +{pred_7d:.2f}% in 7d")
            elif pred_7d < -2:
                score -= 30
                factors.append(f"ML predicts {pred_7d:.2f}% in 7d")
            else:
                score -= 10
                factors.append(f"ML predicts slight {pred_7d:.2f}% in 7d")

        if pred_30d is not None:
            max_score += 20
            if pred_30d > 5:
                score += 20
                factors.append(f"ML 30d outlook: +{pred_30d:.2f}%")
            elif pred_30d < -5:
                score -= 20
                factors.append(f"ML 30d outlook: {pred_30d:.2f}%")

        # ── Technical Analysis ────────────────────────────
        trend = trend_data.get("Trend", "NEUTRAL")
        rsi_signal = trend_data.get("RSI_Signal", "NEUTRAL")
        macd_signal = trend_data.get("MACD_Signal", "NEUTRAL")

        max_score += 20
        if trend == "BULLISH":
            score += 20
            factors.append("Trend: BULLISH")
        elif trend == "BEARISH":
            score -= 20
            factors.append("Trend: BEARISH")

        max_score += 15
        if rsi_signal == "OVERSOLD":
            score += 15
            factors.append("RSI oversold — potential reversal")
        elif rsi_signal == "OVERBOUGHT":
            score -= 15
            factors.append("RSI overbought — potential pullback")
            risk_indicators.append("Overbought RSI")

        max_score += 15
        if macd_signal == "BULLISH":
            score += 15
            factors.append("MACD bullish crossover")
        elif macd_signal == "BEARISH":
            score -= 15
            factors.append("MACD bearish crossover")

        # ── KPI-Based Risk Assessment ─────────────────────
        total_return = kpi_data.get("TotalReturn_Pct", 0)
        max_drawdown = kpi_data.get("MaxDrawdown_Pct", 0)
        volatility = kpi_data.get("Volatility_Ann_Pct", 0)
        sharpe = kpi_data.get("SharpeRatio", 0)

        if abs(max_drawdown) > 15:
            risk_indicators.append(f"High drawdown: {max_drawdown:.1f}%")
        if volatility > 40:
            risk_indicators.append(f"High volatility: {volatility:.1f}%")
        if sharpe < 0:
            risk_indicators.append(f"Negative Sharpe: {sharpe:.2f}")

        # ── Determine risk level ──────────────────────────
        if len(risk_indicators) >= 3:
            risk_level = "HIGH"
        elif len(risk_indicators) >= 1:
            risk_level = "MEDIUM"
        else:
            risk_level = "LOW"

        # ── Final signal ──────────────────────────────────
        if max_score > 0:
            normalized = (score / max_score) * 100
        else:
            normalized = 0

        if normalized > 25:
            signal = "BUY"
        elif normalized < -25:
            signal = "SELL"
        else:
            signal = "HOLD"

        confidence = min(95, max(5, abs(normalized) * 0.6 + ml_confidence * 0.4))

        # ML agreement assessment
        if ml_agreement > 80:
            ml_agree_str = "STRONG"
        elif ml_agreement > 60:
            ml_agree_str = "MODERATE"
        elif ml_agreement > 40:
            ml_agree_str = "WEAK"
        else:
            ml_agree_str = "CONFLICTING"

        # Build reasoning text
        reasoning = f"Analysis for {ticker} as of the latest pipeline run. "
        reasoning += f"The stock shows a {trend} trend with {total_return:.2f}% total return over the period. "

        if pred_7d is not None:
            reasoning += f"ML models predict a {pred_7d:+.2f}% return over the next 7 days "
            reasoning += f"with {ml_agreement:.0f}% model agreement ({ml_agree_str}). "

        if risk_indicators:
            reasoning += f"Risk factors: {', '.join(risk_indicators)}. "

        reasoning += f"Overall signal: {signal} with {confidence:.0f}% confidence."

        # Target price / stop loss
        end_price = kpi_data.get("EndPrice", 0)
        target_price = None
        stop_loss = None
        if end_price and pred_7d is not None:
            if signal == "BUY":
                target_price = round(end_price * (1 + abs(pred_7d) / 100), 2)
                stop_loss = round(end_price * (1 - abs(max_drawdown) / 200), 2)
            elif signal == "SELL":
                target_price = round(end_price * (1 - abs(pred_7d) / 100), 2)
                stop_loss = round(end_price * (1 + abs(pred_7d) / 100), 2)

        return AgentRecommendation(
            ticker=ticker,
            signal=signal,
            confidence=round(confidence, 2),
            reasoning=reasoning,
            risk_level=risk_level,
            target_price=target_price,
            stop_loss=stop_loss,
            key_factors=factors[:5],
            ml_agreement=ml_agree_str,
        )

    def analyze(
        self,
        ticker: str,
        kpi_data: Dict,
        trend_data: Dict,
        prediction_data: Dict,
        price_data: Dict,
    ) -> AgentRecommendation:
        """
        Run the full agent analysis for a single ticker.
        Uses Gemini if available, otherwise falls back to rule-based.
        """
        logger.info(f"Agent analyzing {ticker}...")

        if self.ai_available:
            try:
                import google.generativeai as genai
                genai.configure(api_key=self.api_key)

                prompt = self._build_analysis_prompt(
                    ticker, kpi_data, trend_data, prediction_data, price_data
                )

                model_obj = genai.GenerativeModel(self.model_name)
                response = model_obj.generate_content(prompt)
                recommendation = self._parse_gemini_response(response.text, ticker)
                logger.info(f"Agent recommendation for {ticker}: {recommendation.signal} ({recommendation.confidence:.0f}%)")
                return recommendation

            except Exception as e:
                logger.error(f"Gemini agent error for {ticker}: {e} — using rule-based fallback")

        # Fallback to rule-based
        return self._rule_based_analysis(
            ticker, kpi_data, trend_data, prediction_data, price_data
        )

    def analyze_all(
        self,
        kpi_df: pd.DataFrame,
        trend_df: pd.DataFrame,
        prediction_df: pd.DataFrame,
        price_df: pd.DataFrame,
    ) -> List[AgentRecommendation]:
        """
        Run agent analysis for all tickers.
        Returns list of AgentRecommendation objects.
        """
        recommendations = []

        tickers = kpi_df.index.tolist() if isinstance(kpi_df.index, pd.Index) else []

        for ticker in tickers:
            try:
                # Extract per-ticker data
                kpi_data = kpi_df.loc[ticker].to_dict() if ticker in kpi_df.index else {}

                trend_data = {}
                if trend_df is not None and ticker in trend_df.index:
                    trend_data = trend_df.loc[ticker].to_dict()

                pred_data = {}
                if prediction_df is not None and not prediction_df.empty:
                    ticker_pred = prediction_df[prediction_df["Ticker"] == ticker]
                    if not ticker_pred.empty:
                        pred_data = ticker_pred.iloc[0].to_dict()

                # Recent price summary
                price_data = {}
                if price_df is not None and not price_df.empty:
                    ticker_prices = price_df[price_df["Ticker"] == ticker]
                    if not ticker_prices.empty:
                        recent = ticker_prices.tail(5)
                        price_data = {
                            "last_5_closes": recent["Close"].tolist(),
                            "current_price": float(recent["Close"].iloc[-1]),
                            "5d_change_pct": round(
                                float((recent["Close"].iloc[-1] / recent["Close"].iloc[0] - 1) * 100), 2
                            ),
                        }

                recommendation = self.analyze(
                    ticker, kpi_data, trend_data, pred_data, price_data
                )
                recommendations.append(recommendation)

            except Exception as e:
                logger.error(f"Agent analysis failed for {ticker}: {e}")
                recommendations.append(AgentRecommendation(
                    ticker=ticker,
                    signal="HOLD",
                    confidence=0,
                    reasoning=f"Analysis failed: {str(e)}",
                    risk_level="HIGH",
                ))

        logger.info(f"Agent analysis complete | {len(recommendations)} recommendations generated")
        return recommendations
