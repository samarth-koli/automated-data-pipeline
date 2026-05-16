"""
ai_agents/chat_agent.py
-------------------------
Core chat engine for the StockSense Learning Platform.
Connects to NVIDIA API (Kimi K2.6) with OpenAI-compatible interface.
Manages conversation history, data context injection, and quiz generation.
Falls back to Gemini if NVIDIA is unavailable.
"""

import os
import re
import json
import sqlite3
import logging
from typing import List, Dict, Optional
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

load_dotenv()

from ai_agents.security import sanitize_input, validate_output, rate_limiter, add_disclaimer
from ai_agents.tutors import get_tutor, get_all_tutors, format_system_prompt

logger = logging.getLogger("ai_agents.chat_agent")

# ── Database path ────────────────────────────────
DB_PATH = os.getenv("DB_PATH", "data/pipeline.db")


# ══════════════════════════════════════════════════════════════════
#  DATA CONTEXT BUILDER
# ══════════════════════════════════════════════════════════════════

class DataContext:
    """Pulls relevant pipeline data from the database for AI context injection."""

    def __init__(self, db_path: str = None):
        self.db_path = db_path or DB_PATH

    def _query(self, sql: str, params: tuple = ()) -> pd.DataFrame:
        """Safely execute a read-only SQL query."""
        try:
            conn = sqlite3.connect(self.db_path)
            df = pd.read_sql_query(sql, conn, params=params)
            conn.close()
            return df
        except Exception as e:
            logger.error(f"DB query failed: {e}")
            return pd.DataFrame()

    def get_available_tickers(self) -> List[str]:
        """Get list of all tracked tickers."""
        df = self._query("SELECT DISTINCT Ticker FROM kpi_metrics")
        return df["Ticker"].tolist() if not df.empty else []

    def get_ticker_kpis(self, ticker: str) -> Dict:
        """Get KPI metrics for a specific ticker."""
        df = self._query(
            "SELECT * FROM kpi_metrics WHERE Ticker = ? ORDER BY RunDate DESC LIMIT 1",
            (ticker,)
        )
        if df.empty:
            return {}
        return df.iloc[0].to_dict()

    def get_ticker_prices(self, ticker: str, limit: int = 5) -> List[Dict]:
        """Get recent price data for a ticker."""
        df = self._query(
            "SELECT Date, Open, High, Low, Close, Volume, RSI_14, MACD, SMA_20, SMA_50 "
            "FROM cleaned_stock_data WHERE Ticker = ? ORDER BY Date DESC LIMIT ?",
            (ticker, limit)
        )
        if df.empty:
            return []
        return df.to_dict(orient="records")

    def get_ml_prediction(self, ticker: str) -> Dict:
        """Get latest ML prediction for a ticker."""
        df = self._query(
            "SELECT * FROM stock_predictions WHERE Ticker = ? ORDER BY RunDate DESC LIMIT 1",
            (ticker,)
        )
        if df.empty:
            return {}
        return df.iloc[0].to_dict()

    def get_agent_recommendation(self, ticker: str) -> Dict:
        """Get latest AI agent recommendation for a ticker."""
        df = self._query(
            "SELECT * FROM agent_recommendations WHERE Ticker = ? ORDER BY RunDate DESC LIMIT 1",
            (ticker,)
        )
        if df.empty:
            return {}
        return df.iloc[0].to_dict()

    def get_portfolio_overview(self) -> str:
        """Get a summary of all tracked tickers."""
        df = self._query(
            "SELECT Ticker, TotalReturn_Pct, SharpeRatio, MaxDrawdown_Pct, "
            "Volatility_Ann_Pct, EndPrice FROM kpi_metrics ORDER BY RunDate DESC"
        )
        if df.empty:
            return "No portfolio data available. Run the pipeline first."

        # Deduplicate to latest per ticker
        df = df.drop_duplicates(subset=["Ticker"], keep="first")

        lines = ["Portfolio Overview:"]
        for _, row in df.iterrows():
            ticker = row["Ticker"]
            ret = row.get("TotalReturn_Pct", 0)
            sharpe = row.get("SharpeRatio", 0)
            price = row.get("EndPrice", 0)
            lines.append(
                f"  {ticker}: Price=${price:,.2f} | Return={ret:+.2f}% | Sharpe={sharpe:.2f}"
            )
        return "\n".join(lines)

    def build_context(self, user_message: str, selected_tickers: List[str] = None) -> str:
        """
        Build data context string based on the user's message.
        Detects mentioned tickers and pulls their data.
        """
        available = self.get_available_tickers()
        if not available:
            return "No pipeline data available. The pipeline needs to be run first."

        # Detect tickers mentioned in the message
        mentioned = []
        msg_upper = user_message.upper()
        for ticker in available:
            # Match ticker name or base name (AAPL from AAPL, RELIANCE from RELIANCE.NS)
            base = ticker.replace(".NS", "").replace("-USD", "")
            if ticker.upper() in msg_upper or base.upper() in msg_upper:
                mentioned.append(ticker)

        # If no specific ticker mentioned, use selected or first few available
        if not mentioned:
            mentioned = (selected_tickers or available)[:3]

        context_parts = []

        # Portfolio overview
        context_parts.append(self.get_portfolio_overview())
        context_parts.append("")

        # Per-ticker data
        for ticker in mentioned[:5]:  # Limit to 5 to keep context size manageable
            context_parts.append(f"--- {ticker} ---")

            kpis = self.get_ticker_kpis(ticker)
            if kpis:
                context_parts.append(f"KPIs: Return={kpis.get('TotalReturn_Pct', 'N/A')}% | "
                                     f"Sharpe={kpis.get('SharpeRatio', 'N/A')} | "
                                     f"MaxDrawdown={kpis.get('MaxDrawdown_Pct', 'N/A')}% | "
                                     f"Volatility={kpis.get('Volatility_Ann_Pct', 'N/A')}% | "
                                     f"Price=${kpis.get('EndPrice', 'N/A')}")

            prices = self.get_ticker_prices(ticker, 3)
            if prices:
                latest = prices[0]
                context_parts.append(
                    f"Latest: Open={latest.get('Open', 'N/A')} | "
                    f"High={latest.get('High', 'N/A')} | "
                    f"Low={latest.get('Low', 'N/A')} | "
                    f"Close={latest.get('Close', 'N/A')} | "
                    f"RSI={latest.get('RSI_14', 'N/A')} | "
                    f"MACD={latest.get('MACD', 'N/A')} | "
                    f"SMA20={latest.get('SMA_20', 'N/A')} | "
                    f"SMA50={latest.get('SMA_50', 'N/A')}"
                )

            prediction = self.get_ml_prediction(ticker)
            if prediction:
                context_parts.append(
                    f"ML Prediction: 7d={prediction.get('PredictedReturn_7d', 'N/A')}% | "
                    f"30d={prediction.get('PredictedReturn_30d', 'N/A')}% | "
                    f"Signal={prediction.get('Signal_7d', 'N/A')} | "
                    f"Confidence={prediction.get('Confidence_7d', 'N/A')}%"
                )

            rec = self.get_agent_recommendation(ticker)
            if rec:
                context_parts.append(
                    f"AI Agent: Signal={rec.get('Signal', 'N/A')} | "
                    f"Confidence={rec.get('Confidence', 'N/A')}% | "
                    f"Risk={rec.get('RiskLevel', 'N/A')}"
                )

            context_parts.append("")

        return "\n".join(context_parts)


# ══════════════════════════════════════════════════════════════════
#  CHAT ENGINE
# ══════════════════════════════════════════════════════════════════

class StockSenseChat:
    """
    Core chat engine for the StockSense Learning Platform.
    Manages conversations with 5 specialized AI tutors.
    """

    def __init__(self, db_path: str = None):
        self.data_context = DataContext(db_path)
        self.nvidia_api_key = os.getenv("NVIDIA_API_KEY", "")
        self.gemini_api_key = os.getenv("GEMINI_API_KEY", "")

        # Determine which API to use
        self.api_provider = self._detect_provider()
        logger.info(f"Chat engine initialized | provider={self.api_provider}")

    def _detect_provider(self) -> str:
        """Detect which AI provider is available."""
        if self.nvidia_api_key and self.nvidia_api_key != "your_nvidia_api_key_here":
            return "nvidia"
        elif self.gemini_api_key and self.gemini_api_key != "your_gemini_api_key_here":
            return "gemini"
        else:
            return "fallback"

    def _call_nvidia(self, system_prompt: str, messages: List[Dict]) -> str:
        """Call NVIDIA API with OpenAI-compatible interface."""
        try:
            from openai import OpenAI

            client = OpenAI(
                base_url="https://integrate.api.nvidia.com/v1",
                api_key=self.nvidia_api_key,
            )

            api_messages = [{"role": "system", "content": system_prompt}]
            # Keep last 6 messages for faster context
            api_messages.extend(messages[-6:])

            response = client.chat.completions.create(
                model="meta/llama-3.3-70b-instruct",
                messages=api_messages,
                max_tokens=1024,
                temperature=0.7,
                top_p=0.9,
                stream=False,
            )

            return response.choices[0].message.content

        except Exception as e:
            logger.error(f"NVIDIA API error: {e}")
            # Try Gemini fallback
            if self.gemini_api_key and self.gemini_api_key != "your_gemini_api_key_here":
                logger.info("Falling back to Gemini...")
                return self._call_gemini(system_prompt, messages)
            return f"I'm having trouble connecting right now. Error: {str(e)[:100]}"

    def _stream_nvidia(self, system_prompt: str, messages: List[Dict]):
        """Stream response from NVIDIA API for real-time display."""
        try:
            from openai import OpenAI

            client = OpenAI(
                base_url="https://integrate.api.nvidia.com/v1",
                api_key=self.nvidia_api_key,
            )

            api_messages = [{"role": "system", "content": system_prompt}]
            api_messages.extend(messages[-6:])

            stream = client.chat.completions.create(
                model="meta/llama-3.3-70b-instruct",
                messages=api_messages,
                max_tokens=1024,
                temperature=0.7,
                top_p=0.9,
                stream=True,
            )

            for chunk in stream:
                if chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content

        except Exception as e:
            logger.error(f"NVIDIA streaming error: {e}")
            yield self._call_nvidia(system_prompt, messages)

    def _call_gemini(self, system_prompt: str, messages: List[Dict]) -> str:
        """Fallback: Call Gemini API."""
        try:
            import google.generativeai as genai

            genai.configure(api_key=self.gemini_api_key)
            model = genai.GenerativeModel("gemini-1.5-flash")

            # Build conversation for Gemini
            full_prompt = system_prompt + "\n\n"
            for msg in messages[-10:]:
                role = "User" if msg["role"] == "user" else "Assistant"
                full_prompt += f"{role}: {msg['content']}\n\n"
            full_prompt += "Assistant:"

            response = model.generate_content(full_prompt)
            return response.text

        except Exception as e:
            logger.error(f"Gemini API error: {e}")
            return f"Both AI providers are unavailable. Please check your API keys in the .env file."

    def _fallback_response(self, tutor_id: str, user_message: str) -> str:
        """Generate a basic response when no AI provider is available."""
        tutor = get_tutor(tutor_id)
        context = self.data_context.build_context(user_message)

        responses = {
            "basics": f"📚 I'd love to teach you about {user_message}! "
                      f"To unlock the full AI tutor experience, add your NVIDIA_API_KEY to the .env file.\n\n"
                      f"Here's what I can show you from the pipeline data:\n{context}",
            "charts": f"📊 Great question about charts! "
                      f"I need an AI connection to explain this properly. "
                      f"Add NVIDIA_API_KEY to .env for full chart analysis.\n\n"
                      f"Current data:\n{context}",
            "indicators": f"📈 Technical indicators are my specialty! "
                          f"Connect an AI provider (NVIDIA_API_KEY in .env) for detailed explanations.\n\n"
                          f"Current indicators:\n{context}",
            "strategy": f"🧠 Risk management is critical! "
                        f"I need AI capabilities to give you a proper strategy lesson. "
                        f"Add NVIDIA_API_KEY to .env.\n\n"
                        f"Portfolio data:\n{context}",
            "ai_data": f"🤖 AI and ML in finance is fascinating! "
                       f"Ironically, I need an AI connection to explain this. "
                       f"Add NVIDIA_API_KEY to .env.\n\n"
                       f"Model predictions:\n{context}",
        }

        return responses.get(tutor_id, responses["basics"])

    def respond(
        self,
        user_message: str,
        tutor_id: str,
        chat_history: List[Dict],
        selected_tickers: List[str] = None,
    ) -> str:
        """
        Generate a response from the specified tutor.

        Args:
            user_message: The user's message
            tutor_id: Which tutor to use (basics, charts, indicators, strategy, ai_data)
            chat_history: Previous messages in the conversation
            selected_tickers: Currently selected tickers in the dashboard

        Returns:
            The tutor's response string
        """
        # Security: sanitize input
        safe_message = sanitize_input(user_message)
        if safe_message.startswith("["):
            return safe_message  # Blocked message

        # Security: rate limiting
        if not rate_limiter.is_allowed():
            remaining_str = "Please wait a moment before asking another question."
            return f"⏳ You're asking questions too fast! {remaining_str}"

        # Build data context from pipeline
        context = self.data_context.build_context(safe_message, selected_tickers)

        # Build system prompt with injected data
        system_prompt = format_system_prompt(tutor_id, context)

        # Format messages for API
        api_messages = []
        for msg in chat_history:
            api_messages.append({
                "role": msg["role"],
                "content": msg["content"],
            })
        api_messages.append({"role": "user", "content": safe_message})

        # Call AI provider
        if self.api_provider == "nvidia":
            response = self._call_nvidia(system_prompt, api_messages)
        elif self.api_provider == "gemini":
            response = self._call_gemini(system_prompt, api_messages)
        else:
            response = self._fallback_response(tutor_id, safe_message)

        return self._finalize_response(response, safe_message)

    def respond_stream(
        self,
        user_message: str,
        tutor_id: str,
        chat_history: List[Dict],
        selected_tickers: List[str] = None,
    ):
        """
        Stream a response from the specified tutor (yields chunks).
        """
        safe_message = sanitize_input(user_message)
        if safe_message.startswith("["):
            yield safe_message
            return

        if not rate_limiter.is_allowed():
            yield "Please wait a moment before asking another question."
            return

        context = self.data_context.build_context(safe_message, selected_tickers)
        system_prompt = format_system_prompt(tutor_id, context)

        api_messages = [{"role": m["role"], "content": m["content"]} for m in chat_history]
        api_messages.append({"role": "user", "content": safe_message})

        if self.api_provider == "nvidia":
            yield from self._stream_nvidia(system_prompt, api_messages)
        else:
            # Non-streaming fallback
            response = self.respond(user_message, tutor_id, chat_history, selected_tickers)
            yield response

    def _finalize_response(self, response, safe_message):

        # Security: validate output
        response = validate_output(response)

        # Add disclaimer for financial topics
        financial_keywords = ["buy", "sell", "invest", "portfolio", "risk", "return", "profit", "loss"]
        if any(kw in safe_message.lower() for kw in financial_keywords):
            response = add_disclaimer(response)

        return response

    def generate_quiz(
        self,
        tutor_id: str,
        topic: str,
        chat_history: List[Dict],
        selected_tickers: List[str] = None,
    ) -> str:
        """
        Generate a quiz question based on the current lesson.
        """
        quiz_prompt = f"""Based on our conversation about "{topic}", create ONE multiple-choice quiz question.

Use REAL data from the pipeline to make the question practical.

Format:
❓ QUESTION: [Your question here]

A) [Option A]
B) [Option B]
C) [Option C]
D) [Option D]

(Don't reveal the answer yet — wait for the user to respond!)
"""

        return self.respond(quiz_prompt, tutor_id, chat_history, selected_tickers)


# ── Module-level convenience ─────────────────────
def create_chat_engine(db_path: str = None) -> StockSenseChat:
    """Factory function to create a chat engine instance."""
    return StockSenseChat(db_path)
