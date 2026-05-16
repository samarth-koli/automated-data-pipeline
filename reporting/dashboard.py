"""
reporting/dashboard.py
-----------------------
StockSense — Gen-Z Pro Financial Dashboard
With Candlestick Charts, SMC Analysis & Predictions
Run with: streamlit run reporting/dashboard.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import sqlite3
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from datetime import datetime, timezone

# ── Page Config ────────────────────────────────
st.set_page_config(
    page_title="StockSense",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;600;700;800&display=swap');

:root {
    --bg-primary: #050508;
    --bg-card: rgba(255,255,255,0.03);
    --bg-card-hover: rgba(255,255,255,0.06);
    --border: rgba(255,255,255,0.08);
    --border-bright: rgba(0,255,163,0.3);
    --accent: #00FFA3;
    --accent2: #00D4FF;
    --accent3: #FF6B6B;
    --text-primary: #F0F0F0;
    --text-secondary: #888;
    --text-dim: #444;
    --font-display: 'Syne', sans-serif;
    --font-mono: 'Space Mono', monospace;
}

/* Base */
.stApp { background: var(--bg-primary) !important; }
.stApp > header { background: transparent !important; }
section[data-testid="stSidebar"] {
    background: rgba(5,5,8,0.95) !important;
    border-right: 1px solid var(--border) !important;
}

/* Hide default streamlit elements */
#MainMenu, footer, .stDeployButton { display: none !important; }
.block-container { padding: 1.5rem 2rem !important; max-width: 100% !important; }

/* Typography */
h1, h2, h3, .stMarkdown h1, .stMarkdown h2, .stMarkdown h3 {
    font-family: var(--font-display) !important;
    color: var(--text-primary) !important;
    letter-spacing: -0.02em;
}

/* Hero Header */
.hero-header {
    background: linear-gradient(135deg, rgba(0,255,163,0.05) 0%, rgba(0,212,255,0.05) 100%);
    border: 1px solid var(--border);
    border-top: 2px solid var(--accent);
    border-radius: 16px;
    padding: 2rem 2.5rem;
    margin-bottom: 1.5rem;
    position: relative;
    overflow: hidden;
}
.hero-header::before {
    content: '';
    position: absolute;
    top: -50%;
    right: -10%;
    width: 300px;
    height: 300px;
    background: radial-gradient(circle, rgba(0,255,163,0.06) 0%, transparent 70%);
    pointer-events: none;
}
.hero-title {
    font-family: var(--font-display);
    font-size: 2.5rem;
    font-weight: 800;
    color: var(--text-primary);
    letter-spacing: -0.04em;
    line-height: 1;
}
.hero-title span { color: var(--accent); }
.hero-subtitle {
    font-family: var(--font-mono);
    font-size: 0.65rem;
    color: var(--text-secondary);
    letter-spacing: 0.12em;
    text-transform: uppercase;
    margin-top: 0.5rem;
}
.hero-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    background: rgba(0,255,163,0.08);
    border: 1px solid rgba(0,255,163,0.2);
    border-radius: 20px;
    padding: 0.3rem 0.8rem;
    font-family: var(--font-mono);
    font-size: 0.6rem;
    color: var(--accent);
    letter-spacing: 0.08em;
    margin-top: 1rem;
}

/* Section Headers */
.section-header {
    font-family: var(--font-mono);
    font-size: 0.65rem;
    color: var(--text-secondary);
    letter-spacing: 0.15em;
    text-transform: uppercase;
    padding: 1.5rem 0 0.75rem;
    border-bottom: 1px solid var(--border);
    margin-bottom: 1rem;
}

/* Metric Cards */
.metric-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1rem 1.2rem;
    transition: all 0.2s ease;
    position: relative;
    overflow: hidden;
    margin-bottom: 0.5rem;
}
.metric-card::after {
    content: '';
    position: absolute;
    bottom: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, var(--accent), var(--accent2));
    opacity: 0.4;
}
.metric-ticker {
    font-family: var(--font-display);
    font-size: 0.9rem;
    font-weight: 800;
    color: var(--text-primary);
    letter-spacing: 0.02em;
}
.metric-price {
    font-family: var(--font-mono);
    font-size: 1rem;
    color: var(--text-primary);
    margin: 0.3rem 0;
}
.metric-return-pos {
    font-family: var(--font-mono);
    font-size: 0.75rem;
    color: var(--accent);
    font-weight: 700;
}
.metric-return-neg {
    font-family: var(--font-mono);
    font-size: 0.75rem;
    color: var(--accent3);
    font-weight: 700;
}

/* Prediction Cards */
.pred-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.5rem;
    position: relative;
}
.pred-bullish { border-left: 3px solid #00FFA3; }
.pred-bearish { border-left: 3px solid #FF6B6B; }
.pred-neutral { border-left: 3px solid #888; }
.pred-ticker {
    font-family: var(--font-display);
    font-size: 0.85rem;
    font-weight: 800;
    color: var(--text-primary);
}
.pred-signal {
    font-family: var(--font-mono);
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    margin: 0.3rem 0;
}
.pred-signal-bull { color: #00FFA3; }
.pred-signal-bear { color: #FF6B6B; }
.pred-signal-neut { color: #888; }
.pred-confidence {
    font-family: var(--font-mono);
    font-size: 0.6rem;
    color: #666;
}
.pred-reasons {
    font-family: var(--font-mono);
    font-size: 0.6rem;
    color: #555;
    margin-top: 0.4rem;
    line-height: 1.6;
}

/* ML Prediction Cards */
.ml-card {
    background: linear-gradient(135deg, rgba(168,85,247,0.05), rgba(0,212,255,0.05));
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.2rem;
    margin-bottom: 0.5rem;
    position: relative;
    overflow: hidden;
}
.ml-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, #A855F7, #00D4FF);
    opacity: 0.6;
}
.ml-pred-value {
    font-family: var(--font-display);
    font-size: 1.3rem;
    font-weight: 800;
}
.ml-pred-pos { color: #00FFA3; }
.ml-pred-neg { color: #FF6B6B; }
.ml-model-bar {
    background: rgba(255,255,255,0.05);
    border-radius: 4px;
    height: 6px;
    margin: 0.2rem 0;
    overflow: hidden;
}
.ml-model-fill {
    height: 100%;
    border-radius: 4px;
    transition: width 0.5s ease;
}

/* Agent Recommendation Cards */
.agent-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.2rem;
    margin-bottom: 0.75rem;
    position: relative;
}
.agent-card-buy { border-left: 3px solid #00FFA3; background: linear-gradient(135deg, rgba(0,255,163,0.03), transparent); }
.agent-card-sell { border-left: 3px solid #FF6B6B; background: linear-gradient(135deg, rgba(255,107,107,0.03), transparent); }
.agent-card-hold { border-left: 3px solid #FFD93D; background: linear-gradient(135deg, rgba(255,217,61,0.03), transparent); }
.agent-reasoning {
    font-family: var(--font-mono);
    font-size: 0.65rem;
    color: #777;
    line-height: 1.7;
    margin-top: 0.5rem;
    padding: 0.6rem;
    background: rgba(255,255,255,0.02);
    border-radius: 8px;
}
.risk-badge {
    display: inline-block;
    padding: 0.15rem 0.5rem;
    border-radius: 4px;
    font-family: var(--font-mono);
    font-size: 0.55rem;
    font-weight: 700;
    letter-spacing: 0.05em;
}
.risk-low { background: rgba(0,255,163,0.15); color: #00FFA3; }
.risk-medium { background: rgba(255,217,61,0.15); color: #FFD93D; }
.risk-high { background: rgba(255,107,107,0.15); color: #FF6B6B; }

/* Portfolio Overview Card */
.portfolio-card {
    background: linear-gradient(135deg, rgba(0,255,163,0.04) 0%, rgba(168,85,247,0.04) 100%);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 1.5rem 2rem;
    margin-bottom: 1rem;
    position: relative;
}
.portfolio-card::after {
    content: '';
    position: absolute;
    bottom: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, #A855F7, #00FFA3, #00D4FF);
    opacity: 0.5;
}

/* SMC Tag */
.smc-tag {
    display: inline-block;
    background: rgba(168,85,247,0.15);
    border: 1px solid rgba(168,85,247,0.3);
    border-radius: 4px;
    padding: 0.1rem 0.4rem;
    font-family: var(--font-mono);
    font-size: 0.55rem;
    color: #A855F7;
    letter-spacing: 0.05em;
    margin: 0.15rem 0.1rem;
}

/* Stat Pills */
.stat-pill {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 0.8rem 1rem;
    text-align: center;
    margin-bottom: 0.5rem;
}
.stat-pill-label {
    font-family: var(--font-mono);
    font-size: 0.55rem;
    color: var(--text-secondary);
    letter-spacing: 0.12em;
    text-transform: uppercase;
}
.stat-pill-value {
    font-family: var(--font-display);
    font-size: 1.1rem;
    font-weight: 800;
    color: var(--accent);
}

/* Sidebar Styles */
.sidebar-logo {
    font-family: var(--font-display);
    font-size: 1.3rem;
    font-weight: 800;
    color: var(--text-primary);
    letter-spacing: -0.02em;
    padding: 0.5rem 0;
}
.sidebar-logo span { color: var(--accent); }
.sidebar-section {
    font-family: var(--font-mono);
    font-size: 0.6rem;
    color: var(--text-dim);
    letter-spacing: 0.12em;
    text-transform: uppercase;
    margin: 1rem 0 0.4rem 0;
}

/* Streamlit widget overrides */
.stMultiSelect > div > div {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
}
.stSelectbox > div > div {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
}
label { font-family: var(--font-mono) !important; font-size: 0.7rem !important; color: var(--text-secondary) !important; }
.stButton > button {
    background: rgba(0,255,163,0.1) !important;
    border: 1px solid rgba(0,255,163,0.3) !important;
    color: var(--accent) !important;
    font-family: var(--font-mono) !important;
    font-size: 0.7rem !important;
    letter-spacing: 0.08em !important;
    border-radius: 8px !important;
    width: 100% !important;
}
.stButton > button:hover {
    background: rgba(0,255,163,0.2) !important;
    border-color: var(--accent) !important;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    background: transparent !important;
    border-bottom: 1px solid var(--border) !important;
    gap: 0 !important;
}
.stTabs [data-baseweb="tab"] {
    font-family: var(--font-mono) !important;
    font-size: 0.7rem !important;
    letter-spacing: 0.08em !important;
    color: var(--text-secondary) !important;
    background: transparent !important;
    border: none !important;
    padding: 0.6rem 1.2rem !important;
}
.stTabs [aria-selected="true"] {
    color: var(--accent) !important;
    border-bottom: 2px solid var(--accent) !important;
}

/* Dataframe */
.stDataFrame { border: 1px solid var(--border) !important; border-radius: 12px !important; overflow: hidden; }

/* Alert / Info */
.stAlert { border-radius: 10px !important; }

/* Divider */
hr { border-color: var(--border) !important; }

/* Footer */
.dashboard-footer {
    font-family: var(--font-mono);
    font-size: 0.6rem;
    color: var(--text-dim);
    text-align: center;
    padding: 2rem 0 1rem;
    letter-spacing: 0.08em;
}

/* ── LEARN TAB STYLES ────────────────────── */
.tutor-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1.2rem;
    margin-bottom: 0.8rem;
    cursor: pointer;
    transition: all 0.25s ease;
    position: relative;
    overflow: hidden;
}
.tutor-card:hover {
    background: var(--bg-card-hover);
    border-color: var(--border-bright);
    transform: translateY(-2px);
}
.tutor-card-active {
    border-color: var(--accent) !important;
    background: rgba(0,255,163,0.04) !important;
}
.tutor-icon {
    font-size: 1.8rem;
    margin-bottom: 0.4rem;
}
.tutor-name {
    font-family: var(--font-display);
    font-size: 0.85rem;
    font-weight: 800;
    color: var(--text-primary);
    margin-bottom: 0.2rem;
}
.tutor-tagline {
    font-family: var(--font-mono);
    font-size: 0.55rem;
    color: var(--text-secondary);
    letter-spacing: 0.05em;
}
.tutor-topics {
    font-family: var(--font-mono);
    font-size: 0.5rem;
    color: var(--text-dim);
    margin-top: 0.5rem;
    line-height: 1.5;
}

/* Chat Interface */
.learn-chat-container {
    background: rgba(0,0,0,0.3);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 1rem;
    margin-top: 0.5rem;
    min-height: 400px;
}
.learn-header {
    background: linear-gradient(135deg, rgba(0,255,163,0.06) 0%, rgba(168,85,247,0.06) 100%);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1.5rem 2rem;
    margin-bottom: 1rem;
    text-align: center;
}
.learn-title {
    font-family: var(--font-display);
    font-size: 1.8rem;
    font-weight: 800;
    color: var(--text-primary);
}
.learn-title span { color: var(--accent); }
.learn-subtitle {
    font-family: var(--font-mono);
    font-size: 0.6rem;
    color: var(--text-secondary);
    letter-spacing: 0.1em;
    margin-top: 0.3rem;
}
.quick-action-btn {
    display: inline-block;
    background: rgba(0,255,163,0.08);
    border: 1px solid rgba(0,255,163,0.2);
    border-radius: 20px;
    padding: 0.3rem 0.8rem;
    font-family: var(--font-mono);
    font-size: 0.6rem;
    color: var(--accent);
    letter-spacing: 0.05em;
    margin: 0.2rem;
    cursor: pointer;
    transition: all 0.2s ease;
}
.quick-action-btn:hover {
    background: rgba(0,255,163,0.15);
    border-color: var(--accent);
}
.learn-disclaimer {
    font-family: var(--font-mono);
    font-size: 0.5rem;
    color: var(--text-dim);
    text-align: center;
    padding: 0.8rem;
    border-top: 1px solid var(--border);
    margin-top: 1rem;
}
</style>
""", unsafe_allow_html=True)

DB_PATH = "data/pipeline.db"

# ══════════════════════════════════════════════════════════════════
#  SMC ENGINE
# ══════════════════════════════════════════════════════════════════

def detect_swing_points(df: pd.DataFrame, window: int = 5):
    """Detect swing highs and lows."""
    highs = df["High"].values
    lows = df["Low"].values
    n = len(df)
    swing_highs = []
    swing_lows = []
    for i in range(window, n - window):
        if highs[i] == max(highs[i - window:i + window + 1]):
            swing_highs.append(i)
        if lows[i] == min(lows[i - window:i + window + 1]):
            swing_lows.append(i)
    return swing_highs, swing_lows


def detect_order_blocks(df: pd.DataFrame, n_blocks: int = 3):
    """
    Bullish OB: last bearish candle before a strong bullish move.
    Bearish OB: last bullish candle before a strong bearish move.
    Returns list of dicts with: type, top, bottom, start_date, end_date
    """
    obs = []
    closes = df["Close"].values
    opens = df["Open"].values
    highs = df["High"].values
    lows = df["Low"].values
    dates = df["Date"].values

    for i in range(2, len(df) - 3):
        # Bullish OB: bearish candle followed by 2+ strong bullish candles
        if closes[i] < opens[i]:  # bearish candle
            future_move = closes[i + 2] - closes[i + 1]
            avg_body = np.mean(np.abs(closes[max(0,i-10):i] - opens[max(0,i-10):i]))
            if future_move > avg_body * 1.5 and closes[i+1] > opens[i+1]:
                obs.append({
                    "type": "bullish_ob",
                    "top": highs[i],
                    "bottom": lows[i],
                    "start_date": dates[i],
                    "end_date": dates[min(i + 10, len(df) - 1)],
                    "idx": i
                })

        # Bearish OB: bullish candle followed by 2+ strong bearish candles
        if closes[i] > opens[i]:  # bullish candle
            future_move = closes[i + 1] - closes[i + 2]
            avg_body = np.mean(np.abs(closes[max(0,i-10):i] - opens[max(0,i-10):i]))
            if future_move > avg_body * 1.5 and closes[i+1] < opens[i+1]:
                obs.append({
                    "type": "bearish_ob",
                    "top": highs[i],
                    "bottom": lows[i],
                    "start_date": dates[i],
                    "end_date": dates[min(i + 10, len(df) - 1)],
                    "idx": i
                })

    # Return most recent N blocks
    return obs[-n_blocks:] if len(obs) > n_blocks else obs


def detect_bos_choch(df: pd.DataFrame, swing_window: int = 5):
    """
    BOS: Break of Structure — price breaks past a previous swing high/low in same trend.
    CHoCH: Change of Character — price breaks past a swing in opposite direction (trend change).
    Returns list of dicts: type (BOS/CHoCH), direction, price, date
    """
    results = []
    swing_highs, swing_lows = detect_swing_points(df, window=swing_window)
    closes = df["Close"].values
    highs = df["High"].values
    lows = df["Low"].values
    dates = df["Date"].values

    if len(swing_highs) < 2 or len(swing_lows) < 2:
        return results

    # Determine prevailing trend from last few swing points
    last_highs = [highs[i] for i in swing_highs[-3:]]
    last_lows = [lows[i] for i in swing_lows[-3:]]

    uptrend = len(last_highs) >= 2 and last_highs[-1] > last_highs[-2]
    downtrend = len(last_lows) >= 2 and last_lows[-1] < last_lows[-2]

    # Check last 20 candles for BOS/CHoCH
    check_from = max(0, len(df) - 30)
    prev_high = max([highs[i] for i in swing_highs if i < check_from], default=None)
    prev_low = min([lows[i] for i in swing_lows if i < check_from], default=None)

    if prev_high is None or prev_low is None:
        return results

    for i in range(check_from, len(df)):
        # Bullish BOS: uptrend, breaks above prev swing high
        if uptrend and highs[i] > prev_high:
            results.append({
                "type": "BOS", "direction": "bullish",
                "price": prev_high, "date": dates[i],
                "label": "BOS ↑"
            })
            prev_high = highs[i]

        # Bearish BOS: downtrend, breaks below prev swing low
        if downtrend and lows[i] < prev_low:
            results.append({
                "type": "BOS", "direction": "bearish",
                "price": prev_low, "date": dates[i],
                "label": "BOS ↓"
            })
            prev_low = lows[i]

        # CHoCH: trend reversal
        if uptrend and lows[i] < prev_low:
            results.append({
                "type": "CHoCH", "direction": "bearish",
                "price": prev_low, "date": dates[i],
                "label": "CHoCH ↓"
            })
            uptrend = False
            downtrend = True

        if downtrend and highs[i] > prev_high:
            results.append({
                "type": "CHoCH", "direction": "bullish",
                "price": prev_high, "date": dates[i],
                "label": "CHoCH ↑"
            })
            downtrend = False
            uptrend = True

    return results[-5:]  # last 5 events


def get_ma_signals(df: pd.DataFrame):
    """MA crossover signals: Golden Cross / Death Cross."""
    signals = []
    if "SMA_20" not in df.columns or "SMA_50" not in df.columns:
        return signals
    sma20 = df["SMA_20"].values
    sma50 = df["SMA_50"].values
    dates = df["Date"].values
    for i in range(1, len(df)):
        if pd.isna(sma20[i]) or pd.isna(sma50[i]):
            continue
        # Golden Cross
        if sma20[i] > sma50[i] and sma20[i-1] <= sma50[i-1]:
            signals.append({"type": "golden_cross", "date": dates[i], "price": df["Close"].iloc[i], "label": "GC"})
        # Death Cross
        if sma20[i] < sma50[i] and sma20[i-1] >= sma50[i-1]:
            signals.append({"type": "death_cross", "date": dates[i], "price": df["Close"].iloc[i], "label": "DC"})
    return signals[-3:]


def get_rsi_signals(df: pd.DataFrame):
    """RSI oversold/overbought signals."""
    signals = []
    if "RSI_14" not in df.columns:
        return signals
    rsi = df["RSI_14"].values
    dates = df["Date"].values
    closes = df["Close"].values
    for i in range(1, len(df)):
        if pd.isna(rsi[i]):
            continue
        if rsi[i] <= 30 and rsi[i-1] > 30:
            signals.append({"type": "oversold", "date": dates[i], "price": closes[i], "label": "OS"})
        if rsi[i] >= 70 and rsi[i-1] < 70:
            signals.append({"type": "overbought", "date": dates[i], "price": closes[i], "label": "OB"})
    return signals[-3:]


# ══════════════════════════════════════════════════════════════════
#  PREDICTION ENGINE
# ══════════════════════════════════════════════════════════════════

def generate_prediction(df: pd.DataFrame, ticker: str):
    """
    Score-based prediction: combines SMC, MA, RSI signals.
    Returns: direction (BULLISH/BEARISH/NEUTRAL), confidence (0-100), reasons list
    """
    if df.empty or len(df) < 20:
        return "NEUTRAL", 50, ["Insufficient data"]

    score = 0
    reasons = []
    max_score = 0

    # ── RSI signal ──────────────────────────────
    if "RSI_14" in df.columns:
        rsi = df["RSI_14"].dropna()
        if not rsi.empty:
            last_rsi = rsi.iloc[-1]
            max_score += 20
            if last_rsi < 35:
                score += 20
                reasons.append(f"RSI oversold ({last_rsi:.0f})")
            elif last_rsi > 65:
                score -= 20
                reasons.append(f"RSI overbought ({last_rsi:.0f})")
            else:
                score += 0
                reasons.append(f"RSI neutral ({last_rsi:.0f})")

    # ── MA signal ───────────────────────────────
    if "SMA_20" in df.columns and "SMA_50" in df.columns:
        last = df.dropna(subset=["SMA_20", "SMA_50"]).iloc[-1] if not df.dropna(subset=["SMA_20","SMA_50"]).empty else None
        max_score += 20
        if last is not None:
            if last["SMA_20"] > last["SMA_50"]:
                score += 20
                reasons.append("SMA20 > SMA50 (bullish)")
            else:
                score -= 20
                reasons.append("SMA20 < SMA50 (bearish)")

    # ── Recent price trend ──────────────────────
    max_score += 20
    last_n = df["Close"].tail(10)
    if len(last_n) >= 2:
        pct = (last_n.iloc[-1] - last_n.iloc[0]) / last_n.iloc[0] * 100
        if pct > 2:
            score += 20
            reasons.append(f"Price +{pct:.1f}% (10d)")
        elif pct < -2:
            score -= 20
            reasons.append(f"Price {pct:.1f}% (10d)")
        else:
            reasons.append(f"Price flat ({pct:.1f}%)")

    # ── MACD signal ─────────────────────────────
    if "MACD" in df.columns:
        macd = df["MACD"].dropna()
        max_score += 20
        if len(macd) >= 2:
            if macd.iloc[-1] > 0 and macd.iloc[-2] <= 0:
                score += 20
                reasons.append("MACD crossed above 0")
            elif macd.iloc[-1] < 0 and macd.iloc[-2] >= 0:
                score -= 20
                reasons.append("MACD crossed below 0")
            elif macd.iloc[-1] > 0:
                score += 10
                reasons.append("MACD positive")
            else:
                score -= 10
                reasons.append("MACD negative")

    # ── SMC: BOS/CHoCH ──────────────────────────
    bos_choch = detect_bos_choch(df)
    max_score += 20
    if bos_choch:
        last_event = bos_choch[-1]
        if last_event["direction"] == "bullish":
            score += 20 if last_event["type"] == "CHoCH" else 10
            reasons.append(f"SMC {last_event['type']} bullish")
        else:
            score -= 20 if last_event["type"] == "CHoCH" else 10
            reasons.append(f"SMC {last_event['type']} bearish")

    # ── Order Blocks ────────────────────────────
    obs = detect_order_blocks(df)
    if obs:
        last_price = df["Close"].iloc[-1]
        recent_ob = obs[-1]
        if recent_ob["type"] == "bullish_ob" and last_price >= recent_ob["bottom"] and last_price <= recent_ob["top"]:
            score += 10
            reasons.append("Price at bullish OB")
        elif recent_ob["type"] == "bearish_ob" and last_price >= recent_ob["bottom"] and last_price <= recent_ob["top"]:
            score -= 10
            reasons.append("Price at bearish OB")

    # ── Normalize to confidence ──────────────────
    if max_score == 0:
        confidence = 50
        direction = "NEUTRAL"
    else:
        normalized = (score / max_score) * 100
        confidence = min(95, max(5, abs(normalized) + 40))
        if normalized > 20:
            direction = "BULLISH"
        elif normalized < -20:
            direction = "BEARISH"
        else:
            direction = "NEUTRAL"
            confidence = max(5, 100 - abs(normalized) * 2)

    return direction, int(confidence), reasons[:4]


# ══════════════════════════════════════════════════════════════════
#  DATA LOADERS
# ══════════════════════════════════════════════════════════════════

@st.cache_data(ttl=300)
def load_kpi() -> pd.DataFrame:
    try:
        conn = sqlite3.connect(DB_PATH)
        df = pd.read_sql_query("SELECT * FROM kpi_metrics ORDER BY RunDate DESC", conn)
        conn.close()
        for col in ["index", "level_0"]:
            if col in df.columns:
                df = df.drop(columns=[col])
        if "Ticker" not in df.columns and len(df.columns) > 0:
            df = df.rename(columns={df.columns[0]: "Ticker"})
        df["Ticker"] = df["Ticker"].astype(str)
        return df
    except:
        return pd.DataFrame()


@st.cache_data(ttl=300)
def load_prices() -> pd.DataFrame:
    try:
        conn = sqlite3.connect(DB_PATH)
        df = pd.read_sql_query(
            "SELECT Date, Ticker, Open, High, Low, Close, Volume, SMA_20, SMA_50, RSI_14, MACD FROM cleaned_stock_data ORDER BY Date",
            conn
        )
        conn.close()
        df["Date"] = pd.to_datetime(df["Date"])
        return df
    except:
        # Fallback: try without OHLC
        try:
            conn = sqlite3.connect(DB_PATH)
            df = pd.read_sql_query(
                "SELECT Date, Ticker, Close, Volume, SMA_20, SMA_50, RSI_14, MACD FROM cleaned_stock_data ORDER BY Date",
                conn
            )
            conn.close()
            df["Date"] = pd.to_datetime(df["Date"])
            # Create synthetic OHLC if not available
            df["Open"] = df["Close"].shift(1).fillna(df["Close"])
            df["High"] = df["Close"] * 1.005
            df["Low"] = df["Close"] * 0.995
            return df
        except:
            return pd.DataFrame()


@st.cache_data(ttl=300)
def load_runs() -> pd.DataFrame:
    try:
        conn = sqlite3.connect(DB_PATH)
        df = pd.read_sql_query("SELECT * FROM pipeline_runs ORDER BY CreatedAt DESC LIMIT 10", conn)
        conn.close()
        return df
    except:
        return pd.DataFrame()


@st.cache_data(ttl=300)
def load_ml_predictions() -> pd.DataFrame:
    """Load ML stock predictions from database."""
    try:
        conn = sqlite3.connect(DB_PATH)
        df = pd.read_sql_query("SELECT * FROM stock_predictions ORDER BY RunDate DESC", conn)
        conn.close()
        return df
    except:
        return pd.DataFrame()


@st.cache_data(ttl=300)
def load_agent_recommendations() -> pd.DataFrame:
    """Load AI agent recommendations from database."""
    try:
        conn = sqlite3.connect(DB_PATH)
        df = pd.read_sql_query("SELECT * FROM agent_recommendations ORDER BY RunDate DESC", conn)
        conn.close()
        return df
    except:
        return pd.DataFrame()


@st.cache_data(ttl=300)
def load_portfolio_advice() -> pd.DataFrame:
    """Load portfolio-level AI advice from database."""
    try:
        conn = sqlite3.connect(DB_PATH)
        df = pd.read_sql_query("SELECT * FROM portfolio_advice ORDER BY RunDate DESC LIMIT 1", conn)
        conn.close()
        return df
    except:
        return pd.DataFrame()


kpi_df = load_kpi()
price_df = load_prices()
ml_pred_df = load_ml_predictions()
agent_rec_df = load_agent_recommendations()
portfolio_df = load_portfolio_advice()

# ── Sidebar ────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="sidebar-logo">Stock<span>Sense</span></div>', unsafe_allow_html=True)
    st.markdown('<div style="font-family:Space Mono;font-size:0.6rem;color:#444;letter-spacing:0.1em;margin-bottom:1rem;">AUTOMATED PIPELINE v2.0 · SMC EDITION</div>', unsafe_allow_html=True)
    st.divider()

    if not kpi_df.empty and "Ticker" in kpi_df.columns:
        available_tickers = sorted(kpi_df["Ticker"].unique().tolist())
        st.markdown('<div class="sidebar-section">Assets</div>', unsafe_allow_html=True)
        selected_tickers = st.multiselect(
            "Select tickers",
            options=available_tickers,
            default=available_tickers[:6],
            label_visibility="collapsed",
        )
        st.markdown('<div class="sidebar-section">Run Date</div>', unsafe_allow_html=True)
        run_dates = sorted(kpi_df["RunDate"].unique().tolist(), reverse=True)
        selected_date = st.selectbox("Date", options=run_dates, label_visibility="collapsed")
    else:
        selected_tickers = []
        selected_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        st.warning("Run `python run_pipeline.py` first")

    st.divider()
    st.markdown('<div class="sidebar-section">Chart Settings</div>', unsafe_allow_html=True)
    show_ob = st.checkbox("Order Blocks", value=True)
    show_bos = st.checkbox("BOS / CHoCH", value=True)
    show_ma = st.checkbox("MA Signals", value=True)
    show_rsi_sig = st.checkbox("RSI Signals", value=True)

    st.divider()
    if st.button("↻  REFRESH"):
        st.cache_data.clear()
        st.rerun()

    st.markdown(f'<div style="font-family:Space Mono;font-size:0.6rem;color:#333;margin-top:1rem;">LAST SYNC<br><span style="color:#555;">{datetime.now(timezone.utc).strftime("%H:%M:%S UTC")}</span></div>', unsafe_allow_html=True)

# ── Hero Header ────────────────────────────────
st.markdown(f"""
<div class="hero-header">
    <div class="hero-title">Stock<span>Sense</span></div>
    <div class="hero-subtitle">Candlestick Analysis · SMC Detection · AI Predictions</div>
    <div class="hero-badge">⬤ LIVE · {selected_date} · {len(selected_tickers)} ASSETS TRACKED</div>
</div>
""", unsafe_allow_html=True)

if kpi_df.empty or not selected_tickers:
    st.info("Run `python run_pipeline.py` to populate the dashboard.")
    st.stop()

filtered = kpi_df[
    (kpi_df["Ticker"].isin(selected_tickers)) &
    (kpi_df["RunDate"] == selected_date)
].copy()

# ── Summary Stats Row ──────────────────────────
if not filtered.empty:
    valid_returns = filtered["TotalReturn_Pct"].dropna()
    gainers = int((valid_returns > 0).sum())
    losers = int((valid_returns < 0).sum())
    best = filtered.loc[filtered["TotalReturn_Pct"].idxmax(), "Ticker"] if not valid_returns.empty else "N/A"
    avg_ret = valid_returns.mean()

    c1, c2, c3, c4, c5 = st.columns(5)
    stats = [
        ("ASSETS", str(len(filtered))),
        ("GAINERS", str(gainers)),
        ("LOSERS", str(losers)),
        ("TOP PICK", best),
        ("AVG RETURN", f"{avg_ret:+.1f}%"),
    ]
    for col, (label, val) in zip([c1, c2, c3, c4, c5], stats):
        with col:
            st.markdown(f"""
            <div class="stat-pill">
                <div class="stat-pill-label">{label}</div>
                <div class="stat-pill-value">{val}</div>
            </div>""", unsafe_allow_html=True)

# ── Metric Cards ───────────────────────────────
st.markdown('<div class="section-header">Portfolio Snapshot</div>', unsafe_allow_html=True)

if not filtered.empty:
    cards = filtered.head(8)
    cols = st.columns(min(len(cards), 4))
    for i, (_, row) in enumerate(cards.iterrows()):
        ticker = str(row["Ticker"])
        price = float(row.get("EndPrice") or 0)
        ret = float(row.get("TotalReturn_Pct") or 0)
        sharpe = row.get("SharpeRatio")
        sharpe_str = f"SR: {float(sharpe):.2f}" if pd.notna(sharpe) else "SR: N/A"
        ret_class = "metric-return-pos" if ret >= 0 else "metric-return-neg"
        ret_arrow = "▲" if ret >= 0 else "▼"

        with cols[i % 4]:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-ticker">{ticker}</div>
                <div class="metric-price">${price:,.2f}</div>
                <div class="{ret_class}">{ret_arrow} {abs(ret):.2f}%</div>
                <div style="font-family:Space Mono;font-size:0.6rem;color:#444;margin-top:0.4rem;">{sharpe_str}</div>
            </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════
#  CANDLESTICK CHART + SMC OVERLAYS
# ══════════════════════════════════════════════════════════════════

CHART_THEME = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Space Mono", size=10, color="#888"),
    xaxis=dict(gridcolor="rgba(255,255,255,0.04)", showline=False, zeroline=False, rangeslider_visible=False),
    yaxis=dict(gridcolor="rgba(255,255,255,0.04)", showline=False, zeroline=False),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, font=dict(size=9)),
    margin=dict(l=0, r=0, t=30, b=0),
    height=500,
    hovermode="x unified",
)

NEON_COLORS = ["#00FFA3", "#00D4FF", "#FF6B6B", "#FFD93D", "#A855F7", "#F97316", "#EC4899", "#14B8A6"]

if not price_df.empty:
    st.markdown('<div class="section-header">Market Charts</div>', unsafe_allow_html=True)

    # Ticker selector for detailed chart
    chart_ticker = st.selectbox(
        "Select asset for detailed analysis",
        options=selected_tickers,
        key="chart_ticker"
    )

    t_df = price_df[price_df["Ticker"] == chart_ticker].copy().reset_index(drop=True)

    tab1, tab2, tab3, tab4 = st.tabs(["CANDLESTICK + SMC", "RSI", "VOLUME", "MACD"])

    with tab1:
        if not t_df.empty and all(c in t_df.columns for c in ["Open", "High", "Low", "Close"]):
            fig = go.Figure()

            # ── Compute clean Y-axis range from actual price data ──
            price_min = t_df["Low"].min()
            price_max = t_df["High"].max()
            price_pad = (price_max - price_min) * 0.08  # 8% padding
            y_min = price_min - price_pad
            y_max = price_max + price_pad

            # ── Candlestick ────────────────────────────
            fig.add_trace(go.Candlestick(
                x=t_df["Date"],
                open=t_df["Open"],
                high=t_df["High"],
                low=t_df["Low"],
                close=t_df["Close"],
                name=chart_ticker,
                increasing=dict(line=dict(color="#00FFA3", width=1.5), fillcolor="rgba(0,255,163,0.7)"),
                decreasing=dict(line=dict(color="#FF6B6B", width=1.5), fillcolor="rgba(255,107,107,0.7)"),
            ))

            # ── SMA Lines (only show if values are within price range) ──
            if "SMA_20" in t_df.columns:
                sma20 = t_df["SMA_20"].dropna()
                if not sma20.empty and sma20.median() < price_max * 3:
                    fig.add_trace(go.Scatter(
                        x=t_df["Date"], y=t_df["SMA_20"], name="SMA 20",
                        mode="lines", line=dict(color="#00D4FF", width=1.5, dash="dot"),
                        opacity=0.8
                    ))
            if "SMA_50" in t_df.columns:
                sma50 = t_df["SMA_50"].dropna()
                if not sma50.empty and sma50.median() < price_max * 3:
                    fig.add_trace(go.Scatter(
                        x=t_df["Date"], y=t_df["SMA_50"], name="SMA 50",
                        mode="lines", line=dict(color="#FFD93D", width=1.5, dash="dot"),
                        opacity=0.8
                    ))

            # ── Order Blocks (clamped to price range) ──
            if show_ob:
                obs = detect_order_blocks(t_df)
                for ob in obs:
                    # Only show if within visible price range
                    if ob["top"] < y_max * 2 and ob["bottom"] > y_min * 0.5:
                        color = "rgba(0,255,163,0.08)" if ob["type"] == "bullish_ob" else "rgba(255,107,107,0.08)"
                        border_color = "rgba(0,255,163,0.35)" if ob["type"] == "bullish_ob" else "rgba(255,107,107,0.35)"
                        label = "Bull OB" if ob["type"] == "bullish_ob" else "Bear OB"
                        fig.add_shape(
                            type="rect",
                            x0=ob["start_date"], x1=ob["end_date"],
                            y0=ob["bottom"], y1=ob["top"],
                            fillcolor=color,
                            line=dict(color=border_color, width=1, dash="dot"),
                        )
                        fig.add_annotation(
                            x=ob["start_date"], y=ob["top"],
                            text=label, showarrow=False,
                            font=dict(size=8, color=border_color, family="Space Mono"),
                            xanchor="left", yanchor="bottom",
                        )

            # ── BOS / CHoCH (only last 3, with subtle lines) ──
            if show_bos:
                bos_events = detect_bos_choch(t_df)
                for ev in bos_events[-3:]:
                    if y_min <= ev["price"] <= y_max:
                        color = "#00FFA3" if ev["direction"] == "bullish" else "#FF6B6B"
                        dash = "solid" if ev["type"] == "CHoCH" else "dash"
                        fig.add_hline(
                            y=ev["price"],
                            line=dict(color=color, width=0.8, dash=dash),
                            annotation_text=ev["label"],
                            annotation_font=dict(size=8, color=color, family="Space Mono"),
                            annotation_position="right",
                            opacity=0.5,
                        )

            # ── MA Crossover Signals ──────────────────
            if show_ma:
                ma_sigs = get_ma_signals(t_df)
                for sig in ma_sigs:
                    color = "#00FFA3" if sig["type"] == "golden_cross" else "#FF6B6B"
                    symbol = "triangle-up" if sig["type"] == "golden_cross" else "triangle-down"
                    fig.add_trace(go.Scatter(
                        x=[sig["date"]], y=[sig["price"]],
                        mode="markers+text",
                        marker=dict(symbol=symbol, size=12, color=color),
                        text=[sig["label"]],
                        textposition="top center",
                        textfont=dict(size=8, color=color, family="Space Mono"),
                        name=f"MA {sig['label']}",
                        showlegend=False,
                    ))

            # ── RSI Signals on price chart ────────────
            if show_rsi_sig:
                rsi_sigs = get_rsi_signals(t_df)
                for sig in rsi_sigs:
                    color = "#00FFA3" if sig["type"] == "oversold" else "#FF6B6B"
                    fig.add_trace(go.Scatter(
                        x=[sig["date"]], y=[sig["price"]],
                        mode="markers+text",
                        marker=dict(symbol="circle", size=9, color=color, line=dict(color="white", width=1)),
                        text=[sig["label"]],
                        textposition="bottom center",
                        textfont=dict(size=8, color=color, family="Space Mono"),
                        name=f"RSI {sig['label']}",
                        showlegend=False,
                    ))

            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(family="Space Mono", size=10, color="#888"),
                xaxis=dict(
                    gridcolor="rgba(255,255,255,0.04)",
                    showline=False, zeroline=False,
                    rangeslider_visible=False,
                ),
                yaxis=dict(
                    gridcolor="rgba(255,255,255,0.04)",
                    showline=False, zeroline=False,
                    range=[y_min, y_max],
                    tickformat=",.2f",
                ),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, font=dict(size=9)),
                margin=dict(l=60, r=20, t=40, b=40),
                height=550,
                hovermode="x unified",
                title=dict(
                    text=f"{chart_ticker} · Candlestick + SMC Analysis",
                    font=dict(family="Space Mono", size=12, color="#666"),
                    x=0.5,
                ),
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("OHLC data not available for candlestick chart.")

    with tab2:
        fig_rsi = go.Figure()
        fig_rsi.add_hrect(y0=70, y1=100, fillcolor="rgba(255,107,107,0.05)", line_width=0)
        fig_rsi.add_hrect(y0=0, y1=30, fillcolor="rgba(0,255,163,0.05)", line_width=0)
        fig_rsi.add_hline(y=70, line_dash="dash", line_color="rgba(255,107,107,0.5)",
                          annotation_text="OVERBOUGHT", annotation_font_size=9)
        fig_rsi.add_hline(y=30, line_dash="dash", line_color="rgba(0,255,163,0.5)",
                          annotation_text="OVERSOLD", annotation_font_size=9)
        for j, ticker in enumerate(selected_tickers):
            td = price_df[price_df["Ticker"] == ticker]
            if td.empty or "RSI_14" not in td.columns:
                continue
            fig_rsi.add_trace(go.Scatter(
                x=td["Date"], y=td["RSI_14"], name=ticker,
                mode="lines", line=dict(color=NEON_COLORS[j % len(NEON_COLORS)], width=1.5)
            ))
        rsi_layout = {**CHART_THEME}
        rsi_layout["height"] = 380
        rsi_layout["yaxis"] = {**CHART_THEME["yaxis"], "range": [0, 100]}
        fig_rsi.update_layout(**rsi_layout)
        st.plotly_chart(fig_rsi, use_container_width=True)

    with tab3:
        fig_vol = go.Figure()
        for j, ticker in enumerate(selected_tickers[:5]):
            td = price_df[price_df["Ticker"] == ticker]
            if td.empty:
                continue
            fig_vol.add_trace(go.Bar(
                x=td["Date"], y=td["Volume"], name=ticker,
                marker_color=NEON_COLORS[j % len(NEON_COLORS)],
                marker_opacity=0.7,
            ))
        vol_layout = {**CHART_THEME}
        vol_layout["height"] = 380
        vol_layout["barmode"] = "overlay"
        fig_vol.update_layout(**vol_layout)
        st.plotly_chart(fig_vol, use_container_width=True)

    with tab4:
        fig_macd = go.Figure()
        for j, ticker in enumerate(selected_tickers[:4]):
            td = price_df[price_df["Ticker"] == ticker]
            if td.empty or "MACD" not in td.columns:
                continue
            fig_macd.add_trace(go.Scatter(
                x=td["Date"], y=td["MACD"], name=f"{ticker} MACD",
                mode="lines", line=dict(color=NEON_COLORS[j % len(NEON_COLORS)], width=1.5)
            ))
        fig_macd.add_hline(y=0, line_dash="dash", line_color="rgba(255,255,255,0.15)")
        macd_layout = {**CHART_THEME}
        macd_layout["height"] = 380
        fig_macd.update_layout(**macd_layout)
        st.plotly_chart(fig_macd, use_container_width=True)


# ══════════════════════════════════════════════════════════════════
#  PREDICTION PANEL
# ══════════════════════════════════════════════════════════════════

st.markdown('<div class="section-header">AI Predictions · SMC + MA + RSI</div>', unsafe_allow_html=True)

if not price_df.empty:
    pred_cols = st.columns(min(len(selected_tickers), 4))
    for i, ticker in enumerate(selected_tickers):
        t_df_pred = price_df[price_df["Ticker"] == ticker].copy().reset_index(drop=True)
        direction, confidence, reasons = generate_prediction(t_df_pred, ticker)

        if direction == "BULLISH":
            card_class = "pred-bullish"
            sig_class = "pred-signal-bull"
            icon = "▲"
        elif direction == "BEARISH":
            card_class = "pred-bearish"
            sig_class = "pred-signal-bear"
            icon = "▼"
        else:
            card_class = "pred-neutral"
            sig_class = "pred-signal-neut"
            icon = "◆"

        # SMC tags
        bos_events = detect_bos_choch(t_df_pred)
        obs = detect_order_blocks(t_df_pred)
        smc_tags_html = ""
        if bos_events:
            last_ev = bos_events[-1]
            smc_tags_html += f'<span class="smc-tag">{last_ev["label"]}</span>'
        if obs:
            last_ob = obs[-1]
            ob_label = "Bull OB" if last_ob["type"] == "bullish_ob" else "Bear OB"
            smc_tags_html += f'<span class="smc-tag">{ob_label}</span>'

        reasons_html = "<br>".join([f"· {r}" for r in reasons])

        with pred_cols[i % 4]:
            st.markdown(f"""
            <div class="pred-card {card_class}">
                <div class="pred-ticker">{ticker}</div>
                <div class="pred-signal {sig_class}">{icon} {direction}</div>
                <div class="pred-confidence">Confidence: {confidence}%</div>
                {f'<div style="margin:0.3rem 0;">{smc_tags_html}</div>' if smc_tags_html else ''}
                <div class="pred-reasons">{reasons_html}</div>
            </div>""", unsafe_allow_html=True)


# ── KPI Table ──────────────────────────────────
st.markdown('<div class="section-header">KPI Breakdown</div>', unsafe_allow_html=True)

display_df = filtered.set_index("Ticker") if not filtered.empty else kpi_df.set_index("Ticker")
cols_to_show = ["TotalReturn_Pct", "CAGR_Pct", "MaxDrawdown_Pct", "SharpeRatio",
                "SortinoRatio", "Volatility_Ann_Pct", "WinRate_Pct"]
cols_to_show = [c for c in cols_to_show if c in display_df.columns]

if cols_to_show:
    def color_val(val):
        if not isinstance(val, float):
            return ""
        if val > 0:
            return "color: #00FFA3; font-weight: 600"
        elif val < 0:
            return "color: #FF6B6B; font-weight: 600"
        return "color: #888"

    col_labels = {
        "TotalReturn_Pct": "Total Return %",
        "CAGR_Pct": "CAGR %",
        "MaxDrawdown_Pct": "Max Drawdown %",
        "SharpeRatio": "Sharpe",
        "SortinoRatio": "Sortino",
        "Volatility_Ann_Pct": "Volatility %",
        "WinRate_Pct": "Win Rate %",
    }
    styled = (
        display_df[cols_to_show]
        .rename(columns=col_labels)
        .style
        .applymap(color_val)
        .format("{:.2f}", na_rep="—")
    )
    st.dataframe(styled, use_container_width=True)

# ══════════════════════════════════════════════════════════════════
#  ML PREDICTIONS PANEL
# ══════════════════════════════════════════════════════════════════

st.markdown('<div class="section-header">ML Stock Predictions · LSTM + Ensemble</div>', unsafe_allow_html=True)

if not ml_pred_df.empty:
    ml_filtered = ml_pred_df[ml_pred_df["Ticker"].isin(selected_tickers)].copy()

    if not ml_filtered.empty:
        # Prediction cards
        ml_cols = st.columns(min(len(ml_filtered), 4))
        for i, (_, row) in enumerate(ml_filtered.iterrows()):
            ticker = str(row.get("Ticker", ""))
            pred_7d = row.get("PredictedReturn_7d")
            pred_30d = row.get("PredictedReturn_30d")
            conf_7d = row.get("Confidence_7d", 0)
            signal_7d = row.get("Signal_7d", "HOLD")
            agreement_7d = row.get("ModelAgreement_7d", 0)

            # Color classes
            pred_7d_class = "ml-pred-pos" if (pred_7d and pred_7d > 0) else "ml-pred-neg"
            pred_30d_class = "ml-pred-pos" if (pred_30d and pred_30d > 0) else "ml-pred-neg"

            if signal_7d == "BUY":
                signal_icon = "▲"
                signal_color = "#00FFA3"
            elif signal_7d == "SELL":
                signal_icon = "▼"
                signal_color = "#FF6B6B"
            else:
                signal_icon = "◆"
                signal_color = "#FFD93D"

            # Individual model predictions
            lstm_pred = row.get("lstm_7d", None)
            rf_pred = row.get("random_forest_7d", None)
            gb_pred = row.get("gradient_boosting_7d", None)
            lr_pred = row.get("linear_regression_7d", None)

            models_html = ""
            model_data = [
                ("LSTM", lstm_pred, "#A855F7"),
                ("RF", rf_pred, "#00D4FF"),
                ("GB", gb_pred, "#FFD93D"),
                ("LR", lr_pred, "#F97316"),
            ]
            for m_name, m_pred, m_color in model_data:
                if m_pred is not None and not pd.isna(m_pred):
                    m_sign = "+" if m_pred > 0 else ""
                    models_html += f'''<div style="display:flex;justify-content:space-between;align-items:center;margin:0.15rem 0;">
<span style="font-family:Space Mono;font-size:0.55rem;color:#555;">{m_name}</span>
<span style="font-family:Space Mono;font-size:0.55rem;color:{m_color};font-weight:700;">{m_sign}{m_pred:.2f}%</span>
</div>'''

            pred_7d_str = f"{pred_7d:+.2f}%" if pred_7d is not None and not pd.isna(pred_7d) else "N/A"
            pred_30d_str = f"{pred_30d:+.2f}%" if pred_30d is not None and not pd.isna(pred_30d) else "N/A"

            with ml_cols[i % 4]:
                st.markdown(f"""
<div class="ml-card">
<div style="display:flex;justify-content:space-between;align-items:center;">
<div class="pred-ticker">{ticker}</div>
<span style="font-family:Space Mono;font-size:0.7rem;font-weight:700;color:{signal_color};">{signal_icon} {signal_7d}</span>
</div>
<div style="margin:0.5rem 0;">
<div style="font-family:Space Mono;font-size:0.55rem;color:#555;letter-spacing:0.1em;">7-DAY PREDICTED RETURN</div>
<div class="ml-pred-value {pred_7d_class}">{pred_7d_str}</div>
</div>
<div style="margin:0.3rem 0;">
<div style="font-family:Space Mono;font-size:0.55rem;color:#555;letter-spacing:0.1em;">30-DAY PREDICTED RETURN</div>
<div style="font-family:var(--font-display);font-size:0.9rem;font-weight:700;" class="{pred_30d_class}">{pred_30d_str}</div>
</div>
<div style="margin:0.5rem 0;">
<div style="display:flex;justify-content:space-between;">
<span style="font-family:Space Mono;font-size:0.55rem;color:#555;">Confidence</span>
<span style="font-family:Space Mono;font-size:0.55rem;color:#00FFA3;font-weight:700;">{conf_7d:.0f}%</span>
</div>
<div class="ml-model-bar">
<div class="ml-model-fill" style="width:{min(conf_7d, 100):.0f}%;background:linear-gradient(90deg,#A855F7,#00D4FF);"></div>
</div>
</div>
<div style="margin:0.5rem 0;">
<div style="display:flex;justify-content:space-between;">
<span style="font-family:Space Mono;font-size:0.55rem;color:#555;">Model Agreement</span>
<span style="font-family:Space Mono;font-size:0.55rem;color:#FFD93D;font-weight:700;">{agreement_7d:.0f}%</span>
</div>
<div class="ml-model-bar">
<div class="ml-model-fill" style="width:{min(agreement_7d, 100):.0f}%;background:linear-gradient(90deg,#FFD93D,#00FFA3);"></div>
</div>
</div>
<div style="margin-top:0.5rem;padding-top:0.4rem;border-top:1px solid rgba(255,255,255,0.05);">
<div style="font-family:Space Mono;font-size:0.5rem;color:#444;letter-spacing:0.1em;margin-bottom:0.2rem;">MODEL BREAKDOWN</div>
{models_html}
</div>
</div>""", unsafe_allow_html=True)

        # Predictions comparison chart
        st.markdown('<div style="margin-top:1rem;"></div>', unsafe_allow_html=True)
        if len(ml_filtered) > 1:
            fig_pred = go.Figure()

            tickers_list = ml_filtered["Ticker"].tolist()
            pred_7d_vals = [float(v) if pd.notna(v) else 0 for v in ml_filtered.get("PredictedReturn_7d", [])]
            pred_30d_vals = [float(v) if pd.notna(v) else 0 for v in ml_filtered.get("PredictedReturn_30d", [])]

            colors_7d = ["#00FFA3" if v > 0 else "#FF6B6B" for v in pred_7d_vals]
            colors_30d = ["#00D4FF" if v > 0 else "#FF6B6B" for v in pred_30d_vals]

            fig_pred.add_trace(go.Bar(
                x=tickers_list, y=pred_7d_vals, name="7d Predicted Return",
                marker_color=colors_7d, opacity=0.8,
            ))
            fig_pred.add_trace(go.Bar(
                x=tickers_list, y=pred_30d_vals, name="30d Predicted Return",
                marker_color=colors_30d, opacity=0.6,
            ))

            pred_layout = {**CHART_THEME}
            pred_layout["height"] = 350
            pred_layout["barmode"] = "group"
            fig_pred.update_layout(**pred_layout)
            st.plotly_chart(fig_pred, use_container_width=True)
    else:
        st.markdown('<div style="font-family:Space Mono;font-size:0.7rem;color:#444;padding:1rem 0;">No ML predictions for selected tickers. Run: python run_pipeline.py --stage predict</div>', unsafe_allow_html=True)
else:
    st.markdown('<div style="font-family:Space Mono;font-size:0.7rem;color:#444;padding:1rem 0;">ML predictions not available. Run: python run_pipeline.py --stage predict</div>', unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════
#  AI AGENT PANEL
# ══════════════════════════════════════════════════════════════════

st.markdown('<div class="section-header">AI Agent Recommendations</div>', unsafe_allow_html=True)

# Portfolio Overview
if not portfolio_df.empty:
    pf = portfolio_df.iloc[0]
    outlook = str(pf.get("MarketOutlook", "N/A"))
    pf_risk = str(pf.get("RiskAssessment", "N/A"))
    pf_summary = str(pf.get("Summary", ""))
    pf_allocation = str(pf.get("AllocationAdvice", ""))
    div_score = float(pf.get("DiversificationScore", 0))

    outlook_color = "#00FFA3" if outlook == "BULLISH" else ("#FF6B6B" if outlook == "BEARISH" else "#FFD93D")
    risk_class = f"risk-{pf_risk.lower()}" if pf_risk.lower() in ["low", "medium", "high"] else "risk-medium"

    # Parse top picks and avoid list
    try:
        import json as _json
        top_picks = _json.loads(str(pf.get("TopPicks", "[]")))
        avoid_list = _json.loads(str(pf.get("AvoidList", "[]")))
    except:
        top_picks = []
        avoid_list = []

    top_picks_html = " ".join([f'<span style="font-family:Space Mono;font-size:0.6rem;background:rgba(0,255,163,0.15);color:#00FFA3;padding:0.1rem 0.4rem;border-radius:4px;margin:0.1rem;">{t}</span>' for t in top_picks]) if top_picks else '<span style="font-family:Space Mono;font-size:0.6rem;color:#555;">None</span>'
    avoid_html = " ".join([f'<span style="font-family:Space Mono;font-size:0.6rem;background:rgba(255,107,107,0.15);color:#FF6B6B;padding:0.1rem 0.4rem;border-radius:4px;margin:0.1rem;">{t}</span>' for t in avoid_list]) if avoid_list else '<span style="font-family:Space Mono;font-size:0.6rem;color:#555;">None</span>'

    st.markdown(f"""
<div class="portfolio-card">
<div style="display:flex;justify-content:space-between;align-items:flex-start;">
<div>
<div style="font-family:var(--font-mono);font-size:0.6rem;color:#555;letter-spacing:0.15em;text-transform:uppercase;">Portfolio Overview</div>
<div style="font-family:var(--font-display);font-size:1.3rem;font-weight:800;color:var(--text-primary);margin:0.3rem 0;">Market Outlook: <span style="color:{outlook_color};">{outlook}</span></div>
</div>
<div style="text-align:right;">
<span class="risk-badge {risk_class}">RISK: {pf_risk}</span>
<div style="font-family:Space Mono;font-size:0.55rem;color:#555;margin-top:0.3rem;">Diversification: {div_score:.0f}/100</div>
</div>
</div>
<div style="font-family:Space Mono;font-size:0.65rem;color:#888;margin:0.8rem 0;line-height:1.7;">{pf_summary}</div>
<div style="margin:0.5rem 0;">
<div style="font-family:Space Mono;font-size:0.55rem;color:#555;letter-spacing:0.1em;margin-bottom:0.3rem;">ALLOCATION ADVICE</div>
<div style="font-family:Space Mono;font-size:0.65rem;color:#999;line-height:1.6;">{pf_allocation}</div>
</div>
<div style="display:flex;gap:2rem;margin-top:0.8rem;">
<div>
<div style="font-family:Space Mono;font-size:0.5rem;color:#555;letter-spacing:0.1em;">TOP PICKS</div>
<div style="margin-top:0.2rem;">{top_picks_html}</div>
</div>
<div>
<div style="font-family:Space Mono;font-size:0.5rem;color:#555;letter-spacing:0.1em;">AVOID</div>
<div style="margin-top:0.2rem;">{avoid_html}</div>
</div>
</div>
</div>
""", unsafe_allow_html=True)

# Per-ticker agent recommendations
if not agent_rec_df.empty:
    agent_filtered = agent_rec_df[agent_rec_df["Ticker"].isin(selected_tickers)].copy()

    if not agent_filtered.empty:
        agent_cols = st.columns(min(len(agent_filtered), 2))
        for i, (_, row) in enumerate(agent_filtered.iterrows()):
            ticker = str(row.get("Ticker", ""))
            signal = str(row.get("Signal", "HOLD"))
            confidence = float(row.get("Confidence", 0))
            reasoning = str(row.get("Reasoning", ""))
            risk_level = str(row.get("RiskLevel", "MEDIUM"))
            target_price = row.get("TargetPrice")
            stop_loss = row.get("StopLoss")
            ml_agreement = str(row.get("MLAgreement", ""))
            time_horizon = str(row.get("TimeHorizon", "7-30 days"))

            # Parse key factors
            try:
                import json as _json
                key_factors = _json.loads(str(row.get("KeyFactors", "[]")))
            except:
                key_factors = []

            card_class = f"agent-card-{signal.lower()}" if signal.lower() in ["buy", "sell", "hold"] else "agent-card-hold"
            risk_class = f"risk-{risk_level.lower()}" if risk_level.lower() in ["low", "medium", "high"] else "risk-medium"

            if signal == "BUY":
                signal_icon = "▲"
                signal_color = "#00FFA3"
            elif signal == "SELL":
                signal_icon = "▼"
                signal_color = "#FF6B6B"
            else:
                signal_icon = "◆"
                signal_color = "#FFD93D"

            # Factors HTML
            factors_html = ""
            if key_factors:
                for f in key_factors[:4]:
                    factors_html += f'<div style="font-family:Space Mono;font-size:0.55rem;color:#666;margin:0.1rem 0;">· {f}</div>'

            # Target / Stop Loss
            targets_html = ""
            if target_price and not pd.isna(target_price):
                targets_html += f'<span style="font-family:Space Mono;font-size:0.55rem;color:#00FFA3;">TP: ${float(target_price):,.2f}</span>'
            if stop_loss and not pd.isna(stop_loss):
                targets_html += f'  <span style="font-family:Space Mono;font-size:0.55rem;color:#FF6B6B;">SL: ${float(stop_loss):,.2f}</span>'

            with agent_cols[i % 2]:
                st.markdown(f"""
<div class="agent-card {card_class}">
<div style="display:flex;justify-content:space-between;align-items:center;">
<div class="pred-ticker">{ticker}</div>
<div>
<span style="font-family:Space Mono;font-size:0.8rem;font-weight:700;color:{signal_color};">{signal_icon} {signal}</span>
<span class="risk-badge {risk_class}" style="margin-left:0.4rem;">{risk_level}</span>
</div>
</div>
<div style="margin:0.4rem 0;display:flex;gap:1rem;align-items:center;">
<div>
<div style="font-family:Space Mono;font-size:0.5rem;color:#555;">CONFIDENCE</div>
<div style="font-family:var(--font-display);font-size:1rem;font-weight:800;color:{signal_color};">{confidence:.0f}%</div>
</div>
<div>
<div style="font-family:Space Mono;font-size:0.5rem;color:#555;">ML AGREEMENT</div>
<div style="font-family:Space Mono;font-size:0.7rem;font-weight:700;color:#A855F7;">{ml_agreement}</div>
</div>
<div>
<div style="font-family:Space Mono;font-size:0.5rem;color:#555;">HORIZON</div>
<div style="font-family:Space Mono;font-size:0.65rem;color:#888;">{time_horizon}</div>
</div>
</div>
{f'<div style="margin:0.3rem 0;">{targets_html}</div>' if targets_html else ''}
<div class="agent-reasoning">{reasoning}</div>
{f'<div style="margin-top:0.4rem;padding-top:0.3rem;border-top:1px solid rgba(255,255,255,0.05);"><div style="font-family:Space Mono;font-size:0.5rem;color:#444;letter-spacing:0.1em;margin-bottom:0.2rem;">KEY FACTORS</div>{factors_html}</div>' if factors_html else ''}
</div>""", unsafe_allow_html=True)
    else:
        st.markdown('<div style="font-family:Space Mono;font-size:0.7rem;color:#444;padding:1rem 0;">No agent recommendations for selected tickers.</div>', unsafe_allow_html=True)
else:
    st.markdown('<div style="font-family:Space Mono;font-size:0.7rem;color:#444;padding:1rem 0;">AI Agent not run yet. Run: python run_pipeline.py --stage agent</div>', unsafe_allow_html=True)


# ── KPI Table ──────────────────────────────────
st.markdown('<div class="section-header">KPI Breakdown</div>', unsafe_allow_html=True)

display_df = filtered.set_index("Ticker") if not filtered.empty else kpi_df.set_index("Ticker")
cols_to_show = ["TotalReturn_Pct", "CAGR_Pct", "MaxDrawdown_Pct", "SharpeRatio",
                "SortinoRatio", "Volatility_Ann_Pct", "WinRate_Pct"]
cols_to_show = [c for c in cols_to_show if c in display_df.columns]

if cols_to_show:
    def color_val(val):
        if not isinstance(val, float):
            return ""
        if val > 0:
            return "color: #00FFA3; font-weight: 600"
        elif val < 0:
            return "color: #FF6B6B; font-weight: 600"
        return "color: #888"

    col_labels = {
        "TotalReturn_Pct": "Total Return %",
        "CAGR_Pct": "CAGR %",
        "MaxDrawdown_Pct": "Max Drawdown %",
        "SharpeRatio": "Sharpe",
        "SortinoRatio": "Sortino",
        "Volatility_Ann_Pct": "Volatility %",
        "WinRate_Pct": "Win Rate %",
    }
    styled = (
        display_df[cols_to_show]
        .rename(columns=col_labels)
        .style
        .map(color_val)
        .format("{:.2f}", na_rep="—")
    )
    st.dataframe(styled)

# ── Pipeline Log ───────────────────────────────
st.markdown('<div class="section-header">Pipeline Log</div>', unsafe_allow_html=True)
runs_df = load_runs()
if not runs_df.empty:
    st.dataframe(runs_df, hide_index=True)
else:
    st.markdown('<div style="font-family:Space Mono;font-size:0.7rem;color:#444;padding:1rem 0;">No pipeline runs recorded yet.</div>', unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════
#  LEARNING PLATFORM LAUNCHER
# ══════════════════════════════════════════════════════════════════

st.markdown('<div class="section-header">StockSense Academy</div>', unsafe_allow_html=True)

st.markdown("""
<div style="background: linear-gradient(135deg, rgba(0,255,163,0.04), rgba(168,85,247,0.04), rgba(0,212,255,0.04));
            border: 1px solid rgba(255,255,255,0.08); border-radius: 16px;
            padding: 2rem; text-align: center; position: relative; overflow: hidden;">
    <div style="position: absolute; top: 0; left: 0; right: 0; height: 2px;
                background: linear-gradient(90deg, #00FFA3, #A855F7, #00D4FF);"></div>
    <div style="font-size: 2.5rem; margin-bottom: 0.5rem;">🎓</div>
    <div style="font-family: 'Syne', sans-serif; font-size: 1.5rem; font-weight: 800; color: #F0F0F0;">
        Stock<span style="color: #00FFA3;">Sense</span> Academy
    </div>
    <div style="font-family: 'Space Mono', monospace; font-size: 0.6rem; color: #888;
                letter-spacing: 0.1em; margin-top: 0.3rem;">
        5 AI TUTORS · REAL MARKET DATA · INTERACTIVE QUIZZES
    </div>
    <div style="font-family: 'Inter', sans-serif; font-size: 0.8rem; color: #666;
                margin: 1rem auto; max-width: 500px; line-height: 1.6;">
        Learn stocks, charts, indicators, strategy, and AI — taught by
        specialist AI tutors using your real pipeline data.
    </div>
    <div style="display: flex; justify-content: center; gap: 1.5rem; margin-top: 1rem;">
        <div style="text-align: center;"><div style="font-size: 1.2rem;">🎯</div>
            <div style="font-family: 'Space Mono'; font-size: 0.5rem; color: #555;">BASICS</div></div>
        <div style="text-align: center;"><div style="font-size: 1.2rem;">📊</div>
            <div style="font-family: 'Space Mono'; font-size: 0.5rem; color: #555;">CHARTS</div></div>
        <div style="text-align: center;"><div style="font-size: 1.2rem;">📈</div>
            <div style="font-family: 'Space Mono'; font-size: 0.5rem; color: #555;">INDICATORS</div></div>
        <div style="text-align: center;"><div style="font-size: 1.2rem;">🧠</div>
            <div style="font-family: 'Space Mono'; font-size: 0.5rem; color: #555;">STRATEGY</div></div>
        <div style="text-align: center;"><div style="font-size: 1.2rem;">🤖</div>
            <div style="font-family: 'Space Mono'; font-size: 0.5rem; color: #555;">AI & ML</div></div>
    </div>
</div>
""", unsafe_allow_html=True)

_lcol1, _lcol2, _lcol3 = st.columns([1, 2, 1])
with _lcol2:
    if st.button("🚀  LAUNCH STOCKSENSE ACADEMY", key="launch_academy", use_container_width=True):
        st.switch_page("pages/1_Learn.py")


# ── Footer ─────────────────────────────────────
st.markdown("""
<div class="dashboard-footer">
    STOCKSENSE v4.0 · ML PREDICTION ENGINE · 5 AI TUTORS · LEARNING PLATFORM · SMC + ORDER BLOCKS + BOS/CHoCH
</div>
""", unsafe_allow_html=True)