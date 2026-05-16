"""
reporting/pages/1_Learn.py
----------------------------
StockSense Academy — Dedicated AI Learning Platform Page.
A standalone page with premium design, streaming chat, and 5 specialist tutors.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import streamlit as st
from datetime import datetime, timezone

# ── Page Config ────────────────────────────────
st.set_page_config(
    page_title="StockSense Academy",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Premium CSS ────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;600;700;800&family=Inter:wght@300;400;500;600;700&display=swap');

:root {
    --bg: #07070B;
    --bg-card: rgba(255,255,255,0.025);
    --bg-hover: rgba(255,255,255,0.05);
    --border: rgba(255,255,255,0.06);
    --accent: #00FFA3;
    --accent2: #00D4FF;
    --purple: #A855F7;
    --orange: #F97316;
    --yellow: #FFD93D;
    --red: #FF6B6B;
    --text: #F0F0F0;
    --text2: #888;
    --text3: #555;
    --font-display: 'Syne', sans-serif;
    --font-mono: 'Space Mono', monospace;
    --font-body: 'Inter', sans-serif;
}

.stApp { background: var(--bg) !important; }
.stApp > header { background: transparent !important; }
#MainMenu, footer, .stDeployButton { display: none !important; }
.block-container { padding: 1rem 2rem !important; max-width: 100% !important; }

/* ── HERO ────────────────────────────── */
.academy-hero {
    background: linear-gradient(135deg, rgba(0,255,163,0.04), rgba(168,85,247,0.04), rgba(0,212,255,0.04));
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 2rem 3rem;
    margin-bottom: 1.5rem;
    position: relative;
    overflow: hidden;
}
.academy-hero::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, var(--accent), var(--purple), var(--accent2));
}
.academy-hero::after {
    content: '';
    position: absolute;
    top: -100px; right: -50px;
    width: 300px; height: 300px;
    background: radial-gradient(circle, rgba(0,255,163,0.05), transparent 70%);
    pointer-events: none;
}
.hero-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
}
.hero-left .hero-brand {
    font-family: var(--font-display);
    font-size: 2rem;
    font-weight: 800;
    color: var(--text);
    letter-spacing: -0.03em;
}
.hero-left .hero-brand span { color: var(--accent); }
.hero-left .hero-sub {
    font-family: var(--font-mono);
    font-size: 0.55rem;
    color: var(--text2);
    letter-spacing: 0.15em;
    text-transform: uppercase;
    margin-top: 0.3rem;
}
.hero-right {
    display: flex;
    gap: 1.5rem;
    align-items: center;
}
.hero-stat {
    text-align: center;
}
.hero-stat-val {
    font-family: var(--font-display);
    font-size: 1.3rem;
    font-weight: 800;
    color: var(--accent);
}
.hero-stat-label {
    font-family: var(--font-mono);
    font-size: 0.5rem;
    color: var(--text3);
    letter-spacing: 0.1em;
}

/* ── TUTOR CARDS ─────────────────────── */
.tutor-pill {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 0.8rem 1rem;
    text-align: center;
    transition: all 0.2s ease;
    cursor: pointer;
}
.tutor-pill:hover {
    background: var(--bg-hover);
    transform: translateY(-2px);
}
.tutor-pill-active {
    border-color: var(--accent) !important;
    background: rgba(0,255,163,0.05) !important;
    box-shadow: 0 0 20px rgba(0,255,163,0.08);
}
.tutor-emoji { font-size: 1.5rem; }
.tutor-label {
    font-family: var(--font-display);
    font-size: 0.7rem;
    font-weight: 700;
    color: var(--text);
    margin-top: 0.3rem;
}

/* ── CHAT AREA ───────────────────────── */
.chat-wrapper {
    background: rgba(0,0,0,0.2);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 1rem;
    min-height: 60vh;
}
.welcome-box {
    text-align: center;
    padding: 3rem 2rem;
}
.welcome-emoji { font-size: 4rem; margin-bottom: 0.8rem; }
.welcome-title {
    font-family: var(--font-display);
    font-size: 1.4rem;
    font-weight: 800;
    color: var(--text);
}
.welcome-desc {
    font-family: var(--font-body);
    font-size: 0.8rem;
    color: var(--text2);
    margin-top: 0.5rem;
    max-width: 450px;
    margin-left: auto;
    margin-right: auto;
    line-height: 1.6;
}
.topic-chip {
    display: inline-block;
    background: rgba(0,255,163,0.06);
    border: 1px solid rgba(0,255,163,0.15);
    border-radius: 20px;
    padding: 0.25rem 0.7rem;
    font-family: var(--font-mono);
    font-size: 0.55rem;
    color: var(--accent);
    margin: 0.15rem;
    transition: all 0.15s ease;
}
.topic-chip:hover {
    background: rgba(0,255,163,0.12);
    border-color: var(--accent);
}

/* ── CHAT MESSAGES ───────────────────── */
[data-testid="stChatMessage"] {
    background: transparent !important;
    border: none !important;
    padding: 0.5rem 0 !important;
}

/* ── BUTTONS ─────────────────────────── */
.stButton > button {
    background: rgba(0,255,163,0.08) !important;
    border: 1px solid rgba(0,255,163,0.25) !important;
    color: var(--accent) !important;
    font-family: var(--font-mono) !important;
    font-size: 0.65rem !important;
    letter-spacing: 0.06em !important;
    border-radius: 10px !important;
    transition: all 0.2s ease !important;
}
.stButton > button:hover {
    background: rgba(0,255,163,0.15) !important;
    border-color: var(--accent) !important;
    transform: translateY(-1px) !important;
}

/* ── TABS ────────────────────────────── */
.stTabs [data-baseweb="tab-list"] {
    background: transparent !important;
    border-bottom: 1px solid var(--border) !important;
}
.stTabs [data-baseweb="tab"] {
    font-family: var(--font-mono) !important;
    font-size: 0.65rem !important;
    color: var(--text2) !important;
    background: transparent !important;
    letter-spacing: 0.08em !important;
}
.stTabs [aria-selected="true"] {
    color: var(--accent) !important;
    border-bottom: 2px solid var(--accent) !important;
}

/* ── SIDEBAR ─────────────────────────── */
section[data-testid="stSidebar"] {
    background: rgba(7,7,11,0.98) !important;
    border-right: 1px solid var(--border) !important;
}

/* ── CHAT INPUT ──────────────────────── */
.stChatInput > div {
    border-color: var(--border) !important;
    background: var(--bg-card) !important;
    border-radius: 12px !important;
}
.stChatInput textarea {
    font-family: var(--font-body) !important;
    color: var(--text) !important;
}

.disclaimer-bar {
    font-family: var(--font-mono);
    font-size: 0.45rem;
    color: var(--text3);
    text-align: center;
    padding: 0.6rem;
    letter-spacing: 0.1em;
    border-top: 1px solid var(--border);
    margin-top: 1rem;
}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════
#  INIT
# ══════════════════════════════════════════════════════════════════

DB_PATH = "data/pipeline.db"

# Initialize chat engine
if "chat_engine" not in st.session_state:
    try:
        from ai_agents.chat_agent import create_chat_engine
        st.session_state.chat_engine = create_chat_engine(DB_PATH)
    except Exception as e:
        st.session_state.chat_engine = None
        st.error(f"Chat engine failed to load: {e}")

if "learn_history" not in st.session_state:
    st.session_state.learn_history = {}
if "active_tutor" not in st.session_state:
    st.session_state.active_tutor = "basics"
if "msg_count" not in st.session_state:
    st.session_state.msg_count = 0

# Load tutors
try:
    from ai_agents.tutors import get_all_tutors
    TUTORS = get_all_tutors()
except ImportError:
    TUTORS = {}
    st.error("Could not load tutor definitions.")
    st.stop()


# ══════════════════════════════════════════════════════════════════
#  HERO HEADER
# ══════════════════════════════════════════════════════════════════

st.markdown(f"""
<div class="academy-hero">
    <div class="hero-row">
        <div class="hero-left">
            <div class="hero-brand">Stock<span>Sense</span> Academy</div>
            <div class="hero-sub">AI-Powered Stock Market Education · 5 Specialist Tutors · Real Market Data</div>
        </div>
        <div class="hero-right">
            <div class="hero-stat">
                <div class="hero-stat-val">5</div>
                <div class="hero-stat-label">AI TUTORS</div>
            </div>
            <div class="hero-stat">
                <div class="hero-stat-val">{st.session_state.msg_count}</div>
                <div class="hero-stat-label">MESSAGES</div>
            </div>
            <div class="hero-stat">
                <div class="hero-stat-val">LIVE</div>
                <div class="hero-stat-label">MARKET DATA</div>
            </div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════
#  TUTOR SELECTOR
# ══════════════════════════════════════════════════════════════════

tutor_cols = st.columns(5)
for i, (tid, tdata) in enumerate(TUTORS.items()):
    with tutor_cols[i]:
        is_active = st.session_state.active_tutor == tid
        cls = "tutor-pill tutor-pill-active" if is_active else "tutor-pill"
        st.markdown(f"""
        <div class="{cls}">
            <div class="tutor-emoji">{tdata['icon']}</div>
            <div class="tutor-label" style="color: {tdata['color'] if is_active else 'var(--text)'};">{tdata['name']}</div>
        </div>
        """, unsafe_allow_html=True)
        if st.button(tdata['name'], key=f"t_{tid}", use_container_width=True):
            st.session_state.active_tutor = tid
            st.rerun()


# ══════════════════════════════════════════════════════════════════
#  CHAT INTERFACE
# ══════════════════════════════════════════════════════════════════

active_id = st.session_state.active_tutor
tutor = TUTORS[active_id]

# Initialize history for this tutor
if active_id not in st.session_state.learn_history:
    st.session_state.learn_history[active_id] = []

history = st.session_state.learn_history[active_id]

# ── Quick Actions Row ─────────────────────────────
quick = {
    "basics": ["What is a stock?", "How does the market work?", "What is Nifty 50?"],
    "charts": ["How to read a candlestick?", "What is support & resistance?", "Chart patterns 101"],
    "indicators": ["Explain RSI simply", "What is MACD?", "Moving averages guide"],
    "strategy": ["How to manage risk?", "What is diversification?", "When should I sell?"],
    "ai_data": ["How does AI predict stocks?", "Are ML models accurate?", "What is LSTM?"],
}

qcols = st.columns(3)
for i, q in enumerate(quick.get(active_id, [])[:3]):
    with qcols[i]:
        if st.button(f"💡 {q}", key=f"q_{active_id}_{i}", use_container_width=True):
            history.append({"role": "user", "content": q})
            if st.session_state.chat_engine:
                response = st.session_state.chat_engine.respond(
                    q, active_id, history[:-1], []
                )
                history.append({"role": "assistant", "content": response})
                st.session_state.msg_count += 2
            st.rerun()

# ── Chat Messages ─────────────────────────────────
if not history:
    st.markdown(f"""
    <div class="welcome-box">
        <div class="welcome-emoji">{tutor['icon']}</div>
        <div class="welcome-title">Hi! I'm your {tutor['name']} tutor.</div>
        <div class="welcome-desc">
            {tutor['description']}<br><br>
            I teach using <strong>real market data</strong> from the StockSense pipeline.
            Ask me anything or try a quick action above!
        </div>
        <div style="margin-top: 1rem;">
            {"".join([f'<span class="topic-chip">{t}</span>' for t in tutor['topics']])}
        </div>
    </div>
    """, unsafe_allow_html=True)
else:
    for msg in history:
        avatar = "🧑‍💻" if msg["role"] == "user" else tutor["icon"]
        with st.chat_message(msg["role"], avatar=avatar):
            st.markdown(msg["content"])

# ── Chat Input with Streaming ─────────────────────
if prompt := st.chat_input(f"Ask the {tutor['name']} tutor anything..."):
    history.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar="🧑‍💻"):
        st.markdown(prompt)

    with st.chat_message("assistant", avatar=tutor["icon"]):
        if st.session_state.chat_engine and st.session_state.chat_engine.api_provider == "nvidia":
            # Stream response for instant feel
            response_placeholder = st.empty()
            full_response = ""
            try:
                for chunk in st.session_state.chat_engine.respond_stream(
                    prompt, active_id, history[:-1], []
                ):
                    full_response += chunk
                    response_placeholder.markdown(full_response + "▌")
                response_placeholder.markdown(full_response)
            except Exception as e:
                full_response = f"Connection error: {str(e)[:100]}. Check your NVIDIA_API_KEY."
                response_placeholder.markdown(full_response)
        elif st.session_state.chat_engine:
            with st.spinner("Thinking..."):
                full_response = st.session_state.chat_engine.respond(
                    prompt, active_id, history[:-1], []
                )
            st.markdown(full_response)
        else:
            full_response = "⚠️ AI engine not connected. Add NVIDIA_API_KEY to your .env file."
            st.markdown(full_response)

        history.append({"role": "assistant", "content": full_response})
        st.session_state.msg_count += 2


# ── Bottom Actions ────────────────────────────────
if len(history) >= 4:
    st.divider()
    bcols = st.columns([1, 1, 1])
    with bcols[0]:
        if st.button("🧪 Quiz Me!", key="quiz", use_container_width=True):
            if st.session_state.chat_engine:
                quiz = st.session_state.chat_engine.generate_quiz(
                    active_id, history[-2]["content"], history, []
                )
                history.append({"role": "assistant", "content": quiz})
                st.session_state.msg_count += 1
                st.rerun()
    with bcols[1]:
        if st.button("🗑️ Clear Chat", key="clear", use_container_width=True):
            st.session_state.learn_history[active_id] = []
            st.rerun()
    with bcols[2]:
        back_label = "📊 Back to Dashboard"
        if st.button(back_label, key="back_dash", use_container_width=True):
            st.switch_page("dashboard.py")

# ── Disclaimer ────────────────────────────────────
st.markdown("""
<div class="disclaimer-bar">
    ⚠️ FOR EDUCATIONAL PURPOSES ONLY · NOT FINANCIAL ADVICE · ALWAYS DO YOUR OWN RESEARCH BEFORE INVESTING
</div>
""", unsafe_allow_html=True)
