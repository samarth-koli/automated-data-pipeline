# 📈 StockSense v3.0 — ML Prediction Engine + AI Agents + Automated Data Pipeline

> **Diploma Final Year Project | AIML | Automated Financial Data Engineering + ML Stock Prediction**

A production-grade, end-to-end financial data pipeline that automatically collects stock market data, cleans and transforms it, runs KPI analysis, **trains ML models (LSTM + Ensemble) to predict stock returns**, deploys **AI Agents for autonomous trading recommendations**, generates AI-powered insights, and delivers a professional dashboard — all orchestrated seamlessly.

---

## 🏗️ Architecture Overview

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                         STOCKSENSE PIPELINE v3.0                            │
│                                                                              │
│  [INGEST] → [CLEAN] → [TRANSFORM] → [ANALYZE] → [PREDICT] → [AGENT]       │
│                                                        │          │          │
│                                                    ML Models   Gemini AI     │
│                                                    (LSTM,      Agent Chain   │
│                                                    RF, GB,     (Per-Ticker   │
│                                                    LR)         + Portfolio)  │
│                                                        │          │          │
│                                                        └──────────┘          │
│                                                             │                │
│                                                         [REPORT]             │
│                                                    PDF + Streamlit Dashboard │
│                                                    + Email Notifications     │
└──────────────────────────────────────────────────────────────────────────────┘
```

---

## 🚀 Quick Start

### 1. Clone and Setup

```bash
git clone <your-repo-url>
cd automated-data-pipeline
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
# Edit .env file
GEMINI_API_KEY=your_key_here    # Get free at: aistudio.google.com
EMAIL_SENDER=your@gmail.com     # Optional: for email reports
EMAIL_PASSWORD=your_app_pass
EMAIL_RECEIVER=recipient@email.com
```

### 3. Run the Full Pipeline

```bash
python run_pipeline.py
```

### 4. Launch Dashboard

```bash
streamlit run reporting/dashboard.py
```

### 5. Run Specific Stage

```bash
python run_pipeline.py --stage ingest     # Only fetch data
python run_pipeline.py --stage clean      # Only clean data
python run_pipeline.py --stage transform  # Only feature engineering
python run_pipeline.py --stage analyze    # Only KPI analysis
python run_pipeline.py --stage predict    # Only ML prediction (NEW!)
python run_pipeline.py --stage agent      # Only AI agent analysis (NEW!)
python run_pipeline.py --stage report     # Only generate report
```

---

## 📁 Project Structure

```
automated-data-pipeline/
│
├── README.md               ← You are here
├── requirements.txt        ← All dependencies
├── .env                    ← API keys & credentials (never commit!)
├── .gitignore
├── run_pipeline.py         ← Main pipeline runner (no Airflow needed)
│
├── config/
│   ├── config.yaml         ← Tickers, periods, cleaning, prediction config
│   ├── logging.yaml        ← Rotating log handler config
│   └── db_config.yaml      ← SQLite path and table names
│
├── ingestion/
│   ├── api_fetcher.py      ← yfinance batch fetcher with retry logic
│   ├── scraper.py          ← News headlines + Fear/Greed scraper
│   └── file_loader.py      ← CSV/Excel/Parquet file loader
│
├── cleaning/
│   ├── missing_values.py   ← ffill/bfill/mean/drop strategies
│   ├── duplicates.py       ← Subset-based deduplication
│   ├── standardization.py  ← Schema, dtype, index normalization
│   └── outliers.py         ← IQR & Z-score outlier detection
│
├── transformation/
│   ├── feature_engineering.py  ← RSI, MACD, Bollinger, volatility, MA
│   └── aggregations.py         ← Weekly/monthly rollups, correlation matrix
│
├── prediction/                     ← NEW: ML Prediction Engine
│   ├── feature_builder.py      ← ML feature matrix (lags, rolling, temporal)
│   ├── models.py               ← LSTM, Random Forest, GB, Linear Regression
│   ├── predictor.py            ← Ensemble prediction orchestrator
│   └── backtester.py           ← Walk-forward backtesting
│
├── ai_agents/                      ← NEW: AI Agent System
│   ├── stock_agent.py          ← Per-ticker Gemini reasoning agent
│   └── portfolio_agent.py      ← Portfolio-level advisor agent
│
├── storage/
│   ├── db_connector.py     ← SQLAlchemy engine singleton
│   ├── load_to_db.py       ← DataFrame → SQLite loader with audit trail
│   └── schema.sql          ← Full database schema
│
├── analysis/
│   ├── kpi_calculations.py ← Sharpe, Sortino, CAGR, Max Drawdown, Win Rate
│   └── trend_analysis.py   ← Trend classification, RSI/MACD signals
│
├── reporting/
│   ├── dashboard.py        ← Streamlit interactive dashboard (v3.0)
│   ├── report_generator.py ← fpdf2 PDF report generator
│   └── email_sender.py     ← SMTP email dispatch with PDF attachment
│
├── orchestration/
│   └── dags/
│       └── pipeline_dag.py ← Airflow DAG (daily 06:00 UTC)
│
├── ai_layer/
│   ├── data_quality_summary.py  ← Gemini AI data quality narrative
│   └── insight_generator.py     ← Gemini AI market insights generator
│
├── data/
│   ├── raw/                ← Parquet files from ingestion
│   ├── cleaned/            ← Parquet files after cleaning
│   ├── processed/          ← Analytics-ready data
│   ├── models/             ← Trained ML model cache (NEW!)
│   └── reports/            ← Generated PDF reports
│
└── logs/
    └── pipeline.log        ← Rotating log file
```

---

## 🤖 ML Prediction Engine (NEW!)

### Models

| Model | Type | Role | Ensemble Weight |
|---|---|---|---|
| **LSTM** | Deep Learning | Primary/Default model | 40% |
| **Gradient Boosting** | XGBoost ensemble | Secondary model | 25% |
| **Random Forest** | Ensemble | Supporting model | 20% |
| **Linear Regression** | Ridge baseline | Benchmark | 15% |

### Features Used

- **Price lags**: 1, 2, 3, 5, 7, 14, 21, 30 day lagged closes & returns
- **Rolling statistics**: 5, 10, 20, 50 day mean, std, min, max, position
- **Technical indicators**: RSI_14, MACD, SMA_20, SMA_50, Bollinger Bands, volatility
- **Volume features**: Relative volume, volume SMA, volume momentum
- **Temporal features**: Day of week, month, quarter, week of year

### Prediction Output

| Field | Description |
|---|---|
| PredictedReturn_7d | Predicted 7-day return (%) |
| PredictedReturn_30d | Predicted 30-day return (%) |
| Signal | BUY / SELL / HOLD |
| Confidence | Model confidence (0–100%) |
| ModelAgreement | % of models agreeing on direction |

### Backtesting

Walk-forward backtesting evaluates model accuracy on historical data:
- Expanding training window
- No future data leakage
- Reports MAE, RMSE, R², Direction Accuracy

---

## 🧠 AI Agent System (NEW!)

### Stock Analysis Agent
- Powered by **Gemini 1.5 Flash** (free tier)
- Multi-step reasoning chain:
  1. **Data Interpretation** — Analyze raw KPI and technical data
  2. **Signal Confluence** — Check if ML predictions align with technical indicators
  3. **Risk Assessment** — Evaluate drawdown, volatility, position risk
  4. **Final Recommendation** — BUY/SELL/HOLD with reasoning, target price, stop loss

### Portfolio Advisor Agent
- Aggregates all per-ticker recommendations
- Generates portfolio-level market outlook (BULLISH/BEARISH/NEUTRAL)
- Provides allocation advice and diversification scoring
- Identifies top picks and assets to avoid

**Fallback**: If `GEMINI_API_KEY` is not set, both agents produce rule-based recommendations automatically.

---

## 📊 Tracked Assets

| Category | Tickers |
|---|---|
| US Stocks | AAPL, MSFT, GOOGL, AMZN, TSLA |
| Indian Stocks | RELIANCE.NS, TCS.NS, INFY.NS |
| Crypto | BTC-USD, ETH-USD, BNB-USD |
| Macro Indices | ^GSPC (S&P500), ^DJI (Dow), ^IXIC (NASDAQ), GC=F (Gold), CL=F (Oil) |

> Edit `config/config.yaml` to add/remove tickers.

---

## 📈 KPIs Computed Per Ticker

| Metric | Description |
|---|---|
| Total Return % | Price appreciation over period |
| CAGR % | Compound Annual Growth Rate |
| Max Drawdown % | Largest peak-to-trough decline |
| Sharpe Ratio | Risk-adjusted return (vs 5% risk-free) |
| Sortino Ratio | Downside risk-adjusted return |
| Win Rate % | % of days with positive returns |
| Annualized Volatility % | Std dev of log returns × √252 |

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.10+ |
| Data Source | yfinance (free, no API key) |
| Data Processing | Pandas, NumPy |
| ML Models | TensorFlow/Keras (LSTM), scikit-learn, XGBoost |
| AI Agents | Google Gemini 1.5 Flash |
| Database | SQLite + SQLAlchemy |
| Orchestration | Apache Airflow |
| Dashboard | Streamlit + Plotly |
| PDF Reports | fpdf2 |
| Logging | Python logging + colorlog |
| Config | YAML + python-dotenv |

---

## 📡 Apache Airflow Setup (Optional)

```bash
# Set Airflow home to project orchestration folder
set AIRFLOW_HOME=./orchestration

# Initialize Airflow DB
airflow db init

# Create admin user
airflow users create --username admin --password admin --firstname Admin --lastname User --role Admin --email admin@example.com

# Start scheduler and webserver (separate terminals)
airflow scheduler
airflow webserver --port 8080
```

Then access Airflow UI at `http://localhost:8080` and enable the `stocksense_financial_pipeline` DAG.

---

## 🎓 Project By

**Diploma in AIML — Final Year Project**
Automated Data Collection, Cleaning & Reporting Pipeline — Finance Domain
With ML Stock Prediction & AI Agent System

---

## 📝 License

MIT License — Free to use for educational purposes.
