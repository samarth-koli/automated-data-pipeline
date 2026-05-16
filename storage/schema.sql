-- ─────────────────────────────────────────────
-- Financial Data Pipeline — SQLite Schema
-- ─────────────────────────────────────────────

-- Raw ingested stock data
CREATE TABLE IF NOT EXISTS raw_stock_data (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    Date        TEXT NOT NULL,
    Ticker      TEXT NOT NULL,
    Open        REAL,
    High        REAL,
    Low         REAL,
    Close       REAL,
    Volume      INTEGER,
    FetchedAt   TEXT,
    DayOfWeek   TEXT,
    Month       INTEGER,
    Year        INTEGER,
    Quarter     INTEGER,
    IsOutlier   INTEGER DEFAULT 0,
    UNIQUE(Date, Ticker)
);

-- Cleaned and standardized stock data
CREATE TABLE IF NOT EXISTS cleaned_stock_data (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    Date            TEXT NOT NULL,
    Ticker          TEXT NOT NULL,
    Open            REAL,
    High            REAL,
    Low             REAL,
    Close           REAL,
    Volume          INTEGER,
    IsOutlier       INTEGER DEFAULT 0,
    DailyReturn_Pct REAL,
    SMA_20          REAL,
    SMA_50          REAL,
    EMA_20          REAL,
    RSI_14          REAL,
    MACD            REAL,
    MACD_Signal     REAL,
    BB_Upper        REAL,
    BB_Lower        REAL,
    Volatility_30d  REAL,
    Year            INTEGER,
    Month           INTEGER,
    Quarter         INTEGER,
    UNIQUE(Date, Ticker)
);

-- KPI metrics computed per ticker
CREATE TABLE IF NOT EXISTS kpi_metrics (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    RunDate             TEXT NOT NULL,
    Ticker              TEXT NOT NULL,
    StartPrice          REAL,
    EndPrice            REAL,
    TotalReturn_Pct     REAL,
    CAGR_Pct            REAL,
    MaxDrawdown_Pct     REAL,
    SharpeRatio         REAL,
    SortinoRatio        REAL,
    WinRate_Pct         REAL,
    AvgDailyReturn_Pct  REAL,
    Volatility_Ann_Pct  REAL,
    AvgVolume           INTEGER,
    DataPoints          INTEGER,
    DateFrom            TEXT,
    DateTo              TEXT,
    UNIQUE(RunDate, Ticker)
);

-- Data quality report per pipeline run
CREATE TABLE IF NOT EXISTS data_quality_report (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    RunDate             TEXT NOT NULL,
    Source              TEXT NOT NULL,
    TotalRows           INTEGER,
    MissingBefore       INTEGER,
    MissingAfter        INTEGER,
    DuplicatesRemoved   INTEGER,
    OutliersDetected    INTEGER,
    CreatedAt           TEXT DEFAULT (datetime('now'))
);

-- Pipeline run audit log
CREATE TABLE IF NOT EXISTS pipeline_runs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    RunDate     TEXT NOT NULL,
    Stage       TEXT NOT NULL,
    Status      TEXT NOT NULL,   -- SUCCESS | FAILED | SKIPPED
    Duration_s  REAL,
    Message     TEXT,
    CreatedAt   TEXT DEFAULT (datetime('now'))
);

-- ML Stock Predictions
CREATE TABLE IF NOT EXISTS stock_predictions (
    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    RunDate               TEXT NOT NULL,
    Ticker                TEXT NOT NULL,
    PredictedReturn_7d    REAL,
    PredictedReturn_30d   REAL,
    Confidence_7d         REAL,
    Confidence_30d        REAL,
    Signal_7d             TEXT,       -- BUY / SELL / HOLD
    Signal_30d            TEXT,
    ModelAgreement_7d     REAL,
    ModelAgreement_30d    REAL,
    lstm_7d               REAL,
    linear_regression_7d  REAL,
    random_forest_7d      REAL,
    gradient_boosting_7d  REAL,
    lstm_30d              REAL,
    linear_regression_30d REAL,
    random_forest_30d     REAL,
    gradient_boosting_30d REAL,
    TrainingTime_s        REAL,
    CreatedAt             TEXT DEFAULT (datetime('now')),
    UNIQUE(RunDate, Ticker)
);

-- AI Agent Recommendations
CREATE TABLE IF NOT EXISTS agent_recommendations (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    RunDate           TEXT NOT NULL,
    Ticker            TEXT NOT NULL,
    Signal            TEXT,           -- BUY / SELL / HOLD
    Confidence        REAL,
    Reasoning         TEXT,
    RiskLevel         TEXT,           -- LOW / MEDIUM / HIGH
    TargetPrice       REAL,
    StopLoss          REAL,
    TimeHorizon       TEXT,
    KeyFactors        TEXT,           -- JSON array
    MLAgreement       TEXT,           -- STRONG / MODERATE / WEAK / CONFLICTING
    CreatedAt         TEXT DEFAULT (datetime('now')),
    UNIQUE(RunDate, Ticker)
);

-- Portfolio-level AI Advice
CREATE TABLE IF NOT EXISTS portfolio_advice (
    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    RunDate               TEXT NOT NULL,
    MarketOutlook         TEXT,
    RiskAssessment        TEXT,
    Summary               TEXT,
    AllocationAdvice      TEXT,
    TopPicks              TEXT,       -- JSON array
    AvoidList             TEXT,       -- JSON array
    DiversificationScore  REAL,
    CreatedAt             TEXT DEFAULT (datetime('now')),
    UNIQUE(RunDate)
);

