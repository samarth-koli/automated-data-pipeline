"""
run_pipeline.py
----------------
Standalone pipeline runner — executes all stages sequentially without Airflow.
Use this for local development, testing, or manual runs on Windows.

Usage:
    python run_pipeline.py
    python run_pipeline.py --stage ingest
    python run_pipeline.py --stage predict
    python run_pipeline.py --stage agent
    python run_pipeline.py --stage all
"""

import sys
import time
import argparse
import logging
import logging.config
import yaml
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

# ──────────────────────────────────────────────
# Bootstrap logging before any imports
# ──────────────────────────────────────────────
Path("logs").mkdir(exist_ok=True)

with open("config/logging.yaml") as f:
    log_config = yaml.safe_load(f)

try:
    logging.config.dictConfig(log_config)
except Exception:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

logger = logging.getLogger("pipeline.main")

# ──────────────────────────────────────────────
# Load Config
# ──────────────────────────────────────────────
with open("config/config.yaml") as f:
    CONFIG = yaml.safe_load(f)

RUN_DATE = datetime.now().strftime("%Y-%m-%d")


def _timer(func):
    """Decorator to time stage execution."""
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = round(time.perf_counter() - start, 2)
        logger.info(f"Stage '{func.__name__}' completed in {elapsed}s")
        return result, elapsed
    return wrapper


# ──────────────────────────────────────────────
# Stage 1: Ingestion
# ──────────────────────────────────────────────
@_timer
def run_ingestion():
    from ingestion.api_fetcher import FinancialDataFetcher
    logger.info("▶ STAGE 1: DATA INGESTION")
    fetcher = FinancialDataFetcher(CONFIG)
    return fetcher.run()


# ──────────────────────────────────────────────
# Stage 2: Cleaning
# ──────────────────────────────────────────────
@_timer
def run_cleaning():
    import pandas as pd
    from ingestion.file_loader import load_all_raw
    from cleaning.missing_values import handle_missing
    from cleaning.duplicates import remove_duplicates
    from cleaning.standardization import run_standardization
    from cleaning.outliers import handle_outliers
    from storage.db_connector import get_engine, initialize_schema
    from storage.load_to_db import load_dataframe, log_pipeline_run

    logger.info("▶ STAGE 2: DATA CLEANING")
    engine = get_engine()
    initialize_schema(engine)

    quality_meta = {}
    for source in CONFIG["data_sources"]:
        df = load_all_raw(CONFIG["paths"]["raw_data"], source, RUN_DATE)
        if df.empty:
            logger.warning(f"No raw data for source '{source}' on {RUN_DATE}")
            continue

        df = run_standardization(df)
        df, missing_meta = handle_missing(df, strategy=CONFIG["cleaning"]["missing_value_strategy"])
        df, dupe_meta = remove_duplicates(df, subset=CONFIG["cleaning"].get("duplicate_subset"))
        df, outlier_meta = handle_outliers(
            df,
            strategy="flag",
            method=CONFIG["cleaning"]["outlier_method"],
            threshold=CONFIG["cleaning"]["outlier_threshold"],
        )

        load_dataframe(df, "raw_stock_data", engine, if_exists="append")

        quality_meta[source] = {
            **missing_meta,
            **dupe_meta,
            **outlier_meta,
            "total_rows": len(df),
        }

    return quality_meta


# ──────────────────────────────────────────────
# Stage 3: Transformation
# ──────────────────────────────────────────────
@_timer
def run_transformation():
    import pandas as pd
    from transformation.feature_engineering import run_feature_engineering
    from storage.db_connector import get_engine
    from storage.load_to_db import load_dataframe

    logger.info("▶ STAGE 3: FEATURE ENGINEERING & TRANSFORMATION")
    engine = get_engine()
    df = pd.read_sql("SELECT * FROM raw_stock_data", con=engine, index_col="Date", parse_dates=["Date"])

    if df.empty:
        logger.error("No cleaned data found for transformation")
        return None

    df = run_feature_engineering(df, CONFIG)
    load_dataframe(df, "cleaned_stock_data", engine, if_exists="replace")

    cleaned_path = Path(CONFIG["paths"]["cleaned_data"]) / "yfinance" / RUN_DATE
    cleaned_path.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cleaned_path / "all_tickers_cleaned.parquet")
    logger.info(f"Cleaned data also saved to {cleaned_path}")
    return df


# ──────────────────────────────────────────────
# Stage 4: Analysis
# ──────────────────────────────────────────────
@_timer
def run_analysis():
    import pandas as pd
    from analysis.kpi_calculations import run_kpi_calculations
    from analysis.trend_analysis import run_trend_analysis
    from storage.db_connector import get_engine
    from storage.load_to_db import load_dataframe

    logger.info("▶ STAGE 4: KPI & TREND ANALYSIS")
    engine = get_engine()
    df = pd.read_sql("SELECT * FROM cleaned_stock_data", con=engine, index_col="Date", parse_dates=["Date"])

    if df.empty:
        logger.error("No transformed data for analysis")
        return None, None

    kpi_df = run_kpi_calculations(df, run_date=RUN_DATE)
    kpi_df["RunDate"] = RUN_DATE
    load_dataframe(kpi_df, "kpi_metrics", engine, if_exists="append", index=True, index_label="Ticker")

    trend_df = run_trend_analysis(df)

    # Save analytics-ready data
    analytics_path = Path(CONFIG["paths"]["processed_data"])
    analytics_path.mkdir(parents=True, exist_ok=True)
    kpi_df.to_parquet(analytics_path / f"kpis_{RUN_DATE}.parquet")
    trend_df.to_parquet(analytics_path / f"trends_{RUN_DATE}.parquet")

    logger.info(f"KPI Table:\n{kpi_df[['TotalReturn_Pct', 'MaxDrawdown_Pct', 'SharpeRatio']].to_string()}")
    return kpi_df, trend_df


# ──────────────────────────────────────────────
# Stage 5: Reporting & AI
# ──────────────────────────────────────────────
@_timer
def run_reporting(kpi_df, trend_df, quality_meta, prediction_df=None, agent_recommendations=None, portfolio_advice=None):
    from cleaning.ai_layer.data_quality_summary import generate_quality_summary
    from cleaning.ai_layer.insight_generator import generate_insights
    from reporting.report_generator import generate_pdf_report
    from reporting.email_sender import send_report_email

    logger.info("▶ STAGE 5: AI INSIGHTS & REPORT GENERATION")

    quality_summary = generate_quality_summary(quality_meta)
    ai_insights = generate_insights(kpi_df, trend_df=trend_df, run_date=RUN_DATE)
    report_path = generate_pdf_report(kpi_df, quality_summary, ai_insights, run_date=RUN_DATE)

    logger.info(f"Report generated: {report_path}")

    if CONFIG["reporting"].get("send_email", False):
        send_report_email(report_path, RUN_DATE)

    return report_path


# ──────────────────────────────────────────────
# Stage 6: ML Prediction
# ──────────────────────────────────────────────
@_timer
def run_prediction():
    import pandas as pd
    from prediction.predictor import run_predictions
    from storage.db_connector import get_engine
    from storage.load_to_db import load_dataframe

    logger.info("▶ STAGE 6: ML STOCK PREDICTION")
    engine = get_engine()
    df = pd.read_sql("SELECT * FROM cleaned_stock_data", con=engine, index_col="Date", parse_dates=["Date"])

    if df.empty:
        logger.error("No transformed data for ML prediction")
        return None

    pred_df = run_predictions(df, CONFIG, run_date=RUN_DATE)

    if not pred_df.empty:
        # Save predictions to DB
        load_dataframe(pred_df, "stock_predictions", engine, if_exists="replace", index=False, index_label=None)

        # Save to parquet
        pred_path = Path(CONFIG["paths"]["processed_data"])
        pred_path.mkdir(parents=True, exist_ok=True)
        pred_df.to_parquet(pred_path / f"predictions_{RUN_DATE}.parquet", index=False)
        logger.info(f"Predictions saved | tickers={len(pred_df)}")
    else:
        logger.warning("No predictions generated")

    return pred_df


# ──────────────────────────────────────────────
# Stage 7: AI Agent Analysis
# ──────────────────────────────────────────────
@_timer
def run_agent_analysis(kpi_df, trend_df, prediction_df):
    import pandas as pd
    import json
    from ai_agents.stock_agent import StockAnalysisAgent
    from ai_agents.portfolio_agent import PortfolioAdvisorAgent
    from storage.db_connector import get_engine
    from storage.load_to_db import load_dataframe

    logger.info("▶ STAGE 7: AI AGENT ANALYSIS")

    agent_config = CONFIG.get("ai_agents", {})
    if not agent_config.get("enabled", True):
        logger.info("AI agents disabled in config — skipping")
        return None, None

    engine = get_engine()

    # Load price data for agent context
    price_df = pd.read_sql(
        "SELECT Date, Ticker, Close, Volume FROM cleaned_stock_data ORDER BY Date",
        con=engine, parse_dates=["Date"]
    )

    # Per-ticker agent analysis
    stock_agent = StockAnalysisAgent(
        model=agent_config.get("agent_model", "gemini-1.5-flash"),
        confidence_threshold=agent_config.get("confidence_threshold", 60),
    )

    recommendations = stock_agent.analyze_all(
        kpi_df=kpi_df,
        trend_df=trend_df,
        prediction_df=prediction_df if prediction_df is not None else pd.DataFrame(),
        price_df=price_df,
    )

    # Save agent recommendations to DB
    if recommendations:
        rec_records = []
        for rec in recommendations:
            rec_records.append({
                "RunDate": RUN_DATE,
                "Ticker": rec.ticker,
                "Signal": rec.signal,
                "Confidence": rec.confidence,
                "Reasoning": rec.reasoning,
                "RiskLevel": rec.risk_level,
                "TargetPrice": rec.target_price,
                "StopLoss": rec.stop_loss,
                "TimeHorizon": rec.time_horizon,
                "KeyFactors": json.dumps(rec.key_factors) if rec.key_factors else None,
                "MLAgreement": rec.ml_agreement,
            })
        rec_df = pd.DataFrame(rec_records)
        load_dataframe(rec_df, "agent_recommendations", engine, if_exists="replace", index=False, index_label=None)
        logger.info(f"Agent recommendations saved | tickers={len(rec_df)}")

    # Portfolio-level advice
    portfolio_advice = None
    if agent_config.get("portfolio_advice", True):
        portfolio_agent = PortfolioAdvisorAgent(
            model=agent_config.get("agent_model", "gemini-1.5-flash"),
        )
        portfolio_advice = portfolio_agent.advise(recommendations)

        # Save portfolio advice to DB
        advice_record = pd.DataFrame([{
            "RunDate": RUN_DATE,
            "MarketOutlook": portfolio_advice.market_outlook,
            "RiskAssessment": portfolio_advice.risk_assessment,
            "Summary": portfolio_advice.summary,
            "AllocationAdvice": portfolio_advice.allocation_advice,
            "TopPicks": json.dumps(portfolio_advice.top_picks),
            "AvoidList": json.dumps(portfolio_advice.avoid_list),
            "DiversificationScore": portfolio_advice.diversification_score,
        }])
        load_dataframe(advice_record, "portfolio_advice", engine, if_exists="replace", index=False, index_label=None)
        logger.info(f"Portfolio advice saved | outlook={portfolio_advice.market_outlook}")

    return recommendations, portfolio_advice


# ──────────────────────────────────────────────
# Main Entrypoint
# ──────────────────────────────────────────────
def main(stage: str = "all"):
    logger.info("=" * 70)
    logger.info(f"  STOCKSENSE PIPELINE v3.0 STARTED | run_date={RUN_DATE} | stage={stage}")
    logger.info("=" * 70)

    from storage.db_connector import get_engine, initialize_schema
    engine = get_engine()
    initialize_schema(engine)

    try:
        if stage in ("all", "ingest"):
            run_ingestion()

        quality_meta = {}
        if stage in ("all", "clean"):
            result, _ = run_cleaning()
            quality_meta = result

        if stage in ("all", "transform"):
            run_transformation()

        kpi_df, trend_df = None, None
        if stage in ("all", "analyze"):
            result, _ = run_analysis()
            kpi_df, trend_df = result

        # ── New: ML Prediction Stage ──────────────────
        prediction_df = None
        if stage in ("all", "predict"):
            result, _ = run_prediction()
            prediction_df = result

        # ── New: AI Agent Stage ───────────────────────
        agent_recommendations, portfolio_advice = None, None
        if stage in ("all", "agent"):
            # Load kpi/trend from DB if not already in memory
            if kpi_df is None:
                import pandas as pd
                kpi_df = pd.read_sql(
                    "SELECT * FROM kpi_metrics ORDER BY RunDate DESC", con=engine
                )
                if not kpi_df.empty:
                    kpi_df = kpi_df.set_index("Ticker")
            if trend_df is None:
                trend_df = pd.DataFrame()
            if prediction_df is None:
                import pandas as pd
                try:
                    prediction_df = pd.read_sql("SELECT * FROM stock_predictions", con=engine)
                except Exception:
                    prediction_df = pd.DataFrame()

            result, _ = run_agent_analysis(kpi_df, trend_df, prediction_df)
            agent_recommendations, portfolio_advice = result

        if stage in ("all", "report") and kpi_df is not None:
            run_reporting(kpi_df, trend_df, quality_meta, prediction_df, agent_recommendations, portfolio_advice)

        logger.info("=" * 70)
        logger.info("  PIPELINE COMPLETED SUCCESSFULLY")
        logger.info(f"  Launch dashboard: streamlit run reporting/dashboard.py")
        logger.info("=" * 70)

    except Exception as e:
        logger.critical(f"Pipeline failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="StockSense Financial Pipeline Runner v3.0")
    parser.add_argument(
        "--stage",
        choices=["all", "ingest", "clean", "transform", "analyze", "predict", "agent", "report"],
        default="all",
        help="Run a specific pipeline stage (default: all)",
    )
    args = parser.parse_args()
    main(stage=args.stage)
