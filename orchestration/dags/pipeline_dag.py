"""
orchestration/dags/pipeline_dag.py
------------------------------------
Apache Airflow DAG for the StockSense financial data pipeline.
Runs daily at 06:00 UTC, orchestrating all pipeline stages in dependency order.
"""

import sys
import os
from pathlib import Path

# Ensure project root is on sys.path when running under Airflow
PROJECT_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator

# ──────────────────────────────────────────────
# Default Args
# ──────────────────────────────────────────────
DEFAULT_ARGS = {
    "owner": "data-engineering",
    "depends_on_past": False,
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
    "start_date": datetime(2024, 1, 1),
}

# ──────────────────────────────────────────────
# Task Functions
# ──────────────────────────────────────────────

def task_ingest(**context):
    import yaml
    from ingestion.api_fetcher import FinancialDataFetcher
    with open("config/config.yaml") as f:
        config = yaml.safe_load(f)
    fetcher = FinancialDataFetcher(config)
    results = fetcher.run()
    context["ti"].xcom_push(key="ingestion_results", value=str(results))


def task_load_and_clean(**context):
    import yaml
    import pandas as pd
    from datetime import datetime as dt
    from ingestion.file_loader import load_all_raw
    from cleaning.missing_values import handle_missing
    from cleaning.duplicates import remove_duplicates
    from cleaning.standardization import run_standardization
    from cleaning.outliers import handle_outliers
    from storage.db_connector import get_engine, initialize_schema
    from storage.load_to_db import load_dataframe, log_pipeline_run
    from pathlib import Path

    with open("config/config.yaml") as f:
        config = yaml.safe_load(f)

    run_date = dt.utcnow().strftime("%Y-%m-%d")
    engine = get_engine()
    initialize_schema(engine)

    quality_meta = {}
    for source in config["data_sources"]:
        df = load_all_raw(config["paths"]["raw_data"], source, run_date)
        if df.empty:
            continue

        df = run_standardization(df)
        df, missing_meta = handle_missing(df, strategy=config["cleaning"]["missing_value_strategy"])
        df, dupe_meta = remove_duplicates(df, subset=config["cleaning"].get("duplicate_subset"))
        df, outlier_meta = handle_outliers(
            df,
            strategy="flag",
            method=config["cleaning"]["outlier_method"],
            threshold=config["cleaning"]["outlier_threshold"],
        )

        load_dataframe(df, "raw_stock_data", engine, if_exists="append")

        quality_meta[source] = {
            **missing_meta,
            **dupe_meta,
            **outlier_meta,
            "total_rows": len(df),
        }

    context["ti"].xcom_push(key="quality_meta", value=str(quality_meta))


def task_transform(**context):
    import yaml
    import pandas as pd
    from transformation.feature_engineering import run_feature_engineering
    from storage.db_connector import get_engine
    from storage.load_to_db import load_dataframe

    with open("config/config.yaml") as f:
        config = yaml.safe_load(f)

    engine = get_engine()
    df = pd.read_sql("SELECT * FROM raw_stock_data", con=engine, index_col="Date", parse_dates=["Date"])
    if df.empty:
        return

    df = run_feature_engineering(df, config)
    load_dataframe(df, "cleaned_stock_data", engine, if_exists="replace")


def task_analyze(**context):
    import pandas as pd
    from datetime import datetime as dt
    from analysis.kpi_calculations import run_kpi_calculations
    from analysis.trend_analysis import run_trend_analysis
    from storage.db_connector import get_engine
    from storage.load_to_db import load_dataframe

    engine = get_engine()
    df = pd.read_sql("SELECT * FROM cleaned_stock_data", con=engine, index_col="Date", parse_dates=["Date"])
    if df.empty:
        return

    run_date = dt.utcnow().strftime("%Y-%m-%d")
    kpi_df = run_kpi_calculations(df, run_date=run_date)
    kpi_df["RunDate"] = run_date
    load_dataframe(kpi_df, "kpi_metrics", engine, if_exists="append")


def task_generate_report(**context):
    import ast
    import pandas as pd
    from datetime import datetime as dt
    from analysis.trend_analysis import run_trend_analysis
    from ai_layer.data_quality_summary import generate_quality_summary
    from ai_layer.insight_generator import generate_insights
    from reporting.report_generator import generate_pdf_report
    from reporting.email_sender import send_report_email
    from storage.db_connector import get_engine
    import yaml

    with open("config/config.yaml") as f:
        config = yaml.safe_load(f)

    engine = get_engine()
    run_date = dt.utcnow().strftime("%Y-%m-%d")

    kpi_df = pd.read_sql(
        f"SELECT * FROM kpi_metrics WHERE RunDate='{run_date}'",
        con=engine, index_col="Ticker"
    )
    cleaned_df = pd.read_sql("SELECT * FROM cleaned_stock_data", con=engine, index_col="Date", parse_dates=["Date"])

    trend_df = run_trend_analysis(cleaned_df) if not cleaned_df.empty else None

    quality_meta_raw = context["ti"].xcom_pull(key="quality_meta", task_ids="clean_data")
    quality_meta = ast.literal_eval(quality_meta_raw) if quality_meta_raw else {}

    quality_summary = generate_quality_summary(quality_meta)
    ai_insights = generate_insights(kpi_df, trend_df=trend_df, run_date=run_date)

    report_path = generate_pdf_report(kpi_df, quality_summary, ai_insights, run_date=run_date)

    if config["reporting"].get("send_email", False):
        send_report_email(report_path, run_date)


# ──────────────────────────────────────────────
# DAG Definition
# ──────────────────────────────────────────────
with DAG(
    dag_id="stocksense_financial_pipeline",
    description="Automated stock data collection, cleaning, analysis, and reporting",
    default_args=DEFAULT_ARGS,
    schedule_interval="0 6 * * *",   # Daily at 06:00 UTC
    catchup=False,
    tags=["finance", "pipeline", "production"],
) as dag:

    ingest = PythonOperator(
        task_id="ingest_data",
        python_callable=task_ingest,
    )

    clean = PythonOperator(
        task_id="clean_data",
        python_callable=task_load_and_clean,
    )

    transform = PythonOperator(
        task_id="transform_data",
        python_callable=task_transform,
    )

    analyze = PythonOperator(
        task_id="analyze_data",
        python_callable=task_analyze,
    )

    report = PythonOperator(
        task_id="generate_report",
        python_callable=task_generate_report,
    )

    # Pipeline dependency chain
    ingest >> clean >> transform >> analyze >> report
