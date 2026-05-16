"""
prediction/predictor.py
------------------------
Main orchestrator for the ML prediction stage.
Trains models per ticker, generates ensemble predictions,
and saves results to the database.
"""

import logging
import time
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

from prediction.feature_builder import (
    build_feature_matrix,
    get_feature_columns,
    prepare_train_test,
)
from prediction.models import (
    get_model,
    MODEL_WEIGHTS,
    MODEL_REGISTRY,
    LSTMModel,
)

logger = logging.getLogger("prediction.predictor")


def _should_retrain(model_dir: str, ticker: str, model_name: str, max_age_hours: int = 24) -> bool:
    """Check if a cached model exists and is recent enough to skip retraining."""
    model_path = Path(model_dir) / f"{model_name}_{ticker}.joblib"
    if model_name == "lstm":
        model_path = Path(model_dir) / f"lstm_{ticker}_model.keras"

    if not model_path.exists():
        return True

    age = datetime.now() - datetime.fromtimestamp(model_path.stat().st_mtime)
    return age > timedelta(hours=max_age_hours)


def _generate_signal(predicted_return: float, confidence: float) -> str:
    """Convert predicted return + confidence into BUY/SELL/HOLD signal."""
    if confidence < 40:
        return "HOLD"
    if predicted_return > 1.0:
        return "BUY"
    elif predicted_return < -1.0:
        return "SELL"
    return "HOLD"


def predict_ticker(
    df: pd.DataFrame,
    ticker: str,
    horizons: List[int] = [7, 30],
    model_names: List[str] = None,
    model_dir: str = "data/models",
    train_ratio: float = 0.8,
    retrain_hours: int = 24,
) -> Optional[Dict]:
    """
    Run full prediction pipeline for a single ticker:
    1. Build feature matrix for each horizon
    2. Train/load models
    3. Generate predictions
    4. Create ensemble prediction
    5. Return prediction dict

    Returns:
        Dict with keys: Ticker, predictions per horizon, model details, signal
    """
    logger.info(f"Predicting {ticker}...")
    result = {"Ticker": ticker}

    for horizon in horizons:
        try:
            # Build features
            feature_df = build_feature_matrix(
                df[df["Ticker"] == ticker].copy() if "Ticker" in df.columns else df.copy(),
                horizon=horizon,
            )

            feature_cols = get_feature_columns(feature_df, horizon)
            if len(feature_cols) < 5:
                logger.warning(f"{ticker} | Not enough features for {horizon}d prediction")
                result[f"PredictedReturn_{horizon}d"] = None
                continue

            # Prepare train/test split
            split_result = prepare_train_test(
                feature_df, ticker, horizon, train_ratio, feature_cols
            )
            X_train, X_test, y_train, y_test, train_dates, test_dates = split_result

            if X_train is None:
                logger.warning(f"{ticker} | Insufficient data for {horizon}d horizon")
                result[f"PredictedReturn_{horizon}d"] = None
                continue

            # Train & predict with each model
            if model_names is None:
                model_names = list(MODEL_REGISTRY.keys())

            predictions = {}
            model_metrics = {}

            for model_name in model_names:
                try:
                    model = get_model(model_name, model_dir)

                    # Check if we can load cached model
                    if not _should_retrain(model_dir, ticker, model_name, retrain_hours):
                        loaded = model.load(ticker)
                        if loaded:
                            logger.info(f"{ticker} | {model_name} loaded from cache")
                        else:
                            model.train(X_train, y_train)
                            model.save(ticker)
                    else:
                        model.train(X_train, y_train)
                        model.save(ticker)

                    if not model.is_trained:
                        logger.warning(f"{ticker} | {model_name} failed to train")
                        continue

                    # Evaluate on test set
                    metrics = model.evaluate(X_test, y_test)
                    model_metrics[model_name] = metrics

                    # Predict using the LATEST data point
                    # For LSTM, we need the last sequence_length rows
                    latest_features = feature_df[feature_cols].dropna()
                    if len(latest_features) == 0:
                        continue

                    if isinstance(model, LSTMModel):
                        latest_X = latest_features.values
                        pred = model.predict(latest_X)
                        if len(pred) > 0:
                            predictions[model_name] = float(pred[-1])
                    else:
                        latest_X = latest_features.iloc[-1:].values
                        pred = model.predict(latest_X)
                        predictions[model_name] = float(pred[0])

                except Exception as e:
                    logger.error(f"{ticker} | {model_name} error: {e}")
                    continue

            # Ensemble prediction (weighted average)
            if predictions:
                weighted_sum = 0.0
                total_weight = 0.0
                for m_name, pred_val in predictions.items():
                    weight = MODEL_WEIGHTS.get(m_name, 0.1)
                    weighted_sum += pred_val * weight
                    total_weight += weight

                ensemble_pred = weighted_sum / total_weight if total_weight > 0 else 0.0

                # Model agreement: % of models predicting same direction
                directions = [np.sign(v) for v in predictions.values()]
                majority_direction = np.sign(ensemble_pred)
                agreement = sum(1 for d in directions if d == majority_direction) / len(directions) * 100

                # Confidence = combination of model agreement + average R²
                avg_dir_acc = np.mean([
                    m.get("direction_accuracy", 50) for m in model_metrics.values()
                    if m.get("direction_accuracy") is not None
                ])
                confidence = (agreement * 0.5 + avg_dir_acc * 0.5)
                confidence = min(95, max(5, confidence))

                result[f"PredictedReturn_{horizon}d"] = round(ensemble_pred, 4)
                result[f"Confidence_{horizon}d"] = round(confidence, 2)
                result[f"ModelAgreement_{horizon}d"] = round(agreement, 2)
                result[f"Signal_{horizon}d"] = _generate_signal(ensemble_pred, confidence)

                # Store individual model predictions
                for m_name, pred_val in predictions.items():
                    result[f"{m_name}_{horizon}d"] = round(pred_val, 4)

                # Store model metrics
                result[f"Metrics_{horizon}d"] = model_metrics

                logger.info(
                    f"{ticker} | {horizon}d | ensemble={ensemble_pred:.4f}% | "
                    f"confidence={confidence:.1f}% | agreement={agreement:.0f}% | "
                    f"signal={result[f'Signal_{horizon}d']}"
                )
            else:
                result[f"PredictedReturn_{horizon}d"] = None
                logger.warning(f"{ticker} | No valid predictions for {horizon}d horizon")

        except Exception as e:
            logger.error(f"{ticker} | {horizon}d prediction failed: {e}")
            result[f"PredictedReturn_{horizon}d"] = None

    return result


def run_predictions(
    df: pd.DataFrame,
    config: dict,
    run_date: str = None,
) -> pd.DataFrame:
    """
    Main entry point: run ML predictions for all tickers.

    Args:
        df: Transformed stock data with technical indicators
        config: Pipeline config dict
        run_date: Current run date string

    Returns:
        DataFrame of predictions, one row per ticker
    """
    run_date = run_date or datetime.utcnow().strftime("%Y-%m-%d")
    pred_config = config.get("prediction", {})

    horizons = pred_config.get("horizons", [7, 30])
    model_names = pred_config.get("models", list(MODEL_REGISTRY.keys()))
    model_dir = pred_config.get("model_cache_dir", "data/models")
    train_ratio = pred_config.get("train_test_split", 0.8)
    retrain_hours = pred_config.get("retrain_interval_hours", 24)

    logger.info("=" * 60)
    logger.info(f"ML PREDICTION STAGE | horizons={horizons} | models={model_names}")
    logger.info("=" * 60)

    tickers = df["Ticker"].unique() if "Ticker" in df.columns else ["UNKNOWN"]
    results = []

    for ticker in tickers:
        start = time.perf_counter()
        prediction = predict_ticker(
            df=df,
            ticker=ticker,
            horizons=horizons,
            model_names=model_names,
            model_dir=model_dir,
            train_ratio=train_ratio,
            retrain_hours=retrain_hours,
        )
        elapsed = round(time.perf_counter() - start, 2)

        if prediction:
            prediction["RunDate"] = run_date
            prediction["TrainingTime_s"] = elapsed
            # Remove nested dict metrics (not DB-friendly)
            for key in list(prediction.keys()):
                if key.startswith("Metrics_"):
                    del prediction[key]
            results.append(prediction)

        logger.info(f"{ticker} completed in {elapsed}s")

    if not results:
        logger.warning("No predictions generated for any ticker")
        return pd.DataFrame()

    pred_df = pd.DataFrame(results)
    logger.info(f"ML Prediction stage complete | tickers={len(pred_df)} | horizons={horizons}")
    return pred_df
