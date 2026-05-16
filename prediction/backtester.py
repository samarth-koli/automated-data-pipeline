"""
prediction/backtester.py
--------------------------
Backtesting module for evaluating ML model accuracy on historical data.
Performs walk-forward backtesting to simulate real-world performance.
"""

import logging
import numpy as np
import pandas as pd
from typing import Dict, List, Optional
from datetime import datetime

from prediction.feature_builder import (
    build_feature_matrix,
    get_feature_columns,
)
from prediction.models import get_model, MODEL_REGISTRY, MODEL_WEIGHTS, LSTMModel

logger = logging.getLogger("prediction.backtester")


def walk_forward_backtest(
    df: pd.DataFrame,
    ticker: str,
    horizon: int = 7,
    model_names: List[str] = None,
    initial_train_ratio: float = 0.6,
    step_size: int = 5,
    model_dir: str = "data/models",
) -> Dict:
    """
    Walk-forward backtesting: train on expanding window, predict next step.

    Process:
    1. Start with initial_train_ratio of data for training
    2. Predict the next `step_size` days
    3. Expand training window by step_size
    4. Repeat until end of data

    Returns:
        Dict with: actual returns, predicted returns, accuracy metrics,
        per-model performance, and timestamps.
    """
    logger.info(f"Walk-forward backtest | {ticker} | horizon={horizon}d | step_size={step_size}")

    if model_names is None:
        model_names = list(MODEL_REGISTRY.keys())

    # Build feature matrix
    ticker_df = df[df["Ticker"] == ticker].copy() if "Ticker" in df.columns else df.copy()
    feature_df = build_feature_matrix(ticker_df, horizon=horizon)

    target_col = f"Target_Return_{horizon}d"
    feature_cols = get_feature_columns(feature_df, horizon)

    # Clean NaN rows
    valid_mask = feature_df[feature_cols + [target_col]].notna().all(axis=1)
    clean_df = feature_df[valid_mask].copy()

    if len(clean_df) < 50:
        logger.warning(f"Insufficient data for backtesting {ticker}: {len(clean_df)} rows")
        return {}

    # Walk-forward setup
    initial_train_size = int(len(clean_df) * initial_train_ratio)
    X_all = clean_df[feature_cols].values
    y_all = clean_df[target_col].values
    dates = clean_df.index

    # Results storage
    all_actuals = []
    all_predictions = {name: [] for name in model_names}
    all_ensemble = []
    all_dates = []

    current_train_end = initial_train_size

    while current_train_end + step_size <= len(clean_df):
        # Train on data up to current_train_end
        X_train = X_all[:current_train_end]
        y_train = y_all[:current_train_end]

        # Predict next step_size points
        test_end = min(current_train_end + step_size, len(clean_df))
        X_test = X_all[current_train_end:test_end]
        y_test = y_all[current_train_end:test_end]
        test_dates = dates[current_train_end:test_end]

        step_predictions = {}

        for model_name in model_names:
            try:
                model = get_model(model_name, model_dir)
                model.train(X_train, y_train)

                if isinstance(model, LSTMModel):
                    # LSTM needs sequence context — use all data up to prediction point
                    full_X = X_all[:test_end]
                    preds = model.predict(full_X)
                    if len(preds) >= step_size:
                        step_preds = preds[-step_size:]
                    else:
                        step_preds = preds
                else:
                    step_preds = model.predict(X_test)

                if len(step_preds) == len(y_test):
                    step_predictions[model_name] = step_preds
                    all_predictions[model_name].extend(step_preds.tolist())

            except Exception as e:
                logger.debug(f"Backtest step failed for {model_name}: {e}")
                continue

        # Ensemble prediction for this step
        if step_predictions:
            ensemble = np.zeros(len(y_test))
            total_weight = 0
            for m_name, preds in step_predictions.items():
                weight = MODEL_WEIGHTS.get(m_name, 0.1)
                ensemble += np.array(preds[:len(y_test)]) * weight
                total_weight += weight
            if total_weight > 0:
                ensemble /= total_weight
            all_ensemble.extend(ensemble.tolist())

        all_actuals.extend(y_test.tolist())
        all_dates.extend([str(d) for d in test_dates])

        current_train_end += step_size

    # Compute final metrics
    if not all_actuals or not all_ensemble:
        logger.warning(f"Backtest produced no results for {ticker}")
        return {}

    actuals = np.array(all_actuals)
    ensemble_preds = np.array(all_ensemble[:len(actuals)])

    # Overall metrics
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    mae = mean_absolute_error(actuals, ensemble_preds)
    rmse = np.sqrt(mean_squared_error(actuals, ensemble_preds))
    r2 = r2_score(actuals, ensemble_preds)
    direction_acc = float((np.sign(actuals) == np.sign(ensemble_preds)).mean() * 100)

    # Per-model metrics
    model_performance = {}
    for m_name in model_names:
        m_preds = np.array(all_predictions[m_name])
        if len(m_preds) == len(actuals):
            model_performance[m_name] = {
                "mae": round(float(mean_absolute_error(actuals, m_preds)), 4),
                "rmse": round(float(np.sqrt(mean_squared_error(actuals, m_preds))), 4),
                "r2": round(float(r2_score(actuals, m_preds)), 4),
                "direction_accuracy": round(
                    float((np.sign(actuals) == np.sign(m_preds)).mean() * 100), 2
                ),
            }

    result = {
        "ticker": ticker,
        "horizon": horizon,
        "total_predictions": len(actuals),
        "ensemble_metrics": {
            "mae": round(float(mae), 4),
            "rmse": round(float(rmse), 4),
            "r2": round(float(r2), 4),
            "direction_accuracy": round(direction_acc, 2),
        },
        "model_performance": model_performance,
        "actuals": actuals.tolist(),
        "predictions": ensemble_preds.tolist(),
        "dates": all_dates,
    }

    logger.info(
        f"Backtest complete | {ticker} | {horizon}d | "
        f"MAE={mae:.4f} | R²={r2:.4f} | DirAcc={direction_acc:.1f}%"
    )

    return result


def run_backtests(
    df: pd.DataFrame,
    config: dict,
) -> Dict:
    """
    Run backtests for all tickers and horizons.

    Returns:
        Dict keyed by ticker, containing backtest results per horizon.
    """
    pred_config = config.get("prediction", {})
    horizons = pred_config.get("horizons", [7, 30])
    model_names = pred_config.get("models", list(MODEL_REGISTRY.keys()))
    model_dir = pred_config.get("model_cache_dir", "data/models")

    tickers = df["Ticker"].unique() if "Ticker" in df.columns else ["UNKNOWN"]

    logger.info("=" * 60)
    logger.info(f"BACKTESTING | tickers={len(tickers)} | horizons={horizons}")
    logger.info("=" * 60)

    all_results = {}

    for ticker in tickers:
        ticker_results = {}
        for horizon in horizons:
            result = walk_forward_backtest(
                df=df,
                ticker=ticker,
                horizon=horizon,
                model_names=model_names,
                model_dir=model_dir,
            )
            if result:
                ticker_results[f"{horizon}d"] = result

        if ticker_results:
            all_results[ticker] = ticker_results
            logger.info(f"Backtest complete for {ticker}")

    return all_results


def generate_backtest_report(backtest_results: Dict) -> pd.DataFrame:
    """
    Convert backtest results into a summary DataFrame for display.
    """
    records = []
    for ticker, horizons in backtest_results.items():
        for horizon_key, result in horizons.items():
            metrics = result.get("ensemble_metrics", {})
            records.append({
                "Ticker": ticker,
                "Horizon": horizon_key,
                "MAE": metrics.get("mae"),
                "RMSE": metrics.get("rmse"),
                "R²": metrics.get("r2"),
                "Direction_Accuracy_%": metrics.get("direction_accuracy"),
                "Total_Predictions": result.get("total_predictions"),
            })

    return pd.DataFrame(records)
