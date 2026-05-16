"""
prediction/models.py
---------------------
ML model classes for stock price prediction.
Each model implements a consistent interface: train, predict, evaluate, save, load.

Models:
- LinearRegressionModel (baseline)
- RandomForestModel (ensemble)
- GradientBoostingModel (boosted trees)
- LSTMModel (deep learning — default/primary model)
"""

import os
import logging
import json
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Optional, Tuple
from abc import ABC, abstractmethod

logger = logging.getLogger("prediction.models")


class BaseModel(ABC):
    """Abstract base for all prediction models."""

    def __init__(self, name: str, model_dir: str = "data/models"):
        self.name = name
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.model = None
        self.is_trained = False
        self.metrics: Dict = {}

    @abstractmethod
    def train(self, X_train: np.ndarray, y_train: np.ndarray, **kwargs) -> None:
        pass

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        pass

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict:
        """Compute regression metrics on test set."""
        from sklearn.metrics import (
            mean_absolute_error,
            mean_squared_error,
            r2_score,
        )

        y_pred = self.predict(X_test)

        # Handle LSTM returning None
        if y_pred is None or len(y_pred) == 0:
            return {"mae": None, "rmse": None, "r2": None, "direction_accuracy": None}

        # If y_test was trimmed for LSTM sequences, align lengths
        if len(y_test) != len(y_pred):
            y_test = y_test[-len(y_pred):]

        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)

        # Direction accuracy: did we predict the sign correctly?
        direction_match = np.sign(y_pred) == np.sign(y_test)
        direction_acc = float(direction_match.mean() * 100)

        self.metrics = {
            "mae": round(float(mae), 4),
            "rmse": round(float(rmse), 4),
            "r2": round(float(r2), 4),
            "direction_accuracy": round(direction_acc, 2),
        }
        logger.info(f"{self.name} evaluation | MAE={mae:.4f} | RMSE={rmse:.4f} | R²={r2:.4f} | DirAcc={direction_acc:.1f}%")
        return self.metrics

    def save(self, ticker: str) -> Path:
        """Save trained model to disk."""
        import joblib
        path = self.model_dir / f"{self.name}_{ticker}.joblib"
        joblib.dump({"model": self.model, "metrics": self.metrics}, path)
        logger.info(f"Model saved → {path}")
        return path

    def load(self, ticker: str) -> bool:
        """Load a previously saved model."""
        import joblib
        path = self.model_dir / f"{self.name}_{ticker}.joblib"
        if path.exists():
            data = joblib.load(path)
            self.model = data["model"]
            self.metrics = data.get("metrics", {})
            self.is_trained = True
            logger.info(f"Model loaded ← {path}")
            return True
        return False


class LinearRegressionModel(BaseModel):
    """Simple linear regression baseline."""

    def __init__(self, model_dir: str = "data/models"):
        super().__init__("linear_regression", model_dir)

    def train(self, X_train: np.ndarray, y_train: np.ndarray, **kwargs) -> None:
        from sklearn.linear_model import Ridge
        from sklearn.preprocessing import StandardScaler

        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X_train)

        self.model = Ridge(alpha=1.0)
        self.model.fit(X_scaled, y_train)
        self.is_trained = True
        logger.info(f"LinearRegression trained | samples={len(X_train)}")

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.is_trained:
            raise RuntimeError("Model not trained. Call train() first.")
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)

    def save(self, ticker: str) -> Path:
        import joblib
        path = self.model_dir / f"{self.name}_{ticker}.joblib"
        joblib.dump({
            "model": self.model,
            "scaler": self.scaler,
            "metrics": self.metrics,
        }, path)
        logger.info(f"Model saved → {path}")
        return path

    def load(self, ticker: str) -> bool:
        import joblib
        path = self.model_dir / f"{self.name}_{ticker}.joblib"
        if path.exists():
            data = joblib.load(path)
            self.model = data["model"]
            self.scaler = data["scaler"]
            self.metrics = data.get("metrics", {})
            self.is_trained = True
            return True
        return False


class RandomForestModel(BaseModel):
    """Random Forest regressor with feature importance tracking."""

    def __init__(self, model_dir: str = "data/models"):
        super().__init__("random_forest", model_dir)

    def train(self, X_train: np.ndarray, y_train: np.ndarray, **kwargs) -> None:
        from sklearn.ensemble import RandomForestRegressor

        n_estimators = kwargs.get("n_estimators", 100)
        max_depth = kwargs.get("max_depth", 15)

        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )
        self.model.fit(X_train, y_train)
        self.is_trained = True
        logger.info(f"RandomForest trained | samples={len(X_train)} | trees={n_estimators}")

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.is_trained:
            raise RuntimeError("Model not trained.")
        return self.model.predict(X)

    def get_feature_importance(self, feature_names: list) -> pd.DataFrame:
        """Return feature importance ranking."""
        if not self.is_trained:
            return pd.DataFrame()
        importance = self.model.feature_importances_
        fi_df = pd.DataFrame({
            "Feature": feature_names,
            "Importance": importance,
        }).sort_values("Importance", ascending=False)
        return fi_df


class GradientBoostingModel(BaseModel):
    """XGBoost/Gradient Boosting regressor."""

    def __init__(self, model_dir: str = "data/models"):
        super().__init__("gradient_boosting", model_dir)

    def train(self, X_train: np.ndarray, y_train: np.ndarray, **kwargs) -> None:
        try:
            from xgboost import XGBRegressor
            self.model = XGBRegressor(
                n_estimators=kwargs.get("n_estimators", 200),
                max_depth=kwargs.get("max_depth", 6),
                learning_rate=kwargs.get("learning_rate", 0.1),
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                verbosity=0,
            )
        except ImportError:
            from sklearn.ensemble import GradientBoostingRegressor
            logger.warning("xgboost not available, using sklearn GradientBoostingRegressor")
            self.model = GradientBoostingRegressor(
                n_estimators=kwargs.get("n_estimators", 200),
                max_depth=kwargs.get("max_depth", 6),
                learning_rate=kwargs.get("learning_rate", 0.1),
                subsample=0.8,
                random_state=42,
            )

        self.model.fit(X_train, y_train)
        self.is_trained = True
        logger.info(f"GradientBoosting trained | samples={len(X_train)}")

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.is_trained:
            raise RuntimeError("Model not trained.")
        return self.model.predict(X)


class LSTMModel(BaseModel):
    """
    LSTM deep learning model for sequential stock prediction.
    This is the DEFAULT/PRIMARY model in the ensemble.
    Uses TensorFlow/Keras for the LSTM architecture.
    """

    def __init__(self, model_dir: str = "data/models", sequence_length: int = 30):
        super().__init__("lstm", model_dir)
        self.sequence_length = sequence_length
        self.scaler = None
        self.history = None

    def _build_model(self, input_shape: Tuple[int, int]) -> None:
        """Build LSTM architecture."""
        import tensorflow as tf
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
        from tensorflow.keras.optimizers import Adam

        # Suppress TF warnings
        tf.get_logger().setLevel('ERROR')

        model = Sequential([
            LSTM(128, return_sequences=True, input_shape=input_shape),
            Dropout(0.2),
            BatchNormalization(),

            LSTM(64, return_sequences=True),
            Dropout(0.2),
            BatchNormalization(),

            LSTM(32, return_sequences=False),
            Dropout(0.2),

            Dense(32, activation="relu"),
            Dropout(0.1),
            Dense(16, activation="relu"),
            Dense(1),  # Regression output: predicted return %
        ])

        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss="huber",  # Robust to outliers
            metrics=["mae"],
        )

        self.model = model
        logger.info(f"LSTM model built | input_shape={input_shape} | params={model.count_params():,}")

    def _prepare_sequences(self, X: np.ndarray, y: np.ndarray = None) -> Tuple:
        """Convert flat arrays to LSTM 3D sequences."""
        from prediction.feature_builder import prepare_lstm_sequences

        if y is not None:
            return prepare_lstm_sequences(X, y, self.sequence_length)
        else:
            # For prediction only (no target needed)
            if len(X) < self.sequence_length:
                return None, None
            X_seq = []
            for i in range(self.sequence_length, len(X)):
                X_seq.append(X[i - self.sequence_length:i])
            return np.array(X_seq), None

    def train(self, X_train: np.ndarray, y_train: np.ndarray, **kwargs) -> None:
        from sklearn.preprocessing import StandardScaler
        import tensorflow as tf

        # Scale features
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X_train)

        # Create sequences
        X_seq, y_seq = self._prepare_sequences(X_scaled, y_train)

        if X_seq is None or len(X_seq) < 10:
            logger.warning("Insufficient data for LSTM training after sequencing")
            return

        epochs = kwargs.get("epochs", 50)
        batch_size = kwargs.get("batch_size", 32)

        # Build model
        self._build_model(input_shape=(X_seq.shape[1], X_seq.shape[2]))

        # Train with early stopping
        early_stop = tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=10,
            restore_best_weights=True,
            verbose=0,
        )

        # Use last 20% as validation
        val_split = 0.2

        self.history = self.model.fit(
            X_seq, y_seq,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=val_split,
            callbacks=[early_stop],
            verbose=0,
        )

        self.is_trained = True
        final_loss = self.history.history["loss"][-1]
        final_val_loss = self.history.history.get("val_loss", [None])[-1]
        logger.info(f"LSTM trained | epochs_run={len(self.history.history['loss'])} | loss={final_loss:.4f} | val_loss={final_val_loss}")

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.is_trained or self.model is None:
            raise RuntimeError("LSTM model not trained.")

        X_scaled = self.scaler.transform(X)
        X_seq, _ = self._prepare_sequences(X_scaled)

        if X_seq is None or len(X_seq) == 0:
            logger.warning("Insufficient data for LSTM prediction")
            return np.array([])

        predictions = self.model.predict(X_seq, verbose=0)
        return predictions.flatten()

    def save(self, ticker: str) -> Path:
        """Save LSTM model (Keras format) + scaler."""
        import joblib

        # Save Keras model
        model_path = self.model_dir / f"lstm_{ticker}_model.keras"
        if self.model is not None:
            self.model.save(model_path)

        # Save scaler and metadata
        meta_path = self.model_dir / f"lstm_{ticker}_meta.joblib"
        joblib.dump({
            "scaler": self.scaler,
            "metrics": self.metrics,
            "sequence_length": self.sequence_length,
        }, meta_path)

        logger.info(f"LSTM model saved → {model_path}")
        return model_path

    def load(self, ticker: str) -> bool:
        """Load LSTM model and scaler from disk."""
        import joblib

        model_path = self.model_dir / f"lstm_{ticker}_model.keras"
        meta_path = self.model_dir / f"lstm_{ticker}_meta.joblib"

        if model_path.exists() and meta_path.exists():
            try:
                import tensorflow as tf
                self.model = tf.keras.models.load_model(model_path)
                meta = joblib.load(meta_path)
                self.scaler = meta["scaler"]
                self.metrics = meta.get("metrics", {})
                self.sequence_length = meta.get("sequence_length", 30)
                self.is_trained = True
                logger.info(f"LSTM model loaded ← {model_path}")
                return True
            except Exception as e:
                logger.error(f"Failed to load LSTM model: {e}")
                return False
        return False


# ══════════════════════════════════════════════════════════════════
#  MODEL REGISTRY
# ══════════════════════════════════════════════════════════════════

MODEL_REGISTRY = {
    "lstm": LSTMModel,
    "linear": LinearRegressionModel,
    "random_forest": RandomForestModel,
    "gradient_boosting": GradientBoostingModel,
}

# LSTM is the default/primary model — gets highest weight in ensemble
MODEL_WEIGHTS = {
    "lstm": 0.40,
    "gradient_boosting": 0.25,
    "random_forest": 0.20,
    "linear": 0.15,
}


def get_model(name: str, model_dir: str = "data/models") -> BaseModel:
    """Factory function to create a model by name."""
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {name}. Available: {list(MODEL_REGISTRY.keys())}")
    return MODEL_REGISTRY[name](model_dir=model_dir)
