"""
Productivity Prediction Model
Uses XGBoost and LightGBM to predict next-hour productivity score.
"""
import numpy as np
import pandas as pd
import joblib
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import config


class ProductivityModel:
    """Ensemble of XGBoost and LightGBM for productivity forecasting."""

    FEATURE_COLS = [
        "hour", "day_of_week", "is_weekend", "hour_sin", "hour_cos",
        "dow_sin", "dow_cos", "duration_min", "typing_speed_wpm",
        "mouse_clicks", "location_encoded", "time_bin_encoded",
        "app_category_encoded", "app_switch_freq", "focus_duration",
        "distraction_rate", "typing_rhythm_var", "mouse_intensity",
        "session_length_encoded", "rolling_productivity_avg",
        "productivity_trend", "addiction_score", "burnout_index",
        "prev_app_category_encoded",
    ]

    def __init__(self):
        self.xgb_model = XGBRegressor(**config.XGBOOST_PARAMS)
        self.lgbm_model = LGBMRegressor(**config.LIGHTGBM_PARAMS)
        self.metrics = {}

    def _prepare_data(self, df: pd.DataFrame):
        """Prepare features and target for productivity prediction."""
        df = df.copy()

        # Target: productivity score of the next session
        df["next_productivity"] = df["productivity_score"].shift(-1)
        df = df.dropna(subset=["next_productivity"])

        X = df[self.FEATURE_COLS].fillna(0)
        y = df["next_productivity"]
        return X, y

    def _evaluate(self, y_true, y_pred, model_name: str) -> dict:
        """Evaluate regression model."""
        mae = round(mean_absolute_error(y_true, y_pred), 4)
        rmse = round(np.sqrt(mean_squared_error(y_true, y_pred)), 4)
        r2 = round(r2_score(y_true, y_pred), 4)
        print(f"  [{model_name}] MAE: {mae}, RMSE: {rmse}, R²: {r2}")
        return {"mae": mae, "rmse": rmse, "r2": r2}

    def train(self, df: pd.DataFrame) -> dict:
        """Train both XGBoost and LightGBM models."""
        print("\n[ProductivityModel] Training...")

        X, y = self._prepare_data(df)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=config.RANDOM_SEED
        )

        # XGBoost
        self.xgb_model.fit(X_train, y_train)
        xgb_pred = self.xgb_model.predict(X_test)
        xgb_metrics = self._evaluate(y_test, xgb_pred, "XGBoost")

        # LightGBM
        self.lgbm_model.fit(X_train, y_train)
        lgbm_pred = self.lgbm_model.predict(X_test)
        lgbm_metrics = self._evaluate(y_test, lgbm_pred, "LightGBM")

        # Ensemble (average)
        ensemble_pred = (xgb_pred + lgbm_pred) / 2
        ensemble_metrics = self._evaluate(y_test, ensemble_pred, "Ensemble")

        self.metrics = {
            "xgboost": xgb_metrics,
            "lightgbm": lgbm_metrics,
            "ensemble": ensemble_metrics,
        }

        return self.metrics

    def predict(self, features: dict) -> dict:
        """Predict productivity score using ensemble."""
        X = pd.DataFrame([features])[self.FEATURE_COLS].fillna(0)

        xgb_pred = float(self.xgb_model.predict(X)[0])
        lgbm_pred = float(self.lgbm_model.predict(X)[0])
        ensemble_pred = (xgb_pred + lgbm_pred) / 2

        return {
            "predicted_productivity": round(np.clip(ensemble_pred, 0, 1), 4),
            "xgboost_prediction": round(np.clip(xgb_pred, 0, 1), 4),
            "lightgbm_prediction": round(np.clip(lgbm_pred, 0, 1), 4),
        }

    def save(self):
        """Save models to disk."""
        joblib.dump(self.xgb_model, config.MODELS_DIR / "productivity_xgb.pkl")
        joblib.dump(self.lgbm_model, config.MODELS_DIR / "productivity_lgbm.pkl")
        print("[ProductivityModel] Models saved.")

    def load(self):
        """Load models from disk."""
        self.xgb_model = joblib.load(config.MODELS_DIR / "productivity_xgb.pkl")
        self.lgbm_model = joblib.load(config.MODELS_DIR / "productivity_lgbm.pkl")
        print("[ProductivityModel] Models loaded.")
