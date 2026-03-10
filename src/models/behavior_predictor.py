"""
Behavior Prediction Model
Uses Markov Chain + XGBoost to predict the next app a user will open.
"""
import numpy as np
import pandas as pd
import joblib
from collections import defaultdict
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import config


class MarkovChainPredictor:
    """First-order Markov Chain for app transition prediction."""

    def __init__(self):
        self.transition_matrix = None
        self.categories = None

    def fit(self, app_categories: pd.Series):
        """Build transition probability matrix."""
        cats = sorted(app_categories.unique())
        self.categories = cats
        cat_to_idx = {c: i for i, c in enumerate(cats)}
        n = len(cats)
        counts = np.zeros((n, n))

        prev = None
        for cat in app_categories:
            if prev is not None:
                counts[cat_to_idx[prev], cat_to_idx[cat]] += 1
            prev = cat

        # Normalize rows to get probabilities
        row_sums = counts.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1  # Avoid division by zero
        self.transition_matrix = counts / row_sums
        return self

    def predict(self, current_category: str) -> dict:
        """Predict next app category with probabilities."""
        if current_category not in self.categories:
            # Uniform distribution for unknown categories
            return {c: 1.0 / len(self.categories) for c in self.categories}
        idx = self.categories.index(current_category)
        probs = self.transition_matrix[idx]
        return dict(zip(self.categories, probs))

    def predict_top(self, current_category: str) -> str:
        """Predict most likely next category."""
        probs = self.predict(current_category)
        return max(probs, key=probs.get)


class BehaviorPredictor:
    """XGBoost-based next-app-category predictor."""

    FEATURE_COLS = [
        "hour", "day_of_week", "is_weekend", "hour_sin", "hour_cos",
        "dow_sin", "dow_cos", "duration_min", "typing_speed_wpm",
        "mouse_clicks", "location_encoded", "time_bin_encoded",
        "app_switch_freq", "focus_duration", "distraction_rate",
        "typing_rhythm_var", "mouse_intensity", "session_length_encoded",
        "rolling_productivity_avg", "productivity_trend",
        "addiction_score", "burnout_index", "prev_app_category_encoded",
        "productivity_score",
    ]

    def __init__(self):
        self.markov = MarkovChainPredictor()
        self.xgb_model = XGBClassifier(
            **config.XGBOOST_PARAMS,
            use_label_encoder=False,
            eval_metric="mlogloss",
        )
        self.metrics = {}

    def _prepare_data(self, df: pd.DataFrame):
        """Prepare features and target."""
        # Target: next app category
        df = df.copy()
        df["next_app_category"] = df["app_category_encoded"].shift(-1)
        df = df.dropna(subset=["next_app_category"])
        df["next_app_category"] = df["next_app_category"].astype(int)

        X = df[self.FEATURE_COLS].fillna(0)
        y = df["next_app_category"]
        return X, y

    def train(self, df: pd.DataFrame) -> dict:
        """Train both Markov Chain and XGBoost models."""
        print("\n[BehaviorPredictor] Training...")

        # Train Markov Chain
        self.markov.fit(df["app_category"])
        print("[BehaviorPredictor] Markov Chain trained.")
        print(f"  Transition matrix shape: {self.markov.transition_matrix.shape}")

        # Train XGBoost
        X, y = self._prepare_data(df)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=config.RANDOM_SEED
        )

        self.xgb_model.fit(X_train, y_train)
        y_pred = self.xgb_model.predict(X_test)

        self.metrics = {
            "accuracy": round(accuracy_score(y_test, y_pred), 4),
            "f1_weighted": round(f1_score(y_test, y_pred, average="weighted"), 4),
        }

        print(f"[BehaviorPredictor] XGBoost Results:")
        print(f"  Accuracy: {self.metrics['accuracy']}")
        print(f"  F1 (weighted): {self.metrics['f1_weighted']}")

        return self.metrics

    def predict(self, features: dict) -> dict:
        """Predict next app category using XGBoost."""
        X = pd.DataFrame([features])[self.FEATURE_COLS].fillna(0)
        pred = self.xgb_model.predict(X)[0]
        proba = self.xgb_model.predict_proba(X)[0]

        # Map back to category names
        idx_to_cat = {i: cat for i, cat in enumerate(config.APP_CATEGORIES.keys())}
        return {
            "predicted_category": idx_to_cat.get(pred, "unknown"),
            "confidence": round(float(max(proba)), 4),
            "probabilities": {
                idx_to_cat.get(i, f"cat_{i}"): round(float(p), 4)
                for i, p in enumerate(proba)
            },
        }

    def save(self):
        """Save models to disk."""
        joblib.dump(self.xgb_model, config.MODELS_DIR / "behavior_xgb.pkl")
        joblib.dump(self.markov, config.MODELS_DIR / "behavior_markov.pkl")
        print("[BehaviorPredictor] Models saved.")

    def load(self):
        """Load models from disk."""
        self.xgb_model = joblib.load(config.MODELS_DIR / "behavior_xgb.pkl")
        self.markov = joblib.load(config.MODELS_DIR / "behavior_markov.pkl")
        print("[BehaviorPredictor] Models loaded.")
