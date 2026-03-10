"""
Anomaly Detection Model
Uses Isolation Forest to detect burnout risk and addiction spikes.
"""
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import config


class AnomalyDetector:
    """Isolation Forest for detecting anomalous behavioral sessions."""

    FEATURE_COLS = [
        "duration_min", "typing_speed_wpm", "mouse_clicks",
        "productivity_score", "distraction_rate", "app_switch_freq",
        "focus_duration", "typing_rhythm_var", "mouse_intensity",
        "rolling_productivity_avg", "addiction_score", "burnout_index",
    ]

    def __init__(self):
        self.model = IsolationForest(**config.ANOMALY_PARAMS)
        self.scaler = StandardScaler()
        self.metrics = {}

    def _prepare_data(self, df: pd.DataFrame):
        """Prepare features for anomaly detection."""
        X = df[self.FEATURE_COLS].fillna(0).values
        return X

    def train(self, df: pd.DataFrame) -> dict:
        """Train the Isolation Forest model."""
        print("\n[AnomalyDetector] Training Isolation Forest...")

        X = self._prepare_data(df)
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled)

        # Get predictions and scores
        predictions = self.model.predict(X_scaled)
        scores = self.model.decision_function(X_scaled)

        n_anomalies = (predictions == -1).sum()
        anomaly_rate = n_anomalies / len(predictions)

        self.metrics = {
            "total_sessions": len(predictions),
            "anomalies_detected": int(n_anomalies),
            "anomaly_rate": round(float(anomaly_rate), 4),
            "avg_anomaly_score": round(float(scores.mean()), 4),
        }

        print(f"[AnomalyDetector] Results:")
        print(f"  Total sessions: {self.metrics['total_sessions']}")
        print(f"  Anomalies detected: {self.metrics['anomalies_detected']}")
        print(f"  Anomaly rate: {self.metrics['anomaly_rate']:.2%}")

        return self.metrics

    def predict(self, features: dict) -> dict:
        """Detect if a session is anomalous."""
        X = pd.DataFrame([features])[self.FEATURE_COLS].fillna(0).values
        X_scaled = self.scaler.transform(X)

        prediction = self.model.predict(X_scaled)[0]
        score = self.model.decision_function(X_scaled)[0]

        is_anomaly = prediction == -1
        anomaly_type = None
        if is_anomaly:
            # Determine type based on features
            if features.get("burnout_index", 0) > 0.5:
                anomaly_type = "burnout_risk"
            elif features.get("addiction_score", 0) > 0.6:
                anomaly_type = "addiction_spike"
            elif features.get("distraction_rate", 0) > 0.7:
                anomaly_type = "high_distraction"
            else:
                anomaly_type = "unusual_pattern"

        return {
            "is_anomaly": bool(is_anomaly),
            "anomaly_score": round(float(score), 4),
            "anomaly_type": anomaly_type,
            "severity": "high" if score < -0.3 else "medium" if score < -0.1 else "low",
        }

    def save(self):
        """Save model and scaler."""
        joblib.dump(self.model, config.MODELS_DIR / "anomaly_iforest.pkl")
        joblib.dump(self.scaler, config.MODELS_DIR / "anomaly_scaler.pkl")
        print("[AnomalyDetector] Model saved.")

    def load(self):
        """Load model and scaler."""
        self.model = joblib.load(config.MODELS_DIR / "anomaly_iforest.pkl")
        self.scaler = joblib.load(config.MODELS_DIR / "anomaly_scaler.pkl")
        print("[AnomalyDetector] Model loaded.")
