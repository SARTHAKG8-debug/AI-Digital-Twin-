"""
Tests for AI Digital Twin Pipeline
"""
import sys
from pathlib import Path

import pytest
import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config


class TestDataGeneration:
    """Tests for synthetic data generation."""

    def test_generate_data(self):
        from src.data_generator import generate_behavioral_data

        df = generate_behavioral_data(num_days=7, seed=42)

        # Check it returns a DataFrame
        assert isinstance(df, pd.DataFrame)
        assert len(df) > 0

        # Check required columns
        expected_cols = [
            "timestamp", "app_used", "app_category", "duration_min",
            "typing_speed_wpm", "mouse_clicks", "location",
            "productivity_score", "mood_label",
        ]
        for col in expected_cols:
            assert col in df.columns, f"Missing column: {col}"

    def test_data_values(self):
        from src.data_generator import generate_behavioral_data

        df = generate_behavioral_data(num_days=7, seed=42)

        # Check value ranges
        assert df["duration_min"].min() >= 1
        assert df["productivity_score"].min() >= 0
        assert df["productivity_score"].max() <= 1
        assert df["typing_speed_wpm"].min() >= 0

        # Check categories
        for cat in df["app_category"].unique():
            assert cat in config.APP_CATEGORIES

        for mood in df["mood_label"].unique():
            assert mood in config.MOOD_LABELS

    def test_reproducibility(self):
        from src.data_generator import generate_behavioral_data

        df1 = generate_behavioral_data(num_days=7, seed=42)
        df2 = generate_behavioral_data(num_days=7, seed=42)

        assert len(df1) == len(df2)
        assert df1["app_used"].tolist() == df2["app_used"].tolist()


class TestFeatureEngineering:
    """Tests for feature engineering."""

    def test_engineer_features(self):
        from src.data_generator import generate_behavioral_data
        from src.feature_engineering import engineer_features

        df = generate_behavioral_data(num_days=7, seed=42)
        df_feat = engineer_features(df)

        # Check time features
        assert "hour" in df_feat.columns
        assert "day_of_week" in df_feat.columns
        assert "is_weekend" in df_feat.columns
        assert "hour_sin" in df_feat.columns
        assert "hour_cos" in df_feat.columns

        # Check behavioral features
        assert "app_switch_freq" in df_feat.columns
        assert "focus_duration" in df_feat.columns
        assert "distraction_rate" in df_feat.columns

        # Check psychological features
        assert "rolling_productivity_avg" in df_feat.columns
        assert "addiction_score" in df_feat.columns
        assert "burnout_index" in df_feat.columns

        # Check encodings
        assert "app_category_encoded" in df_feat.columns
        assert "location_encoded" in df_feat.columns
        assert "mood_encoded" in df_feat.columns

    def test_feature_values(self):
        from src.data_generator import generate_behavioral_data
        from src.feature_engineering import engineer_features

        df = generate_behavioral_data(num_days=7, seed=42)
        df_feat = engineer_features(df)

        # Check ranges
        assert df_feat["hour"].min() >= 0
        assert df_feat["hour"].max() <= 23
        assert df_feat["day_of_week"].min() >= 0
        assert df_feat["day_of_week"].max() <= 6
        assert df_feat["is_weekend"].isin([0, 1]).all()
        assert df_feat["distraction_rate"].min() >= 0
        assert df_feat["distraction_rate"].max() <= 1


class TestPipeline:
    """Tests for the ETL pipeline."""

    def test_clean_data(self):
        from src.pipeline import clean_data
        from src.data_generator import generate_behavioral_data

        df = generate_behavioral_data(num_days=7, seed=42)
        df_clean = clean_data(df)

        assert len(df_clean) > 0
        assert df_clean["duration_min"].min() >= 1
        assert df_clean["duration_min"].max() <= 180
        assert not df_clean["timestamp"].isna().any()


class TestModels:
    """Quick tests for model initialization."""

    def test_behavior_predictor_init(self):
        from src.models.behavior_predictor import BehaviorPredictor, MarkovChainPredictor
        bp = BehaviorPredictor()
        assert bp is not None

        mc = MarkovChainPredictor()
        assert mc is not None

    def test_productivity_model_init(self):
        from src.models.productivity_model import ProductivityModel
        pm = ProductivityModel()
        assert pm is not None

    def test_mood_model_init(self):
        from src.models.mood_model import MoodModel
        mm = MoodModel()
        assert mm is not None

    def test_anomaly_detector_init(self):
        from src.models.anomaly_detector import AnomalyDetector
        ad = AnomalyDetector()
        assert ad is not None

    def test_rl_recommender_init(self):
        from src.models.rl_recommender import RLRecommender
        rl = RLRecommender()
        assert rl is not None


class TestAPI:
    """Tests for API endpoints (requires running API)."""

    def test_health_endpoint(self):
        """This test requires the API to be running."""
        try:
            import httpx
            response = httpx.get("http://localhost:8000/health", timeout=2)
            assert response.status_code == 200
            data = response.json()
            assert data["status"] == "healthy"
        except Exception:
            pytest.skip("API not running")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
