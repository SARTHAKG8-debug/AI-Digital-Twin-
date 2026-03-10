"""
FastAPI Backend for AI Digital Twin
Serves predictions, recommendations, and analytics via REST API.
"""
import sys
from pathlib import Path
from datetime import datetime
from typing import Optional

import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from src.models.behavior_predictor import BehaviorPredictor
from src.models.productivity_model import ProductivityModel
from src.models.mood_model import MoodModel
from src.models.anomaly_detector import AnomalyDetector
from src.models.rl_recommender import RLRecommender
from src.explainability import ModelExplainer

# ─── App Setup ────────────────────────────────────────────────────────────────

app = FastAPI(
    title="AI Digital Twin API",
    description="Predict user behavior, productivity, mood, and get AI recommendations",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Models (loaded on startup) ──────────────────────────────────────────────

behavior_model: Optional[BehaviorPredictor] = None
productivity_model: Optional[ProductivityModel] = None
mood_model: Optional[MoodModel] = None
anomaly_model: Optional[AnomalyDetector] = None
rl_model: Optional[RLRecommender] = None
explainer: Optional[ModelExplainer] = None
processed_data: Optional[pd.DataFrame] = None


@app.on_event("startup")
def load_models():
    """Load all trained models on startup."""
    global behavior_model, productivity_model, mood_model
    global anomaly_model, rl_model, explainer, processed_data

    print("[API] Loading models...")

    try:
        behavior_model = BehaviorPredictor()
        behavior_model.load()
    except Exception as e:
        print(f"[API] Warning: Could not load behavior model: {e}")

    try:
        productivity_model = ProductivityModel()
        productivity_model.load()
    except Exception as e:
        print(f"[API] Warning: Could not load productivity model: {e}")

    try:
        mood_model = MoodModel()
        mood_model.load()
    except Exception as e:
        print(f"[API] Warning: Could not load mood model: {e}")

    try:
        anomaly_model = AnomalyDetector()
        anomaly_model.load()
    except Exception as e:
        print(f"[API] Warning: Could not load anomaly model: {e}")

    try:
        rl_model = RLRecommender()
        rl_model.load()
    except Exception as e:
        print(f"[API] Warning: Could not load RL model: {e}")

    try:
        explainer = ModelExplainer()
        explainer.load()
    except Exception as e:
        print(f"[API] Warning: Could not load explainer: {e}")

    # Load processed data for analytics
    features_path = config.PROCESSED_DATA_DIR / "features.csv"
    if features_path.exists():
        processed_data = pd.read_csv(features_path)
        print(f"[API] Loaded {len(processed_data)} processed records.")

    print("[API] All models loaded successfully.")


# ─── Request/Response Models ─────────────────────────────────────────────────

class SessionFeatures(BaseModel):
    """Input features for prediction."""
    hour: float = 14.0
    day_of_week: float = 2.0
    is_weekend: float = 0.0
    hour_sin: float = 0.0
    hour_cos: float = 0.0
    dow_sin: float = 0.0
    dow_cos: float = 0.0
    duration_min: float = 30.0
    typing_speed_wpm: float = 60.0
    mouse_clicks: float = 50.0
    location_encoded: float = 1.0
    time_bin_encoded: float = 2.0
    app_category_encoded: float = 0.0
    app_switch_freq: float = 0.3
    focus_duration: float = 45.0
    distraction_rate: float = 0.2
    typing_rhythm_var: float = 5.0
    mouse_intensity: float = 1.5
    session_length_encoded: float = 2.0
    rolling_productivity_avg: float = 0.6
    productivity_trend: float = 0.02
    addiction_score: float = 0.1
    burnout_index: float = 0.15
    prev_app_category_encoded: float = 0.0
    productivity_score: float = 0.65


# ─── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/health")
def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "models_loaded": {
            "behavior": behavior_model is not None,
            "productivity": productivity_model is not None,
            "mood": mood_model is not None,
            "anomaly": anomaly_model is not None,
            "rl_recommender": rl_model is not None,
            "explainer": explainer is not None,
        },
    }


@app.post("/predict/next-app")
def predict_next_app(features: SessionFeatures):
    """Predict the next app the user will open."""
    if behavior_model is None:
        raise HTTPException(503, "Behavior model not loaded. Run training first.")
    result = behavior_model.predict(features.model_dump())
    return result


@app.post("/predict/productivity")
def predict_productivity(features: SessionFeatures):
    """Predict the user's productivity for the next hour."""
    if productivity_model is None:
        raise HTTPException(503, "Productivity model not loaded. Run training first.")
    result = productivity_model.predict(features.model_dump())
    return result


@app.post("/predict/mood")
def predict_mood(features: SessionFeatures):
    """Predict the user's current mood."""
    if mood_model is None:
        raise HTTPException(503, "Mood model not loaded. Run training first.")
    result = mood_model.predict(features.model_dump())
    return result


@app.post("/detect/anomaly")
def detect_anomaly(features: SessionFeatures):
    """Detect if the current session is anomalous (burnout/addiction)."""
    if anomaly_model is None:
        raise HTTPException(503, "Anomaly model not loaded. Run training first.")
    result = anomaly_model.predict(features.model_dump())
    return result


@app.post("/recommend")
def get_recommendation(features: SessionFeatures):
    """Get an AI-driven productivity recommendation."""
    if rl_model is None:
        raise HTTPException(503, "RL model not loaded. Run training first.")
    result = rl_model.recommend(features.model_dump())
    return result


@app.get("/analytics/summary")
def analytics_summary():
    """Get aggregated analytics from the dataset."""
    if processed_data is None:
        raise HTTPException(503, "No processed data available.")

    df = processed_data

    # Parse numeric safely
    prod_scores = pd.to_numeric(df.get("productivity_score", pd.Series(dtype=float)), errors="coerce")
    duration = pd.to_numeric(df.get("duration_min", pd.Series(dtype=float)), errors="coerce")

    return {
        "total_sessions": len(df),
        "avg_productivity": round(float(prod_scores.mean()), 4),
        "avg_session_duration": round(float(duration.mean()), 2),
        "total_days": int(df.get("timestamp", pd.Series(dtype=str)).nunique()),
        "app_category_distribution": df.get("app_category", pd.Series(dtype=str)).value_counts().to_dict(),
        "mood_distribution": df.get("mood_label", pd.Series(dtype=str)).value_counts().to_dict(),
        "location_distribution": df.get("location", pd.Series(dtype=str)).value_counts().to_dict(),
        "avg_typing_speed": round(float(pd.to_numeric(df.get("typing_speed_wpm", 0), errors="coerce").mean()), 2),
    }


@app.get("/analytics/timeline")
def analytics_timeline():
    """Get productivity timeline data."""
    if processed_data is None:
        raise HTTPException(503, "No processed data available.")

    df = processed_data.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["date"] = df["timestamp"].dt.date.astype(str)

    # Daily aggregation
    daily = df.groupby("date").agg({
        "productivity_score": "mean",
        "duration_min": "sum",
        "app_category": "count",
    }).reset_index()

    daily.columns = ["date", "avg_productivity", "total_duration", "session_count"]
    daily["avg_productivity"] = daily["avg_productivity"].round(4)
    daily["total_duration"] = daily["total_duration"].round(2)

    return {
        "timeline": daily.to_dict(orient="records"),
    }


@app.get("/analytics/heatmap")
def analytics_heatmap():
    """Get app usage heatmap data (hour x app_category)."""
    if processed_data is None:
        raise HTTPException(503, "No processed data available.")

    df = processed_data.copy()
    df["hour"] = pd.to_numeric(df.get("hour", 0), errors="coerce").fillna(0).astype(int)

    heatmap = df.groupby(["hour", "app_category"]).size().reset_index(name="count")

    return {
        "heatmap": heatmap.to_dict(orient="records"),
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=config.API_HOST, port=config.API_PORT)
