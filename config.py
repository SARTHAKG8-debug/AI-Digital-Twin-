"""
Central Configuration for AI Digital Twin Project
"""
import os
from pathlib import Path

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"

# Create directories
for d in [RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ─── Database ─────────────────────────────────────────────────────────────────
SQLITE_DB_PATH = DATA_DIR / "digital_twin.db"
SQLITE_URL = f"sqlite:///{SQLITE_DB_PATH}"

# ─── Data Generation ─────────────────────────────────────────────────────────
NUM_DAYS = 90  # Days of synthetic data to generate
RANDOM_SEED = 42

# App categories and their properties
APP_CATEGORIES = {
    "productivity": {
        "apps": ["VS Code", "Google Docs", "Notion", "Terminal", "Jupyter"],
        "avg_duration": 45,
        "productivity_score": 0.85,
    },
    "communication": {
        "apps": ["Slack", "Gmail", "Zoom", "Microsoft Teams", "Discord"],
        "avg_duration": 15,
        "productivity_score": 0.60,
    },
    "social_media": {
        "apps": ["Instagram", "Twitter", "Reddit", "TikTok", "YouTube"],
        "avg_duration": 25,
        "productivity_score": 0.15,
    },
    "entertainment": {
        "apps": ["Netflix", "Spotify", "Steam", "Twitch"],
        "avg_duration": 40,
        "productivity_score": 0.10,
    },
    "utilities": {
        "apps": ["Chrome", "File Explorer", "Settings", "Calculator"],
        "avg_duration": 5,
        "productivity_score": 0.50,
    },
    "health": {
        "apps": ["Meditation App", "Fitness Tracker", "Sleep Tracker"],
        "avg_duration": 15,
        "productivity_score": 0.70,
    },
}

LOCATIONS = ["home", "office", "cafe", "library", "commute"]
MOOD_LABELS = ["happy", "neutral", "stressed", "tired"]

# ─── Feature Engineering ─────────────────────────────────────────────────────
TIME_BINS = {
    "night": (0, 6),
    "morning": (6, 12),
    "afternoon": (12, 18),
    "evening": (18, 24),
}

ROLLING_WINDOW = 5  # Sessions for rolling averages

# ─── Model Hyperparameters ───────────────────────────────────────────────────

# XGBoost
XGBOOST_PARAMS = {
    "n_estimators": 200,
    "max_depth": 6,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": RANDOM_SEED,
}

# LightGBM
LIGHTGBM_PARAMS = {
    "n_estimators": 200,
    "max_depth": 6,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": RANDOM_SEED,
    "verbose": -1,
}

# Neural Network (Mood Model)
MOOD_NN_PARAMS = {
    "hidden_sizes": [128, 64, 32],
    "dropout": 0.3,
    "learning_rate": 0.001,
    "epochs": 100,
    "batch_size": 64,
}

# Isolation Forest
ANOMALY_PARAMS = {
    "n_estimators": 100,
    "contamination": 0.05,
    "random_state": RANDOM_SEED,
}

# Reinforcement Learning
RL_PARAMS = {
    "state_dim": 8,
    "action_dim": 5,
    "hidden_dim": 128,
    "gamma": 0.99,
    "epsilon_start": 1.0,
    "epsilon_end": 0.01,
    "epsilon_decay": 0.995,
    "learning_rate": 0.001,
    "memory_size": 10000,
    "batch_size": 64,
    "num_episodes": 500,
}

RL_ACTIONS = [
    "take_break",
    "switch_task",
    "block_distractors",
    "start_deep_work",
    "continue_current",
]

# ─── API ──────────────────────────────────────────────────────────────────────
API_HOST = "0.0.0.0"
API_PORT = 8000

# ─── Dashboard ────────────────────────────────────────────────────────────────
DASHBOARD_PORT = 8501
API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")
