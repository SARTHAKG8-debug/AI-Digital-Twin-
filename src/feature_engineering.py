"""
Feature Engineering Module
Creates time, behavioral, and psychological features from raw behavioral data.
"""
import numpy as np
import pandas as pd

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add time-based features."""
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["day_of_month"] = df["timestamp"].dt.day
    df["week_of_year"] = df["timestamp"].dt.isocalendar().week.astype(int)

    # Time of day bin
    def _time_bin(hour):
        for bin_name, (start, end) in config.TIME_BINS.items():
            if start <= hour < end:
                return bin_name
        return "night"

    df["time_of_day_bin"] = df["hour"].apply(_time_bin)

    # Cyclical encoding of hour and day
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)

    return df


def add_behavioral_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add behavioral features based on usage patterns."""
    df = df.copy()

    # Session index
    df["session_idx"] = range(len(df))

    # Time since last session (minutes)
    df["time_since_last_session"] = df["timestamp"].diff().dt.total_seconds().fillna(0) / 60

    # App switching: did the user switch app category?
    df["app_switch"] = (df["app_category"] != df["app_category"].shift(1)).astype(int)

    # Rolling app switch frequency (over last N sessions)
    window = config.ROLLING_WINDOW
    df["app_switch_freq"] = df["app_switch"].rolling(window=window, min_periods=1).mean()

    # Focus duration: consecutive same-category duration
    df["same_cat_as_prev"] = (df["app_category"] == df["app_category"].shift(1)).astype(int)
    focus_groups = (df["same_cat_as_prev"] == 0).cumsum()
    df["focus_duration"] = df.groupby(focus_groups)["duration_min"].cumsum()

    # Distraction rate: ratio of social_media + entertainment in last N sessions
    df["is_distraction"] = df["app_category"].isin(["social_media", "entertainment"]).astype(int)
    df["distraction_rate"] = df["is_distraction"].rolling(window=window, min_periods=1).mean()

    # Typing rhythm variability
    df["typing_rhythm_var"] = df["typing_speed_wpm"].rolling(window=window, min_periods=1).std().fillna(0)

    # Mouse activity intensity
    df["mouse_intensity"] = df["mouse_clicks"] / df["duration_min"].replace(0, 1)

    # Session length category
    df["session_length_cat"] = pd.cut(
        df["duration_min"],
        bins=[0, 5, 15, 30, 60, float("inf")],
        labels=["very_short", "short", "medium", "long", "very_long"],
    )

    return df


def add_psychological_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add psychological / wellness features."""
    df = df.copy()
    window = config.ROLLING_WINDOW

    # Rolling average productivity
    df["rolling_productivity_avg"] = (
        df["productivity_score"].rolling(window=window, min_periods=1).mean()
    )

    # Productivity trend (slope over last N sessions)
    df["productivity_trend"] = (
        df["productivity_score"]
        .rolling(window=window, min_periods=2)
        .apply(lambda x: np.polyfit(range(len(x)), x, 1)[0] if len(x) > 1 else 0, raw=False)
        .fillna(0)
    )

    # Addiction score: consecutive social media / entertainment sessions
    df["addiction_streak"] = 0
    streak = 0
    streaks = []
    for _, row in df.iterrows():
        if row["app_category"] in ["social_media", "entertainment"]:
            streak += 1
        else:
            streak = 0
        streaks.append(streak)
    df["addiction_streak"] = streaks

    # Addiction score (normalized)
    max_streak = max(df["addiction_streak"].max(), 1)
    df["addiction_score"] = df["addiction_streak"] / max_streak

    # Burnout index: high duration + low productivity + high fatigue signal
    df["burnout_index"] = (
        (1 - df["rolling_productivity_avg"])
        * df["distraction_rate"]
        * (df["duration_min"] / df["duration_min"].max())
    )

    # Productivity cycle: deviation from daily average
    df["date"] = df["timestamp"].dt.date
    daily_avg = df.groupby("date")["productivity_score"].transform("mean")
    df["productivity_deviation"] = df["productivity_score"] - daily_avg

    return df


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """Encode categorical variables for modeling."""
    df = df.copy()

    # Label encode app_category
    cat_map = {cat: i for i, cat in enumerate(config.APP_CATEGORIES.keys())}
    df["app_category_encoded"] = df["app_category"].map(cat_map)

    # Label encode location
    loc_map = {loc: i for i, loc in enumerate(config.LOCATIONS)}
    df["location_encoded"] = df["location"].map(loc_map).fillna(0).astype(int)

    # Label encode mood
    mood_map = {m: i for i, m in enumerate(config.MOOD_LABELS)}
    df["mood_encoded"] = df["mood_label"].map(mood_map)

    # Label encode time_of_day_bin
    bin_map = {b: i for i, b in enumerate(config.TIME_BINS.keys())}
    df["time_bin_encoded"] = df["time_of_day_bin"].map(bin_map)

    # Label encode session_length_cat
    len_map = {"very_short": 0, "short": 1, "medium": 2, "long": 3, "very_long": 4}
    df["session_length_encoded"] = df["session_length_cat"].map(len_map).fillna(0).astype(int)
    df["session_length_cat"] = df["session_length_cat"].astype(str)

    # Previous app category (for transition prediction)
    df["prev_app_category_encoded"] = df["app_category_encoded"].shift(1).fillna(0).astype(int)

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Run the full feature engineering pipeline."""
    print("[FeatureEngineering] Adding time features...")
    df = add_time_features(df)
    print("[FeatureEngineering] Adding behavioral features...")
    df = add_behavioral_features(df)
    print("[FeatureEngineering] Adding psychological features...")
    df = add_psychological_features(df)
    print("[FeatureEngineering] Encoding categoricals...")
    df = encode_categoricals(df)
    print(f"[FeatureEngineering] Done. Shape: {df.shape}")
    return df


if __name__ == "__main__":
    raw_path = config.RAW_DATA_DIR / "user_behavior.csv"
    df = pd.read_csv(raw_path)
    df = engineer_features(df)
    print(f"\nFeature columns:\n{list(df.columns)}")
    print(f"\nSample:\n{df.head()}")
