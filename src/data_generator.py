"""
Synthetic Behavioral Data Generator
Generates realistic user behavior logs with circadian rhythms,
weekday/weekend patterns, and natural app usage transitions.
"""
import random
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config


def _get_time_weights(hour: int) -> dict:
    """Return app category weights based on time of day (circadian rhythm)."""
    if 0 <= hour < 6:  # Late night
        return {
            "productivity": 0.02, "communication": 0.02, "social_media": 0.15,
            "entertainment": 0.60, "utilities": 0.05, "health": 0.16,
        }
    elif 6 <= hour < 9:  # Early morning
        return {
            "productivity": 0.15, "communication": 0.20, "social_media": 0.15,
            "entertainment": 0.05, "utilities": 0.15, "health": 0.30,
        }
    elif 9 <= hour < 12:  # Morning work
        return {
            "productivity": 0.50, "communication": 0.25, "social_media": 0.05,
            "entertainment": 0.02, "utilities": 0.15, "health": 0.03,
        }
    elif 12 <= hour < 14:  # Lunch break
        return {
            "productivity": 0.10, "communication": 0.15, "social_media": 0.35,
            "entertainment": 0.25, "utilities": 0.10, "health": 0.05,
        }
    elif 14 <= hour < 18:  # Afternoon work
        return {
            "productivity": 0.45, "communication": 0.25, "social_media": 0.08,
            "entertainment": 0.05, "utilities": 0.12, "health": 0.05,
        }
    elif 18 <= hour < 21:  # Evening
        return {
            "productivity": 0.10, "communication": 0.15, "social_media": 0.30,
            "entertainment": 0.30, "utilities": 0.05, "health": 0.10,
        }
    else:  # Night
        return {
            "productivity": 0.05, "communication": 0.05, "social_media": 0.25,
            "entertainment": 0.50, "utilities": 0.05, "health": 0.10,
        }


def _get_location(hour: int, is_weekend: bool) -> str:
    """Determine location based on time and day type."""
    if is_weekend:
        return random.choices(
            ["home", "cafe", "library", "commute"],
            weights=[0.60, 0.20, 0.10, 0.10],
        )[0]
    if 9 <= hour < 18:
        return random.choices(
            ["office", "home", "cafe"],
            weights=[0.70, 0.20, 0.10],
        )[0]
    if 7 <= hour < 9 or 18 <= hour < 20:
        return random.choices(
            ["commute", "home", "office"],
            weights=[0.40, 0.40, 0.20],
        )[0]
    return "home"


def _compute_typing_speed(category: str, hour: int, fatigue: float) -> float:
    """Simulate typing speed based on activity, time, and fatigue."""
    base_speeds = {
        "productivity": 75, "communication": 55, "social_media": 30,
        "entertainment": 10, "utilities": 40, "health": 5,
    }
    base = base_speeds.get(category, 40)
    # Fatigue reduces speed; peak performance at 10 AM
    hour_factor = 1.0 - 0.3 * abs(hour - 10) / 14
    fatigue_factor = 1.0 - 0.4 * fatigue
    return max(5, base * hour_factor * fatigue_factor + np.random.normal(0, 5))


def _compute_mood(productivity_score: float, hour: int, fatigue: float) -> str:
    """Determine mood based on productivity, time, and fatigue."""
    score = productivity_score * 0.4 + (1 - fatigue) * 0.3 + (1 - abs(hour - 14) / 14) * 0.3
    noise = np.random.normal(0, 0.1)
    score = np.clip(score + noise, 0, 1)
    if score > 0.7:
        return "happy"
    elif score > 0.45:
        return "neutral"
    elif score > 0.25:
        return "stressed"
    else:
        return "tired"


def generate_behavioral_data(num_days: int = None, seed: int = None) -> pd.DataFrame:
    """
    Generate synthetic behavioral data for a simulated user.

    Returns a DataFrame with columns:
        timestamp, app_used, app_category, duration_min, typing_speed_wpm,
        mouse_clicks, location, productivity_score, mood_label
    """
    num_days = num_days or config.NUM_DAYS
    seed = seed or config.RANDOM_SEED
    np.random.seed(seed)
    random.seed(seed)

    records = []
    start_date = datetime(2025, 1, 1, 7, 0, 0)

    for day in range(num_days):
        current_date = start_date + timedelta(days=day)
        is_weekend = current_date.weekday() >= 5

        # Each day: user is active from ~7 AM to ~midnight
        # Fewer sessions on weekends
        num_sessions = random.randint(15, 35) if not is_weekend else random.randint(8, 20)
        fatigue = 0.0  # Builds up throughout the day

        current_time = current_date.replace(
            hour=random.randint(6, 8),
            minute=random.randint(0, 59),
        )

        for session in range(num_sessions):
            hour = current_time.hour
            if hour >= 24:
                break

            # Pick app category based on time weights
            weights = _get_time_weights(hour)
            if is_weekend:
                # Boost entertainment and social media on weekends
                weights["entertainment"] *= 1.5
                weights["social_media"] *= 1.3
                weights["productivity"] *= 0.4
                total = sum(weights.values())
                weights = {k: v / total for k, v in weights.items()}

            categories = list(weights.keys())
            probs = list(weights.values())
            category = np.random.choice(categories, p=probs)

            cat_info = config.APP_CATEGORIES[category]
            app = random.choice(cat_info["apps"])

            # Duration with some randomness
            duration = max(1, int(np.random.normal(cat_info["avg_duration"], 10)))

            # Productivity score
            prod_base = cat_info["productivity_score"]
            prod_score = np.clip(prod_base + np.random.normal(0, 0.1) - fatigue * 0.2, 0, 1)
            prod_score = round(prod_score, 3)

            # Other features
            typing_speed = round(_compute_typing_speed(category, hour, fatigue), 1)
            mouse_clicks = max(0, int(np.random.normal(duration * 2.5, duration * 0.5)))
            location = _get_location(hour, is_weekend)
            mood = _compute_mood(prod_score, hour, fatigue)

            records.append({
                "timestamp": current_time,
                "app_used": app,
                "app_category": category,
                "duration_min": duration,
                "typing_speed_wpm": typing_speed,
                "mouse_clicks": mouse_clicks,
                "location": location,
                "productivity_score": prod_score,
                "mood_label": mood,
            })

            # Advance time
            current_time += timedelta(minutes=duration + random.randint(1, 15))
            # Fatigue increases with time
            fatigue = min(1.0, fatigue + 0.03 + 0.01 * (1 if category == "productivity" else 0))

    df = pd.DataFrame(records)
    return df


def save_raw_data(df: pd.DataFrame) -> str:
    """Save generated data to CSV."""
    output_path = config.RAW_DATA_DIR / "user_behavior.csv"
    df.to_csv(output_path, index=False)
    print(f"[DataGenerator] Saved {len(df)} records to {output_path}")
    return str(output_path)


if __name__ == "__main__":
    df = generate_behavioral_data()
    save_raw_data(df)
    print(f"\nSample data:\n{df.head(10)}")
    print(f"\nShape: {df.shape}")
    print(f"\nApp categories distribution:\n{df['app_category'].value_counts()}")
