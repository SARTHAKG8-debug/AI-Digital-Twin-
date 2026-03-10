"""
ETL Pipeline
Ingests raw data, cleans it, runs feature engineering, and stores to SQLite.
"""
import pandas as pd
from sqlalchemy import create_engine

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from src.data_generator import generate_behavioral_data, save_raw_data
from src.feature_engineering import engineer_features


def ingest_raw_data() -> pd.DataFrame:
    """Load raw data from CSV, or generate if not present."""
    raw_path = config.RAW_DATA_DIR / "user_behavior.csv"
    if raw_path.exists():
        print(f"[Pipeline] Loading existing raw data from {raw_path}")
        df = pd.read_csv(raw_path)
    else:
        print("[Pipeline] No raw data found. Generating synthetic data...")
        df = generate_behavioral_data()
        save_raw_data(df)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw behavioral data."""
    df = df.copy()
    print(f"[Pipeline] Cleaning data. Initial shape: {df.shape}")

    # Parse timestamp
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    # Remove duplicates
    before = len(df)
    df = df.drop_duplicates(subset=["timestamp", "app_used"])
    print(f"[Pipeline] Removed {before - len(df)} duplicates")

    # Handle missing values
    df["typing_speed_wpm"] = df["typing_speed_wpm"].fillna(df["typing_speed_wpm"].median())
    df["mouse_clicks"] = df["mouse_clicks"].fillna(0)
    df["productivity_score"] = df["productivity_score"].fillna(df["productivity_score"].mean())

    # Clip outliers
    df["duration_min"] = df["duration_min"].clip(1, 180)
    df["typing_speed_wpm"] = df["typing_speed_wpm"].clip(0, 200)
    df["mouse_clicks"] = df["mouse_clicks"].clip(0, 500)
    df["productivity_score"] = df["productivity_score"].clip(0, 1)

    # Sort by timestamp
    df = df.sort_values("timestamp").reset_index(drop=True)

    print(f"[Pipeline] Cleaned data shape: {df.shape}")
    return df


def store_to_sqlite(df: pd.DataFrame, table_name: str = "behavioral_data"):
    """Store processed data to SQLite database."""
    engine = create_engine(config.SQLITE_URL)
    df_to_store = df.copy()

    # Convert timestamp to string for SQLite compatibility
    if "timestamp" in df_to_store.columns:
        df_to_store["timestamp"] = df_to_store["timestamp"].astype(str)
    if "date" in df_to_store.columns:
        df_to_store["date"] = df_to_store["date"].astype(str)

    # Convert categorical columns to string
    for col in df_to_store.select_dtypes(include=["category"]).columns:
        df_to_store[col] = df_to_store[col].astype(str)

    df_to_store.to_sql(table_name, engine, if_exists="replace", index=False)
    print(f"[Pipeline] Stored {len(df_to_store)} rows to SQLite table '{table_name}'")


def save_processed_data(df: pd.DataFrame):
    """Save processed data to CSV."""
    output_path = config.PROCESSED_DATA_DIR / "features.csv"
    df_to_save = df.copy()

    # Convert to serializable types
    if "date" in df_to_save.columns:
        df_to_save["date"] = df_to_save["date"].astype(str)
    for col in df_to_save.select_dtypes(include=["category"]).columns:
        df_to_save[col] = df_to_save[col].astype(str)

    df_to_save.to_csv(output_path, index=False)
    print(f"[Pipeline] Saved processed data to {output_path}")


def run_pipeline() -> pd.DataFrame:
    """Execute the full ETL pipeline."""
    print("=" * 60)
    print("  AI Digital Twin — ETL Pipeline")
    print("=" * 60)

    # Step 1: Ingest
    df = ingest_raw_data()

    # Step 2: Clean
    df = clean_data(df)

    # Step 3: Feature engineering
    df = engineer_features(df)

    # Step 4: Store
    store_to_sqlite(df)
    save_processed_data(df)

    print("=" * 60)
    print(f"  Pipeline complete. Final shape: {df.shape}")
    print("=" * 60)
    return df


if __name__ == "__main__":
    run_pipeline()
