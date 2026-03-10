"""
Training Orchestrator
Runs the full pipeline: data generation -> ETL -> model training -> evaluation.
"""
import json
import time
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from src.pipeline import run_pipeline
from src.models.behavior_predictor import BehaviorPredictor
from src.models.productivity_model import ProductivityModel
from src.models.mood_model import MoodModel
from src.models.anomaly_detector import AnomalyDetector
from src.models.rl_recommender import RLRecommender
from src.explainability import ModelExplainer


def train_all():
    """Execute the complete training pipeline."""
    start_time = time.time()

    print("+" + "=" * 58 + "+")
    print("|   AI Digital Twin - Full Training Pipeline               |")
    print("+" + "=" * 58 + "+")

    # -- Step 1: ETL Pipeline
    print("\n" + "-" * 60)
    print("  STEP 1: Data Pipeline")
    print("-" * 60)
    df = run_pipeline()

    all_metrics = {}

    # -- Step 2: Behavior Prediction
    print("\n" + "-" * 60)
    print("  STEP 2: Behavior Prediction Model")
    print("-" * 60)
    behavior_model = BehaviorPredictor()
    all_metrics["behavior_prediction"] = behavior_model.train(df)
    behavior_model.save()

    # -- Step 3: Productivity Prediction
    print("\n" + "-" * 60)
    print("  STEP 3: Productivity Prediction Model")
    print("-" * 60)
    productivity_model = ProductivityModel()
    all_metrics["productivity_prediction"] = productivity_model.train(df)
    productivity_model.save()

    # -- Step 4: Mood Prediction
    print("\n" + "-" * 60)
    print("  STEP 4: Mood Prediction Model")
    print("-" * 60)
    mood_model = MoodModel()
    all_metrics["mood_prediction"] = mood_model.train(df)
    mood_model.save()

    # -- Step 5: Anomaly Detection
    print("\n" + "-" * 60)
    print("  STEP 5: Anomaly Detection Model")
    print("-" * 60)
    anomaly_model = AnomalyDetector()
    all_metrics["anomaly_detection"] = anomaly_model.train(df)
    anomaly_model.save()

    # -- Step 6: RL Recommender
    print("\n" + "-" * 60)
    print("  STEP 6: Reinforcement Learning Recommender")
    print("-" * 60)
    rl_model = RLRecommender()
    all_metrics["rl_recommender"] = rl_model.train(df)
    rl_model.save()

    # -- Step 7: Explainability
    print("\n" + "-" * 60)
    print("  STEP 7: Model Explainability (SHAP)")
    print("-" * 60)
    explainer = ModelExplainer()

    # Prepare data for SHAP
    behavior_features = df[BehaviorPredictor.FEATURE_COLS].fillna(0)
    productivity_features = df[ProductivityModel.FEATURE_COLS].fillna(0)

    explainer.setup_explainers(
        behavior_model.xgb_model,
        productivity_model.xgb_model,
        behavior_features,
    )
    explainer.generate_summary_plots(
        behavior_model.xgb_model, behavior_features, "Behavior Prediction"
    )
    explainer.generate_summary_plots(
        productivity_model.xgb_model, productivity_features, "Productivity Prediction"
    )
    explainer.save()

    # -- Summary
    elapsed = time.time() - start_time

    print("\n" + "=" * 60)
    print("  TRAINING COMPLETE - SUMMARY")
    print("=" * 60)
    print(f"\n  Total time: {elapsed:.1f}s")
    print(f"  Data points: {len(df)}")
    print(f"\n  Model Metrics:")
    for model_name, metrics in all_metrics.items():
        print(f"\n  {model_name}:")
        if isinstance(metrics, dict):
            for k, v in metrics.items():
                if isinstance(v, dict):
                    print(f"    {k}:")
                    for kk, vv in v.items():
                        print(f"      {kk}: {vv}")
                else:
                    print(f"    {k}: {v}")

    # Save metrics
    metrics_path = config.DATA_DIR / "training_metrics.json"

    def _make_serializable(obj):
        if isinstance(obj, dict):
            return {k: _make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [_make_serializable(v) for v in obj]
        elif hasattr(obj, 'item'):
            return obj.item()
        return obj

    with open(metrics_path, "w") as f:
        json.dump(_make_serializable(all_metrics), f, indent=2)
    print(f"\n  Metrics saved to {metrics_path}")
    print("=" * 60)

    return all_metrics


if __name__ == "__main__":
    train_all()
