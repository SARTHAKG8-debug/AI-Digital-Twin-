"""
Explainability Module
SHAP-based model explanations for XGBoost models.
"""
import numpy as np
import pandas as pd
import shap
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config


class ModelExplainer:
    """Generate SHAP explanations for trained models."""

    def __init__(self):
        self.behavior_explainer = None
        self.productivity_explainer = None

    def setup_explainers(self, behavior_model, productivity_model, X_sample: pd.DataFrame):
        """Initialize SHAP explainers with background data."""
        print("\n[Explainability] Setting up SHAP explainers...")

        # Use a small sample as background
        bg_sample = X_sample.sample(min(100, len(X_sample)), random_state=config.RANDOM_SEED)

        self.behavior_explainer = shap.TreeExplainer(behavior_model)
        self.productivity_explainer = shap.TreeExplainer(productivity_model)

        print("[Explainability] SHAP explainers ready.")

    def explain_behavior_prediction(self, features: pd.DataFrame) -> dict:
        """Explain a behavior prediction."""
        if self.behavior_explainer is None:
            return {"error": "Explainer not initialized"}

        shap_values = self.behavior_explainer.shap_values(features)

        # For multi-class, get the predicted class SHAP values
        if isinstance(shap_values, list):
            # Use the class with highest mean absolute SHAP
            pred_class = np.argmax([np.abs(sv).mean() for sv in shap_values])
            sv = shap_values[pred_class]
        else:
            sv = shap_values

        if len(sv.shape) > 1:
            sv = sv[0]

        importance = dict(zip(features.columns, np.abs(sv).tolist()))
        sorted_importance = dict(
            sorted(importance.items(), key=lambda x: x[1], reverse=True)[:10]
        )

        return {
            "top_features": sorted_importance,
            "shap_values": dict(zip(features.columns, sv.tolist())),
        }

    def explain_productivity_prediction(self, features: pd.DataFrame) -> dict:
        """Explain a productivity prediction."""
        if self.productivity_explainer is None:
            return {"error": "Explainer not initialized"}

        shap_values = self.productivity_explainer.shap_values(features)

        if len(shap_values.shape) > 1:
            sv = shap_values[0]
        else:
            sv = shap_values

        importance = dict(zip(features.columns, np.abs(sv).tolist()))
        sorted_importance = dict(
            sorted(importance.items(), key=lambda x: x[1], reverse=True)[:10]
        )

        return {
            "top_features": sorted_importance,
            "shap_values": dict(zip(features.columns, sv.tolist())),
        }

    def generate_summary_plots(self, model, X_data: pd.DataFrame, model_name: str):
        """Generate and save SHAP summary plots."""
        print(f"[Explainability] Generating SHAP plots for {model_name}...")

        explainer = shap.TreeExplainer(model)
        sample = X_data.sample(min(200, len(X_data)), random_state=config.RANDOM_SEED)
        shap_values = explainer.shap_values(sample)

        # Handle multi-class (list of arrays)
        if isinstance(shap_values, list):
            shap_values = shap_values[0]

        # Summary plot (bar)
        plt.figure(figsize=(10, 6))
        shap.summary_plot(shap_values, sample, plot_type="bar", show=False, max_display=15)
        plt.title(f"SHAP Feature Importance — {model_name}")
        plt.tight_layout()
        plot_path = config.DATA_DIR / f"shap_{model_name.lower().replace(' ', '_')}_bar.png"
        plt.savefig(plot_path, dpi=150, bbox_inches="tight")
        plt.close()

        # Summary plot (dot)
        plt.figure(figsize=(10, 6))
        shap.summary_plot(shap_values, sample, show=False, max_display=15)
        plt.title(f"SHAP Summary — {model_name}")
        plt.tight_layout()
        plot_path2 = config.DATA_DIR / f"shap_{model_name.lower().replace(' ', '_')}_dot.png"
        plt.savefig(plot_path2, dpi=150, bbox_inches="tight")
        plt.close()

        print(f"[Explainability] Plots saved: {plot_path}, {plot_path2}")

    def save(self):
        """Save explainers."""
        joblib.dump({
            "behavior": self.behavior_explainer,
            "productivity": self.productivity_explainer,
        }, config.MODELS_DIR / "explainers.pkl")
        print("[Explainability] Explainers saved.")

    def load(self):
        """Load explainers."""
        data = joblib.load(config.MODELS_DIR / "explainers.pkl")
        self.behavior_explainer = data["behavior"]
        self.productivity_explainer = data["productivity"]
        print("[Explainability] Explainers loaded.")
