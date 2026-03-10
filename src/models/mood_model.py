"""
Mood Prediction Model
PyTorch feedforward neural network for mood classification.
"""
import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import config


class MoodNet(nn.Module):
    """Feedforward neural network for mood classification."""

    def __init__(self, input_dim: int, hidden_sizes: list, num_classes: int, dropout: float):
        super().__init__()
        layers = []
        prev_size = input_dim
        for hidden_size in hidden_sizes:
            layers.extend([
                nn.Linear(prev_size, hidden_size),
                nn.BatchNorm1d(hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            prev_size = hidden_size
        layers.append(nn.Linear(prev_size, num_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


class MoodModel:
    """Mood prediction using PyTorch neural network."""

    FEATURE_COLS = [
        "hour", "day_of_week", "is_weekend", "hour_sin", "hour_cos",
        "dow_sin", "dow_cos", "duration_min", "typing_speed_wpm",
        "mouse_clicks", "location_encoded", "time_bin_encoded",
        "app_category_encoded", "productivity_score",
        "app_switch_freq", "focus_duration", "distraction_rate",
        "typing_rhythm_var", "mouse_intensity", "session_length_encoded",
        "rolling_productivity_avg", "productivity_trend",
        "addiction_score", "burnout_index",
    ]

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.scaler = StandardScaler()
        self.metrics = {}
        self.params = config.MOOD_NN_PARAMS

    def _prepare_data(self, df: pd.DataFrame):
        """Prepare features and target."""
        X = df[self.FEATURE_COLS].fillna(0).values
        y = df["mood_encoded"].values

        # Remove NaN targets
        valid_mask = ~np.isnan(y)
        X = X[valid_mask]
        y = y[valid_mask].astype(int)

        return X, y

    def train(self, df: pd.DataFrame) -> dict:
        """Train the PyTorch mood classification model."""
        print("\n[MoodModel] Training PyTorch Neural Network...")

        X, y = self._prepare_data(df)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=config.RANDOM_SEED, stratify=y
        )

        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        # Convert to tensors
        X_train_t = torch.FloatTensor(X_train_scaled).to(self.device)
        y_train_t = torch.LongTensor(y_train).to(self.device)
        X_test_t = torch.FloatTensor(X_test_scaled).to(self.device)

        # DataLoader
        dataset = TensorDataset(X_train_t, y_train_t)
        loader = DataLoader(dataset, batch_size=self.params["batch_size"], shuffle=True)

        # Build model
        num_classes = len(config.MOOD_LABELS)
        self.model = MoodNet(
            input_dim=len(self.FEATURE_COLS),
            hidden_sizes=self.params["hidden_sizes"],
            num_classes=num_classes,
            dropout=self.params["dropout"],
        ).to(self.device)

        # Loss and optimizer
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=self.params["learning_rate"])
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.5)

        # Training loop
        self.model.train()
        for epoch in range(self.params["epochs"]):
            total_loss = 0
            for batch_X, batch_y in loader:
                optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            scheduler.step()

            if (epoch + 1) % 25 == 0:
                avg_loss = total_loss / len(loader)
                print(f"  Epoch {epoch + 1}/{self.params['epochs']} — Loss: {avg_loss:.4f}")

        # Evaluate
        self.model.eval()
        with torch.no_grad():
            outputs = self.model(X_test_t)
            y_pred = outputs.argmax(dim=1).cpu().numpy()

        self.metrics = {
            "accuracy": round(accuracy_score(y_test, y_pred), 4),
            "f1_weighted": round(f1_score(y_test, y_pred, average="weighted"), 4),
        }

        print(f"[MoodModel] Results:")
        print(f"  Accuracy: {self.metrics['accuracy']}")
        print(f"  F1 (weighted): {self.metrics['f1_weighted']}")

        return self.metrics

    def predict(self, features: dict) -> dict:
        """Predict mood from features."""
        X = pd.DataFrame([features])[self.FEATURE_COLS].fillna(0).values
        X_scaled = self.scaler.transform(X)
        X_t = torch.FloatTensor(X_scaled).to(self.device)

        self.model.eval()
        with torch.no_grad():
            output = self.model(X_t)
            proba = torch.softmax(output, dim=1).cpu().numpy()[0]
            pred_idx = int(output.argmax(dim=1).cpu().numpy()[0])

        return {
            "predicted_mood": config.MOOD_LABELS[pred_idx],
            "confidence": round(float(max(proba)), 4),
            "probabilities": {
                config.MOOD_LABELS[i]: round(float(p), 4)
                for i, p in enumerate(proba)
            },
        }

    def save(self):
        """Save model and scaler."""
        torch.save(self.model.state_dict(), config.MODELS_DIR / "mood_nn.pt")
        joblib.dump(self.scaler, config.MODELS_DIR / "mood_scaler.pkl")
        # Save model architecture info for loading
        joblib.dump({
            "input_dim": len(self.FEATURE_COLS),
            "hidden_sizes": self.params["hidden_sizes"],
            "num_classes": len(config.MOOD_LABELS),
            "dropout": self.params["dropout"],
        }, config.MODELS_DIR / "mood_nn_arch.pkl")
        print("[MoodModel] Model saved.")

    def load(self):
        """Load model and scaler."""
        arch = joblib.load(config.MODELS_DIR / "mood_nn_arch.pkl")
        self.model = MoodNet(
            input_dim=arch["input_dim"],
            hidden_sizes=arch["hidden_sizes"],
            num_classes=arch["num_classes"],
            dropout=arch["dropout"],
        ).to(self.device)
        self.model.load_state_dict(
            torch.load(config.MODELS_DIR / "mood_nn.pt", map_location=self.device, weights_only=True)
        )
        self.scaler = joblib.load(config.MODELS_DIR / "mood_scaler.pkl")
        self.model.eval()
        print("[MoodModel] Model loaded.")
