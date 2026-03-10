# 🧠 AI Digital Twin: Predicting Human Decisions Using Behavioral Data

An **AI-powered Digital Twin** system that predicts user behavior, productivity, and mood using behavioral data, with a real-time dashboard and deployed ML pipeline.

> Built with XGBoost, LightGBM, PyTorch, Deep Q-Learning, SHAP, FastAPI, Streamlit, and Docker.

---

## 🏗️ Architecture

```
User Behavioral Data → ETL Pipeline → Feature Engineering → ML Models → FastAPI → Streamlit Dashboard
                                                                ↓
                                                    RL Recommender (DQN)
```

### System Components

| Component | Technology | Purpose |
|-----------|-----------|---------|
| Data Pipeline | Python, Pandas, SQLite | ETL: ingest, clean, transform, store |
| Behavior Prediction | Markov Chain + XGBoost | Predict next app usage |
| Productivity Model | XGBoost + LightGBM | Forecast productivity score |
| Mood Prediction | PyTorch Neural Network | Classify mood state |
| Anomaly Detection | Isolation Forest | Detect burnout & addiction spikes |
| Explainability | SHAP | Explain model predictions |
| RL Recommender | Deep Q-Network (PyTorch) | Smart productivity recommendations |
| Backend API | FastAPI | RESTful prediction endpoints |
| Dashboard | Streamlit + Plotly | Interactive analytics & predictions |
| Deployment | Docker Compose | Containerized two-service stack |

---

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- pip

### Installation

```bash
# Clone the repository
git clone <your-repo-url>
cd project2

# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

### 1. Generate Data & Train Models

```bash
python -m src.train
```

This will:
- Generate 90 days of synthetic behavioral data
- Run the ETL pipeline
- Engineer features
- Train all ML models (XGBoost, LightGBM, PyTorch NN, Isolation Forest, DQN)
- Save model artifacts to `models/`

### 2. Start the API

```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

API docs available at: `http://localhost:8000/docs`

### 3. Start the Dashboard

```bash
streamlit run dashboard/app.py
```

Dashboard at: `http://localhost:8501`

### 4. Docker Deployment

```bash
docker-compose up --build
```

---

## 📊 Dashboard Features

- **Overview Metrics** — Total sessions, avg productivity, mood distribution
- **Productivity Timeline** — Interactive time-series visualization
- **App Usage Heatmap** — Hour × App usage patterns
- **Distraction Analysis** — Trend lines and patterns
- **Live Predictions** — Next app, productivity forecast, mood, anomaly status
- **AI Recommendations** — RL-driven suggestions with confidence
- **Explainability** — SHAP feature importance plots

---

## 🤖 Models & Metrics

| Model | Task | Key Metrics |
|-------|------|-------------|
| Markov Chain | Next app prediction | Transition probabilities |
| XGBoost Classifier | Next app category | Accuracy, F1 |
| XGBoost Regressor | Productivity forecast | MAE, RMSE, R² |
| LightGBM Regressor | Productivity forecast | MAE, RMSE, R² |
| PyTorch NN | Mood classification | Accuracy, F1, Confusion Matrix |
| Isolation Forest | Anomaly detection | Precision, Recall |
| Deep Q-Network | Recommendations | Avg reward per episode |

---

## 📁 Project Structure

```
├── README.md
├── requirements.txt
├── config.py
├── Dockerfile.api
├── Dockerfile.dashboard
├── docker-compose.yml
├── data/
│   ├── raw/
│   └── processed/
├── src/
│   ├── data_generator.py
│   ├── pipeline.py
│   ├── feature_engineering.py
│   ├── explainability.py
│   ├── train.py
│   └── models/
│       ├── behavior_predictor.py
│       ├── productivity_model.py
│       ├── mood_model.py
│       ├── anomaly_detector.py
│       └── rl_recommender.py
├── api/
│   └── main.py
├── dashboard/
│   └── app.py
├── models/
└── tests/
    └── test_pipeline.py
```

---

## 🔮 Future Enhancements

- **Graph Neural Networks** — Model app relationship graphs
- **LSTM / Transformer** — Sequence-based behavior prediction
- **Real data integration** — RescueTime API, Google Digital Wellbeing
- **PostgreSQL** — Production database with Airflow orchestration
- **Cloud deployment** — AWS/GCP with CI/CD pipeline
- **Mobile app** — React Native companion app

---

## 📜 License

MIT License

---

## 👤 Author

**Sarthak G** — Data Scientist & Analyst

*Built as an industry-grade portfolio project demonstrating data engineering, machine learning, deep learning, reinforcement learning, deployment, and product thinking.*
