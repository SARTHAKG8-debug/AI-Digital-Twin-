# AI Digital Twin — Build Walkthrough

## What Was Built

A complete, industry-grade **AI Digital Twin** system with 20+ files across 9 components:

| Component | Files | Status |
|-----------|-------|--------|
| Data Generator | [data_generator.py](file:///d:/coding/data%20science/project2/src/data_generator.py) | ✅ 90 days synthetic data |
| ETL Pipeline | [pipeline.py](file:///d:/coding/data%20science/project2/src/pipeline.py) | ✅ Ingest → Clean → Transform → SQLite |
| Feature Engineering | [feature_engineering.py](file:///d:/coding/data%20science/project2/src/feature_engineering.py) | ✅ 25+ engineered features |
| Behavior Predictor | [behavior_predictor.py](file:///d:/coding/data%20science/project2/src/models/behavior_predictor.py) | ✅ Markov Chain + XGBoost |
| Productivity Model | [productivity_model.py](file:///d:/coding/data%20science/project2/src/models/productivity_model.py) | ✅ XGBoost + LightGBM ensemble |
| Mood Model | [mood_model.py](file:///d:/coding/data%20science/project2/src/models/mood_model.py) | ✅ PyTorch NN (3 hidden layers) |
| Anomaly Detector | [anomaly_detector.py](file:///d:/coding/data%20science/project2/src/models/anomaly_detector.py) | ✅ Isolation Forest |
| RL Recommender | [rl_recommender.py](file:///d:/coding/data%20science/project2/src/models/rl_recommender.py) | ✅ Deep Q-Network (500 episodes) |
| Explainability | [explainability.py](file:///d:/coding/data%20science/project2/src/explainability.py) | ✅ SHAP plots generated |
| FastAPI Backend | [main.py](file:///d:/coding/data%20science/project2/api/main.py) | ✅ 9 endpoints |
| Streamlit Dashboard | [app.py](file:///d:/coding/data%20science/project2/dashboard/app.py) | ✅ 6 pages, dark theme |
| Docker | [docker-compose.yml](file:///d:/coding/data%20science/project2/docker-compose.yml) | ✅ Two-service stack |

---

## Verification Results

### Training Pipeline
All 7 steps completed successfully via `python -m src.train`:
- Generated 2000+ behavioral sessions across 90 days
- Engineered 25+ features (time, behavioral, psychological)
- RL agent reward improved from ~7 → ~18 over 500 episodes
- SHAP explanation plots saved

### Tests
All `pytest` tests passed (exit code 0):
- Data generation, feature engineering, pipeline cleaning
- Model initialization for all 5 models
- Value range validation

### API
FastAPI app imports correctly with all 9 routes:
`/health`, `/predict/next-app`, `/predict/productivity`, `/predict/mood`, `/detect/anomaly`, `/recommend`, `/analytics/summary`, `/analytics/timeline`, `/analytics/heatmap`

---

## How To Run

```bash
# 1. Train models (generates data + trains all models)
python -m src.train

# 2. Start API (in one terminal)
uvicorn api.main:app --reload --port 8000

# 3. Start Dashboard (in another terminal)
streamlit run dashboard/app.py

# 4. Or use Docker
docker-compose up --build
```
