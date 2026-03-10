"""
Streamlit Dashboard for AI Digital Twin
Interactive analytics, predictions, and recommendations.
"""
import sys
from pathlib import Path
from datetime import datetime

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import json

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

# ─── Page Config ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="AI Digital Twin",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    .stApp {
        font-family: 'Inter', sans-serif;
    }

    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 2rem;
        box-shadow: 0 8px 32px rgba(102, 126, 234, 0.3);
    }

    .main-header h1 {
        font-size: 2.2rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }

    .main-header p {
        font-size: 1.1rem;
        opacity: 0.9;
        font-weight: 300;
    }

    .metric-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        padding: 1.5rem;
        border-radius: 12px;
        border: 1px solid rgba(255,255,255,0.1);
        color: white;
        text-align: center;
        box-shadow: 0 4px 16px rgba(0,0,0,0.2);
        transition: transform 0.2s ease;
    }

    .metric-card:hover {
        transform: translateY(-2px);
    }

    .metric-card .value {
        font-size: 2rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea, #764ba2);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .metric-card .label {
        font-size: 0.85rem;
        opacity: 0.7;
        margin-top: 0.3rem;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    .prediction-card {
        background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
        padding: 1.5rem;
        border-radius: 12px;
        color: white;
        margin: 0.5rem 0;
        border-left: 4px solid #667eea;
    }

    .recommendation-card {
        background: linear-gradient(135deg, #134e5e 0%, #71b280 100%);
        padding: 1.5rem;
        border-radius: 12px;
        color: white;
        margin: 0.5rem 0;
    }

    .anomaly-alert {
        background: linear-gradient(135deg, #e74c3c 0%, #c0392b 100%);
        padding: 1.2rem;
        border-radius: 12px;
        color: white;
        margin: 0.5rem 0;
        font-weight: 500;
    }

    .section-header {
        font-size: 1.4rem;
        font-weight: 600;
        margin: 1.5rem 0 1rem 0;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid #667eea;
    }

    div[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
    }

    div[data-testid="stSidebar"] .stMarkdown {
        color: white;
    }
</style>
""", unsafe_allow_html=True)

# ─── API Helper ───────────────────────────────────────────────────────────────

API_URL = config.API_BASE_URL


def api_get(endpoint: str):
    """Make a GET request to the API."""
    try:
        resp = requests.get(f"{API_URL}{endpoint}", timeout=5)
        resp.raise_for_status()
        return resp.json()
    except Exception:
        return None


def api_post(endpoint: str, data: dict):
    """Make a POST request to the API."""
    try:
        resp = requests.post(f"{API_URL}{endpoint}", json=data, timeout=5)
        resp.raise_for_status()
        return resp.json()
    except Exception:
        return None


# ─── Direct Model Loading (for Streamlit Cloud / standalone mode) ──────────

@st.cache_resource
def load_models_direct():
    """Load ML models directly when API is not available."""
    models = {}
    try:
        from src.models.behavior_predictor import BehaviorPredictor
        bp = BehaviorPredictor()
        bp.load()
        models["behavior"] = bp
    except Exception:
        pass
    try:
        from src.models.productivity_model import ProductivityModel
        pm = ProductivityModel()
        pm.load()
        models["productivity"] = pm
    except Exception:
        pass
    try:
        from src.models.mood_model import MoodModel
        mm = MoodModel()
        mm.load()
        models["mood"] = mm
    except Exception:
        pass
    try:
        from src.models.anomaly_detector import AnomalyDetector
        ad = AnomalyDetector()
        ad.load()
        models["anomaly"] = ad
    except Exception:
        pass
    try:
        from src.models.rl_recommender import RLRecommender
        rl = RLRecommender()
        rl.load()
        models["rl"] = rl
    except Exception:
        pass
    return models


def predict_direct(model_key: str, features: dict, models: dict):
    """Make predictions using locally loaded models."""
    m = models.get(model_key)
    if m is None:
        return None
    try:
        if model_key == "behavior":
            return m.predict(features)
        elif model_key == "productivity":
            return m.predict(features)
        elif model_key == "mood":
            return m.predict(features)
        elif model_key == "anomaly":
            return m.predict(features)
        elif model_key == "rl":
            return m.recommend(features)
    except Exception:
        return None


def smart_predict(endpoint: str, features: dict, model_key: str, local_models: dict):
    """Try API first, fall back to direct model loading."""
    result = api_post(endpoint, features)
    if result:
        return result
    return predict_direct(model_key, features, local_models)


# ─── Load Data Directly (fallback when API is not running) ─────────────────

@st.cache_data(ttl=300)
def load_processed_data():
    """Load processed features data."""
    features_path = config.PROCESSED_DATA_DIR / "features.csv"
    if features_path.exists():
        return pd.read_csv(features_path)
    return None


@st.cache_data(ttl=300)
def load_metrics():
    """Load training metrics."""
    metrics_path = config.DATA_DIR / "training_metrics.json"
    if metrics_path.exists():
        with open(metrics_path) as f:
            return json.load(f)
    return None


# ─── Sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 🧠 AI Digital Twin")
    st.markdown("---")

    page = st.radio(
        "Navigation",
        ["📊 Overview", "📈 Productivity", "📱 App Usage", "🔮 Predictions", "🤖 Recommendations", "🔍 Explainability"],
        index=0,
    )

    st.markdown("---")

    # API status
    health = api_get("/health")
    if health:
        st.success("🟢 API Connected")
        models = health.get("models_loaded", {})
        loaded = sum(1 for v in models.values() if v)
        st.caption(f"{loaded}/{len(models)} models loaded")
    else:
        st.warning("🟡 API Offline — Using local data")

    st.markdown("---")
    st.caption("Built with ❤️ by Sarthak G")
    st.caption(f"v1.0.0 • {datetime.now().strftime('%Y-%m-%d')}")

# ─── Load Data ────────────────────────────────────────────────────────────────

df = load_processed_data()
metrics = load_metrics()
local_models = load_models_direct()

if df is None:
    st.error("⚠️ No data found. Please run `python -m src.train` first to generate data and train models.")
    st.stop()

df["timestamp"] = pd.to_datetime(df["timestamp"])

# ─── Header ───────────────────────────────────────────────────────────────────

st.markdown("""
<div class="main-header">
    <h1>🧠 AI Digital Twin Dashboard</h1>
    <p>Predicting Human Decisions Using Behavioral Data</p>
</div>
""", unsafe_allow_html=True)


# ─── Page: Overview ──────────────────────────────────────────────────────────

if page == "📊 Overview":
    # Metric cards
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="value">{len(df):,}</div>
            <div class="label">Total Sessions</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        avg_prod = df["productivity_score"].mean()
        st.markdown(f"""
        <div class="metric-card">
            <div class="value">{avg_prod:.1%}</div>
            <div class="label">Avg Productivity</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        total_hours = df["duration_min"].sum() / 60
        st.markdown(f"""
        <div class="metric-card">
            <div class="value">{total_hours:.0f}h</div>
            <div class="label">Total Screen Time</div>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        n_days = df["timestamp"].dt.date.nunique()
        st.markdown(f"""
        <div class="metric-card">
            <div class="value">{n_days}</div>
            <div class="label">Days Tracked</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Charts
    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown('<p class="section-header">📱 App Category Distribution</p>', unsafe_allow_html=True)
        cat_counts = df["app_category"].value_counts()
        color_map = {
            "productivity": "#667eea",
            "communication": "#764ba2",
            "social_media": "#e74c3c",
            "entertainment": "#f39c12",
            "utilities": "#3498db",
            "health": "#2ecc71",
        }
        fig_cat = px.pie(
            names=cat_counts.index,
            values=cat_counts.values,
            color=cat_counts.index,
            color_discrete_map=color_map,
            hole=0.4,
        )
        fig_cat.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="white"),
            showlegend=True,
            legend=dict(font=dict(size=12)),
            margin=dict(t=20, b=20),
            height=350,
        )
        st.plotly_chart(fig_cat, use_container_width=True)

    with col_right:
        st.markdown('<p class="section-header">😊 Mood Distribution</p>', unsafe_allow_html=True)
        mood_counts = df["mood_label"].value_counts()
        mood_colors = {
            "happy": "#2ecc71",
            "neutral": "#3498db",
            "stressed": "#e74c3c",
            "tired": "#95a5a6",
        }
        fig_mood = px.bar(
            x=mood_counts.index,
            y=mood_counts.values,
            color=mood_counts.index,
            color_discrete_map=mood_colors,
            labels={"x": "Mood", "y": "Count"},
        )
        fig_mood.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="white"),
            showlegend=False,
            xaxis=dict(showgrid=False),
            yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.1)"),
            margin=dict(t=20, b=20),
            height=350,
        )
        st.plotly_chart(fig_mood, use_container_width=True)

    # Model metrics
    if metrics:
        st.markdown('<p class="section-header">🤖 Model Performance</p>', unsafe_allow_html=True)
        cols = st.columns(4)

        with cols[0]:
            bp = metrics.get("behavior_prediction", {})
            st.metric("Behavior Prediction Accuracy", f"{bp.get('accuracy', 0):.1%}")
            st.metric("Behavior F1 Score", f"{bp.get('f1_weighted', 0):.1%}")

        with cols[1]:
            pp = metrics.get("productivity_prediction", {}).get("ensemble", {})
            st.metric("Productivity MAE", f"{pp.get('mae', 0):.4f}")
            st.metric("Productivity R²", f"{pp.get('r2', 0):.4f}")

        with cols[2]:
            mp = metrics.get("mood_prediction", {})
            st.metric("Mood Accuracy", f"{mp.get('accuracy', 0):.1%}")
            st.metric("Mood F1 Score", f"{mp.get('f1_weighted', 0):.1%}")

        with cols[3]:
            ad = metrics.get("anomaly_detection", {})
            st.metric("Anomalies Detected", ad.get("anomalies_detected", 0))
            st.metric("Anomaly Rate", f"{ad.get('anomaly_rate', 0):.1%}")


# ─── Page: Productivity ──────────────────────────────────────────────────────

elif page == "📈 Productivity":
    st.markdown('<p class="section-header">📈 Productivity Timeline</p>', unsafe_allow_html=True)

    df["date"] = df["timestamp"].dt.date
    daily_prod = df.groupby("date").agg(
        avg_productivity=("productivity_score", "mean"),
        total_duration=("duration_min", "sum"),
        sessions=("productivity_score", "count"),
    ).reset_index()

    fig_timeline = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        subplot_titles=("Daily Productivity Score", "Daily Screen Time (hours)"),
        vertical_spacing=0.12,
    )

    fig_timeline.add_trace(
        go.Scatter(
            x=daily_prod["date"],
            y=daily_prod["avg_productivity"],
            mode="lines+markers",
            name="Productivity",
            line=dict(color="#667eea", width=2),
            marker=dict(size=4),
            fill="tozeroy",
            fillcolor="rgba(102, 126, 234, 0.1)",
        ),
        row=1, col=1,
    )

    # Add trend line
    z = np.polyfit(range(len(daily_prod)), daily_prod["avg_productivity"], 1)
    p = np.poly1d(z)
    fig_timeline.add_trace(
        go.Scatter(
            x=daily_prod["date"],
            y=p(range(len(daily_prod))),
            mode="lines",
            name="Trend",
            line=dict(color="#e74c3c", width=2, dash="dash"),
        ),
        row=1, col=1,
    )

    fig_timeline.add_trace(
        go.Bar(
            x=daily_prod["date"],
            y=daily_prod["total_duration"] / 60,
            name="Screen Time",
            marker_color="#764ba2",
            opacity=0.7,
        ),
        row=2, col=1,
    )

    fig_timeline.update_layout(
        height=600,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="white"),
        showlegend=True,
        legend=dict(orientation="h", y=1.12),
        margin=dict(t=60),
    )
    fig_timeline.update_xaxes(showgrid=False)
    fig_timeline.update_yaxes(showgrid=True, gridcolor="rgba(255,255,255,0.1)")

    st.plotly_chart(fig_timeline, use_container_width=True)

    # Productivity by hour
    st.markdown('<p class="section-header">🕐 Productivity by Hour</p>', unsafe_allow_html=True)

    hourly_prod = df.groupby("hour")["productivity_score"].mean().reset_index()
    fig_hourly = px.bar(
        hourly_prod,
        x="hour",
        y="productivity_score",
        color="productivity_score",
        color_continuous_scale="Viridis",
        labels={"hour": "Hour of Day", "productivity_score": "Avg Productivity"},
    )
    fig_hourly.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="white"),
        xaxis=dict(showgrid=False, dtick=1),
        yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.1)"),
        height=400,
    )
    st.plotly_chart(fig_hourly, use_container_width=True)


# ─── Page: App Usage ─────────────────────────────────────────────────────────

elif page == "📱 App Usage":
    st.markdown('<p class="section-header">🔥 App Usage Heatmap</p>', unsafe_allow_html=True)

    heatmap_data = df.groupby(["hour", "app_category"]).size().reset_index(name="count")
    heatmap_pivot = heatmap_data.pivot(index="app_category", columns="hour", values="count").fillna(0)

    fig_heatmap = px.imshow(
        heatmap_pivot,
        labels=dict(x="Hour of Day", y="App Category", color="Sessions"),
        color_continuous_scale="Magma",
        aspect="auto",
    )
    fig_heatmap.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="white"),
        height=400,
        margin=dict(t=20),
    )
    st.plotly_chart(fig_heatmap, use_container_width=True)

    # Distraction patterns
    st.markdown('<p class="section-header">⚡ Distraction Patterns</p>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        hourly_distraction = df.groupby("hour")["distraction_rate"].mean().reset_index()
        fig_dist = px.area(
            hourly_distraction,
            x="hour",
            y="distraction_rate",
            labels={"hour": "Hour", "distraction_rate": "Distraction Rate"},
            color_discrete_sequence=["#e74c3c"],
        )
        fig_dist.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="white"),
            xaxis=dict(showgrid=False, dtick=2),
            yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.1)"),
            height=350,
            title="Distraction Rate by Hour",
        )
        st.plotly_chart(fig_dist, use_container_width=True)

    with col2:
        # Top distracting apps
        distraction_apps = df[df["app_category"].isin(["social_media", "entertainment"])]
        top_apps = distraction_apps["app_used"].value_counts().head(8)
        fig_top = px.bar(
            x=top_apps.values,
            y=top_apps.index,
            orientation="h",
            color=top_apps.values,
            color_continuous_scale="Reds",
            labels={"x": "Sessions", "y": "App"},
        )
        fig_top.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="white"),
            xaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.1)"),
            yaxis=dict(showgrid=False),
            height=350,
            title="Top Distracting Apps",
            showlegend=False,
        )
        st.plotly_chart(fig_top, use_container_width=True)


# ─── Page: Predictions ───────────────────────────────────────────────────────

elif page == "🔮 Predictions":
    st.markdown('<p class="section-header">🔮 Live Predictions</p>', unsafe_allow_html=True)

    # Use sliders for input
    col1, col2, col3 = st.columns(3)

    with col1:
        pred_hour = st.slider("Hour of Day", 0, 23, datetime.now().hour)
        pred_dow = st.slider("Day of Week (0=Mon)", 0, 6, datetime.now().weekday())

    with col2:
        pred_typing = st.slider("Typing Speed (WPM)", 0, 150, 60)
        pred_duration = st.slider("Session Duration (min)", 1, 120, 30)

    with col3:
        pred_productivity = st.slider("Current Productivity", 0.0, 1.0, 0.6, 0.05)
        pred_distraction = st.slider("Distraction Rate", 0.0, 1.0, 0.2, 0.05)

    # Build features
    features = {
        "hour": pred_hour,
        "day_of_week": pred_dow,
        "is_weekend": 1 if pred_dow >= 5 else 0,
        "hour_sin": float(np.sin(2 * np.pi * pred_hour / 24)),
        "hour_cos": float(np.cos(2 * np.pi * pred_hour / 24)),
        "dow_sin": float(np.sin(2 * np.pi * pred_dow / 7)),
        "dow_cos": float(np.cos(2 * np.pi * pred_dow / 7)),
        "duration_min": pred_duration,
        "typing_speed_wpm": pred_typing,
        "mouse_clicks": pred_duration * 2,
        "location_encoded": 1,
        "time_bin_encoded": 1 if 6 <= pred_hour < 12 else 2 if 12 <= pred_hour < 18 else 3 if 18 <= pred_hour < 24 else 0,
        "app_category_encoded": 0,
        "app_switch_freq": 0.3,
        "focus_duration": pred_duration,
        "distraction_rate": pred_distraction,
        "typing_rhythm_var": 5.0,
        "mouse_intensity": 2.0,
        "session_length_encoded": 2,
        "rolling_productivity_avg": pred_productivity,
        "productivity_trend": 0.0,
        "addiction_score": pred_distraction * 0.5,
        "burnout_index": (1 - pred_productivity) * pred_distraction,
        "prev_app_category_encoded": 0,
        "productivity_score": pred_productivity,
    }

    if st.button("🚀 Generate Predictions", type="primary", use_container_width=True):
        col_a, col_b = st.columns(2)

        with col_a:
            # Next app prediction
            result = smart_predict("/predict/next-app", features, "behavior", local_models)
            if result:
                st.markdown(f"""
                <div class="prediction-card">
                    <h3>📱 Next App Prediction</h3>
                    <p style="font-size: 1.5rem; font-weight: 600;">
                        {result.get('predicted_category', 'N/A').replace('_', ' ').title()}
                    </p>
                    <p>Confidence: {result.get('confidence', 0):.1%}</p>
                </div>
                """, unsafe_allow_html=True)

                # Probability breakdown
                probs = result.get("probabilities", {})
                if probs:
                    fig_probs = px.bar(
                        x=list(probs.values()),
                        y=[k.replace("_", " ").title() for k in probs.keys()],
                        orientation="h",
                        color=list(probs.values()),
                        color_continuous_scale="Viridis",
                    )
                    fig_probs.update_layout(
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font=dict(color="white"),
                        height=250,
                        showlegend=False,
                        title="Category Probabilities",
                        margin=dict(t=40, b=20),
                    )
                    st.plotly_chart(fig_probs, use_container_width=True)
            else:
                st.warning("API not available. Start the API server to use predictions.")

            # Mood prediction
            result = smart_predict("/predict/mood", features, "mood", local_models)
            if result:
                mood_emoji = {"happy": "😊", "neutral": "😐", "stressed": "😰", "tired": "😴"}
                mood = result.get("predicted_mood", "neutral")
                st.markdown(f"""
                <div class="prediction-card">
                    <h3>😊 Mood Prediction</h3>
                    <p style="font-size: 1.5rem; font-weight: 600;">
                        {mood_emoji.get(mood, '😐')} {mood.title()}
                    </p>
                    <p>Confidence: {result.get('confidence', 0):.1%}</p>
                </div>
                """, unsafe_allow_html=True)

        with col_b:
            # Productivity prediction
            result = smart_predict("/predict/productivity", features, "productivity", local_models)
            if result:
                pred_val = result.get("predicted_productivity", 0)
                gauge_color = "#2ecc71" if pred_val > 0.6 else "#f39c12" if pred_val > 0.3 else "#e74c3c"
                st.markdown(f"""
                <div class="prediction-card">
                    <h3>📈 Productivity Forecast</h3>
                    <p style="font-size: 1.5rem; font-weight: 600; color: {gauge_color};">
                        {pred_val:.1%}
                    </p>
                    <p>XGBoost: {result.get('xgboost_prediction', 0):.1%} | LightGBM: {result.get('lightgbm_prediction', 0):.1%}</p>
                </div>
                """, unsafe_allow_html=True)

            # Anomaly detection
            result = smart_predict("/detect/anomaly", features, "anomaly", local_models)
            if result:
                if result.get("is_anomaly"):
                    st.markdown(f"""
                    <div class="anomaly-alert">
                        <h3>⚠️ Anomaly Detected!</h3>
                        <p>Type: {result.get('anomaly_type', 'Unknown').replace('_', ' ').title()}</p>
                        <p>Severity: {result.get('severity', 'unknown').upper()}</p>
                        <p>Score: {result.get('anomaly_score', 0):.4f}</p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown("""
                    <div class="prediction-card" style="border-left-color: #2ecc71;">
                        <h3>✅ Status Normal</h3>
                        <p>No anomalies detected in current session.</p>
                    </div>
                    """, unsafe_allow_html=True)


# ─── Page: Recommendations ───────────────────────────────────────────────────

elif page == "🤖 Recommendations":
    st.markdown('<p class="section-header">🤖 AI-Powered Recommendations</p>', unsafe_allow_html=True)

    st.markdown("""
    The recommendation engine uses **Deep Q-Learning** to learn which actions
    improve your productivity. It considers your current context (time, productivity,
    distraction level) to suggest the best action.
    """)

    col1, col2 = st.columns(2)
    with col1:
        rec_productivity = st.slider("Current Productivity Score", 0.0, 1.0, 0.5, 0.05, key="rec_prod")
        rec_hour = st.slider("Current Hour", 0, 23, 14, key="rec_hour")
        rec_distraction = st.slider("Current Distraction Rate", 0.0, 1.0, 0.3, 0.05, key="rec_dist")

    with col2:
        rec_addiction = st.slider("Addiction Score", 0.0, 1.0, 0.2, 0.05, key="rec_add")
        rec_burnout = st.slider("Burnout Index", 0.0, 1.0, 0.2, 0.05, key="rec_burn")
        rec_focus = st.slider("Focus Duration (min)", 0, 120, 30, key="rec_focus")

    features = {
        "productivity_score": rec_productivity,
        "hour": rec_hour,
        "distraction_rate": rec_distraction,
        "app_category_encoded": 0,
        "typing_speed_wpm": 50,
        "addiction_score": rec_addiction,
        "burnout_index": rec_burnout,
        "focus_duration": rec_focus,
    }

    if st.button("🧠 Get AI Recommendation", type="primary", use_container_width=True):
        result = smart_predict("/recommend", features, "rl", local_models)
        if result:
            action_emoji = {
                "take_break": "☕",
                "switch_task": "🔄",
                "block_distractors": "🚫",
                "start_deep_work": "🎯",
                "continue_current": "▶️",
            }
            action = result.get("recommended_action", "")
            desc = result.get("description", "")
            conf = result.get("confidence", 0)

            st.markdown(f"""
            <div class="recommendation-card">
                <h2>{action_emoji.get(action, '🤖')} {action.replace('_', ' ').title()}</h2>
                <p style="font-size: 1.2rem;">{desc}</p>
                <p>Confidence: {conf:.1%}</p>
            </div>
            """, unsafe_allow_html=True)

            # All actions chart
            all_actions = result.get("all_actions", {})
            if all_actions:
                actions_df = pd.DataFrame([
                    {
                        "action": k.replace("_", " ").title(),
                        "q_value": v["q_value"],
                        "probability": v["probability"],
                    }
                    for k, v in all_actions.items()
                ])

                fig_actions = px.bar(
                    actions_df,
                    x="probability",
                    y="action",
                    orientation="h",
                    color="probability",
                    color_continuous_scale="Tealgrn",
                    labels={"probability": "Probability", "action": "Action"},
                )
                fig_actions.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="white"),
                    height=300,
                    title="Action Probabilities",
                    showlegend=False,
                )
                st.plotly_chart(fig_actions, use_container_width=True)
        else:
            st.warning("API not available. Start the API server to get recommendations.")


# ─── Page: Explainability ────────────────────────────────────────────────────

elif page == "🔍 Explainability":
    st.markdown('<p class="section-header">🔍 Model Explainability (SHAP)</p>', unsafe_allow_html=True)

    st.markdown("""
    SHAP (SHapley Additive exPlanations) shows **why** models make specific predictions.
    Each feature's contribution is visualized, helping you understand the decision process.
    """)

    # Display SHAP plots if they exist
    shap_files = list(config.DATA_DIR.glob("shap_*.png"))

    if shap_files:
        for shap_file in sorted(shap_files):
            name = shap_file.stem.replace("shap_", "").replace("_", " ").title()
            st.markdown(f"#### {name}")
            st.image(str(shap_file), use_container_width=True)
    else:
        st.info("SHAP plots will appear after running `python -m src.train`.")

    # Feature importance from metrics
    if metrics:
        st.markdown("#### 📊 Model Metrics Summary")

        metrics_table = []
        for model_name, model_metrics in metrics.items():
            if isinstance(model_metrics, dict):
                flat = {}
                flat["Model"] = model_name.replace("_", " ").title()
                for k, v in model_metrics.items():
                    if isinstance(v, dict):
                        for kk, vv in v.items():
                            flat[f"{k}_{kk}"] = vv
                    else:
                        flat[k] = v
                metrics_table.append(flat)

        if metrics_table:
            st.dataframe(pd.DataFrame(metrics_table), use_container_width=True)
