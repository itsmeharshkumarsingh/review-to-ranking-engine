import json
import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import requests
import streamlit as st

_raw_api_url = os.getenv("API_URL", "http://localhost:8000").strip().rstrip("/")
API_URL = _raw_api_url if _raw_api_url.startswith(("http://", "https://")) else f"https://{_raw_api_url}"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

st.set_page_config(page_title="Review-to-Ranking Decision Engine", layout="wide")
st.title("Review-to-Ranking Decision Engine")
st.caption("Applied NLP (LDA, TextRank, Word2Vec/SBERT, Aspect Sentiment) + SWARA–TOPSIS Multi-Criteria Optimization")

# Sidebar Controls
st.sidebar.header("Configuration")
embedding_backend = st.sidebar.selectbox(
    "Embedding Backend",
    ["word2vec", "sbert"],
    index=0,
    help="Cloud free tier (512 MB RAM) runs Word2Vec. Run locally via Docker for PyTorch SBERT.",
)
if embedding_backend == "sbert" and "onrender.com" in API_URL:
    st.sidebar.warning("SBERT exceeds Render's 512 MB free-tier RAM limit. Falling back to Word2Vec on cloud demo.")
    embedding_backend = "word2vec"

use_sentiment = st.sidebar.checkbox("Enable Aspect-Level Sentiment Polarity", value=True)
uploaded_file = st.sidebar.file_uploader("Upload Reviews CSV (column: review_text)", type=["csv"])

# Load default dataset and expert weights
default_csv = DATA_DIR / "sample_reviews.csv"
default_json = DATA_DIR / "expert_swara_weights.json"

if uploaded_file is not None:
    df_reviews = pd.read_csv(uploaded_file)
elif default_csv.exists():
    df_reviews = pd.read_csv(default_csv)
else:
    df_reviews = pd.DataFrame({"review_text": ["Cooling is fast and quiet.", "Delivery was delayed and noisy."]})

if "review_text" not in df_reviews.columns:
    st.error("Uploaded CSV must contain a 'review_text' column.")
    st.stop()

if default_json.exists():
    config = json.loads(default_json.read_text(encoding="utf-8"))
else:
    config = {
        "criteria": ["Price", "Cooling", "Noise", "Service"],
        "criteria_seeds": {
            "Price": ["price", "affordable", "budget"],
            "Cooling": ["cooling", "fresh", "freezer"],
            "Noise": ["noise", "noisy", "quiet"],
            "Service": ["delivery", "service", "warranty"],
        },
        "expert_swara_weights": [0.30, 0.35, 0.20, 0.15],
        "benefit_mask": [False, True, False, True],
        "alternatives": ["P1", "P2", "P3"],
        "decision_matrix": [[450, 9.1, 36, 7.2], [540, 8.2, 44, 8.9], [380, 8.0, 46, 7.8]],
    }

st.subheader(f"Loaded Reviews ({len(df_reviews)} rows)")
st.dataframe(df_reviews.head(5), use_container_width=True)

col_btn1, col_btn2 = st.columns(2)
run_single = col_btn1.button("Run Pipeline Analysis", type="primary", use_container_width=True)
run_ablation = col_btn2.button("Run 4-Way Baseline Ablation", use_container_width=True)

payload = {
    "reviews": df_reviews["review_text"].dropna().astype(str).tolist(),
    "criteria_seeds": config["criteria_seeds"],
    "decision_matrix": config["decision_matrix"],
    "benefit_mask": config["benefit_mask"],
    "expert_weights": config["expert_swara_weights"],
    "alternatives": config["alternatives"],
    "embedding_backend": embedding_backend,
    "use_sentiment": use_sentiment,
}

if run_single:
    with st.spinner("Running NLP & TOPSIS pipeline (may take ~50s if backend is waking up)..."):
        try:
            resp = requests.post(f"{API_URL}/analyze", json=payload, timeout=120)
            resp.raise_for_status()
            data = resp.json()
        except requests.RequestException as exc:
            st.error(f"Backend request failed: {exc}")
            st.stop()

    m1, m2, m3 = st.columns(3)
    m1.metric("Filtered Reviews", data["filtered_review_count"])
    m2.metric("Mean Deviation (D̄)", f"{data['validation_metrics']['mean_deviation']:.4f}")
    m3.metric("Spearman Correlation (ρ)", f"{data['validation_metrics']['spearman_rho']:.4f}")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Derived Criterion Weights")
        w_df = pd.DataFrame(
            {"Criterion": list(data["criterion_weights"].keys()), "Weight": list(data["criterion_weights"].values())}
        )
        st.plotly_chart(px.bar(w_df, x="Criterion", y="Weight", text_auto=".3f"), use_container_width=True)
    with c2:
        st.subheader("TOPSIS Ranking Comparison")
        rank_df = pd.DataFrame({
            "Alternative": config["alternatives"],
            "Expert Score": data["expert_topsis"]["scores"],
            "Expert Rank": data["expert_topsis"]["ranks"],
            "Review Score": data["review_topsis"]["scores"],
            "Review Rank": data["review_topsis"]["ranks"],
        })
        st.dataframe(rank_df, use_container_width=True)

if run_ablation:
    with st.spinner("Running 4-way baseline comparison..."):
        try:
            resp = requests.post(f"{API_URL}/compare-baselines", json=payload, timeout=180)
            resp.raise_for_status()
            baselines = resp.json()["baselines"]
        except requests.RequestException as exc:
            st.error(f"Backend request failed: {exc}")
            st.stop()

    summary_rows = []
    for name, res in baselines.items():
        summary_rows.append({
            "Model": name,
            "Mean Deviation (D̄)": round(res["metrics"]["mean_deviation"], 4),
            "Spearman ρ vs Expert": round(res["metrics"]["spearman_rho"], 4),
            "Top Ranked": config["alternatives"][res["ranks"].index(1)],
        })

    st.subheader("Ablation Benchmark Table")
    summary_df = pd.DataFrame(summary_rows)
    st.dataframe(summary_df, use_container_width=True)
    st.plotly_chart(
        px.bar(summary_df, x="Model", y="Mean Deviation (D̄)", title="Ranking Discrimination Power (Higher is Better)"),
        use_container_width=True,
    )