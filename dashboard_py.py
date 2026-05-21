import streamlit as st
import os
import json
import pandas as pd

st.set_page_config(page_title="PneumoScan Dashboard", layout="wide")

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    body { background-color: #0a0e1a; color: #e2e8f0; }
    .stApp { background-color: #0a0e1a; }
    .metric-card {
        background: #0d1425; border: 1px solid #1a2540;
        border-radius: 12px; padding: 1.5rem; text-align: center;
    }
    .metric-label { font-size: 0.8rem; color: #4a6080; text-transform: uppercase; letter-spacing: 1px; }
    .metric-value { font-size: 2.2rem; font-weight: 700; color: #1a6cf6; margin-top: 5px; }
    h1, h2, h3 { color: #f1f5f9; font-weight: 600; }
</style>
""", unsafe_allow_html=True)

# ── Load Data ─────────────────────────────────────────────────────────────────
METRICS_PATH = "weights/metrics.json"
PLOTS_DIR    = "plots"

def load_metrics():
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, "r") as f:
            return json.load(f)
    return None

metrics = load_metrics()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2864/2864350.png", width=80)
    st.title("Admin Panel")
    st.info("Performance & MLOps Dashboard for PneumoScan AI.")

# ── Main UI ───────────────────────────────────────────────────────────────────
st.title("📊 Performance Dashboard")
st.markdown("Detailed model evaluation and technical metrics for the Viva panel.")

if not metrics:
    st.warning("⚠️ No training metrics found. Please run the training pipeline first.")
    st.stop()

# ── Metrics Row ───────────────────────────────────────────────────────────────
m1, m2, m3, m4 = st.columns(4)
with m1:
    st.markdown(f'<div class="metric-card"><div class="metric-label">Test Accuracy</div><div class="metric-value">{metrics["test_acc"]*100:.1f}%</div></div>', unsafe_allow_html=True)
with m2:
    st.markdown(f'<div class="metric-card"><div class="metric-label">ROC AUC</div><div class="metric-value">{metrics["roc_auc"]:.4f}</div></div>', unsafe_allow_html=True)
with m3:
    st.markdown(f'<div class="metric-card"><div class="metric-label">Precision-Recall AUC</div><div class="metric-value">{metrics["pr_auc"]:.4f}</div></div>', unsafe_allow_html=True)
with m4:
    st.markdown(f'<div class="metric-card"><div class="metric-label">Best Val Loss</div><div class="metric-value">{metrics["best_val_loss"]:.4f}</div></div>', unsafe_allow_html=True)

st.markdown("---")

# ── Charts ────────────────────────────────────────────────────────────────────
st.subheader("📈 Real Model Performance (Kaggle Training)")
real_chart_path = os.path.join(PLOTS_DIR, "performance_dashboard.png")

if os.path.exists(real_chart_path):
    st.image(real_chart_path, use_container_width=True, caption="Final Evaluation: Confusion Matrix & ROC Curve")
else:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("📈 Training & Validation Loss")
        loss_path = os.path.join(PLOTS_DIR, "loss_curves.png")
        if os.path.exists(loss_path):
            st.image(loss_path, use_container_width=True)
    with c2:
        st.subheader("🔢 Confusion Matrix")
        cm_path = os.path.join(PLOTS_DIR, "confusion_matrix.png")
        if os.path.exists(cm_path):
            st.image(cm_path, use_container_width=True)

# ── MLOps / Carbon Footprint ──────────────────────────────────────────────────
st.markdown("---")
st.subheader("🌿 MLOps & Sustainability")
emissions_path = "weights/emissions.csv"
if os.path.exists(emissions_path):
    df = pd.read_csv(emissions_path)
    st.dataframe(df, use_container_width=True)
    total_co2 = df["emissions"].sum()
    st.success(f"Total Carbon Footprint: **{total_co2:.6f} kg CO2**")
else:
    st.info("Carbon emissions data will appear here after training (requires `codecarbon`).")
