import os
import streamlit as st
import torch
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as T
import numpy as np
import cv2
from PIL import Image
import io
import time
from gradcam_engine import generate_gradcam

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PneumoScan AI",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  /* ── Global ── */
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

  html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background-color: #0a0e1a;
    color: #e2e8f0;
  }

  .stApp { background-color: #0a0e1a; }

  /* ── Hide Streamlit chrome ── */
  #MainMenu, footer, header { visibility: hidden; }
  .block-container { padding: 2rem 3rem 4rem; max-width: 1200px; }

  /* ── Scrollbar ── */
  ::-webkit-scrollbar { width: 6px; }
  ::-webkit-scrollbar-track { background: #0a0e1a; }
  ::-webkit-scrollbar-thumb { background: #1e2d4a; border-radius: 3px; }

  /* ── Header strip ── */
  .header-bar {
    display: flex; align-items: center; justify-content: space-between;
    padding: 1.2rem 0 2rem;
    border-bottom: 1px solid #1a2540;
    margin-bottom: 2.5rem;
  }
  .header-logo {
    display: flex; align-items: center; gap: 12px;
  }
  .logo-icon {
    width: 38px; height: 38px;
    background: linear-gradient(135deg, #1a6cf6 0%, #0ea5e9 100%);
    border-radius: 10px;
    display: flex; align-items: center; justify-content: center;
    font-size: 18px;
  }
  .logo-text { font-size: 1.15rem; font-weight: 600; letter-spacing: -0.3px; color: #f1f5f9; }
  .logo-sub  { font-size: 0.72rem; font-weight: 400; color: #4a6080; letter-spacing: 0.8px; text-transform: uppercase; }
  .badge {
    font-size: 0.68rem; font-weight: 500; letter-spacing: 0.6px;
    padding: 4px 12px; border-radius: 20px;
    background: #0f1f38; border: 1px solid #1a6cf6;
    color: #60a5fa; text-transform: uppercase;
  }

  /* ── Upload zone ── */
  [data-testid="stFileUploader"] {
    background: #0d1425;
    border: 1.5px dashed #1a2e50;
    border-radius: 14px;
    padding: 2rem;
    transition: border-color 0.2s;
  }
  [data-testid="stFileUploader"]:hover { border-color: #1a6cf6; }
  [data-testid="stFileUploader"] label { color: #4a6080 !important; font-size: 0.85rem; }

  /* ── Stat cards ── */
  .stat-card {
    background: #0d1425;
    border: 1px solid #1a2540;
    border-radius: 12px;
    padding: 1.2rem 1.4rem;
  }
  .stat-label {
    font-size: 0.7rem; font-weight: 500; letter-spacing: 1px;
    text-transform: uppercase; color: #4a6080; margin-bottom: 6px;
  }
  .stat-value {
    font-size: 1.9rem; font-weight: 600; font-family: 'JetBrains Mono', monospace;
    letter-spacing: -1px; line-height: 1;
  }
  .stat-value.normal  { color: #22c55e; }
  .stat-value.pneumo  { color: #f97316; }
  .stat-value.neutral { color: #60a5fa; }

  /* ── Result pill ── */
  .result-pill {
    display: inline-flex; align-items: center; gap: 8px;
    padding: 8px 20px; border-radius: 30px;
    font-size: 0.85rem; font-weight: 600; letter-spacing: 0.5px;
    margin-top: 8px;
  }
  .pill-normal { background: #052e16; border: 1px solid #166534; color: #4ade80; }
  .pill-pneumo { background: #1c0a00; border: 1px solid #9a3412; color: #fb923c; }
  .pill-dot { width: 7px; height: 7px; border-radius: 50%; }
  .dot-normal { background: #4ade80; }
  .dot-pneumo { background: #fb923c; }

  /* ── Section heading ── */
  .section-title {
    font-size: 0.72rem; font-weight: 500; letter-spacing: 1.2px;
    text-transform: uppercase; color: #4a6080;
    margin-bottom: 1rem; padding-bottom: 8px;
    border-bottom: 1px solid #1a2540;
  }

  /* ── Confidence bar ── */
  .conf-bar-bg {
    background: #0d1e35; border-radius: 4px; height: 6px;
    margin-top: 8px; overflow: hidden;
  }
  .conf-bar-fill {
    height: 100%; border-radius: 4px;
    transition: width 0.6s ease;
  }

  /* ── Image panel ── */
  .img-panel {
    background: #0d1425;
    border: 1px solid #1a2540;
    border-radius: 12px;
    padding: 1rem;
    text-align: center;
  }
  .img-caption {
    font-size: 0.7rem; font-weight: 500; color: #4a6080;
    text-transform: uppercase; letter-spacing: 0.8px; margin-top: 8px;
  }

  /* ── Divider ── */
  hr { border-color: #1a2540 !important; margin: 2rem 0; }

  /* ── Buttons ── */
  .stButton > button {
    background: #1a6cf6 !important;
    color: #fff !important;
    border: none !important;
    border-radius: 8px !important;
    font-size: 0.88rem !important;
    font-weight: 500 !important;
    padding: 0.55rem 1.4rem !important;
    transition: opacity 0.15s !important;
  }
  .stButton > button:hover { opacity: 0.85 !important; }

  /* ── Info boxes ── */
  .info-box {
    background: #060f20; border-left: 3px solid #1a6cf6;
    border-radius: 0 8px 8px 0; padding: 0.9rem 1.1rem;
    font-size: 0.83rem; color: #94a3b8; line-height: 1.6;
  }
  .warn-box {
    background: #1c0a00; border-left: 3px solid #f97316;
    border-radius: 0 8px 8px 0; padding: 0.9rem 1.1rem;
    font-size: 0.83rem; color: #94a3b8; line-height: 1.6;
  }

  /* ── Metric grid ── */
  .metric-row { display: flex; gap: 12px; margin-bottom: 1.5rem; }
  .metric-row .stat-card { flex: 1; }

  /* ── Spinner override ── */
  .stSpinner > div { border-top-color: #1a6cf6 !important; }
</style>
""", unsafe_allow_html=True)

# ── Constants ─────────────────────────────────────────────────────────────────
BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH   = os.path.join(BASE_DIR, "weights", "pneumoscan_densenet121.pth")
CLASSES      = ["Normal", "Pneumonia"]
IMG_SIZE     = 224
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TARGET_LAYER = "features.denseblock4.denselayer16.conv2"   # last conv in DenseNet-121

# ── Model loader (cached) ─────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    model = models.densenet121(weights=None)
    model.classifier = torch.nn.Sequential(
        torch.nn.Dropout(0.3),
        torch.nn.Linear(1024, 2)
    )
    state = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state)
    model.to(DEVICE).eval()
    return model

# ── Preprocessing ─────────────────────────────────────────────────────────────
def preprocess(img: Image.Image) -> torch.Tensor:
    arr = np.array(img.convert("L"))           # grayscale
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    arr   = clahe.apply(arr)
    arr   = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    pil   = Image.fromarray(arr)

    tfm = T.Compose([
        T.Resize((IMG_SIZE, IMG_SIZE)),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406],
                    [0.229, 0.224, 0.225]),
    ])
    return tfm(pil).unsqueeze(0).to(DEVICE)

# ── Inference ─────────────────────────────────────────────────────────────────
@torch.no_grad()
def predict(model, tensor: torch.Tensor):
    logits = model(tensor)
    probs  = F.softmax(logits, dim=1).squeeze().cpu().numpy()
    idx    = int(np.argmax(probs))
    return CLASSES[idx], float(probs[idx]) * 100, probs

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="header-bar">
  <div class="header-logo">
    <div class="logo-icon">🫁</div>
    <div>
      <div class="logo-text">PneumoScan AI</div>
      <div class="logo-sub">Chest X-Ray Diagnostic System</div>
    </div>
  </div>
  <div class="badge">DenseNet-121 · Grad-CAM</div>
</div>
""", unsafe_allow_html=True)

# ── Layout ────────────────────────────────────────────────────────────────────
col_upload, col_results = st.columns([1, 1.6], gap="large")

# ── Upload panel ──────────────────────────────────────────────────────────────
with col_upload:
    st.markdown('<div class="section-title">Upload X-Ray</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader(
        "Drag & drop or click to browse",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed",
    )

    st.markdown('<div style="height:1rem"></div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="info-box">
      Accepts standard JPEG/PNG chest X-ray images.<br>
      CLAHE contrast enhancement is applied automatically before inference.
    </div>
    """, unsafe_allow_html=True)

    if uploaded:
        img = Image.open(uploaded).convert("RGB")
        st.markdown('<div style="height:1.2rem"></div>', unsafe_allow_html=True)
        st.markdown('<div class="img-panel">', unsafe_allow_html=True)
        st.image(img, width="stretch")
        st.markdown(f'<div class="img-caption">Input · {img.size[0]}×{img.size[1]}px</div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

# ── Results panel ─────────────────────────────────────────────────────────────
with col_results:
    st.markdown('<div class="section-title">Diagnostic Report</div>', unsafe_allow_html=True)

    if not uploaded:
        st.markdown("""
        <div style="height:220px; display:flex; align-items:center; justify-content:center;
                    color:#1e2d4a; font-size:0.85rem; text-align:center; line-height:1.8;">
          Upload an X-ray on the left<br>to generate a diagnostic report.
        </div>
        """, unsafe_allow_html=True)
    else:
        # ── Run inference ──────────────────────────────────────────────────
        with st.spinner("Running inference…"):
            t0    = time.time()
            model = load_model()
            
            if model is None:
                st.error("🚨 **Model Weights Not Found**")
                st.markdown(f"""
                <div class="warn-box">
                  The model file <code>{MODEL_PATH}</code> is missing.<br><br>
                  <b>How to fix:</b><br>
                  1. Place your Kaggle dataset in the <code>data/</code> folder.<br>
                  2. Run <code>python train_py.py</code> to train the model.<br>
                  3. Once training is complete, the weights will be saved automatically.
                </div>
                """, unsafe_allow_html=True)
                st.stop()

            tensor = preprocess(img)
            label, conf, probs = predict(model, tensor)
            elapsed = (time.time() - t0) * 1000

        is_pneumo = label == "Pneumonia"
        pill_cls  = "pill-pneumo" if is_pneumo else "pill-normal"
        dot_cls   = "dot-pneumo"  if is_pneumo else "dot-normal"
        val_cls   = "pneumo"      if is_pneumo else "normal"
        bar_clr   = "#f97316"     if is_pneumo else "#22c55e"

        # ── Metric row ────────────────────────────────────────────────────
        st.markdown(f"""
        <div class="metric-row">
          <div class="stat-card">
            <div class="stat-label">Diagnosis</div>
            <div class="stat-value {val_cls}">{label}</div>
            <div class="result-pill {pill_cls}">
              <div class="pill-dot {dot_cls}"></div>
              {'HIGH RISK' if is_pneumo else 'CLEAR'}
            </div>
          </div>
          <div class="stat-card">
            <div class="stat-label">Confidence</div>
            <div class="stat-value neutral">{conf:.1f}<span style="font-size:1rem;color:#4a6080">%</span></div>
            <div class="conf-bar-bg">
              <div class="conf-bar-fill" style="width:{conf:.1f}%;background:{bar_clr};"></div>
            </div>
          </div>
          <div class="stat-card">
            <div class="stat-label">Latency</div>
            <div class="stat-value neutral">{elapsed:.0f}<span style="font-size:1rem;color:#4a6080">ms</span></div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        # ── Per-class probabilities ────────────────────────────────────────
        st.markdown('<div class="stat-card" style="margin-bottom:1.2rem">', unsafe_allow_html=True)
        st.markdown('<div class="stat-label">Class probabilities</div>', unsafe_allow_html=True)
        for cls, p in zip(CLASSES, probs):
            clr  = "#22c55e" if cls == "Normal" else "#f97316"
            pct  = p * 100
            st.markdown(f"""
            <div style="margin-bottom:10px">
              <div style="display:flex;justify-content:space-between;font-size:0.8rem;
                          color:#94a3b8;margin-bottom:4px">
                <span>{cls}</span>
                <span style="font-family:'JetBrains Mono';color:{clr}">{pct:.2f}%</span>
              </div>
              <div class="conf-bar-bg">
                <div class="conf-bar-fill" style="width:{pct:.2f}%;background:{clr}"></div>
              </div>
            </div>
            """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        # ── Grad-CAM section ──────────────────────────────────────────────
        st.markdown('<div class="section-title" style="margin-top:1.5rem">Grad-CAM Explainability</div>',
                    unsafe_allow_html=True)

        with st.spinner("Generating saliency map…"):
            heatmap_pil = generate_gradcam(model, tensor, img, TARGET_LAYER)

        c1, c2 = st.columns(2, gap="small")
        with c1:
            st.markdown('<div class="img-panel">', unsafe_allow_html=True)
            st.image(img.resize((IMG_SIZE, IMG_SIZE)), width="stretch")
            st.markdown('<div class="img-caption">Original</div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)
        with c2:
            st.markdown('<div class="img-panel">', unsafe_allow_html=True)
            st.image(heatmap_pil, width="stretch")
            st.markdown('<div class="img-caption">Grad-CAM overlay</div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

        # ── Clinical disclaimer ───────────────────────────────────────────
        st.markdown('<div style="height:1rem"></div>', unsafe_allow_html=True)
        if is_pneumo:
            st.markdown("""
            <div class="warn-box">
              <strong style="color:#fb923c">⚠ Pneumonia indicators detected.</strong><br>
              This tool is a decision-support aid only. All findings must be reviewed by a
              qualified radiologist before clinical action is taken.
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="info-box">
              No pneumonia indicators detected. Routine monitoring recommended.
              This tool is a decision-support aid — consult a clinician for diagnosis.
            </div>
            """, unsafe_allow_html=True)
