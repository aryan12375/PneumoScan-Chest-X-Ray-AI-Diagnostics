# PneumoScan AI 🫁
A production-grade deep learning pipeline for detecting Pneumonia from Chest X-rays. This project uses a DenseNet-121 architecture with Grad-CAM explainability to provide clinicians with both a diagnosis and a visual "proof" of infection.

## 🚀 Key Features
*   **DenseNet-121 Backbone**: Leverages transfer learning for high-accuracy feature extraction.
*   **Grad-CAM Saliency Maps**: Generates heatmaps to visualize exactly where the model is looking, ensuring clinical accountability.
*   **CLAHE Preprocessing**: Automatically enhances X-ray contrast to improve visibility of lung opacities before inference.
*   **Performance Dashboard**: A dedicated admin panel to track ROC-AUC, Confusion Matrices, and training metrics.

## 📊 Performance
The model was trained on the Kaggle Chest X-ray (Pneumonia) dataset. These are the test-set results, as recorded in `weights/metrics.json`:

| Metric | Value |
| --- | --- |
| ROC-AUC | **0.938** |
| PR-AUC | **0.921** |
| Accuracy | 77.7% |

The decision threshold favours sensitivity over accuracy: missing a pneumonia case costs more than a false alarm a radiologist can dismiss. A high AUC alongside lower accuracy shows the model ranks cases well, while the operating point deliberately accepts extra false positives.

## 🛠️ Tech Stack
*   **Engine**: PyTorch (Deep Learning)
*   **UI**: Streamlit (Web Interface)
*   **CV**: OpenCV / PIL (Image Preprocessing)
*   **Explainability**: Torch-based Grad-CAM hooks

## 📦 Project Structure
```text
PneumoScan/
├── app_py.py            # Main Diagnostic App
├── dashboard_py.py      # Performance & Metrics Dashboard
├── gradcam_engine.py    # Grad-CAM Heatmap logic
├── weights/             # Trained .pth model & metrics
├── plots/               # Performance charts (ROC, CM)
└── data/                # Sample test images
```

## ⚙️ Setup & Usage

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Diagnostic App
```bash
streamlit run app_py.py
```

### 3. View the Performance Dashboard
```bash
streamlit run dashboard_py.py --server.port 8502
```

### 4. Run the Pipeline Tests
```bash
python -m unittest test_pipeline.py
```

The checked-in model and sample test images are enough to run the apps. Full
training additionally requires `data/train/{NORMAL,PNEUMONIA}` and
`data/val/{NORMAL,PNEUMONIA}` from the Kaggle dataset; the repository's small
`data/test` subset is only for smoke testing.

## ⚖️ Clinical Note
This tool is designed as a decision-support system for radiologists. It prioritizes sensitivity (Recall) to ensure no potential infections are missed, meaning it may produce occasional false positives that require human verification.
