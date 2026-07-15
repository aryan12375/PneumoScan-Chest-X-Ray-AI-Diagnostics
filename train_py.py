"""
PneumoScan AI — Training Pipeline
DenseNet-121 transfer learning on Kaggle Chest X-Ray dataset.

Folder structure expected:
    data/
      train/
        NORMAL/      *.jpeg
        PNEUMONIA/   *.jpeg
      val/
        NORMAL/
        PNEUMONIA/
      test/
        NORMAL/
        PNEUMONIA/
"""
import os
import time
import json
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from PIL import Image
from sklearn.metrics import (
    confusion_matrix, roc_curve, auc,
    precision_recall_curve, classification_report,
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    from codecarbon import EmissionsTracker
    HAS_CODECARBON = True
except ImportError:
    HAS_CODECARBON = False

# ── Config ────────────────────────────────────────────────────────────────────
CFG = {
    "data_root":   "data",
    "weights_dir": "weights",
    "plots_dir":   "plots",
    "img_size":    224,
    "batch_size":  32,
    "epochs":      20,
    "lr":          1e-4,
    "patience":    5,          # early stopping
    "seed":        42,
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[init] device = {DEVICE}")

torch.manual_seed(CFG["seed"])
os.makedirs(CFG["weights_dir"], exist_ok=True)
os.makedirs(CFG["plots_dir"],   exist_ok=True)

CLASSES = ["NORMAL", "PNEUMONIA"]

# ── CLAHE preprocessing ────────────────────────────────────────────────────────
def clahe_preprocess(img: Image.Image) -> Image.Image:
    """Apply CLAHE to a PIL image → return 3-channel PIL image."""
    gray  = np.array(img.convert("L"))
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray  = clahe.apply(gray)
    rgb   = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    return Image.fromarray(rgb)

# ── Dataset ───────────────────────────────────────────────────────────────────
class XRayDataset(Dataset):
    def __init__(self, root: str, augment: bool = False):
        self.samples: list[tuple[str, int]] = []
        for cls_idx, cls_name in enumerate(CLASSES):
            cls_dir = os.path.join(root, cls_name)
            for fname in os.listdir(cls_dir):
                if fname.lower().endswith((".jpeg", ".jpg", ".png")):
                    self.samples.append((os.path.join(cls_dir, fname), cls_idx))

        base = [
            transforms.Resize((CFG["img_size"], CFG["img_size"])),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                  [0.229, 0.224, 0.225]),
        ]
        aug  = [
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
        ]
        self.tfm = transforms.Compose((aug if augment else []) + base)

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = clahe_preprocess(Image.open(path))
        return self.tfm(img), label


# ── Class weights (handles imbalance) ─────────────────────────────────────────
def compute_class_weights(dataset: XRayDataset) -> torch.Tensor:
    labels = [lbl for _, lbl in dataset.samples]
    counts = np.bincount(labels)            # [n_normal, n_pneumonia]
    N, C   = len(labels), len(CLASSES)
    w = N / (C * counts.astype(float))     # w_c = N / (C * n_c)
    print(f"[data] class counts: {dict(zip(CLASSES, counts))}")
    print(f"[data] class weights: {dict(zip(CLASSES, w.round(3)))}")
    return torch.tensor(w, dtype=torch.float32).to(DEVICE)


# ── Model ─────────────────────────────────────────────────────────────────────
def build_model(num_classes: int = 2, pretrained: bool = True) -> nn.Module:
    """Build DenseNet-121; tests can disable the optional weight download."""
    weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
    model = models.densenet121(weights=weights)
    # Replace final FC: 1024 → 2
    in_feats = model.classifier.in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_feats, num_classes),
    )
    return model.to(DEVICE)


# ── Epoch functions ────────────────────────────────────────────────────────────
def run_epoch(model, loader, criterion, optimizer=None):
    training = optimizer is not None
    model.train() if training else model.eval()
    total_loss, correct, total = 0.0, 0, 0

    ctx = torch.enable_grad() if training else torch.no_grad()
    with ctx:
        for imgs, labels in loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            logits = model(imgs)
            loss   = criterion(logits, labels)

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * len(labels)
            correct    += (logits.argmax(1) == labels).sum().item()
            total      += len(labels)

    return total_loss / total, correct / total


# ── Evaluation (test set) ──────────────────────────────────────────────────────
def evaluate(model, loader, criterion):
    model.eval()
    all_probs, all_preds, all_labels = [], [], []

    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(DEVICE)
            logits = model(imgs)
            probs  = torch.softmax(logits, 1)[:, 1].cpu().numpy()
            preds  = logits.argmax(1).cpu().numpy()
            all_probs.extend(probs)
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    return np.array(all_labels), np.array(all_preds), np.array(all_probs)


# ── Plot helpers ───────────────────────────────────────────────────────────────
DARK = "#0a0e1a"
BLUE = "#1a6cf6"

def _base_fig(figsize=(6, 5)):
    fig, ax = plt.subplots(figsize=figsize, facecolor=DARK)
    ax.set_facecolor("#0d1425")
    for spine in ax.spines.values():
        spine.set_edgecolor("#1a2540")
    ax.tick_params(colors="#4a6080", labelsize=9)
    ax.xaxis.label.set_color("#4a6080")
    ax.yaxis.label.set_color("#4a6080")
    return fig, ax


def plot_loss_curves(hist: dict):
    fig, ax = _base_fig((8, 4))
    ax.plot(hist["train_loss"], color=BLUE,     lw=1.8, label="Train loss")
    ax.plot(hist["val_loss"],   color="#f97316", lw=1.8, label="Val loss")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
    ax.set_title("Training curves", color="#e2e8f0", pad=12, fontsize=11)
    ax.legend(frameon=False, labelcolor="#94a3b8", fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{CFG['plots_dir']}/loss_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(y_true, y_pred):
    cm  = confusion_matrix(y_true, y_pred)
    fig, ax = _base_fig((5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(CLASSES, fontsize=9); ax.set_yticklabels(CLASSES, fontsize=9)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="#e2e8f0", fontsize=14, fontweight="bold")
    ax.set_title("Confusion matrix", color="#e2e8f0", pad=12, fontsize=11)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(f"{CFG['plots_dir']}/confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_roc(y_true, y_prob):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc     = auc(fpr, tpr)
    fig, ax     = _base_fig()
    ax.plot(fpr, tpr, color=BLUE, lw=2, label=f"AUC = {roc_auc:.3f}")
    ax.plot([0, 1], [0, 1], color="#1a2540", lw=1, linestyle="--")
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
    ax.set_title("ROC curve", color="#e2e8f0", pad=12, fontsize=11)
    ax.legend(frameon=False, labelcolor="#94a3b8", fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{CFG['plots_dir']}/roc_curve.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return roc_auc


def plot_pr(y_true, y_prob):
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    pr_auc       = auc(rec, prec)
    fig, ax      = _base_fig()
    ax.plot(rec, prec, color="#22c55e", lw=2, label=f"AP = {pr_auc:.3f}")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall curve", color="#e2e8f0", pad=12, fontsize=11)
    ax.legend(frameon=False, labelcolor="#94a3b8", fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{CFG['plots_dir']}/pr_curve.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return pr_auc


def plot_performance_dashboard(y_true, y_pred, y_prob):
    """Save the combined chart consumed first by dashboard_py.py."""
    cm = confusion_matrix(y_true, y_pred)
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)

    fig, (ax_cm, ax_roc) = plt.subplots(1, 2, figsize=(12, 5))

    image = ax_cm.imshow(cm, cmap="Blues")
    ax_cm.set_xticks([0, 1], labels=["Normal", "Pneumonia"])
    ax_cm.set_yticks([0, 1], labels=["Normal", "Pneumonia"])
    ax_cm.set_xlabel("Predicted")
    ax_cm.set_ylabel("Actual")
    ax_cm.set_title("Confusion Matrix")
    for row in range(2):
        for col in range(2):
            ax_cm.text(col, row, str(cm[row, col]), ha="center", va="center")
    fig.colorbar(image, ax=ax_cm)

    ax_roc.plot(fpr, tpr, color="#1a6cf6", lw=2, label=f"AUC = {roc_auc:.4f}")
    ax_roc.plot([0, 1], [0, 1], linestyle="--", color="#4a6080")
    ax_roc.set_xlabel("FPR")
    ax_roc.set_ylabel("TPR")
    ax_roc.set_title("ROC Curve")
    ax_roc.legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(
        f"{CFG['plots_dir']}/performance_dashboard.png",
        dpi=150,
        bbox_inches="tight",
    )
    plt.close(fig)


# ── Main training loop ─────────────────────────────────────────────────────────
def main():
    train_ds = XRayDataset(os.path.join(CFG["data_root"], "train"), augment=True)
    val_ds   = XRayDataset(os.path.join(CFG["data_root"], "val"),   augment=False)
    test_ds  = XRayDataset(os.path.join(CFG["data_root"], "test"),  augment=False)

    num_workers = 0 if os.name == "nt" else 4
    train_dl = DataLoader(train_ds, batch_size=CFG["batch_size"], shuffle=True,  num_workers=num_workers, pin_memory=True)
    val_dl   = DataLoader(val_ds,   batch_size=CFG["batch_size"], shuffle=False, num_workers=num_workers, pin_memory=True)
    test_dl  = DataLoader(test_ds,  batch_size=CFG["batch_size"], shuffle=False, num_workers=num_workers, pin_memory=True)

    cw        = compute_class_weights(train_ds)
    criterion = nn.CrossEntropyLoss(weight=cw)
    model     = build_model()
    optimizer = optim.Adam(model.parameters(), lr=CFG["lr"])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=2, factor=0.5, verbose=True)

    hist = {"train_loss": [], "val_loss": [], "val_acc": []}
    best_val_loss = float("inf")
    patience_ctr  = 0

    tracker = None
    if HAS_CODECARBON:
        print("[ops] codecarbon tracker started")
        tracker = EmissionsTracker(project_name="PneumoScan_Training", output_dir=CFG["weights_dir"])
        tracker.start()

    for epoch in range(1, CFG["epochs"] + 1):
        t0 = time.time()
        tr_loss, tr_acc = run_epoch(model, train_dl, criterion, optimizer)
        vl_loss, vl_acc = run_epoch(model, val_dl,   criterion)
        elapsed = time.time() - t0

        hist["train_loss"].append(tr_loss)
        hist["val_loss"].append(vl_loss)
        hist["val_acc"].append(vl_acc)

        scheduler.step(vl_loss)

        print(
            f"[{epoch:02d}/{CFG['epochs']}]  "
            f"train_loss={tr_loss:.4f}  train_acc={tr_acc:.4f}  "
            f"val_loss={vl_loss:.4f}  val_acc={vl_acc:.4f}  "
            f"({elapsed:.1f}s)"
        )

        # ── Checkpoint ────────────────────────────────────────────────────
        if vl_loss < best_val_loss:
            best_val_loss = vl_loss
            patience_ctr  = 0
            torch.save(model.state_dict(), f"{CFG['weights_dir']}/pneumoscan_densenet121.pth")
            print(f"    ✓ checkpoint saved (val_loss={best_val_loss:.4f})")
        else:
            patience_ctr += 1
            if patience_ctr >= CFG["patience"]:
                print(f"[early stop] no improvement for {CFG['patience']} epochs.")
                break

    if tracker:
        emissions: float = tracker.stop()
        print(f"[ops] training emissions: {emissions:.4f} kg CO2")

    # ── Final evaluation on test set ──────────────────────────────────────
    print("\n[eval] loading best checkpoint …")
    model.load_state_dict(torch.load(
        f"{CFG['weights_dir']}/pneumoscan_densenet121.pth",
        map_location=DEVICE,
        weights_only=True,
    ))

    y_true, y_pred, y_prob = evaluate(model, test_dl, criterion)

    print("\n[eval] Classification report:")
    print(classification_report(y_true, y_pred, target_names=CLASSES))

    roc_auc = plot_roc(y_true, y_prob)
    pr_auc  = plot_pr(y_true, y_prob)
    plot_confusion_matrix(y_true, y_pred)
    plot_loss_curves(hist)
    plot_performance_dashboard(y_true, y_pred, y_prob)

    summary = {
        "roc_auc":    round(roc_auc, 4),
        "pr_auc":     round(pr_auc,  4),
        "test_acc":   round(float((y_true == y_pred).mean()), 4),
        "best_val_loss": round(best_val_loss, 4),
    }
    with open(f"{CFG['weights_dir']}/metrics.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n[done] {summary}")
    print(f"[done] plots saved to ./{CFG['plots_dir']}/")


if __name__ == "__main__":
    main()
