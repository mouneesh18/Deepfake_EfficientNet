import sys
from pathlib import Path

import torch
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import roc_curve, roc_auc_score


# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(
    0,
    str(PROJECT_ROOT)
)

sys.path.insert(
    0,
    str(PROJECT_ROOT / "src")
)

sys.path.insert(
    0,
    str(PROJECT_ROOT / "models")
)


# ============================================================
# IMPORTS
# ============================================================

from dataset_loader import test_loader

from efficientnet_attention import (
    EfficientNetB3Attention
)


# ============================================================
# SETTINGS
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "best_efficientnet_attention_finetuned.pth"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "roc_curve.png"
)


# ============================================================
# LOAD MODEL
# ============================================================

print("=" * 60)
print("LOADING MODEL")
print("=" * 60)

print(
    f"Device: {DEVICE}"
)

print(
    f"Model: {MODEL_PATH}"
)


model = EfficientNetB3Attention(
    num_classes=1
)


checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE
)


model.load_state_dict(
    checkpoint["model_state_dict"]
)


model = model.to(DEVICE)

model.eval()


print()
print("Model loaded successfully.")


# ============================================================
# GENERATE TEST PREDICTIONS
# ============================================================

print()
print("=" * 60)
print("GENERATING TEST PREDICTIONS")
print("=" * 60)


all_labels = []

all_probabilities = []


with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(DEVICE)

        outputs = model(
            images
        )

        probabilities = torch.sigmoid(
            outputs
        ).view(-1)

        all_probabilities.extend(
            probabilities.cpu().numpy()
        )

        all_labels.extend(
            labels.numpy()
        )


# ============================================================
# CONVERT TO NUMPY
# ============================================================

all_labels = np.array(
    all_labels
).astype(int)


all_probabilities = np.array(
    all_probabilities
)


print(
    f"Test samples: {len(all_labels)}"
)


# ============================================================
# ROC CURVE
# ============================================================

fpr, tpr, thresholds = roc_curve(
    all_labels,
    all_probabilities
)


auc_score = roc_auc_score(
    all_labels,
    all_probabilities
)


# ============================================================
# PLOT
# ============================================================

plt.figure(
    figsize=(8, 6)
)


plt.plot(
    fpr,
    tpr,
    linewidth=2,
    label=(
        "EfficientNet-B3 + Attention "
        f"(AUC = {auc_score:.4f})"
    )
)


plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)


plt.xlabel(
    "False Positive Rate"
)

plt.ylabel(
    "True Positive Rate"
)


plt.title(
    "ROC Curve - Deepfake Detection"
)


plt.legend()

plt.grid(
    True
)


plt.tight_layout()


# ============================================================
# SAVE
# ============================================================

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)


plt.savefig(
    OUTPUT_PATH,
    dpi=300
)


plt.show()


# ============================================================
# RESULT
# ============================================================

print()
print("=" * 60)
print("ROC CURVE COMPLETED")
print("=" * 60)

print(
    f"ROC-AUC: {auc_score:.4f}"
)

print()
print(
    f"Saved to: {OUTPUT_PATH}"
)

print("=" * 60)