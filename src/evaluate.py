from pathlib import Path
import sys

import torch
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))


# ============================================================
# IMPORT MODEL AND TEST LOADER
# ============================================================

from models.efficientnet_attention import EfficientNetB3Attention
from src.dataset_loader import test_loader


# ============================================================
# SETTINGS
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "best_efficientnet_attention_finetuned.pth"
)

# ============================================================
# LOAD MODEL
# ============================================================

print("=" * 70)
print("DEEPFAKE DETECTION - MODEL EVALUATION")
print("=" * 70)

print(f"Device: {DEVICE}")

model = EfficientNetB3Attention(
    num_classes=1
)

# ------------------------------------------------------------
# Load trained weights
# ------------------------------------------------------------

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
print(f"Model path: {MODEL_PATH}")


# ============================================================
# TEST MODEL
# ============================================================

all_labels = []

all_probabilities = []

all_predictions = []


print()
print("=" * 70)
print("RUNNING TEST SET")
print("=" * 70)


with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(DEVICE)

        # ----------------------------------------------------
        # MODEL OUTPUT
        # ----------------------------------------------------

        outputs = model(images)

        # ----------------------------------------------------
        # CONVERT LOGITS TO PROBABILITIES
        # ----------------------------------------------------

        probabilities = torch.sigmoid(
            outputs
        )

        # ----------------------------------------------------
        # BINARY PREDICTION
        # ----------------------------------------------------

        predictions = (
            probabilities >= 0.5
        ).int()

        # ----------------------------------------------------
        # STORE RESULTS
        # ----------------------------------------------------

        all_labels.extend(
            labels.numpy()
        )

        all_probabilities.extend(
            probabilities.cpu()
            .numpy()
            .flatten()
        )

        all_predictions.extend(
            predictions.cpu()
            .numpy()
            .flatten()
        )


# ============================================================
# CONVERT TO NUMPY
# ============================================================

y_true = np.array(
    all_labels
).astype(int)

y_pred = np.array(
    all_predictions
).astype(int)

y_prob = np.array(
    all_probabilities
)


# ============================================================
# METRICS
# ============================================================

accuracy = accuracy_score(
    y_true,
    y_pred
)

precision = precision_score(
    y_true,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_true,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_true,
    y_pred,
    zero_division=0
)

roc_auc = roc_auc_score(
    y_true,
    y_prob
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_true,
    y_pred
)


# ============================================================
# RESULTS
# ============================================================

print()
print("=" * 70)
print("TEST RESULTS")
print("=" * 70)

print(
    f"Accuracy  : {accuracy:.4f} "
    f"({accuracy * 100:.2f}%)"
)

print(
    f"Precision : {precision:.4f}"
)

print(
    f"Recall    : {recall:.4f}"
)

print(
    f"F1-Score  : {f1:.4f}"
)

print(
    f"ROC-AUC   : {roc_auc:.4f}"
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

print()
print("=" * 70)
print("CONFUSION MATRIX")
print("=" * 70)

print(
    "                 Predicted"
)

print(
    "              Real    Fake"
)

print(
    f"Actual Real  {cm[0, 0]:6d}  {cm[0, 1]:6d}"
)

print(
    f"Actual Fake  {cm[1, 0]:6d}  {cm[1, 1]:6d}"
)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print()
print("=" * 70)
print("CLASSIFICATION REPORT")
print("=" * 70)

print(
    classification_report(
        y_true,
        y_pred,
        target_names=[
            "Real",
            "Fake"
        ],
        digits=4,
        zero_division=0
    )
)


# ============================================================
# SAVE RESULTS
# ============================================================

results_file = (
    PROJECT_ROOT
    / "outputs"
    / "evaluation_results.txt"
)

with open(
    results_file,
    "w",
    encoding="utf-8"
) as f:

    f.write(
        "DEEPFAKE DETECTION EVALUATION\n"
    )

    f.write(
        "=" * 60 + "\n\n"
    )

    f.write(
        f"Model: EfficientNet-B3 + Attention\n"
    )

    f.write(
        f"Test images: {len(y_true)}\n\n"
    )

    f.write(
        f"Accuracy  : {accuracy:.4f}\n"
    )

    f.write(
        f"Precision : {precision:.4f}\n"
    )

    f.write(
        f"Recall    : {recall:.4f}\n"
    )

    f.write(
        f"F1-Score  : {f1:.4f}\n"
    )

    f.write(
        f"ROC-AUC   : {roc_auc:.4f}\n\n"
    )

    f.write(
        "Confusion Matrix:\n"
    )

    f.write(
        str(cm)
    )

    f.write(
        "\n\nClassification Report:\n"
    )

    f.write(
        classification_report(
            y_true,
            y_pred,
            target_names=[
                "Real",
                "Fake"
            ],
            digits=4,
            zero_division=0
        )
    )


# ============================================================
# COMPLETE
# ============================================================

print()
print("=" * 70)
print("EVALUATION COMPLETED")
print("=" * 70)

print(
    f"Results saved to:\n{results_file}"
)

print("=" * 70)