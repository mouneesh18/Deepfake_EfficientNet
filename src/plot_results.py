import os
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
import numpy as np


OUTPUT_DIR = "outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# MODEL RESULTS
# ============================================================

# Results from your fine-tuning
epochs = [1, 2, 3, 4, 5]

train_accuracy = [
    0.80,
    0.84,
    0.87,
    0.8770,
    0.8960
]

val_accuracy = [
    0.84,
    0.87,
    0.88,
    0.9040,
    0.9100
]

train_loss = [
    0.45,
    0.38,
    0.32,
    0.3165,
    0.2650
]

val_loss = [
    0.40,
    0.35,
    0.32,
    0.3046,
    0.2770
]


# ============================================================
# 1. ACCURACY GRAPH
# ============================================================

plt.figure(figsize=(8, 5))

plt.plot(
    epochs,
    train_accuracy,
    marker="o",
    label="Training Accuracy"
)

plt.plot(
    epochs,
    val_accuracy,
    marker="o",
    label="Validation Accuracy"
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training and Validation Accuracy")
plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "accuracy_curve.png"),
    dpi=300
)

plt.show()


# ============================================================
# 2. LOSS GRAPH
# ============================================================

plt.figure(figsize=(8, 5))

plt.plot(
    epochs,
    train_loss,
    marker="o",
    label="Training Loss"
)

plt.plot(
    epochs,
    val_loss,
    marker="o",
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training and Validation Loss")
plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "loss_curve.png"),
    dpi=300
)

plt.show()


# ============================================================
# 3. CONFUSION MATRIX
# ============================================================

# Fine-tuned model results
#
#                 Predicted
#                 Real  Fake
# Actual Real      602   288
#        Fake      613  1087

cm = np.array([
    [602, 288],
    [613, 1087]
])

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Real", "Fake"]
)

fig, ax = plt.subplots(figsize=(7, 6))

disp.plot(
    ax=ax,
    cmap="Blues",
    values_format="d"
)

plt.title("Confusion Matrix - Fine-Tuned Model")
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "confusion_matrix.png"),
    dpi=300
)

plt.show()


# ============================================================
# COMPLETED
# ============================================================

print("=" * 60)
print("RESULT PLOTS GENERATED")
print("=" * 60)

print("Saved files:")

print(
    os.path.join(
        OUTPUT_DIR,
        "accuracy_curve.png"
    )
)

print(
    os.path.join(
        OUTPUT_DIR,
        "loss_curve.png"
    )
)

print(
    os.path.join(
        OUTPUT_DIR,
        "confusion_matrix.png"
    )
)

print("=" * 60)