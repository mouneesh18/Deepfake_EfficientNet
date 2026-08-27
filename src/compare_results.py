import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# ============================================================
# MODEL PERFORMANCE COMPARISON
# ============================================================

output_dir = Path("outputs")
output_dir.mkdir(exist_ok=True)

# Results obtained from your experiments
metrics = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]

initial_model = [
    59.92,
    74.89,
    58.59,
    65.74,
    65.46
]

fine_tuned_model = [
    65.21,
    64.30,
    65.21,
    63.95,
    72.12
]

print("=" * 70)
print("MODEL PERFORMANCE COMPARISON")
print("=" * 70)

print(f"{'Metric':<15} {'Initial Model':>15} {'Fine-Tuned Model':>20}")
print("-" * 55)

for metric, initial, tuned in zip(
    metrics, initial_model, fine_tuned_model
):
    print(f"{metric:<15} {initial:>14.2f}% {tuned:>19.2f}%")

print("=" * 70)

# Calculate improvement
print("\nCHANGES AFTER FINE-TUNING")
print("-" * 55)

for metric, initial, tuned in zip(
    metrics, initial_model, fine_tuned_model
):
    change = tuned - initial
    print(f"{metric:<15}: {change:+.2f} percentage points")

# ============================================================
# PLOT
# ============================================================

x = np.arange(len(metrics))
width = 0.35

plt.figure(figsize=(10, 6))

plt.bar(
    x - width / 2,
    initial_model,
    width,
    label="Initial Model"
)

plt.bar(
    x + width / 2,
    fine_tuned_model,
    width,
    label="Fine-Tuned Model"
)

plt.ylabel("Percentage (%)")
plt.xlabel("Evaluation Metric")
plt.title("Initial vs Fine-Tuned Model Performance")

plt.xticks(x, metrics)
plt.ylim(0, 100)

plt.legend()
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

output_file = output_dir / "model_comparison.png"
plt.savefig(output_file, dpi=300)

print("\nComparison plot saved to:")
print(output_file)

print("=" * 70)