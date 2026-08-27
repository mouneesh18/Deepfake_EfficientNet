import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from models.efficientnet_attention import EfficientNetB3Attention
from src.dataset_loader import train_loader, val_loader


# ============================================================
# SETTINGS
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

EPOCHS = 5

LEARNING_RATE = 1e-5

WEIGHT_DECAY = 1e-4

MODEL_DIR = PROJECT_ROOT / "models"

MODEL_DIR.mkdir(
    exist_ok=True
)

BEST_MODEL_PATH = (
    MODEL_DIR
    / "best_efficientnet_attention_finetuned.pth"
)


# ============================================================
# INFORMATION
# ============================================================

print("=" * 70)
print("EFFICIENTNET-B3 + ATTENTION FINE-TUNING")
print("=" * 70)

print(f"Device       : {DEVICE}")
print(f"Epochs       : {EPOCHS}")
print(f"Learning rate: {LEARNING_RATE}")


# ============================================================
# MODEL
# ============================================================

model = EfficientNetB3Attention(
    num_classes=1
)

model = model.to(DEVICE)


# ============================================================
# LOSS
# ============================================================

criterion = nn.BCEWithLogitsLoss()


# ============================================================
# OPTIMIZER
# ============================================================

optimizer = AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)


# ============================================================
# SCHEDULER
# ============================================================

scheduler = ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=1
)


# ============================================================
# TRAIN ONE EPOCH
# ============================================================

def train_one_epoch():

    model.train()

    running_loss = 0.0

    correct = 0
    total = 0

    progress = tqdm(
        train_loader,
        desc="Training"
    )

    for images, labels in progress:

        images = images.to(DEVICE)

        labels = labels.to(
            DEVICE
        ).view(-1, 1)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(
            outputs,
            labels
        )

        loss.backward()

        optimizer.step()

        running_loss += (
            loss.item()
            * images.size(0)
        )

        probabilities = torch.sigmoid(
            outputs
        )

        predictions = (
            probabilities >= 0.5
        ).float()

        correct += (
            predictions == labels
        ).sum().item()

        total += labels.size(0)

        progress.set_postfix(
            loss=f"{loss.item():.4f}"
        )

    loss = running_loss / total

    accuracy = correct / total

    return loss, accuracy


# ============================================================
# VALIDATION
# ============================================================

def validate():

    model.eval()

    running_loss = 0.0

    correct = 0
    total = 0

    with torch.no_grad():

        progress = tqdm(
            val_loader,
            desc="Validation"
        )

        for images, labels in progress:

            images = images.to(DEVICE)

            labels = labels.to(
                DEVICE
            ).view(-1, 1)

            outputs = model(images)

            loss = criterion(
                outputs,
                labels
            )

            running_loss += (
                loss.item()
                * images.size(0)
            )

            probabilities = torch.sigmoid(
                outputs
            )

            predictions = (
                probabilities >= 0.5
            ).float()

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

    loss = running_loss / total

    accuracy = correct / total

    return loss, accuracy


# ============================================================
# TRAINING
# ============================================================

best_val_loss = float("inf")


for epoch in range(EPOCHS):

    print()
    print("=" * 70)
    print(
        f"EPOCH {epoch + 1}/{EPOCHS}"
    )
    print("=" * 70)

    train_loss, train_acc = (
        train_one_epoch()
    )

    val_loss, val_acc = validate()

    scheduler.step(
        val_loss
    )

    current_lr = (
        optimizer.param_groups[0]["lr"]
    )

    print()
    print(
        f"Train Loss     : {train_loss:.4f}"
    )

    print(
        f"Train Accuracy : {train_acc:.4f}"
    )

    print(
        f"Val Loss       : {val_loss:.4f}"
    )

    print(
        f"Val Accuracy   : {val_acc:.4f}"
    )

    print(
        f"Learning Rate  : {current_lr:.7f}"
    )

    # --------------------------------------------------------
    # SAVE BEST MODEL
    # --------------------------------------------------------

    if val_loss < best_val_loss:

        best_val_loss = val_loss

        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
                "val_accuracy": val_acc
            },
            BEST_MODEL_PATH
        )

        print()
        print("✓ Best fine-tuned model saved")
        print(
            BEST_MODEL_PATH
        )


# ============================================================
# COMPLETE
# ============================================================

print()
print("=" * 70)
print("FINE-TUNING COMPLETED")
print("=" * 70)

print(
    f"Best model:\n{BEST_MODEL_PATH}"
)