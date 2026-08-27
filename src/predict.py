import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

# Allow imports from models/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "models"))

from efficientnet_attention import EfficientNetB3Attention


# ============================================================
# SETTINGS
# ============================================================

MODEL_PATH = Path("models/best_efficientnet_attention_finetuned.pth")

IMAGE_PATH = Path("dataset/test/real/00011_frame_000000.jpg")

IMAGE_SIZE = 300

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# IMAGE TRANSFORM
# ============================================================

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ============================================================
# LOAD MODEL
# ============================================================

print("=" * 60)
print("DEEPFAKE DETECTION - PREDICTION")
print("=" * 60)

print("Device:", DEVICE)
print("Model :", MODEL_PATH)
print("Image :", IMAGE_PATH)

model = EfficientNetB3Attention()

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE
)

if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
    model.load_state_dict(checkpoint["model_state_dict"])
else:
    model.load_state_dict(checkpoint)

model.to(DEVICE)
model.eval()

print("\nModel loaded successfully.")


# ============================================================
# LOAD IMAGE
# ============================================================

if not IMAGE_PATH.exists():
    print("\nERROR: Image not found!")
    print("Check IMAGE_PATH in predict.py")
    sys.exit(1)

image = Image.open(IMAGE_PATH).convert("RGB")

image_tensor = transform(image)
image_tensor = image_tensor.unsqueeze(0)
image_tensor = image_tensor.to(DEVICE)


# ============================================================
# PREDICTION
# ============================================================

with torch.no_grad():

    output = model(image_tensor)

    probability = torch.sigmoid(output).item()

    if probability >= 0.5:
        prediction = "FAKE"
    else:
        prediction = "REAL"


# ============================================================
# RESULT
# ============================================================

print("\n" + "=" * 60)
print("PREDICTION RESULT")
print("=" * 60)

print(f"Fake probability : {probability:.4f}")
print(f"Real probability : {1 - probability:.4f}")
print(f"Prediction       : {prediction}")

print("=" * 60)