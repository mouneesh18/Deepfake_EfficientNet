from pathlib import Path
import sys

import torch
import torch.nn.functional as F

import numpy as np
import cv2

from PIL import Image

from torchvision import transforms

import matplotlib.pyplot as plt


# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

sys.path.append(str(PROJECT_ROOT))


# ============================================================
# IMPORT MODEL
# ============================================================

from models.efficientnet_attention import EfficientNetB3Attention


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
# IMAGE SETTINGS
# ============================================================

IMAGE_SIZE = 300

MEAN = np.array(
    [0.485, 0.456, 0.406]
)

STD = np.array(
    [0.229, 0.224, 0.225]
)


transform = transforms.Compose([
    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=MEAN.tolist(),
        std=STD.tolist()
    )
])


# ============================================================
# FIND TEST IMAGE
# ============================================================

TEST_DIR = (
    PROJECT_ROOT
    / "dataset"
    / "test"
)


def find_image():

    real_dir = TEST_DIR / "real"
    fake_dir = TEST_DIR / "fake"

    real_images = list(
        real_dir.glob("*.jpg")
    )

    fake_images = list(
        fake_dir.glob("*.jpg")
    )

    if len(real_images) > 0:

        return real_images[0]

    if len(fake_images) > 0:

        return fake_images[0]

    raise FileNotFoundError(
        "No test images found."
    )


IMAGE_PATH = find_image()


# ============================================================
# LOAD MODEL
# ============================================================

print("=" * 70)
print("GRAD-CAM EXPLAINABLE AI")
print("=" * 70)

print(
    f"Device: {DEVICE}"
)

print(
    f"Model: {MODEL_PATH}"
)

print(
    f"Image: {IMAGE_PATH}"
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


# ============================================================
# GRAD-CAM STORAGE
# ============================================================

activations = []

gradients = []


# ============================================================
# HOOK FUNCTIONS
# ============================================================

def forward_hook(
    module,
    input,
    output
):

    activations.append(
        output.detach()
    )


def backward_hook(
    module,
    grad_input,
    grad_output
):

    gradients.append(
        grad_output[0].detach()
    )


# ============================================================
# TARGET LAYER
# ============================================================

target_layer = model.features[-1]


target_layer.register_forward_hook(
    forward_hook
)

target_layer.register_full_backward_hook(
    backward_hook
)


# ============================================================
# LOAD IMAGE
# ============================================================

original_image = Image.open(
    IMAGE_PATH
).convert("RGB")


input_tensor = transform(
    original_image
).unsqueeze(0)


input_tensor = input_tensor.to(
    DEVICE
)


# ============================================================
# FORWARD PASS
# ============================================================

model.zero_grad()

output = model(
    input_tensor
)


probability = torch.sigmoid(
    output
).item()


prediction = (
    "FAKE"
    if probability >= 0.5
    else "REAL"
)


print()
print(
    f"Fake probability: {probability:.4f}"
)

print(
    f"Prediction      : {prediction}"
)


# ============================================================
# BACKWARD PASS
# ============================================================

output.backward()


# ============================================================
# GET ACTIVATIONS
# ============================================================

activation = activations[0]

gradient = gradients[0]


print()
print(
    "Activation shape:",
    activation.shape
)

print(
    "Gradient shape  :",
    gradient.shape
)


# ============================================================
# GLOBAL AVERAGE POOLING OF GRADIENTS
# ============================================================

weights = torch.mean(
    gradient,
    dim=(2, 3),
    keepdim=True
)


# ============================================================
# WEIGHT ACTIVATIONS
# ============================================================

cam = torch.sum(
    weights * activation,
    dim=1
)


cam = F.relu(
    cam
)


# ============================================================
# NORMALIZE CAM
# ============================================================

cam = cam.squeeze().cpu().numpy()


cam = np.maximum(
    cam,
    0
)


if cam.max() != 0:

    cam = (
        cam
        / cam.max()
    )


# ============================================================
# RESIZE HEATMAP
# ============================================================

original_array = np.array(
    original_image
)

height, width = (
    original_array.shape[:2]
)


heatmap = cv2.resize(
    cam,
    (width, height)
)


heatmap_uint8 = np.uint8(
    255 * heatmap
)


heatmap_color = cv2.applyColorMap(
    heatmap_uint8,
    cv2.COLORMAP_JET
)


heatmap_color = cv2.cvtColor(
    heatmap_color,
    cv2.COLOR_BGR2RGB
)


# ============================================================
# OVERLAY
# ============================================================

overlay = (
    0.55 * heatmap_color
    +
    0.45 * original_array
)


overlay = np.uint8(
    np.clip(
        overlay,
        0,
        255
    )
)


# ============================================================
# OUTPUT DIRECTORY
# ============================================================

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "gradcam"
)


OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# SAVE IMAGES
# ============================================================

original_output = (
    OUTPUT_DIR
    / "original.png"
)

heatmap_output = (
    OUTPUT_DIR
    / "heatmap.png"
)

overlay_output = (
    OUTPUT_DIR
    / "gradcam_overlay.png"
)


Image.fromarray(
    original_array
).save(
    original_output
)


Image.fromarray(
    heatmap_color
).save(
    heatmap_output
)


Image.fromarray(
    overlay
).save(
    overlay_output
)


# ============================================================
# DISPLAY
# ============================================================

plt.figure(
    figsize=(12, 4)
)

plt.subplot(
    1,
    3,
    1
)

plt.imshow(
    original_array
)

plt.title(
    "Original Image"
)

plt.axis(
    "off"
)


plt.subplot(
    1,
    3,
    2
)

plt.imshow(
    heatmap_color
)

plt.title(
    "Grad-CAM Heatmap"
)

plt.axis(
    "off"
)


plt.subplot(
    1,
    3,
    3
)

plt.imshow(
    overlay
)

plt.title(
    f"{prediction} ({probability:.2f})"
)

plt.axis(
    "off"
)


plt.tight_layout()


plt.show()


# ============================================================
# COMPLETE
# ============================================================

print()
print("=" * 70)
print("GRAD-CAM COMPLETED")
print("=" * 70)

print(
    f"Original : {original_output}"
)

print(
    f"Heatmap  : {heatmap_output}"
)

print(
    f"Overlay  : {overlay_output}"
)

print("=" * 70)