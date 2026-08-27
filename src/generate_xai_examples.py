from pathlib import Path
import sys

import torch
import torch.nn.functional as F
import numpy as np
import cv2

from PIL import Image
from torchvision import transforms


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

TEST_DIR = (
    PROJECT_ROOT
    / "dataset"
    / "test"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "xai_examples"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

IMAGE_SIZE = 300


# ============================================================
# TRANSFORM
# ============================================================

transform = transforms.Compose([
    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ============================================================
# LOAD MODEL
# ============================================================

print("=" * 70)
print("XAI EXAMPLE GENERATION")
print("=" * 70)

print(f"Device: {DEVICE}")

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

print("Model loaded successfully.")


# ============================================================
# GRAD-CAM FUNCTION
# ============================================================

def generate_gradcam(
    image_path,
    output_path,
    title
):

    activations = []
    gradients = []

    # --------------------------------------------------------
    # HOOKS
    # --------------------------------------------------------

    def forward_hook(
        module,
        inputs,
        output
    ):
        activations.append(
            output
        )

    def backward_hook(
        module,
        grad_input,
        grad_output
    ):
        gradients.append(
            grad_output[0]
        )

    target_layer = model.features[-1]

    forward_handle = (
        target_layer.register_forward_hook(
            forward_hook
        )
    )

    backward_handle = (
        target_layer.register_full_backward_hook(
            backward_hook
        )
    )

    # --------------------------------------------------------
    # LOAD IMAGE
    # --------------------------------------------------------

    original = Image.open(
        image_path
    ).convert("RGB")

    original_array = np.array(
        original
    )

    input_tensor = transform(
        original
    ).unsqueeze(0).to(DEVICE)

    # --------------------------------------------------------
    # FORWARD
    # --------------------------------------------------------

    model.zero_grad()

    output = model(
        input_tensor
    )

    probability = torch.sigmoid(
        output
    ).item()

    prediction = (
        1
        if probability >= 0.5
        else 0
    )

    # --------------------------------------------------------
    # BACKWARD
    # --------------------------------------------------------

    output.backward()

    # --------------------------------------------------------
    # ACTIVATIONS + GRADIENTS
    # --------------------------------------------------------

    activation = (
        activations[0]
    )

    gradient = (
        gradients[0]
    )

    # --------------------------------------------------------
    # GRAD-CAM WEIGHTS
    # --------------------------------------------------------

    weights = torch.mean(
        gradient,
        dim=(2, 3),
        keepdim=True
    )

    cam = torch.sum(
        weights * activation,
        dim=1
    )

    cam = F.relu(
        cam
    )

    cam = (
        cam.squeeze()
        .detach()
        .cpu()
        .numpy()
    )

    # --------------------------------------------------------
    # NORMALIZE
    # --------------------------------------------------------

    if cam.max() > 0:

        cam = (
            cam / cam.max()
        )

    # --------------------------------------------------------
    # RESIZE
    # --------------------------------------------------------

    height, width = (
        original_array.shape[:2]
    )

    heatmap = cv2.resize(
        cam,
        (width, height)
    )

    heatmap = np.uint8(
        255 * heatmap
    )

    heatmap_color = cv2.applyColorMap(
        heatmap,
        cv2.COLORMAP_JET
    )

    heatmap_color = cv2.cvtColor(
        heatmap_color,
        cv2.COLOR_BGR2RGB
    )

    # --------------------------------------------------------
    # OVERLAY
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # SAVE
    # --------------------------------------------------------

    Image.fromarray(
        original_array
    ).save(
        output_path.parent
        / f"{output_path.stem}_original.jpg"
    )

    Image.fromarray(
        heatmap_color
    ).save(
        output_path.parent
        / f"{output_path.stem}_heatmap.jpg"
    )

    Image.fromarray(
        overlay
    ).save(
        output_path
    )

    # --------------------------------------------------------
    # REMOVE HOOKS
    # --------------------------------------------------------

    forward_handle.remove()
    backward_handle.remove()

    return prediction, probability


# ============================================================
# FIND FOUR EXAMPLES
# ============================================================

examples = {
    "correct_real": None,
    "correct_fake": None,
    "incorrect_real": None,
    "incorrect_fake": None
}


# ------------------------------------------------------------
# REAL IMAGES
# ------------------------------------------------------------

real_dir = TEST_DIR / "real"

real_images = sorted(
    real_dir.glob("*.jpg")
)


print()
print(
    f"Searching {len(real_images)} real test images..."
)


for image_path in real_images:

    prediction, probability = (
        generate_gradcam(
            image_path,
            OUTPUT_DIR / "temporary.jpg",
            "temporary"
        )
    )

    # Actual label = REAL = 0

    if prediction == 0:

        if examples["correct_real"] is None:

            examples["correct_real"] = (
                image_path,
                probability
            )

    else:

        if examples["incorrect_real"] is None:

            examples["incorrect_real"] = (
                image_path,
                probability
            )

    if (
        examples["correct_real"] is not None
        and
        examples["incorrect_real"] is not None
    ):

        break


# ------------------------------------------------------------
# FAKE IMAGES
# ------------------------------------------------------------

fake_dir = TEST_DIR / "fake"

fake_images = sorted(
    fake_dir.glob("*.jpg")
)


print(
    f"Searching {len(fake_images)} fake test images..."
)


for image_path in fake_images:

    prediction, probability = (
        generate_gradcam(
            image_path,
            OUTPUT_DIR / "temporary.jpg",
            "temporary"
        )
    )

    # Actual label = FAKE = 1

    if prediction == 1:

        if examples["correct_fake"] is None:

            examples["correct_fake"] = (
                image_path,
                probability
            )

    else:

        if examples["incorrect_fake"] is None:

            examples["incorrect_fake"] = (
                image_path,
                probability
            )

    if (
        examples["correct_fake"] is not None
        and
        examples["incorrect_fake"] is not None
    ):

        break


# ============================================================
# DELETE TEMPORARY FILES
# ============================================================

for temp_file in OUTPUT_DIR.glob(
    "temporary*"
):

    try:
        temp_file.unlink()
    except:
        pass


# ============================================================
# GENERATE FINAL EXAMPLES
# ============================================================

print()
print("=" * 70)
print("GENERATING FINAL XAI EXAMPLES")
print("=" * 70)


for name, result in examples.items():

    if result is None:

        print(
            f"Could not find: {name}"
        )

        continue

    image_path, probability = result

    output_path = (
        OUTPUT_DIR
        / f"{name}_gradcam.jpg"
    )

    prediction, probability = (
        generate_gradcam(
            image_path,
            output_path,
            name
        )
    )

    actual_label = (
        "REAL"
        if "real" in name
        else "FAKE"
    )

    predicted_label = (
        "FAKE"
        if prediction == 1
        else "REAL"
    )

    print()
    print(
        f"Example       : {name}"
    )

    print(
        f"Image         : {image_path.name}"
    )

    print(
        f"Actual        : {actual_label}"
    )

    print(
        f"Prediction    : {predicted_label}"
    )

    print(
        f"Fake prob.    : {probability:.4f}"
    )

    print(
        f"Grad-CAM      : {output_path}"
    )


# ============================================================
# COMPLETE
# ============================================================

print()
print("=" * 70)
print("XAI GENERATION COMPLETED")
print("=" * 70)

print(
    f"Output folder:\n{OUTPUT_DIR}"
)

print("=" * 70)