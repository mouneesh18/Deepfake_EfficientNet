from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from PIL import Image


# ============================================================
# SETTINGS
# ============================================================

DATASET_DIR = Path("dataset")

IMAGE_SIZE = 300

BATCH_SIZE = 8

NUM_WORKERS = 0


# ============================================================
# CPU DEVELOPMENT MODE
# ============================================================

MAX_TRAIN_PER_CLASS = 1000

MAX_VAL_PER_CLASS = 250


# ============================================================
# IMAGE TRANSFORMS
# ============================================================

train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    transforms.RandomHorizontalFlip(p=0.5),

    transforms.RandomRotation(degrees=10),

    transforms.ColorJitter(
        brightness=0.15,
        contrast=0.15,
        saturation=0.10
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


eval_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ============================================================
# CUSTOM DATASET
# ============================================================

class DeepfakeDataset(Dataset):

    def __init__(self, root_dir, transform=None):

        self.root_dir = Path(root_dir)

        self.transform = transform

        self.samples = []

        # ----------------------------------------------------
        # CLASS LABELS
        # ----------------------------------------------------

        class_mapping = {
            "real": 0,
            "fake": 1
        }

        # ----------------------------------------------------
        # DETERMINE IMAGE LIMIT
        # ----------------------------------------------------

        if self.root_dir.name == "train":

            max_images = MAX_TRAIN_PER_CLASS

        elif self.root_dir.name == "val":

            max_images = MAX_VAL_PER_CLASS

        else:

            # Test set is NOT limited
            max_images = None

        # ----------------------------------------------------
        # LOAD IMAGES
        # ----------------------------------------------------

        for class_name, label in class_mapping.items():

            class_dir = self.root_dir / class_name

            if not class_dir.exists():

                continue

            image_files = sorted(
                class_dir.glob("*.jpg")
            )

            # Limit train and validation
            if max_images is not None:

                image_files = image_files[
                    :max_images
                ]

            for image_path in image_files:

                self.samples.append(
                    (
                        image_path,
                        label
                    )
                )

        # ----------------------------------------------------
        # CHECK DATASET
        # ----------------------------------------------------

        if len(self.samples) == 0:

            raise RuntimeError(
                f"No images found in: {self.root_dir}"
            )

    def __len__(self):

        return len(self.samples)

    def __getitem__(self, index):

        image_path, label = self.samples[index]

        # ----------------------------------------------------
        # LOAD IMAGE
        # ----------------------------------------------------

        image = Image.open(
            image_path
        ).convert("RGB")

        # ----------------------------------------------------
        # APPLY TRANSFORM
        # ----------------------------------------------------

        if self.transform is not None:

            image = self.transform(image)

        # ----------------------------------------------------
        # RETURN
        # ----------------------------------------------------

        return image, torch.tensor(
            label,
            dtype=torch.float32
        )


# ============================================================
# CREATE DATASETS
# ============================================================

train_dataset = DeepfakeDataset(
    DATASET_DIR / "train",
    transform=train_transform
)

val_dataset = DeepfakeDataset(
    DATASET_DIR / "val",
    transform=eval_transform
)

test_dataset = DeepfakeDataset(
    DATASET_DIR / "test",
    transform=eval_transform
)


# ============================================================
# CLASS COUNTS
# ============================================================

train_labels = [
    label
    for _, label in train_dataset.samples
]

real_count = train_labels.count(0)

fake_count = train_labels.count(1)


print("=" * 60)
print("DATASET INFORMATION")
print("=" * 60)

print(
    f"Training images   : {len(train_dataset)}"
)

print(
    f"Validation images : {len(val_dataset)}"
)

print(
    f"Test images       : {len(test_dataset)}"
)

print()

print(
    f"Training REAL     : {real_count}"
)

print(
    f"Training FAKE     : {fake_count}"
)


# ============================================================
# WEIGHTED SAMPLING
# ============================================================

class_counts = torch.tensor(
    [real_count, fake_count],
    dtype=torch.float
)

class_weights = 1.0 / class_counts

sample_weights = torch.tensor([
    class_weights[label]
    for label in train_labels
])


train_sampler = WeightedRandomSampler(
    weights=sample_weights,
    num_samples=len(train_dataset),
    replacement=True
)


# ============================================================
# DATA LOADERS
# ============================================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    sampler=train_sampler,
    num_workers=NUM_WORKERS
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS
)


# ============================================================
# TEST DATA LOADING
# ============================================================

if __name__ == "__main__":

    print()

    print("=" * 60)
    print("TESTING DATALOADERS")
    print("=" * 60)

    images, labels = next(
        iter(train_loader)
    )

    print()

    print(
        "Batch image shape :",
        images.shape
    )

    print(
        "Batch label shape :",
        labels.shape
    )

    print(
        "Labels            :",
        labels.tolist()
    )

    print()

    print(
        "Train batches :",
        len(train_loader)
    )

    print(
        "Val batches   :",
        len(val_loader)
    )

    print(
        "Test batches  :",
        len(test_loader)
    )

    print()

    print(
        "DATASET LOADER TEST SUCCESSFUL"
    )

    print("=" * 60)