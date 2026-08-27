from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

# ============================================================
# PATHS
# ============================================================

DATASET_DIR = Path(
    r"C:\Users\moune\OneDrive\Documents\Dataset\Celeb-DF-v2"
)

TEST_LIST = DATASET_DIR / "List_of_testing_videos.txt"

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# SETTINGS
# ============================================================

VALIDATION_SIZE = 0.20
RANDOM_STATE = 42

# ============================================================
# VIDEO DIRECTORIES
# ============================================================

VIDEO_DIRS = {
    "Celeb-real": 0,
    "YouTube-real": 0,
    "Celeb-synthesis": 1,
}

# ============================================================
# READ OFFICIAL TEST LIST
# ============================================================

print("=" * 70)
print("CELEB-DF-V2 DATASET PREPARATION")
print("=" * 70)

if not TEST_LIST.exists():
    raise FileNotFoundError(
        f"Test list not found:\n{TEST_LIST}"
    )

test_videos = set()

with open(TEST_LIST, "r", encoding="utf-8") as file:

    for line in file:

        line = line.strip()

        if not line:
            continue

        parts = line.split()

        if len(parts) < 2:
            continue

        video_path = parts[1].replace("\\", "/")

        test_videos.add(video_path)

print(f"Official test videos: {len(test_videos)}")

# ============================================================
# FIND ALL VIDEOS
# ============================================================

records = []

for folder_name, label in VIDEO_DIRS.items():

    folder = DATASET_DIR / folder_name

    if not folder.exists():
        print(f"WARNING: Folder not found: {folder}")
        continue

    videos = sorted(folder.glob("*.mp4"))

    print(
        f"{folder_name:20s}: "
        f"{len(videos)} videos"
    )

    for video in videos:

        relative_path = (
            f"{folder_name}/{video.name}"
        )

        # Official test videos stay in test
        if relative_path in test_videos:
            split = "test"

        else:
            split = "train"

        records.append(
            {
                "video_path": str(video),
                "relative_path": relative_path,
                "label": label,
                "class_name": (
                    "fake" if label == 1 else "real"
                ),
                "split": split,
            }
        )

# ============================================================
# CREATE DATAFRAME
# ============================================================

df = pd.DataFrame(records)

if df.empty:
    raise RuntimeError(
        "No videos were found."
    )

# ============================================================
# CREATE VALIDATION SET
# ============================================================

train_df = df[df["split"] == "train"].copy()
test_df = df[df["split"] == "test"].copy()

print()
print("Before validation split:")
print(f"Training videos : {len(train_df)}")
print(f"Test videos     : {len(test_df)}")

# Stratified split at VIDEO level
train_df, val_df = train_test_split(
    train_df,
    test_size=VALIDATION_SIZE,
    random_state=RANDOM_STATE,
    stratify=train_df["label"],
)

train_df["split"] = "train"
val_df["split"] = "val"

# ============================================================
# COMBINE DATA
# ============================================================

final_df = pd.concat(
    [train_df, val_df, test_df],
    ignore_index=True
)

# Shuffle manifest
final_df = final_df.sample(
    frac=1,
    random_state=RANDOM_STATE
).reset_index(drop=True)

# ============================================================
# SAVE MANIFEST
# ============================================================

manifest_path = OUTPUT_DIR / "dataset_manifest.csv"

final_df.to_csv(
    manifest_path,
    index=False
)

# ============================================================
# DISPLAY SUMMARY
# ============================================================

print()
print("=" * 70)
print("FINAL DATASET SPLIT")
print("=" * 70)

print(
    final_df.groupby(
        ["split", "class_name"]
    ).size()
)

print()
print("Total videos:", len(final_df))
print("Train videos:", len(final_df[final_df["split"] == "train"]))
print("Validation videos:", len(final_df[final_df["split"] == "val"]))
print("Test videos:", len(final_df[final_df["split"] == "test"]))

print()
print(f"Manifest saved to:")
print(manifest_path.resolve())

print("=" * 70)