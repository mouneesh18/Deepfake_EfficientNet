from pathlib import Path
import pandas as pd
import cv2
from tqdm import tqdm

# ============================================================
# PATHS
# ============================================================

MANIFEST_PATH = Path("outputs") / "dataset_manifest.csv"
OUTPUT_DIR = Path("dataset")

# ============================================================
# SETTINGS
# ============================================================

FRAMES_PER_VIDEO = 5

# TEST MODE:
# Only 3 videos from each split will be processed first.
MAX_VIDEOS_PER_SPLIT = None

# ============================================================
# CREATE OUTPUT DIRECTORIES
# ============================================================

for split in ["train", "val", "test"]:
    for class_name in ["real", "fake"]:
        (OUTPUT_DIR / split / class_name).mkdir(
            parents=True,
            exist_ok=True
        )

# ============================================================
# LOAD MANIFEST
# ============================================================

if not MANIFEST_PATH.exists():
    raise FileNotFoundError(
        f"Manifest not found:\n{MANIFEST_PATH}"
    )

df = pd.read_csv(MANIFEST_PATH)

print("=" * 70)
print("CELEB-DF-V2 FRAME EXTRACTION")
print("=" * 70)

print(f"Manifest: {MANIFEST_PATH}")
print(f"Total videos: {len(df)}")

# ============================================================
# PROCESS EACH SPLIT
# ============================================================

for split in ["train", "val", "test"]:

    split_df = df[df["split"] == split].copy()

    # TEST MODE
    if MAX_VIDEOS_PER_SPLIT is not None:
        split_df = split_df.head(MAX_VIDEOS_PER_SPLIT)

    print()
    print("-" * 70)
    print(f"PROCESSING: {split.upper()}")
    print(f"Videos in this test run: {len(split_df)}")
    print("-" * 70)

    # ========================================================
    # PROCESS VIDEOS
    # ========================================================

    for _, row in tqdm(
        split_df.iterrows(),
        total=len(split_df),
        desc=split
    ):

        video_path = Path(row["video_path"])
        class_name = row["class_name"]

        # ----------------------------------------------------
        # CHECK VIDEO
        # ----------------------------------------------------

        if not video_path.exists():
            print(f"\nWARNING: Video not found:")
            print(video_path)
            continue

        # ----------------------------------------------------
        # OUTPUT DIRECTORY
        # ----------------------------------------------------

        output_class_dir = (
            OUTPUT_DIR / split / class_name
        )

        # ----------------------------------------------------
        # OPEN VIDEO
        # ----------------------------------------------------

        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            print(f"\nWARNING: Could not open:")
            print(video_path)
            continue

        # ----------------------------------------------------
        # VIDEO INFORMATION
        # ----------------------------------------------------

        total_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if total_frames <= 0:
            cap.release()
            print(f"\nWARNING: Invalid video:")
            print(video_path)
            continue

        # ----------------------------------------------------
        # SELECT FRAMES
        # ----------------------------------------------------

        if total_frames <= FRAMES_PER_VIDEO:

            frame_indices = list(range(total_frames))

        else:

            frame_indices = [
                int(
                    i * (total_frames - 1)
                    / (FRAMES_PER_VIDEO - 1)
                )
                for i in range(FRAMES_PER_VIDEO)
            ]

        # ----------------------------------------------------
        # EXTRACT FRAMES
        # ----------------------------------------------------

        for frame_number in frame_indices:

            cap.set(
                cv2.CAP_PROP_POS_FRAMES,
                frame_number
            )

            success, frame = cap.read()

            if not success:
                continue

            frame = cv2.resize(
            frame,
            (300, 300),
            interpolation=cv2.INTER_AREA
            )

            output_filename = (
                f"{video_path.stem}"
                f"_frame_{frame_number:06d}.jpg"
            )

            output_path = (
                output_class_dir / output_filename
            )

            # Don't overwrite existing images
            if output_path.exists():
                continue

            cv2.imwrite(
                str(output_path),
                frame
            )

        cap.release()

# ============================================================
# FINAL SUMMARY
# ============================================================

print()
print("=" * 70)
print("FRAME EXTRACTION TEST COMPLETED")
print("=" * 70)

for split in ["train", "val", "test"]:

    for class_name in ["real", "fake"]:

        folder = (
            OUTPUT_DIR / split / class_name
        )

        count = len(
            list(folder.glob("*.jpg"))
        )

        print(
            f"{split:5s} | "
            f"{class_name:4s} | "
            f"{count} images"
        )

print("=" * 70)

print()
print(
    "IMPORTANT: Only "
    f"{MAX_VIDEOS_PER_SPLIT} videos per split "
    "were processed in this test."
)