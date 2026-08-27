import cv2
from pathlib import Path

# ============================================================
# DATASET PATH
# ============================================================

DATASET_DIR = Path(
    r"C:\Users\moune\OneDrive\Documents\Dataset\Celeb-DF-v2"
)

REAL_DIR = DATASET_DIR / "Celeb-real"

# ============================================================
# OUTPUT PATH
# ============================================================

OUTPUT_DIR = Path("dataset") / "test_frames" / "real"

# ============================================================
# SETTINGS
# ============================================================

FRAMES_PER_VIDEO = 10

# ============================================================
# CREATE OUTPUT DIRECTORY
# ============================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# FIND FIRST VIDEO
# ============================================================

videos = sorted(REAL_DIR.glob("*.mp4"))

if not videos:
    raise FileNotFoundError(
        f"No MP4 videos found in:\n{REAL_DIR}"
    )

video_path = videos[0]

print("=" * 60)
print("DEEPFAKE FRAME EXTRACTION TEST")
print("=" * 60)

print(f"Dataset       : {DATASET_DIR}")
print(f"Video         : {video_path.name}")
print(f"Output folder : {OUTPUT_DIR}")

print("=" * 60)

# ============================================================
# OPEN VIDEO
# ============================================================

cap = cv2.VideoCapture(str(video_path))

if not cap.isOpened():
    raise RuntimeError(
        f"Could not open video:\n{video_path}"
    )

# ============================================================
# VIDEO INFORMATION
# ============================================================

total_frames = int(
    cap.get(cv2.CAP_PROP_FRAME_COUNT)
)

fps = cap.get(
    cv2.CAP_PROP_FPS
)

print(f"Total frames  : {total_frames}")
print(f"FPS           : {fps:.2f}")

if total_frames <= 0:
    cap.release()
    raise RuntimeError(
        "Could not determine the number of frames."
    )

# ============================================================
# SELECT FRAME POSITIONS
# ============================================================

frame_indices = [
    int(i * (total_frames - 1) / (FRAMES_PER_VIDEO - 1))
    for i in range(FRAMES_PER_VIDEO)
]

print(f"Frames to extract: {len(frame_indices)}")
print("=" * 60)

# ============================================================
# EXTRACT FRAMES
# ============================================================

saved = 0

for frame_number in frame_indices:

    # Move to selected frame
    cap.set(
        cv2.CAP_PROP_POS_FRAMES,
        frame_number
    )

    success, frame = cap.read()

    if not success:
        print(
            f"WARNING: Could not read frame {frame_number}"
        )
        continue

    # Output filename
    output_file = (
        OUTPUT_DIR
        / f"{video_path.stem}_frame_{frame_number:06d}.jpg"
    )

    # Save frame
    success = cv2.imwrite(
        str(output_file),
        frame
    )

    if success:
        saved += 1
        print(f"Saved: {output_file.name}")
    else:
        print(
            f"WARNING: Failed to save {output_file.name}"
        )

# ============================================================
# RELEASE VIDEO
# ============================================================

cap.release()

# ============================================================
# FINAL RESULT
# ============================================================

print("=" * 60)
print("EXTRACTION COMPLETED")
print("=" * 60)

print(f"Frames saved: {saved}")
print(
    f"Location    : {OUTPUT_DIR.resolve()}"
)

print("=" * 60)