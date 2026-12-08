import cv2
import numpy as np
from pathlib import Path
from argparse import Namespace

from ultralytics import YOLO
from tracker.mr_sort.mr_sort import BoTSORT


# ==============================
# CONFIGURATION
# ==============================

FRAME_DIR = Path("outputs/mot1_vlad/frames")
MODEL_PATH = "models/best.pt"

OUTPUT_DIR = Path("outputs/mr_sort_mot1")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "mr_sort_results.txt"

IMAGE_FILES = sorted(FRAME_DIR.glob("frame_*.png"))

if not IMAGE_FILES:
    raise RuntimeError("Frame MOT1 tidak ditemukan.")

print(f"Total Frames : {len(IMAGE_FILES)}")

if len(IMAGE_FILES) != 421:
    raise RuntimeError(
        f"Jumlah frame tidak sesuai! Ditemukan {len(IMAGE_FILES)}, seharusnya 421."
    )


# ==============================
# LOAD YOLO
# ==============================

model = YOLO(MODEL_PATH)


# ==============================
# INITIALIZE MR-SORT
# ==============================

args = Namespace(
    track_high_thresh=0.6,
    track_low_thresh=0.1,
    new_track_thresh=0.7,
    track_buffer=30,
    proximity_thresh=0.5,
    appearance_thresh=0.7,
    match_thresh=0.8,
    cmc_method="sparseOptFlow",
    name="MR-SORT-MOT1",
    ablation=False,
    mot20=False,
)

# Frame berurutan, tanpa sampling setiap 3 frame.
tracker = BoTSORT(args, frame_rate=30)


# ==============================
# TRACKING
# ==============================

results = []

frame_number = 0

for image_path in IMAGE_FILES:

    img = cv2.imread(str(image_path))

    if img is None:
        print(f"Gagal membaca: {image_path}")
        continue

    frame_number += 1

    # YOLO detection
    prediction = model.predict(
        img,
        conf=0.1,
        verbose=False
    )

    boxes = prediction[0].boxes

    if boxes is None or len(boxes) == 0:
        detections = np.empty((0, 5), dtype=np.float32)
    else:
        detections = boxes.data.cpu().numpy()[:, :5]

    # MR-SORT tracking
    tracks = tracker.update(detections, img)

    # Save tracking coordinates
    for track in tracks:

        x1, y1, x2, y2 = track.tlbr

        results.append([
            frame_number,
            track.track_id,
            x1,
            y1,
            x2 - x1,
            y2 - y1,
            track.score,
            -1,
            -1
        ])

    if frame_number % 10 == 0:
        print(
            f"Frame {frame_number}/{len(IMAGE_FILES)} | "
            f"Detections: {len(detections)} | "
            f"Tracks: {len(tracks)}"
        )


# ==============================
# SAVE MOT RESULTS
# ==============================

with open(OUTPUT_FILE, "w") as f:

    for row in results:

        f.write(
            f"{row[0]},{row[1]},"
            f"{row[2]:.2f},{row[3]:.2f},"
            f"{row[4]:.2f},{row[5]:.2f},"
            f"{row[6]:.6f},{row[7]},{row[8]}\n"
        )


print("\n========== MR-SORT MOT1 COMPLETE ==========")
print(f"Frames processed : {frame_number}")
print(f"Total predictions: {len(results)}")
print(f"Output           : {OUTPUT_FILE}")