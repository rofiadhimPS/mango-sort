import cv2
import numpy as np
from pathlib import Path
from argparse import Namespace
from ultralytics import YOLO

from tracker.mr_sort.mr_sort import BoTSORT


# ==============================
# CONFIGURATION
# ==============================

VIDEO_PATH = "videos/vid07(mot-2).mp4"
MODEL_PATH = "models/best.pt"

OUTPUT_DIR = Path("outputs/mr_sort_mot")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "mr_sort_results.txt"


# ==============================
# LOAD VIDEO
# ==============================

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise RuntimeError("Gagal membuka video.")

fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

print(f"FPS          : {fps:.2f}")
print(f"Total Frames : {total_frames}")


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
    cmc_method="sparseOptFlow",
    name="MR-SORT-MOT2",
    ablation=False,
    mot20=False,
    match_thresh=0.8,
)

tracker = BoTSORT(args, frame_rate=fps)


# ==============================
# TRACKING
# ==============================

results = []

frame_number = 0

while True:

    ret, img = cap.read()

    if not ret:
        break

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
        # Format: x1, y1, x2, y2, confidence
        detections = boxes.data.cpu().numpy()[:, :5]

    # MR-SORT tracking
    tracks = tracker.update(detections, img)

    # Save tracking coordinates
    for track in tracks:

        x1, y1, x2, y2 = track.tlbr

        width = x2 - x1
        height = y2 - y1

        results.append([
            frame_number,
            track.track_id,
            x1,
            y1,
            width,
            height,
            track.score,
            -1,
            -1
        ])

    if frame_number % 10 == 0:
        print(
            f"Frame {frame_number}/{total_frames} | "
            f"Detections: {len(detections)} | "
            f"Tracks: {len(tracks)}"
        )


# ==============================
# SAVE MOT RESULTS
# ==============================

cap.release()

with open(OUTPUT_FILE, "w") as f:

    for row in results:

        f.write(
            f"{row[0]},{row[1]},"
            f"{row[2]:.2f},{row[3]:.2f},"
            f"{row[4]:.2f},{row[5]:.2f},"
            f"{row[6]:.6f},{row[7]},{row[8]}\n"
        )


print("\n========== MR-SORT COMPLETE ==========")
print(f"Frames processed : {frame_number}")
print(f"Total tracks     : {len(results)}")
print(f"Output           : {OUTPUT_FILE}")