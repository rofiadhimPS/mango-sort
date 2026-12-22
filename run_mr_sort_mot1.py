import cv2
import numpy as np
import time

from pathlib import Path
from argparse import Namespace

from ultralytics import YOLO
from tracker.mr_sort.mr_sort import BoTSORT


# ==============================
# CONFIGURATION
# ==============================

VIDEO_PATH = Path("videos/vid06(mot-1).mp4")

OUTPUT_DIR = Path("outputs/mr_sort_mot1")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Model yang akan diuji
MODELS = {
    "yolov8": "models/yolo8.pt",
    "yolov11": "models/yolo11.pt",
    "yolov26": "models/yolo26.pt",
}

CONF_THRESHOLD = 0.1


# ==============================
# CHECK VIDEO
# ==============================

if not VIDEO_PATH.exists():
    raise FileNotFoundError(
        f"Video tidak ditemukan: {VIDEO_PATH}"
    )

cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():
    raise RuntimeError("Gagal membuka video.")

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fps = cap.get(cv2.CAP_PROP_FPS)

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

cap.release()

print("========== VIDEO INFORMATION ==========")
print(f"Video       : {VIDEO_PATH}")
print(f"Total Frames: {total_frames}")
print(f"FPS         : {fps}")
print(f"Resolution  : {width}x{height}")


# ==============================
# INITIALIZE MR-SORT ARGS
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
    name="MR-SORT",
    ablation=False,
    mot20=False,
)


# ==============================
# TRACKING FUNCTION
# ==============================

def run_tracking(model_name, model_path):

    print(f"\n{'=' * 50}")
    print(f"STARTING: {model_name.upper()}")
    print(f"{'=' * 50}")

    model_path = Path(model_path)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model tidak ditemukan: {model_path}"
        )

    # Load YOLO model
    model = YOLO(str(model_path))

    # Initialize tracker baru untuk setiap model
    tracker = BoTSORT(
        args,
        frame_rate=30
    )

    # Output directory
    model_output_dir = OUTPUT_DIR / model_name
    model_output_dir.mkdir(parents=True, exist_ok=True)

    output_file = model_output_dir / "mr_sort_results.txt"

    # Buka ulang video untuk setiap model
    cap = cv2.VideoCapture(str(VIDEO_PATH))

    if not cap.isOpened():
        raise RuntimeError(
            f"Gagal membuka video: {VIDEO_PATH}"
        )

    results = []

    frame_number = 0
    start_time = time.perf_counter()

    # ==============================
    # PROCESS VIDEO
    # ==============================

    while True:

        ret, img = cap.read()

        if not ret:
            break

        frame_number += 1

        # YOLO detection
        prediction = model.predict(
            img,
            conf=CONF_THRESHOLD,
            verbose=False
        )

        boxes = prediction[0].boxes

        if boxes is None or len(boxes) == 0:

            detections = np.empty(
                (0, 5),
                dtype=np.float32
            )

        else:

            detections = (
                boxes.data.cpu().numpy()[:, :5]
            )

        # MR-SORT tracking
        tracks = tracker.update(
            detections,
            img
        )

        # Save tracking results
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

        # Progress
        if frame_number % 10 == 0:

            print(
                f"[{model_name}] "
                f"Frame: {frame_number}/{total_frames} | "
                f"Detections: {len(detections)} | "
                f"Tracks: {len(tracks)}"
            )

    cap.release()

    # ==============================
    # SAVE MOT RESULTS
    # ==============================

    with open(output_file, "w") as f:

        for row in results:

            f.write(
                f"{row[0]},{row[1]},"
                f"{row[2]:.2f},{row[3]:.2f},"
                f"{row[4]:.2f},{row[5]:.2f},"
                f"{row[6]:.6f},{row[7]},{row[8]}\n"
            )

    elapsed_time = time.perf_counter() - start_time

    # Unique predicted IDs
    unique_ids = set(
        int(row[1]) for row in results
    )

    print(f"\n========== {model_name.upper()} COMPLETE ==========")

    print(f"Frames processed : {frame_number}")
    print(f"Total predictions: {len(results)}")
    print(f"Unique Track IDs : {len(unique_ids)}")
    print(f"Processing time  : {elapsed_time:.2f} seconds")
    print(f"Output           : {output_file}")


# ==============================
# RUN ALL MODELS
# ==============================

for model_name, model_path in MODELS.items():

    run_tracking(
        model_name,
        model_path
    )


print("\n========================================")
print("ALL YOLO MODELS TRACKING COMPLETED")
print("========================================")