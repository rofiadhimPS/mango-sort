import cv2
import numpy as np
import time

from pathlib import Path
from argparse import Namespace

from ultralytics import YOLO
from tracker.mr_sort.mr_sort import BoTSORT


# ============================================================
# CONFIGURATION
# ============================================================

VIDEO_PATH = Path("videos/vid08(mot-3).mp4")

OUTPUT_DIR = Path("outputs/mr_sort_mot3")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODELS = {
    "yolov8": "models/yolo8.pt",
    "yolov11": "models/yolo11.pt",
    "yolov26": "models/yolo26.pt",
}

CONF_THRESHOLD = 0.1
FRAME_INTERVAL = 3


# ============================================================
# CHECK VIDEO
# ============================================================

if not VIDEO_PATH.exists():
    raise FileNotFoundError(
        f"Video tidak ditemukan: {VIDEO_PATH}"
    )

cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():
    raise RuntimeError(
        f"Gagal membuka video: {VIDEO_PATH}"
    )

total_frames = int(
    cap.get(cv2.CAP_PROP_FRAME_COUNT)
)

fps = cap.get(
    cv2.CAP_PROP_FPS
)

width = int(
    cap.get(cv2.CAP_PROP_FRAME_WIDTH)
)

height = int(
    cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
)

cap.release()

if total_frames <= 0:
    raise RuntimeError("Jumlah frame video tidak valid.")

if fps <= 0:
    raise RuntimeError("FPS video tidak valid.")

effective_fps = fps / FRAME_INTERVAL

expected_frames = (
    (total_frames - 1) // FRAME_INTERVAL
) + 1


print("\n========== VIDEO INFORMATION ==========")
print(f"Video            : {VIDEO_PATH}")
print(f"Total Frames     : {total_frames}")
print(f"Original FPS     : {fps:.2f}")
print(f"Effective FPS    : {effective_fps:.2f}")
print(f"Frame Interval   : {FRAME_INTERVAL}")
print(f"Resolution       : {width}x{height}")
print(f"Expected Frames  : {expected_frames}")


# ============================================================
# INITIALIZE MR-SORT ARGS
# ============================================================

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


# ============================================================
# TRACKING FUNCTION
# ============================================================

def run_tracking(model_name, model_path):

    print("\n" + "=" * 60)
    print(f"STARTING: {model_name.upper()}")
    print("=" * 60)

    model_path = Path(model_path)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model tidak ditemukan: {model_path}"
        )

    # --------------------------------------------------------
    # LOAD YOLO MODEL
    # --------------------------------------------------------

    model = YOLO(str(model_path))

    # --------------------------------------------------------
    # INITIALIZE MR-SORT
    # --------------------------------------------------------

    tracker = BoTSORT(
        args,
        frame_rate=effective_fps
    )

    # --------------------------------------------------------
    # OUTPUT DIRECTORY
    # --------------------------------------------------------

    model_output_dir = OUTPUT_DIR / model_name

    model_output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = (
        model_output_dir / "mr_sort_results.txt"
    )

    # --------------------------------------------------------
    # OPEN VIDEO
    # --------------------------------------------------------

    cap = cv2.VideoCapture(str(VIDEO_PATH))

    if not cap.isOpened():
        raise RuntimeError(
            f"Gagal membuka video: {VIDEO_PATH}"
        )

    # --------------------------------------------------------
    # INITIALIZE VARIABLES
    # --------------------------------------------------------

    results = []

    original_frame_number = 0
    gt_frame_number = 0

    processed_frames = 0

    total_predictions = 0

    start_time = time.perf_counter()

    # ========================================================
    # PROCESS VIDEO
    # ========================================================

    while True:

        ret, img = cap.read()

        if not ret:
            break

        # ----------------------------------------------------
        # FRAME SAMPLING
        # Original frame: 0, 3, 6, 9, ...
        # ----------------------------------------------------

        if original_frame_number % FRAME_INTERVAL == 0:

            # GT frame numbering starts from 1
            gt_frame_number += 1

            processed_frames += 1

            # ================================================
            # YOLO DETECTION
            # ================================================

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

                detections = detections.astype(
                    np.float32
                )

            # ================================================
            # MR-SORT TRACKING
            # ================================================

            tracks = tracker.update(
                detections,
                img
            )

            # ================================================
            # SAVE TRACKING RESULTS
            # ================================================

            for track in tracks:

                x1, y1, x2, y2 = track.tlbr

                x = float(x1)
                y = float(y1)

                w = float(x2 - x1)
                h = float(y2 - y1)

                track_id = int(track.track_id)
                confidence = float(track.score)

                results.append([
                    gt_frame_number,
                    track_id,
                    x,
                    y,
                    w,
                    h,
                    confidence,
                    -1,
                    -1
                ])

                total_predictions += 1

            # ================================================
            # PROGRESS
            # ================================================

            if processed_frames % 10 == 0:

                print(
                    f"[{model_name}] "
                    f"Original Frame: {original_frame_number} | "
                    f"GT Frame: {gt_frame_number} | "
                    f"Processed: {processed_frames}/{expected_frames} | "
                    f"Detections: {len(detections)} | "
                    f"Tracks: {len(tracks)}"
                )

        # ----------------------------------------------------
        # NEXT ORIGINAL FRAME
        # ----------------------------------------------------

        original_frame_number += 1

    cap.release()

    # ========================================================
    # VALIDATE FRAME COUNT
    # ========================================================

    if processed_frames != expected_frames:

        raise RuntimeError(
            f"Jumlah frame tidak sesuai! "
            f"Expected: {expected_frames}, "
            f"Processed: {processed_frames}"
        )

    # ========================================================
    # SAVE MOT RESULTS
    # ========================================================

    with open(output_file, "w") as f:

        for row in results:

            f.write(
                f"{row[0]},"
                f"{row[1]},"
                f"{row[2]:.2f},"
                f"{row[3]:.2f},"
                f"{row[4]:.2f},"
                f"{row[5]:.2f},"
                f"{row[6]:.6f},"
                f"{row[7]},"
                f"{row[8]}\n"
            )

    # ========================================================
    # SUMMARY
    # ========================================================

    elapsed_time = (
        time.perf_counter() - start_time
    )

    unique_ids = set(
        int(row[1])
        for row in results
    )

    print(
        f"\n========== {model_name.upper()} COMPLETE =========="
    )

    print(f"Total video frames : {total_frames}")
    print(f"Processed frames   : {processed_frames}")
    print(f"Skipped frames     : {total_frames - processed_frames}")
    print(f"Frame interval     : {FRAME_INTERVAL}")
    print(f"GT frame range     : 1 - {gt_frame_number}")
    print(f"Total predictions  : {total_predictions}")
    print(f"Unique Track IDs   : {len(unique_ids)}")
    print(f"Processing time    : {elapsed_time:.2f} seconds")
    print(f"Output             : {output_file}")


# ============================================================
# RUN ALL MODELS
# ============================================================

for model_name, model_path in MODELS.items():

    run_tracking(
        model_name,
        model_path
    )


# ============================================================
# FINISHED
# ============================================================

print("\n" + "=" * 60)
print("ALL YOLO MODELS TRACKING COMPLETED")
print("=" * 60)