import cv2
import numpy as np

from pathlib import Path
from types import SimpleNamespace
from ultralytics import YOLO

from tracker.bot_sort import BoTSORT


# ==========================================
# CONFIGURATION
# ==========================================

VIDEO_PATH = "videos/vid08(mot-3).mp4"

OUTPUT_DIR = Path("outputs/bot_sort_mot3")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CONF_THRESHOLD = 0.1
FRAME_INTERVAL = 3


# ==========================================
# MODEL CONFIGURATION
# ==========================================

MODELS = {
    "yolov8": "models/yolo8.pt",
    "yolov11": "models/yolo11.pt",
    "yolov26": "models/yolo26.pt",
}


# ==========================================
# BOT-SORT CONFIGURATION
# ==========================================

def create_tracker(frame_rate):

    args = SimpleNamespace(
        track_high_thresh=0.6,
        track_low_thresh=0.1,
        new_track_thresh=0.7,
        track_buffer=30,
        proximity_thresh=0.5,
        appearance_thresh=0.25,
        cmc_method="sparseOptFlow",
        name="BoT-SORT",
        ablation=False,
        mot20=False,
        match_thresh=0.8,
        with_reid=False,
    )

    return BoTSORT(
        args,
        frame_rate=frame_rate
    )


# ==========================================
# PROCESS EACH MODEL
# ==========================================

for model_name, model_path in MODELS.items():

    print(f"\n========== {model_name.upper()} + BOT-SORT ==========")

    # --------------------------------------
    # Check model
    # --------------------------------------

    if not Path(model_path).exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}"
        )

    # --------------------------------------
    # Output directory
    # --------------------------------------

    model_output_dir = OUTPUT_DIR / model_name
    model_output_dir.mkdir(parents=True, exist_ok=True)

    output_file = model_output_dir / "bot_sort_results.txt"

    # --------------------------------------
    # Load YOLO
    # --------------------------------------

    model = YOLO(model_path)

    # --------------------------------------
    # Open video
    # --------------------------------------

    cap = cv2.VideoCapture(VIDEO_PATH)

    if not cap.isOpened():
        raise RuntimeError(
            f"Cannot open video: {VIDEO_PATH}"
        )

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    effective_fps = fps / FRAME_INTERVAL

    expected_frames = (
        (total_frames - 1) // FRAME_INTERVAL
    ) + 1

    # --------------------------------------
    # Initialize tracker
    # --------------------------------------

    tracker = create_tracker(effective_fps)

    # --------------------------------------
    # Tracking counters
    # --------------------------------------

    original_frame_id = 0
    evaluation_frame_id = 0
    total_records = 0

    # ======================================
    # TRACKING LOOP
    # ======================================

    with open(output_file, "w") as file:

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            current_original_frame = original_frame_id
            original_frame_id += 1

            # ----------------------------------
            # Frame sampling
            # ----------------------------------

            if current_original_frame % FRAME_INTERVAL != 0:
                continue

            evaluation_frame_id += 1

            # ----------------------------------
            # YOLO detection
            # ----------------------------------

            results = model(
                frame,
                conf=CONF_THRESHOLD,
                verbose=False
            )

            boxes = results[0].boxes.data.cpu().numpy()

            if len(boxes) > 0:
                detections = boxes[:, :5]
            else:
                detections = np.empty((0, 5))

            # ----------------------------------
            # BoT-SORT tracking
            # ----------------------------------

            online_targets = tracker.update(
                detections,
                frame
            )

            # ----------------------------------
            # Save MOT results
            # ----------------------------------

            for track in online_targets:

                x1, y1, x2, y2 = track.tlbr

                track_id = track.track_id
                score = track.score

                width = x2 - x1
                height = y2 - y1

                file.write(
                    f"{evaluation_frame_id},"
                    f"{track_id},"
                    f"{x1:.2f},"
                    f"{y1:.2f},"
                    f"{width:.2f},"
                    f"{height:.2f},"
                    f"{score:.6f},-1,-1\n"
                )

                total_records += 1

            # ----------------------------------
            # Progress
            # ----------------------------------

            if evaluation_frame_id % 50 == 0:

                print(
                    f"Original Frame: "
                    f"{current_original_frame + 1}/{total_frames} | "
                    f"Evaluation Frame: "
                    f"{evaluation_frame_id}/{expected_frames} | "
                    f"Records: {total_records}"
                )

    # ======================================
    # RELEASE RESOURCES
    # ======================================

    cap.release()

    # ======================================
    # VALIDATION
    # ======================================

    print(f"\n========== {model_name.upper()} SUMMARY ==========")

    print(f"Original FPS     : {fps}")
    print(f"Effective FPS    : {effective_fps}")
    print(f"Frame Interval   : {FRAME_INTERVAL}")

    print(f"Original Frames  : {total_frames}")
    print(f"Expected Frames  : {expected_frames}")
    print(f"Processed Frames : {evaluation_frame_id}")

    print(f"Total Records    : {total_records}")
    print(f"Output           : {output_file}")

    if evaluation_frame_id == expected_frames:
        print("Frame Validation : PASSED")
    else:
        print("Frame Validation : FAILED")

    print(f"\n========== {model_name.upper()} COMPLETE ==========")


print("\n========== ALL BOT-SORT MODELS COMPLETE ==========")