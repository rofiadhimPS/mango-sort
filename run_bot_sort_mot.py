import cv2
import torch
from pathlib import Path
from types import SimpleNamespace
from ultralytics import YOLO

from tracker.bot_sort import BoTSORT


VIDEO_PATH = "videos/vid07(mot-2).mp4"
MODEL_PATH = "models/best.pt"

OUTPUT_DIR = Path("outputs/bot_sort_mot")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "bot_sort_results.txt"


args = SimpleNamespace(
    track_high_thresh=0.6,
    track_low_thresh=0.1,
    new_track_thresh=0.7,
    track_buffer=30,
    proximity_thresh=0.5,
    appearance_thresh=0.25,
    cmc_method="sparseOptFlow",
    name="BoT-SORT-MOT2",
    ablation=False,
    mot20=False,
    match_thresh=0.8,
    with_reid=False,
)


model = YOLO(MODEL_PATH)

cap = cv2.VideoCapture(VIDEO_PATH)

fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

tracker = BoTSORT(args, frame_rate=fps)

frame_id = 0
total_records = 0

with open(OUTPUT_FILE, "w") as file:

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        frame_id += 1

        results = model(
            frame,
            conf=0.1,
            verbose=False
        )

        boxes = results[0].boxes.data.cpu().numpy()

        if len(boxes) > 0:
            detections = boxes[:, :5]
        else:
            detections = []

        online_targets = tracker.update(
            detections,
            frame
        )

        for track in online_targets:

            x1, y1, x2, y2 = track.tlbr

            track_id = track.track_id
            score = track.score

            width = x2 - x1
            height = y2 - y1

            file.write(
                f"{frame_id},{track_id},"
                f"{x1:.2f},{y1:.2f},"
                f"{width:.2f},{height:.2f},"
                f"{score:.6f},-1,-1\n"
            )

            total_records += 1

        if frame_id % 50 == 0:
            print(
                f"Frame: {frame_id}/{total_frames} | "
                f"Records: {total_records}"
            )


cap.release()

print("\n========== BoT-SORT COMPLETE ==========")
print(f"Frames processed : {frame_id}")
print(f"Total records    : {total_records}")
print(f"Output           : {OUTPUT_FILE}")