import cv2
from pathlib import Path
from types import SimpleNamespace
from ultralytics import YOLO

from tracker.bot_sort import BoTSORT


FRAME_DIR = Path("outputs/mot3_vlad/frames")
MODEL_PATH = "models/best.pt"

OUTPUT_DIR = Path("outputs/bot_sort_mot3")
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
    name="BoT-SORT-MOT3",
    ablation=False,
    mot20=False,
    match_thresh=0.8,
    with_reid=False,
)


IMAGE_FILES = sorted(FRAME_DIR.glob("frame_*.jpg"))

if not IMAGE_FILES:
    raise RuntimeError("Frame MOT-03 tidak ditemukan!")


model = YOLO(MODEL_PATH)

# Frame MOT-03 diambil setiap 3 frame.
original_fps = 27.83
sampled_fps = original_fps / 3

tracker = BoTSORT(args, frame_rate=sampled_fps)

frame_id = 0
total_records = 0


with open(OUTPUT_FILE, "w") as file:

    for image_path in IMAGE_FILES:

        frame = cv2.imread(str(image_path))

        if frame is None:
            print(f"Gagal membaca: {image_path}")
            continue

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

        if frame_id % 10 == 0:
            print(
                f"Frame: {frame_id}/{len(IMAGE_FILES)} | "
                f"Records: {total_records}"
            )


print("\n========== BoT-SORT MOT3 COMPLETE ==========")
print(f"Frames processed : {frame_id}")
print(f"Total records    : {total_records}")
print(f"Output           : {OUTPUT_FILE}")