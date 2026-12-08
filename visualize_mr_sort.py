import cv2
from pathlib import Path
from argparse import Namespace
from ultralytics import YOLO

from tracker.mr_sort.mr_sort import BoTSORT


# ==========================================
# CONFIGURATION
# ==========================================

MODEL_PATH = "models/best.pt"

IMAGE_DIR = Path(
    "dataset-mango/original/train/images"
)

OUTPUT_DIR = Path("outputs/mr_sort_images")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

START_FRAME = 742
END_FRAME = 751


# ==========================================
# LOAD YOLO
# ==========================================

model = YOLO(MODEL_PATH)


# ==========================================
# INITIALIZE MR-SORT
# ==========================================

args = Namespace(
    track_high_thresh=0.6,
    track_low_thresh=0.1,
    new_track_thresh=0.7,
    track_buffer=30,
    proximity_thresh=0.5,
    appearance_thresh=0.25,
    cmc_method="none",
    name="MR-SORT-Test",
    ablation=False,
    mot20=False,
    match_thresh=0.8,
)

tracker = BoTSORT(args, frame_rate=30)


# ==========================================
# PROCESS FRAMES
# ==========================================

for frame_number in range(START_FRAME, END_FRAME + 1):

    image_path = (
        IMAGE_DIR /
        f"vid06_frame_{frame_number:06d}.png"
    )

    img = cv2.imread(str(image_path))

    if img is None:
        print(f"Frame {frame_number}: gagal dibaca")
        continue

    results = model.predict(
        img,
        conf=0.1,
        verbose=False
    )

    boxes = results[0].boxes

    if boxes is None or len(boxes) == 0:
        detections = []
    else:
        detections = boxes.data.cpu().numpy()[:, :5]

    tracks = tracker.update(detections, img)
    # Detection yang berhasil mendapatkan track
    matched_detection_indices = {
        id(track) for track in tracks
    }

    # Gambar semua detection YOLO yang tidak memiliki track
    tracked_boxes = []

    for track in tracks:
        tracked_boxes.append(track.tlbr)

    for detection in detections:

        x1, y1, x2, y2, score = detection

        # Periksa apakah detection memiliki track
        is_tracked = False

        for track_box in tracked_boxes:

            tx1, ty1, tx2, ty2 = track_box

            intersection_x1 = max(x1, tx1)
            intersection_y1 = max(y1, ty1)
            intersection_x2 = min(x2, tx2)
            intersection_y2 = min(y2, ty2)

            intersection = max(0, intersection_x2 - intersection_x1) * \
                        max(0, intersection_y2 - intersection_y1)

            area_det = (x2 - x1) * (y2 - y1)
            area_track = (tx2 - tx1) * (ty2 - ty1)

            union = area_det + area_track - intersection

            iou = intersection / union if union > 0 else 0

            if iou > 0.9:
                is_tracked = True
                break

        if not is_tracked:

            cv2.rectangle(
                img,
                (int(x1), int(y1)),
                (int(x2), int(y2)),
                (0, 0, 255),
                2
            )

            cv2.putText(
                img,
                f"Untracked {score:.2f}",
                (int(x1), max(int(y1) - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2
            )

    # ======================================
    # DRAW TRACKING RESULTS
    # ======================================

    for track in tracks:

        x1, y1, x2, y2 = map(int, track.tlbr)

        track_id = track.track_id

        cv2.rectangle(
            img,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        label = f"ID: {track_id}"

        cv2.putText(
            img,
            label,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

    # ======================================
    # FRAME INFORMATION
    # ======================================

    cv2.putText(
        img,
        f"Frame: {frame_number}",
        (30, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 255),
        2
    )

    cv2.putText(
        img,
        f"Detections: {len(detections)}",
        (30, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 0, 0),
        2
    )

    cv2.putText(
        img,
        f"Tracked: {len(tracks)}",
        (30, 130),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    # ======================================
    # SAVE IMAGE
    # ======================================

    output_path = (
        OUTPUT_DIR /
        f"mr_sort_frame_{frame_number:06d}.jpg"
    )

    cv2.imwrite(str(output_path), img)

    print(
        f"Frame {frame_number} | "
        f"Detections: {len(detections)} | "
        f"Tracks: {len(tracks)} | "
        f"Saved: {output_path}"
    )


print("\nVisualisasi selesai!")
print(f"Folder output: {OUTPUT_DIR}")
