import cv2
from argparse import Namespace
from ultralytics import YOLO

from tracker.mr_sort.mr_sort import BoTSORT


# 1. Load YOLO
model = YOLO("models/best.pt")

# 2. Inisialisasi MR-SORT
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

# 3. Proses 10 frame berurutan
for frame_number in range(742, 752):

    image_path = (
        f"dataset-mango/original/train/images/"
        f"vid06_frame_{frame_number:06d}.png"
    )

    img = cv2.imread(image_path)

    if img is None:
        print(f"Frame {frame_number}: gagal dibaca")
        continue

    # YOLO detection
    results = model.predict(img, conf=0.1, verbose=False)
    boxes = results[0].boxes

    if boxes is None or len(boxes) == 0:
        detections = []
    else:
        detections = boxes.data.cpu().numpy()[:, :5]

    # MR-SORT tracking
    tracks = tracker.update(detections, img)

    # Hasil
    track_ids = [track.track_id for track in tracks]

    print(
        f"Frame {frame_number} | "
        f"Detections: {len(detections):2d} | "
        f"Tracks: {len(tracks):2d} | "
        f"IDs: {track_ids}"
    )