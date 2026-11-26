import os
import sys
import cv2
import numpy as np
import csv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from types import SimpleNamespace
from ultralytics import YOLO
from tracker.bot_sort import BoTSORT


# ==============================
# KONFIGURASI
# ==============================

MODEL_PATH = "models/best.pt"
VIDEO_PATH = "videos/mot3.mp4"
# OUTPUT_PATH = "outputs/mango_tracking.mp4"

CONF = 0.45
IMGSZ = 640
DEVICE = "cpu"

GMC_METHOD = "sparseOptFlow"

EXPERIMENT = "gmc_on" if GMC_METHOD != "none" else "gmc_off"

OUTPUT_DIR = f"outputs/{EXPERIMENT}"
OUTPUT_VIDEO = f"{OUTPUT_DIR}/mango_tracking.mp4"
OUTPUT_CSV = f"{OUTPUT_DIR}/tracking_log.csv"


# ==============================
# KONFIGURASI BOT-SORT
# ==============================

args = SimpleNamespace(
    track_high_thresh=0.6,
    track_low_thresh=0.1,
    new_track_thresh=0.7,
    track_buffer=30,
    proximity_thresh=0.5,
    appearance_thresh=0.25,
    with_reid=False,
    cmc_method=GMC_METHOD,
    name="mango",
    ablation=False,
    mot20=False,
    match_thresh=0.8
)


# ==============================
# LOAD MODEL
# ==============================

print("Memuat model YOLO11...")

model = YOLO(MODEL_PATH)

print("Model berhasil dimuat.")
print("Classes:", model.names)


# ==============================
# BUKA VIDEO
# ==============================

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise RuntimeError(f"Gagal membuka video: {VIDEO_PATH}")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

print("Resolusi:", width, "x", height)
print("FPS:", fps)
print("Total frame:", total_frames)


# ==============================
# INISIALISASI TRACKER
# ==============================

tracker = BoTSORT(args, frame_rate=fps)

os.makedirs(OUTPUT_DIR, exist_ok=True)

writer = cv2.VideoWriter(
    OUTPUT_VIDEO,
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

# Riwayat tracking setiap ID
track_history = {}
tracking_logs = []

# ==============================
# PROSES VIDEO
# ==============================

frame_id = 0

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame_id += 1

    # --------------------------
    # 1. DETEKSI YOLO11
    # --------------------------

    result = model.predict(
        frame,
        conf=CONF,
        imgsz=IMGSZ,
        device=DEVICE,
        verbose=False
    )[0]

    boxes = result.boxes

    # Format:
    # [x1, y1, x2, y2, confidence, class_confidence, class_id]

    detections = []

    for box in boxes:

        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()

        confidence = float(box.conf[0])
        class_id = int(box.cls[0])

        detections.append([
            x1,
            y1,
            x2,
            y2,
            confidence,
            1.0,
            class_id
        ])

    if len(detections) > 0:
        detections = np.asarray(detections, dtype=np.float32)
    else:
        detections = np.empty((0, 7), dtype=np.float32)

    # --------------------------
    # 2. TRACKING BOT-SORT
    # --------------------------

    online_targets = tracker.update(detections, frame)

    # Catat riwayat setiap ID
    for track in online_targets:

        track_id = track.track_id

        if track_id not in track_history:
            track_history[track_id] = {
                "first_frame": frame_id,
                "last_frame": frame_id,
                "total_frames": 0
            }

        track_history[track_id]["last_frame"] = frame_id
        track_history[track_id]["total_frames"] += 1

        x1, y1, x2, y2 = map(float, track.tlbr)

        tracking_logs.append({
            "frame": frame_id,
            "track_id": track_id,
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2
        })
    # --------------------------
    # 3. VISUALISASI TRACKING
    # --------------------------

    for track in online_targets:

        x1, y1, x2, y2 = map(int, track.tlbr)

        track_id = track.track_id

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Mangga ID: {track_id}",
            (x1, max(20, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    # Informasi frame
    cv2.putText(
        frame,
        f"Frame: {frame_id}/{total_frames}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 255),
        2
    )

    writer.write(frame)

    if frame_id % 10 == 0:
        print(f"Memproses frame: {frame_id}/{total_frames}")


# ==============================
# SELESAI
# ==============================

# Simpan log tracking
with open(OUTPUT_CSV, "w", newline="") as file:
    writer_csv = csv.DictWriter(
        file,
        fieldnames=[
            "frame", "track_id",
            "x1", "y1", "x2", "y2"
        ]
    )

    writer_csv.writeheader()
    writer_csv.writerows(tracking_logs)


# Cetak ringkasan tracking
print("\n========== RINGKASAN TRACKING ==========")

print("Total ID unik:", len(track_history))
print("Total observasi:", len(tracking_logs))

print("\nRiwayat setiap ID:")

for track_id, data in sorted(track_history.items()):

    duration = (
        data["last_frame"] - data["first_frame"] + 1
    )

    print(
        f"ID {track_id}: "
        f"Frame {data['first_frame']}-{data['last_frame']} | "
        f"Terdeteksi {data['total_frames']} frame | "
        f"Rentang {duration} frame"
    )

print("\nLog disimpan di:", OUTPUT_CSV)

cap.release()
writer.release()

print("\nTracking selesai!")
print("Total frame diproses:", frame_id)
print("Hasil video:", OUTPUT_VIDEO)