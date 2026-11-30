import cv2
import csv
import numpy as np

from pathlib import Path
from collections import defaultdict

from tracker.mr_sort.surf_extractor import SURFExtractor
from tracker.mr_sort.vlad_encoder import VLADEEncoder


# ==================================================
# KONFIGURASI
# ==================================================

VIDEO_PATH = "videos/vid07(mot-2).mp4"
GT_PATH = Path("videos/gt-02.txt")

CODEBOOK_PATH = Path("models/vlad/surf_vlad_k64.npz")

OUTPUT_DIR = Path("outputs/mot2_vlad")
FRAME_DIR = OUTPUT_DIR / "frames"

CSV_PATH = OUTPUT_DIR / "vlad_features.csv"
NPZ_PATH = OUTPUT_DIR / "vlad_vectors.npz"


# ==================================================
# INISIALISASI
# ==================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FRAME_DIR.mkdir(parents=True, exist_ok=True)

surf = SURFExtractor(
    hessian_threshold=100,
    n_octaves=4,
    n_octave_layers=3,
    scale_factor=4
)

vlad = VLADEEncoder(
    codebook_path=CODEBOOK_PATH,
    intra_normalization=True
)

print("SURF descriptor size:", surf.descriptor_size)
print("VLAD output size:", vlad.output_size)


# ==================================================
# BACA GROUND TRUTH
# ==================================================

annotations = defaultdict(list)

with open(GT_PATH, newline="") as file:
    reader = csv.reader(file)

    for row in reader:
        frame_id = int(row[0])
        track_id = int(row[1])

        x = float(row[2])
        y = float(row[3])
        width = float(row[4])
        height = float(row[5])

        confidence = float(row[6])
        class_id = int(row[7])
        visibility = float(row[8])

        annotations[frame_id].append({
            "track_id": track_id,
            "bbox": (
                x,
                y,
                x + width,
                y + height
            ),
            "visibility": visibility,
            "confidence": confidence,
            "class_id": class_id
        })


# ==================================================
# BUKA VIDEO
# ==================================================

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise RuntimeError(f"Gagal membuka video: {VIDEO_PATH}")

total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

print("Total frame video:", total_video_frames)
print("Total frame GT:", len(annotations))


# ==================================================
# EKSTRAKSI SURF + VLAD
# ==================================================

metadata = []
vectors = []
feature_rows = []

total_objects = 0
objects_with_surf = 0
objects_without_surf = 0

for frame_id in sorted(annotations):

    # GT frame 1 = video frame index 0
    video_frame_index = frame_id - 1

    cap.set(cv2.CAP_PROP_POS_FRAMES, video_frame_index)

    ret, image = cap.read()

    if not ret:
        raise RuntimeError(
            f"Gagal membaca video frame {video_frame_index}"
        )

    frame_name = f"frame_{frame_id:03d}.jpg"
    frame_path = FRAME_DIR / frame_name

    if not cv2.imwrite(str(frame_path), image):
        raise RuntimeError(f"Gagal menyimpan frame: {frame_path}")

    for detection_id, obj in enumerate(annotations[frame_id]):

        total_objects += 1

        descriptors = surf.extract(
            image,
            obj["bbox"]
        )

        descriptor_count = len(descriptors)

        vector = vlad.encode(descriptors)

        if descriptor_count > 0:
            objects_with_surf += 1
        else:
            objects_without_surf += 1

        metadata.append([
            frame_id,
            obj["track_id"]
        ])

        vectors.append(vector)

        feature_rows.append({
            "frame": frame_id,
            "frame_file": frame_name,
            "detection_id": detection_id,
            "track_id": obj["track_id"],
            "x1": obj["bbox"][0],
            "y1": obj["bbox"][1],
            "x2": obj["bbox"][2],
            "y2": obj["bbox"][3],
            "visibility": obj["visibility"],
            "confidence": obj["confidence"],
            "class_id": obj["class_id"],
            "surf_count": descriptor_count,
            "valid_vlad": int(descriptor_count > 0)
        })

    if frame_id % 10 == 0:
        print(
            f"Progress: {frame_id}/528 frame | "
            f"Objek: {total_objects} | "
            f"SURF berhasil: {objects_with_surf}"
        )

cap.release()


# ==================================================
# SIMPAN CSV
# ==================================================

fieldnames = list(feature_rows[0].keys())

with open(CSV_PATH, "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(feature_rows)


# ==================================================
# SIMPAN NPZ
# ==================================================

metadata = np.asarray(metadata, dtype=np.int32)
vectors = np.asarray(vectors, dtype=np.float32)

np.savez_compressed(
    NPZ_PATH,
    metadata=metadata,
    vlad_k64=vectors
)


# ==================================================
# RINGKASAN
# ==================================================

print("\n========== HASIL EKSTRAKSI MOT-2 ==========")

print("Total frame GT:", len(annotations))
print("Total objek:", total_objects)

print("Objek dengan SURF:", objects_with_surf)
print("Objek tanpa SURF:", objects_without_surf)

print(
    "Persentase SURF:",
    f"{objects_with_surf / total_objects * 100:.2f}%"
)

print("Metadata shape:", metadata.shape)
print("VLAD shape:", vectors.shape)

print("\nCSV:", CSV_PATH)
print("NPZ:", NPZ_PATH)
print("Frame:", FRAME_DIR)