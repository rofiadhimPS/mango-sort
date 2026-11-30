import cv2
import csv
import numpy as np
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity

FRAME_DIR = Path("outputs/vlad_test/frames")

DETECTION_DIR = Path(
    "/home/rofiadhim-rajab/Programming Ground/React/"
    "mango-backend/runs/detect/outputs/vlad_test/"
    "yolo_detection"
)

OUTPUT_DIR = Path("outputs/vlad_test")

data = np.load(OUTPUT_DIR / "vlad_vectors.npz")

with open(OUTPUT_DIR / "vlad_features.csv") as f:
    rows = list(csv.DictReader(f))


# ==================================================
# PASANGAN YANG DIUJI
# ==================================================

pair_a = ("frame_001.jpg", 0)
pair_b = ("frame_030.jpg", 29)


# ==================================================
# AMBIL DATA DETEKSI
# ==================================================

def get_detection(key):
    for row in rows:
        if (
            row["frame"] == key[0]
            and int(row["detection_id"]) == key[1]
        ):
            return row

    raise ValueError(f"Deteksi tidak ditemukan: {key}")


# ==================================================
# CARI INDEKS VEKTOR
# ==================================================

def get_vector_index(key):
    for i, metadata in enumerate(data["metadata"]):
        if (
            metadata[0] == key[0]
            and int(metadata[1]) == key[1]
        ):
            return i

    raise ValueError(f"Vektor tidak ditemukan: {key}")


# ==================================================
# GAMBAR BOUNDING BOX
# ==================================================

def draw_detections(image, frame_name, highlight_id):

    frame_rows = [
        row for row in rows
        if row["frame"] == frame_name
    ]

    for row in frame_rows:

        detection_id = int(row["detection_id"])

        x1 = int(row["x1"])
        y1 = int(row["y1"])
        x2 = int(row["x2"])
        y2 = int(row["y2"])

        if detection_id == highlight_id:
            color = (0, 255, 0)
            thickness = 3
        else:
            color = (0, 165, 255)
            thickness = 1

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            color,
            thickness
        )

        cv2.putText(
            image,
            str(detection_id),
            (x1, max(y1 - 5, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )

    return image


# ==================================================
# LOAD FRAME
# ==================================================

image_a = cv2.imread(
    str(FRAME_DIR / pair_a[0])
)

image_b = cv2.imread(
    str(FRAME_DIR / pair_b[0])
)

if image_a is None or image_b is None:
    raise FileNotFoundError("Gambar frame tidak ditemukan.")


image_a = draw_detections(
    image_a,
    pair_a[0],
    pair_a[1]
)

image_b = draw_detections(
    image_b,
    pair_b[0],
    pair_b[1]
)


# ==================================================
# RESIZE AGAR UKURAN SAMA
# ==================================================

target_height = 1000

def resize_height(image, height):

    scale = height / image.shape[0]

    width = int(image.shape[1] * scale)

    return cv2.resize(
        image,
        (width, height)
    )


image_a = resize_height(image_a, target_height)
image_b = resize_height(image_b, target_height)

canvas = np.hstack((image_a, image_b))


# ==================================================
# HITUNG COSINE SIMILARITY
# ==================================================

index_a = get_vector_index(pair_a)
index_b = get_vector_index(pair_b)

scores = []

for k in [16, 32, 64]:

    vectors = data[f"vlad_k{k}"]

    score = cosine_similarity(
        vectors[index_a:index_a + 1],
        vectors[index_b:index_b + 1]
    )[0, 0]

    scores.append(f"K={k}: {score:.4f}")


# ==================================================
# TAMBAHKAN INFORMASI
# ==================================================

print("\n========== HASIL PERBANDINGAN ==========")

for score in scores:
    print(score)

print("\nPasangan A:", pair_a)
print("Pasangan B:", pair_b)

output = OUTPUT_DIR / "pair_comparison.jpg"

cv2.imwrite(str(output), canvas)

print("\nGambar disimpan:", output)