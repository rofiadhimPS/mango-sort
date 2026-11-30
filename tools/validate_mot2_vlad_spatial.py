import csv
import numpy as np
from pathlib import Path
from collections import defaultdict

# ==================================================
# CONFIGURATION
# ==================================================

CSV_PATH = Path("outputs/mot2_vlad/vlad_features.csv")
NPZ_PATH = Path("outputs/mot2_vlad/vlad_vectors.npz")

OUTPUT_DIR = Path("outputs/mot2_vlad/spatial_validation")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

THRESHOLD = 0.1889
MAX_FRAME_GAP = 1

# Spatial validation configuration
SPATIAL_THRESHOLD = 0.0

# ==================================================
# LOAD DATA
# ==================================================

print("Memuat data VLAD...")

with open(CSV_PATH, newline="") as f:
    rows = list(csv.DictReader(f))

data = np.load(NPZ_PATH)
vectors = data["vlad_k64"].astype(np.float32)

assert len(rows) == len(vectors), "Jumlah data tidak cocok!"

print(f"Total objek       : {len(rows)}")
print(f"Dimensi VLAD      : {vectors.shape}")
print(f"Threshold VLAD    : {THRESHOLD}")
print(f"Frame gap         : {MAX_FRAME_GAP}")

# ==================================================
# NORMALIZE VLAD VECTORS
# ==================================================

print("\nNormalisasi vektor VLAD...")

norms = np.linalg.norm(vectors, axis=1, keepdims=True)

valid_mask = np.array([
    int(row["valid_vlad"]) == 1
    for row in rows
])

valid_mask &= norms[:, 0] > 1e-12

vectors = vectors / np.maximum(norms, 1e-12)

print(f"VLAD valid: {np.sum(valid_mask)}")
print(f"VLAD invalid: {len(rows) - np.sum(valid_mask)}")


# ==================================================
# GROUP OBJECTS BY FRAME
# ==================================================

print("\nMengelompokkan objek berdasarkan frame...")

frames = defaultdict(list)

for idx, row in enumerate(rows):

    if not valid_mask[idx]:
        continue

    frame_id = int(row["frame"])

    x1 = float(row["x1"])
    y1 = float(row["y1"])
    x2 = float(row["x2"])
    y2 = float(row["y2"])

    # Bounding box center
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2

    frames[frame_id].append({
        "index": idx,
        "center": np.array([cx, cy], dtype=np.float32),
        "bbox": np.array([x1, y1, x2, y2], dtype=np.float32),
    })

print(f"Total frame dengan VLAD valid: {len(frames)}")

# SPATIAL VALIDATION DATA COLLECTION

print("\nMenghitung konsistensi spasial...")

spatial_results = []
processed_pairs = set()

frame_ids = sorted(frames.keys())

for frame_id in frame_ids:
    next_frame_id = frame_id + MAX_FRAME_GAP

    if next_frame_id not in frames:
        continue

    objects_a = frames[frame_id]
    objects_b = frames[next_frame_id]

    if len(objects_a) < 2 or len(objects_b) < 1:
        continue

    # Ambil VLAD kedua frame
    indices_a = [obj["index"] for obj in objects_a]
    indices_b = [obj["index"] for obj in objects_b]

    similarity = vectors[indices_a] @ vectors[indices_b].T

    # Mutual nearest VLAD matching
    best_b = np.argmax(similarity, axis=1)
    best_a = np.argmax(similarity, axis=0)

    matches = {}

    for i, j in enumerate(best_b):
        score = similarity[i, j]

        if score < THRESHOLD:
            continue

        if best_a[j] != i:
            continue

        matches[i] = j

    # Cari tetangga spasial terdekat
    for i, obj_a in enumerate(objects_a):

        distances = []

        for j, neighbor in enumerate(objects_a):
            if i == j:
                continue

            distance = np.linalg.norm(
                obj_a["center"] - neighbor["center"]
            )

            distances.append((distance, j))

        if not distances:
            continue

        # Tetangga terdekat
        _, neighbor_idx = min(distances)

        # Kedua objek harus memiliki pasangan VLAD
        if i not in matches or neighbor_idx not in matches:
            continue

        matched_i = matches[i]
        matched_neighbor = matches[neighbor_idx]

        obj_a_next = objects_b[matched_i]
        neighbor_next = objects_b[matched_neighbor]

        # Vektor relatif pada kedua frame
        relative_before = (
            obj_a["center"] - objects_a[neighbor_idx]["center"]
        )

        relative_after = (
            obj_a_next["center"] - neighbor_next["center"]
        )

        # Jarak antarmangga
        distance_before = np.linalg.norm(relative_before)
        distance_after = np.linalg.norm(relative_after)

        # Perubahan jarak
        distance_difference = abs(
            distance_after - distance_before
        )

        # Perubahan vektor relatif
        relative_vector_error = np.linalg.norm(
            relative_after - relative_before
        )

        # Perubahan sudut
        denominator = distance_before * distance_after

        if denominator > 1e-12:
            cosine_angle = np.dot(
                relative_before, relative_after
            ) / denominator

            cosine_angle = np.clip(cosine_angle, -1.0, 1.0)
            angle_difference = np.degrees(
                np.arccos(cosine_angle)
            )
        else:
            angle_difference = 0.0

        # Hindari pasangan yang tercatat dua kali
        pair_key = tuple(sorted((
            (frame_id, i),
            (frame_id, neighbor_idx)
        )))

        if pair_key in processed_pairs:
            continue

        processed_pairs.add(pair_key)

        spatial_results.append({
            "frame_before": frame_id,
            "frame_after": next_frame_id,

            "object_a_index": obj_a["index"],
            "neighbor_index": objects_a[neighbor_idx]["index"],

            "matched_a_index": obj_a_next["index"],
            "matched_neighbor_index": neighbor_next["index"],
            "similarity_a": float(similarity[i, matched_i]),
            "similarity_neighbor": float(
                similarity[neighbor_idx, matched_neighbor]
            ),
            "distance_before": float(distance_before),
            "distance_after": float(distance_after),
            "distance_difference": float(distance_difference),
            "relative_vector_error": float(relative_vector_error),
            "angle_difference": float(angle_difference),
        })


# SIMPAN HASIL
output_csv = OUTPUT_DIR / "spatial_validation.csv"

if spatial_results:
    with open(output_csv, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=spatial_results[0].keys()
        )
        writer.writeheader()
        writer.writerows(spatial_results)

print("\n========== SPATIAL VALIDATION ==========")
print(f"Total pasangan spasial: {len(spatial_results)}")
print(f"Hasil disimpan: {output_csv}")