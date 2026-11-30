import csv
from pathlib import Path

# ==================================================
# KONFIGURASI
# ==================================================

OUTPUT_DIR = Path("outputs/mot2_vlad")

FEATURE_FILE = OUTPUT_DIR / "vlad_features.csv"

SPATIAL_FILE = (
    OUTPUT_DIR / "spatial_validation/spatial_validation.csv"
)

RESULT_FILE = (
    OUTPUT_DIR / "spatial_validation/spatial_errors.csv"
)

SPATIAL_THRESHOLD = 25.0

# ==================================================
# MEMUAT DATA
# ==================================================

print("Memuat data...")

with open(FEATURE_FILE, newline="") as f:
    features = list(csv.DictReader(f))

with open(SPATIAL_FILE, newline="") as f:
    spatial_data = list(csv.DictReader(f))

# ==================================================
# MENCARI MATCHING SALAH YANG LOLOS
# ==================================================

errors = []

for row in spatial_data:

    distance_difference = float(row["distance_difference"])

    if distance_difference > SPATIAL_THRESHOLD:
        continue

    object_a = int(row["object_a_index"])
    neighbor = int(row["neighbor_index"])

    matched_a = int(row["matched_a_index"])
    matched_neighbor = int(row["matched_neighbor_index"])

    gt_a = int(features[object_a]["track_id"])
    gt_neighbor = int(features[neighbor]["track_id"])

    gt_matched_a = int(features[matched_a]["track_id"])
    gt_matched_neighbor = int(
        features[matched_neighbor]["track_id"]
    )

    correct_a = gt_a == gt_matched_a
    correct_neighbor = gt_neighbor == gt_matched_neighbor

    if not correct_a or not correct_neighbor:

        errors.append({
            "frame_before": row["frame_before"],
            "frame_after": row["frame_after"],

            "object_a_index": object_a,
            "neighbor_index": neighbor,
            "matched_a_index": matched_a,
            "matched_neighbor_index": matched_neighbor,

            "gt_a": gt_a,
            "predicted_a": gt_matched_a,
            "gt_neighbor": gt_neighbor,
            "predicted_neighbor": gt_matched_neighbor,

            "similarity_a": row["similarity_a"],
            "similarity_neighbor": row["similarity_neighbor"],

            "distance_before": row["distance_before"],
            "distance_after": row["distance_after"],
            "distance_difference": distance_difference,

            "relative_vector_error": row["relative_vector_error"],
            "angle_difference": row["angle_difference"],

            "correct_a": correct_a,
            "correct_neighbor": correct_neighbor,
        })

# ==================================================
# MENYIMPAN HASIL
# ==================================================

if errors:
    with open(RESULT_FILE, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=errors[0].keys()
        )
        writer.writeheader()
        writer.writerows(errors)

# ==================================================
# RINGKASAN
# ==================================================

print("\n========== SPATIAL MATCHING ERRORS ==========")
print(f"Spatial threshold : {SPATIAL_THRESHOLD}")
print(f"Total pasangan    : {len(spatial_data)}")
print(f"Kesalahan lolos   : {len(errors)}")

print("\n--- Detail Kesalahan ---")

for i, row in enumerate(errors[:20], start=1):
    print(
        f"{i:02d}. Frame {row['frame_before']} -> "
        f"{row['frame_after']} | "
        f"A: {row['gt_a']} -> {row['predicted_a']} | "
        f"Neighbor: {row['gt_neighbor']} -> "
        f"{row['predicted_neighbor']} | "
        f"Distance diff: {row['distance_difference']:.2f}"
    )

print(f"\nHasil disimpan: {RESULT_FILE}")