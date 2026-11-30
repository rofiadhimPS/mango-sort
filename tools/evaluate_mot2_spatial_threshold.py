import csv
from pathlib import Path

# ==================================================
# KONFIGURASI
# ==================================================

OUTPUT_DIR = Path("outputs/mot2_vlad")

SPATIAL_FILE = (
    OUTPUT_DIR / "spatial_validation/spatial_validation.csv"
)

FEATURE_FILE = OUTPUT_DIR / "vlad_features.csv"

THRESHOLDS = [2, 5, 10, 25, 50, 100]

# ==================================================
# MEMUAT DATA
# ==================================================

print("Memuat hasil validasi spasial...")

with open(FEATURE_FILE, newline="") as f:
    features = list(csv.DictReader(f))

with open(SPATIAL_FILE, newline="") as f:
    spatial_data = list(csv.DictReader(f))

print(f"Total fitur GT       : {len(features)}")
print(f"Total pasangan       : {len(spatial_data)}")

# ==================================================
# VALIDASI MATCHING BERDASARKAN GT
# ==================================================

results = []

for row in spatial_data:

    # Indeks mengacu pada baris asli vlad_features.csv
    object_a = int(row["object_a_index"])
    neighbor = int(row["neighbor_index"])

    matched_a = int(row["matched_a_index"])
    matched_neighbor = int(row["matched_neighbor_index"])

    # GT ID hanya digunakan untuk evaluasi
    gt_a = int(features[object_a]["track_id"])
    gt_neighbor = int(features[neighbor]["track_id"])

    gt_matched_a = int(features[matched_a]["track_id"])
    gt_matched_neighbor = int(
        features[matched_neighbor]["track_id"]
    )

    correct_a = gt_a == gt_matched_a

    correct_neighbor = (
        gt_neighbor == gt_matched_neighbor
    )

    results.append({
        "distance_difference": float(
            row["distance_difference"]
        ),
        "correct_a": correct_a,
        "correct_neighbor": correct_neighbor,
        "both_correct": correct_a and correct_neighbor,
    })

# ==================================================
# BASELINE
# ==================================================

total_pairs = len(results)

correct_a_total = sum(
    row["correct_a"] for row in results
)

correct_neighbor_total = sum(
    row["correct_neighbor"] for row in results
)

both_correct_total = sum(
    row["both_correct"] for row in results
)

print("\n========== BASELINE MATCHING ==========")
print(f"Total pasangan       : {total_pairs}")
print(f"A benar              : {correct_a_total}")
print(f"Neighbor benar       : {correct_neighbor_total}")
print(f"Keduanya benar       : {both_correct_total}")

# ==================================================
# EVALUASI THRESHOLD
# ==================================================

print("\n========== SPATIAL THRESHOLD EVALUATION ==========")

print(
    f"{'Threshold':>10}"
    f"{'Accepted':>12}"
    f"{'Precision A':>15}"
    f"{'Retention A':>15}"
    f"{'Both Correct':>15}"
)

for threshold in THRESHOLDS:

    accepted = [
        row for row in results
        if row["distance_difference"] <= threshold
    ]

    accepted_count = len(accepted)

    correct_a = sum(
        row["correct_a"] for row in accepted
    )

    both_correct = sum(
        row["both_correct"] for row in accepted
    )

    precision_a = (
        correct_a / accepted_count
        if accepted_count else 0
    )

    retention_a = (
        correct_a / correct_a_total
        if correct_a_total else 0
    )

    both_precision = (
        both_correct / accepted_count
        if accepted_count else 0
    )

    print(
        f"{threshold:>10}"
        f"{accepted_count:>12}"
        f"{precision_a * 100:>14.2f}%"
        f"{retention_a * 100:>14.2f}%"
        f"{both_precision * 100:>14.2f}%"
    )

print("\nEvaluasi selesai.")