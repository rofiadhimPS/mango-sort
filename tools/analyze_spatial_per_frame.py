import csv
from pathlib import Path
from collections import defaultdict

SPATIAL_PATH = Path(
    "outputs/mot3_vlad/spatial_validation/spatial_validation.csv"
)

FEATURE_PATH = Path(
    "outputs/mot3_vlad/vlad_features.csv"
)

OUTPUT_PATH = Path(
    "outputs/mot3_vlad/spatial_validation/per_frame_analysis.csv"
)

SPATIAL_THRESHOLD = 25.0

# Memetakan indeks objek ke GT track ID
gt_ids = {}

with open(FEATURE_PATH, newline="") as f:
    reader = csv.DictReader(f)

    for index, row in enumerate(reader):
        gt_ids[index] = int(row["track_id"])


frames = defaultdict(list)

# Membaca hasil spatial validation
with open(SPATIAL_PATH, newline="") as f:
    reader = csv.DictReader(f)

    for row in reader:
        frame = int(row["frame_before"])
        frames[frame].append(row)


results = []

for frame, pairs in sorted(frames.items()):

    accepted = [
        p for p in pairs
        if float(p["distance_difference"]) <= SPATIAL_THRESHOLD
    ]

    total = len(pairs)
    rejected = total - len(accepted)

    # Evaluasi A
    correct_a = sum(
        gt_ids[int(p["object_a_index"])]
        == gt_ids[int(p["matched_a_index"])]
        for p in pairs
    )

    accepted_correct_a = sum(
        gt_ids[int(p["object_a_index"])]
        == gt_ids[int(p["matched_a_index"])]
        for p in accepted
    )

    # Evaluasi neighbor
    correct_neighbor = sum(
        gt_ids[int(p["neighbor_index"])]
        == gt_ids[int(p["matched_neighbor_index"])]
        for p in pairs
    )

    accepted_correct_neighbor = sum(
        gt_ids[int(p["neighbor_index"])]
        == gt_ids[int(p["matched_neighbor_index"])]
        for p in accepted
    )

    # Evaluasi kedua objek sekaligus
    both_correct = sum(
        (
            gt_ids[int(p["object_a_index"])]
            == gt_ids[int(p["matched_a_index"])]
        )
        and
        (
            gt_ids[int(p["neighbor_index"])]
            == gt_ids[int(p["matched_neighbor_index"])]
        )
        for p in pairs
    )

    accepted_both_correct = sum(
        (
            gt_ids[int(p["object_a_index"])]
            == gt_ids[int(p["matched_a_index"])]
        )
        and
        (
            gt_ids[int(p["neighbor_index"])]
            == gt_ids[int(p["matched_neighbor_index"])]
        )
        for p in accepted
    )

    results.append({
        "frame_before": frame,
        "total_pairs": total,
        "accepted": len(accepted),
        "rejected": rejected,
        "correct_a_before": correct_a,
        "correct_a_after": accepted_correct_a,
        "correct_neighbor_before": correct_neighbor,
        "correct_neighbor_after": accepted_correct_neighbor,
        "both_correct_before": both_correct,
        "both_correct_after": accepted_both_correct,
    })


# Simpan hasil per-frame
with open(OUTPUT_PATH, "w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=results[0].keys()
    )

    writer.writeheader()
    writer.writerows(results)


# Ringkasan keseluruhan
total_pairs = sum(r["total_pairs"] for r in results)
total_accepted = sum(r["accepted"] for r in results)

correct_a_before = sum(r["correct_a_before"] for r in results)
correct_a_after = sum(r["correct_a_after"] for r in results)

neighbor_before = sum(
    r["correct_neighbor_before"] for r in results
)

neighbor_after = sum(
    r["correct_neighbor_after"] for r in results
)

both_before = sum(r["both_correct_before"] for r in results)
both_after = sum(r["both_correct_after"] for r in results)


print("\n========== SPATIAL VALIDATION EVALUATION ==========")

print(f"Total frame       : {len(results)}")
print(f"Total pasangan    : {total_pairs}")
print(f"Accepted          : {total_accepted}")
print(f"Rejected          : {total_pairs - total_accepted}")

print("\n========== MATCHING A ==========")

print(f"Benar sebelum     : {correct_a_before}")
print(f"Benar setelah     : {correct_a_after}")

print(
    f"Precision         : "
    f"{correct_a_after / total_accepted * 100:.2f}%"
)

print(
    f"Retention         : "
    f"{correct_a_after / correct_a_before * 100:.2f}%"
)

print("\n========== MATCHING NEIGHBOR ==========")

print(f"Benar sebelum     : {neighbor_before}")
print(f"Benar setelah     : {neighbor_after}")

print(
    f"Precision         : "
    f"{neighbor_after / total_accepted * 100:.2f}%"
)

print("\n========== BOTH OBJECTS CORRECT ==========")

print(f"Benar sebelum     : {both_before}")
print(f"Benar setelah     : {both_after}")

print(
    f"Precision         : "
    f"{both_after / total_accepted * 100:.2f}%"
)

print("\n========== PER-FRAME ==========")

for r in results:

    precision = (
        r["correct_a_after"] / r["accepted"] * 100
        if r["accepted"] else 0
    )

    print(
        f"Frame {r['frame_before']:3d} | "
        f"Total: {r['total_pairs']:3d} | "
        f"Accepted: {r['accepted']:3d} | "
        f"Rejected: {r['rejected']:3d} | "
        f"A Precision: {precision:6.2f}%"
    )

print(f"\nCSV tersimpan: {OUTPUT_PATH}")