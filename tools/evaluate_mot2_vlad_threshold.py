import csv
import numpy as np
from pathlib import Path
from collections import defaultdict

# ==================================================
# KONFIGURASI
# ==================================================

OUTPUT_DIR = Path("outputs/mot2_vlad")
EVALUATION_DIR = OUTPUT_DIR / "evaluation"

VECTOR_FILE = OUTPUT_DIR / "vlad_vectors.npz"
FEATURE_FILE = OUTPUT_DIR / "vlad_features.csv"

# Parameter dibekukan dari eksperimen MOT-3
THRESHOLD = 0.1889
MAX_FRAME_GAP = 1

EVALUATION_DIR.mkdir(parents=True, exist_ok=True)

# ==================================================
# MEMUAT DATA
# ==================================================

print("Memuat data VLAD dan Ground Truth...")

data = np.load(VECTOR_FILE)

vectors = data["vlad_k64"].astype(np.float32)
metadata = data["metadata"]

with open(FEATURE_FILE, newline="") as file:
    features = list(csv.DictReader(file))

if len(vectors) != len(features) or len(vectors) != len(metadata):
    raise ValueError("Jumlah data VLAD, metadata, dan fitur tidak sama.")

# Hanya menggunakan objek dengan SURF/VLAD valid
valid_indices = [
    i for i, row in enumerate(features)
    if int(row["valid_vlad"]) == 1
]

vectors = vectors[valid_indices]
metadata = metadata[valid_indices]

# Normalisasi vektor
norms = np.linalg.norm(vectors, axis=1, keepdims=True)

valid_norms = norms[:, 0] > 1e-12
vectors = vectors[valid_norms] / norms[valid_norms]
metadata = metadata[valid_norms]

print(f"Objek valid: {len(vectors)}")

# ==================================================
# MENGELOMPOKKAN OBJEK BERDASARKAN FRAME
# ==================================================

frames = defaultdict(list)

for index, (frame_id, track_id) in enumerate(metadata):
    frames[int(frame_id)].append(index)

frame_ids = sorted(frames.keys())

print(f"Jumlah frame: {len(frame_ids)}")
print(f"Frame pertama: {frame_ids[0]}")
print(f"Frame terakhir: {frame_ids[-1]}")

# ==================================================
# EVALUASI PASANGAN BERDASARKAN GT
# ==================================================

TP = TN = FP = FN = 0
total_pairs = 0
compared_frames = 0

print("\nMemulai evaluasi VLAD...")

for i, frame_a in enumerate(frame_ids):

    indices_a = np.asarray(frames[frame_a])

    for frame_b in frame_ids[i + 1:]:

        # Hanya membandingkan frame yang berurutan
        if frame_b - frame_a > MAX_FRAME_GAP:
            break

        indices_b = np.asarray(frames[frame_b])

        # Cosine similarity karena vektor sudah dinormalisasi
        similarities = vectors[indices_a] @ vectors[indices_b].T

        # Ground Truth: ID sama berarti objek yang sama
        ids_a = metadata[indices_a, 1]
        ids_b = metadata[indices_b, 1]

        actual_same = ids_a[:, None] == ids_b[None, :]

        # Prediksi berdasarkan threshold
        predicted_same = similarities >= THRESHOLD

        TP += int(np.count_nonzero(actual_same & predicted_same))
        TN += int(np.count_nonzero(~actual_same & ~predicted_same))
        FP += int(np.count_nonzero(~actual_same & predicted_same))
        FN += int(np.count_nonzero(actual_same & ~predicted_same))

        total_pairs += similarities.size
        compared_frames += 1

# ==================================================
# MENGHITUNG METRIK
# ==================================================

def safe_divide(a, b):
    return a / b if b else 0.0


precision = safe_divide(TP, TP + FP)
recall = safe_divide(TP, TP + FN)
specificity = safe_divide(TN, TN + FP)
accuracy = safe_divide(TP + TN, total_pairs)
f1 = safe_divide(2 * precision * recall, precision + recall)

fpr = safe_divide(FP, FP + TN)
fnr = safe_divide(FN, FN + TP)

# ==================================================
# MENYIMPAN RINGKASAN
# ==================================================

results = {
    "threshold": THRESHOLD,
    "max_frame_gap": MAX_FRAME_GAP,
    "valid_objects": len(vectors),
    "compared_frame_pairs": compared_frames,
    "total_pairs": total_pairs,
    "TP": TP,
    "TN": TN,
    "FP": FP,
    "FN": FN,
    "precision": precision,
    "recall": recall,
    "specificity": specificity,
    "accuracy": accuracy,
    "f1_score": f1,
    "FPR": fpr,
    "FNR": fnr,
}

output_file = EVALUATION_DIR / "threshold_metrics.csv"

with open(output_file, "w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=results.keys())
    writer.writeheader()
    writer.writerow(results)

# ==================================================
# MENAMPILKAN HASIL
# ==================================================

print("\n========== VLAD K=64 EVALUATION MOT-2 ==========")
print(f"Threshold       : {THRESHOLD}")
print(f"Frame gap       : {MAX_FRAME_GAP}")
print(f"Valid objects   : {len(vectors)}")
print(f"Compared frames : {compared_frames}")
print(f"Total pairs     : {total_pairs}")

print("\n--- Confusion Matrix ---")
print(f"TP              : {TP}")
print(f"TN              : {TN}")
print(f"FP              : {FP}")
print(f"FN              : {FN}")

print("\n--- Evaluation Metrics ---")
print(f"Precision       : {precision:.4f}")
print(f"Recall          : {recall:.4f}")
print(f"Specificity     : {specificity:.4f}")
print(f"Accuracy        : {accuracy:.4f}")
print(f"F1-Score        : {f1:.4f}")
print(f"FPR             : {fpr:.4f}")
print(f"FNR             : {fnr:.4f}")

print(f"\nHasil disimpan: {output_file}")
print("Evaluasi selesai.")