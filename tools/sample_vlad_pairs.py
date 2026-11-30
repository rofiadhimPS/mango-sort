import cv2
import numpy as np
import csv

from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity

# =====================================
# KONFIGURASI
# =====================================

FRAME_DIR = Path("outputs/vlad_test/frames")
OUTPUT_DIR = Path("outputs/vlad_test/threshold_test")

NPZ_PATH = OUTPUT_DIR.parent / "vlad_vectors.npz"
CSV_PATH = OUTPUT_DIR.parent / "vlad_features.csv"

CODEBOOKS = [16, 32, 64]
SAMPLES_PER_GROUP = 20

THRESHOLDS = {
    16: 0.2825,
    32: 0.2306,
    64: 0.1889
}

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# =====================================
# LOAD DATA
# =====================================

data = np.load(NPZ_PATH)
with open(CSV_PATH, newline="") as f:
    df = list(csv.DictReader(f))

metadata = data["metadata"]

# =====================================
# FUNGSI GAMBAR
# =====================================

def draw_box(image, row, color, label):
    h, w = image.shape[:2]

    x1 = int(float(row["x1"]))
    y1 = int(float(row["y1"]))
    x2 = int(float(row["x2"]))
    y2 = int(float(row["y2"]))

    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        color,
        2
    )

    cv2.putText(
        image,
        label,
        (x1, max(y1 - 8, 20)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        color,
        2
    )


def save_pair(index_a, index_b, similarity, k, category, rank):

    frame_a, det_a = metadata[index_a]
    frame_b, det_b = metadata[index_b]

    row_a = df[index_a]
    row_b = df[index_b]

    image_a = cv2.imread(
        str(FRAME_DIR / str(row_a["frame"]))
    )

    image_b = cv2.imread(
        str(FRAME_DIR / str(row_b["frame"]))
    )

    if image_a is None or image_b is None:
        print("Gagal membaca frame:", frame_a, frame_b)
        return

    draw_box(
        image_a,
        row_a,
        (0, 255, 0),
        f"A - Det {det_a}"
    )

    draw_box(
        image_b,
        row_b,
        (0, 0, 255),
        f"B - Det {det_b}"
    )

    target_height = 900

    def resize(image):
        scale = target_height / image.shape[0]
        return cv2.resize(
            image,
            None,
            fx=scale,
            fy=scale
        )

    image_a = resize(image_a)
    image_b = resize(image_b)

    combined = np.hstack((image_a, image_b))

    title = (
        f"K={k} | {category.upper()} | "
        f"Rank={rank} | Similarity={similarity:.4f}"
    )

    cv2.putText(
        combined,
        title,
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    filename = (
      f"k{k}_{category}_{rank:02d}_"
      f"{Path(str(frame_a)).stem}_det{int(det_a)}_"
      f"{Path(str(frame_b)).stem}_det{int(det_b)}.jpg"
    )
    cv2.imwrite(
        str(OUTPUT_DIR / filename),
        combined
    )


# =====================================
# ANALISIS SIMILARITY
# =====================================

frames = metadata[:, 0]

# Hanya pasangan dari frame berbeda.
valid_mask = frames[:, None] != frames[None, :]

# Ambil upper triangle agar tidak ada
# pasangan duplikat A-B dan B-A.
upper_mask = np.triu(
    np.ones(valid_mask.shape, dtype=bool),
    k=1
)

pair_mask = valid_mask & upper_mask

all_pair_results = []
summary_results = []

for k in CODEBOOKS:

    print(f"\n========== K={k} ==========")

    vectors = data[f"vlad_k{k}"]

    similarity = cosine_similarity(vectors)

    indices_a, indices_b = np.where(pair_mask)

    scores = similarity[indices_a, indices_b]

    order = np.argsort(scores)

    groups = {
        "low": order[:SAMPLES_PER_GROUP],
        "medium": order[
            len(order) // 2 - SAMPLES_PER_GROUP // 2:
            len(order) // 2 + SAMPLES_PER_GROUP // 2
        ],
        "high": order[-SAMPLES_PER_GROUP:][::-1],

        # Pasangan paling dekat dengan threshold
        "threshold": np.argsort(
            np.abs(scores - THRESHOLDS[k])
        )[:SAMPLES_PER_GROUP]
    }

    for category, selected in groups.items():
        selected_scores = scores[selected]

        summary_results.append({
            "codebook": k,
            "category": category,
            "total_pairs": len(selected),
            "similarity_min": float(np.min(selected_scores)),
            "similarity_max": float(np.max(selected_scores)),
            "similarity_mean": float(np.mean(selected_scores))
        })

        print(f"\n{category.upper()}")

        for rank, position in enumerate(selected, 1):

            index_a = indices_a[position]
            index_b = indices_b[position]

            score = scores[position]

            all_pair_results.append({
                "codebook": k,
                "category": category,
                "rank": rank,
                "frame_a": str(metadata[index_a, 0]),
                "detection_a": int(metadata[index_a, 1]),
                "frame_b": str(metadata[index_b, 0]),
                "detection_b": int(metadata[index_b, 1]),
                "similarity": float(score)
            })

            save_pair(
                index_a,
                index_b,
                score,
                k,
                category,
                rank
            )

            print(
                f"{rank:02d}. "
                f"{metadata[index_a]} <-> "
                f"{metadata[index_b]} | "
                f"{score:.4f}"
            )

print("\n========== SELESAI ==========")
print("Hasil:", OUTPUT_DIR)

# =====================================
# SIMPAN HASIL CSV
# =====================================

pairs_csv = OUTPUT_DIR / "similarity_pairs.csv"
summary_csv = OUTPUT_DIR / "similarity_summary.csv"

with open(pairs_csv, "w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=all_pair_results[0].keys()
    )
    writer.writeheader()
    writer.writerows(all_pair_results)

with open(summary_csv, "w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=summary_results[0].keys()
    )
    writer.writeheader()
    writer.writerows(summary_results)

print("\n========== CSV TERSIMPAN ==========")
print(pairs_csv)
print(summary_csv)
