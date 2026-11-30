import csv
import numpy as np
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity

DATA_DIR = Path("outputs/vlad_test")

data = np.load(DATA_DIR / "vlad_vectors.npz")
metadata = data["metadata"]

with open(DATA_DIR / "vlad_features.csv") as f:
    detections = list(csv.DictReader(f))

for k in [16, 32, 64]:

    vectors = data[f"vlad_k{k}"]

    similarity = cosine_similarity(vectors)

    # Hanya pasangan antarframe berbeda
    mask = metadata[:, 0, None] != metadata[None, :, 0]

    # Hindari pasangan duplikat (A-B dan B-A)
    mask = np.triu(mask, k=1)

    indices = np.argwhere(mask)

    scores = similarity[mask]

    top_indices = np.argsort(scores)[::-1][:20]

    print(f"\n========== TOP 20 K={k} ==========")

    for rank, idx in enumerate(top_indices, 1):

        i, j = indices[idx]

        a = detections[i]
        b = detections[j]

        print(
            f"{rank:02d}. Similarity={scores[idx]:.4f} | "
            f"{a['frame']} Det-{a['detection_id']} "
            f"<-> "
            f"{b['frame']} Det-{b['detection_id']}"
        )