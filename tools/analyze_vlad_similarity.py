import numpy as np
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity

DATA_PATH = Path("outputs/vlad_test/vlad_vectors.npz")

data = np.load(DATA_PATH)
metadata = data["metadata"]

print("Total deteksi:", len(metadata))

for k in [16, 32, 64]:

    vectors = data[f"vlad_k{k}"]

    # Hitung cosine similarity
    similarity = cosine_similarity(vectors)

    # Ambil hanya pasangan antarframe berbeda
    frame_names = metadata[:, 0]

    mask = frame_names[:, None] != frame_names[None, :]

    values = similarity[mask]

    print(f"\n========== K={k} ==========")
    print("Pasangan antarframe:", len(values))
    print("Minimum:", np.min(values))
    print("Maximum:", np.max(values))
    print("Rata-rata:", np.mean(values))
    print("Median:", np.median(values))