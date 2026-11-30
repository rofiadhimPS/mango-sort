import cv2
import csv
import numpy as np
from pathlib import Path

from tracker.mr_sort.surf_extractor import SURFExtractor
from tracker.mr_sort.vlad_encoder import VLADEEncoder


# ==================================================
# PATH
# ==================================================

FRAME_DIR = Path("outputs/vlad_test/frames")

LABEL_DIR = Path(
    "/home/rofiadhim-rajab/Programming Ground/React/"
    "mango-backend/runs/detect/outputs/vlad_test/"
    "yolo_detection/labels"
)

CODEBOOK_DIR = Path("models/vlad")

OUTPUT_DIR = Path("outputs/vlad_test")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# CONFIGURATION
# ==================================================

SCALE_FACTOR = 4
HESSIAN_THRESHOLD = 100

CODEBOOKS = [16, 32, 64]


# ==================================================
# INITIALIZATION
# ==================================================

surf = SURFExtractor(
    hessian_threshold=HESSIAN_THRESHOLD,
    scale_factor=SCALE_FACTOR
)

encoders = {
    k: VLADEEncoder(
        CODEBOOK_DIR / f"surf_vlad_k{k}.npz"
    )
    for k in CODEBOOKS
}


# ==================================================
# PROCESS FRAMES
# ==================================================

results = []

# Menyimpan vektor VLAD setiap deteksi
vlad_vectors = {
    k: [] for k in CODEBOOKS
}

frame_paths = sorted(FRAME_DIR.glob("*.jpg"))

print(f"Total frame: {len(frame_paths)}")

for frame_index, frame_path in enumerate(frame_paths, 1):

    image = cv2.imread(str(frame_path))

    if image is None:
        print(f"Gagal membaca: {frame_path}")
        continue

    height, width = image.shape[:2]

    label_path = LABEL_DIR / f"{frame_path.stem}.txt"

    if not label_path.exists():
        print(f"Label tidak ditemukan: {label_path}")
        continue

    labels = np.loadtxt(label_path, ndmin=2)

    for detection_index, label in enumerate(labels):

        class_id, xc, yc, bw, bh = label[:5]

        # YOLO normalized coordinates -> pixel coordinates

        x1 = int((xc - bw / 2) * width)
        y1 = int((yc - bh / 2) * height)

        x2 = int((xc + bw / 2) * width)
        y2 = int((yc + bh / 2) * height)

        bbox = (x1, y1, x2, y2)

        # SURF extraction

        descriptors = surf.extract(image, bbox)

        descriptor_count = len(descriptors)

        row = {
            "frame": frame_path.name,
            "detection_id": detection_index,
            "class_id": int(class_id),
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "surf_descriptors": descriptor_count,
        }

        # VLAD encoding

        for k, encoder in encoders.items():

          vlad = encoder.encode(descriptors)

          # Simpan vektor VLAD sebenarnya
          vlad_vectors[k].append(vlad)

          row[f"vlad_k{k}_norm"] = float(
              np.linalg.norm(vlad)
          )

          row[f"vlad_k{k}_dimension"] = len(vlad) 

        results.append(row)

    print(
        f"Progress: {frame_index}/{len(frame_paths)} "
        f"| Deteksi: {len(labels)}"
    )


# ==================================================
# SAVE CSV
# ==================================================

if results:

    csv_path = OUTPUT_DIR / "vlad_features.csv"

    with open(csv_path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )

        writer.writeheader()
        writer.writerows(results)

    print("\n========== SELESAI ==========")
    print(f"Total frame: {len(frame_paths)}")
    print(f"Total objek: {len(results)}")
    print(f"CSV: {csv_path}")

    # Simpan vektor VLAD
    npz_path = OUTPUT_DIR / "vlad_vectors.npz"

    np.savez_compressed(
        npz_path,
        metadata=np.array([
            [r["frame"], r["detection_id"]]
            for r in results
        ]),
        **{
            f"vlad_k{k}": np.stack(vlad_vectors[k])
            for k in CODEBOOKS
        }
    )

    print(f"Vektor VLAD: {npz_path}")

else:
    print("Tidak ada fitur yang berhasil diproses.")