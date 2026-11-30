import cv2
import numpy as np
from pathlib import Path
from sklearn.cluster import MiniBatchKMeans
import time


# =====================================
# KONFIGURASI
# =====================================

DATASET = Path("dataset-mango/original/train")
IMAGE_DIR = DATASET / "images"
LABEL_DIR = DATASET / "labels"

OUTPUT_DIR = Path("models/vlad")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SCALE_FACTOR = 4

HESSIAN_THRESHOLD = 100
N_OCTAVES = 4
N_OCTAVE_LAYERS = 3

CLUSTERS = [16, 32, 64]

# Maksimal descriptor yang dikumpulkan
MAX_DESCRIPTORS = 200_000

# Parameter MiniBatchKMeans
BATCH_SIZE = 4096
RANDOM_STATE = 42


# =====================================
# INISIALISASI SURF
# =====================================

surf = cv2.xfeatures2d.SURF_create(
    hessianThreshold=HESSIAN_THRESHOLD,
    nOctaves=N_OCTAVES,
    nOctaveLayers=N_OCTAVE_LAYERS,
    extended=False,
    upright=False
)


# =====================================
# EKSTRAKSI DESCRIPTOR
# =====================================

def extract_descriptors(image, bbox):
    x1, y1, x2, y2 = bbox

    height, width = image.shape[:2]

    x1 = max(0, min(x1, width))
    y1 = max(0, min(y1, height))
    x2 = max(0, min(x2, width))
    y2 = max(0, min(y2, height))

    if x2 <= x1 or y2 <= y1:
        return None

    crop = image[y1:y2, x1:x2]

    if crop.size == 0:
        return None

    crop = cv2.resize(
        crop,
        None,
        fx=SCALE_FACTOR,
        fy=SCALE_FACTOR,
        interpolation=cv2.INTER_CUBIC
    )

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    _, descriptors = surf.detectAndCompute(gray, None)

    if descriptors is None:
        return None

    return descriptors.astype(np.float32)


# =====================================
# MEMBACA DATASET
# =====================================

def collect_descriptors():

    image_files = sorted(
        p for p in IMAGE_DIR.iterdir()
        if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
    )

    rng = np.random.default_rng(RANDOM_STATE)

    sampled_descriptors = []
    total_descriptors = 0
    processed_images = 0
    processed_objects = 0

    start = time.time()

    for index, image_path in enumerate(image_files):

        label_path = LABEL_DIR / f"{image_path.stem}.txt"

        if not label_path.exists():
            continue

        image = cv2.imread(str(image_path))

        if image is None:
            continue

        height, width = image.shape[:2]

        labels = label_path.read_text().strip().splitlines()

        for line in labels:

            values = line.split()

            if len(values) != 5:
                continue

            class_id, xc, yc, bw, bh = map(float, values)

            # Konversi YOLO ke koordinat pixel
            x1 = int((xc - bw / 2) * width)
            y1 = int((yc - bh / 2) * height)
            x2 = int((xc + bw / 2) * width)
            y2 = int((yc + bh / 2) * height)

            descriptors = extract_descriptors(
                image,
                (x1, y1, x2, y2)
            )

            processed_objects += 1

            if descriptors is None:
                continue

            total_descriptors += len(descriptors)

            # Reservoir sampling agar penggunaan RAM terkendali
            for descriptor in descriptors:

                if len(sampled_descriptors) < MAX_DESCRIPTORS:
                    sampled_descriptors.append(descriptor)

                else:
                    random_index = rng.integers(
                        0, total_descriptors
                    )

                    if random_index < MAX_DESCRIPTORS:
                        sampled_descriptors[random_index] = descriptor

        processed_images += 1

        if (index + 1) % 50 == 0:
            print(
                f"Progress: {index + 1}/{len(image_files)} gambar | "
                f"Objek: {processed_objects} | "
                f"Descriptor: {total_descriptors}"
            )

    print("\n========== HASIL EKSTRAKSI ==========")
    print("Gambar:", processed_images)
    print("Objek:", processed_objects)
    print("Total descriptor:", total_descriptors)
    print("Descriptor sampel:", len(sampled_descriptors))
    print("Waktu:", round(time.time() - start, 2), "detik")

    return np.asarray(sampled_descriptors, dtype=np.float32)


# =====================================
# TRAINING CODEBOOK
# =====================================

def train_codebook(descriptors, k):

    print(f"\n========== TRAINING K={k} ==========")

    start = time.time()

    model = MiniBatchKMeans(
        n_clusters=k,
        batch_size=BATCH_SIZE,
        max_iter=100,
        n_init=3,
        random_state=RANDOM_STATE,
        verbose=1
    )

    model.fit(descriptors)

    output_path = OUTPUT_DIR / f"surf_vlad_k{k}.npz"

    np.savez_compressed(
        output_path,
        centers=model.cluster_centers_,
        descriptor_size=descriptors.shape[1],
        clusters=k,
        scale_factor=SCALE_FACTOR,
        hessian_threshold=HESSIAN_THRESHOLD
    )

    print("Codebook tersimpan:", output_path)
    print("Dimensi codebook:", model.cluster_centers_.shape)
    print("Inertia:", model.inertia_)
    print("Waktu training:", round(time.time() - start, 2), "detik")


# =====================================
# MAIN
# =====================================

if __name__ == "__main__":

    descriptors = collect_descriptors()

    if len(descriptors) < max(CLUSTERS):
        raise RuntimeError("Descriptor tidak cukup untuk training.")

    print("\nDimensi descriptor:", descriptors.shape)

    for k in CLUSTERS:
        train_codebook(descriptors, k)

    print("\nSemua codebook berhasil dibuat.")
    