import cv2

from pathlib import Path
from collections import Counter

image_dir = Path("dataset-mango/train/images")
label_dir = Path("dataset-mango/train/labels")

surf = cv2.xfeatures2d.SURF_create(
    hessianThreshold=100,
    nOctaves=4,
    nOctaveLayers=3,
    extended=False,
    upright=False
)

results = {
    "original": Counter(),
    "2x": Counter(),
    "4x": Counter()
}

total_objects = 0
total_descriptors = Counter()
total_images = 0

for label_path in sorted(label_dir.glob("*.txt")):

    # Mencari gambar berdasarkan nama file anotasi
    image_path = image_dir / f"{label_path.stem}.jpg"

    if not image_path.exists():
        continue

    image = cv2.imread(str(image_path))

    if image is None:
        continue

    total_images += 1

    height, width = image.shape[:2]

    with open(label_path) as file:

        for line in file:

            values = line.strip().split()

            if len(values) != 5:
                continue

            class_id, xc, yc, bw, bh = map(float, values)

            if int(class_id) != 0:
                continue

            x1 = int((xc - bw / 2) * width)
            y1 = int((yc - bh / 2) * height)
            x2 = int((xc + bw / 2) * width)
            y2 = int((yc + bh / 2) * height)

            crop = image[
                max(0, y1):min(height, y2),
                max(0, x1):min(width, x2)
            ]

            if crop.size == 0:
                continue

            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

            # A. Ukuran asli
            _, desc_original = surf.detectAndCompute(gray, None)

            count_original = (
                0 if desc_original is None else len(desc_original)
            )

            # B. Pembesaran 2x
            gray_2x = cv2.resize(
                gray,
                None,
                fx=2,
                fy=2,
                interpolation=cv2.INTER_CUBIC
            )

            _, desc_2x = surf.detectAndCompute(gray_2x, None)

            count_2x = 0 if desc_2x is None else len(desc_2x)

            # C. Pembesaran 4x
            gray_4x = cv2.resize(
                gray,
                None,
                fx=4,
                fy=4,
                interpolation=cv2.INTER_CUBIC
            )

            _, desc_4x = surf.detectAndCompute(gray_4x, None)

            count_4x = 0 if desc_4x is None else len(desc_4x)

            counts = {
                "original": count_original,
                "2x": count_2x,
                "4x": count_4x
            }

            total_objects += 1

            for scale, count in counts.items():

                results[scale][
                    "detected" if count > 0 else "empty"
                ] += 1

                total_descriptors[scale] += count


print("\n========== HASIL PENGUJIAN SURF ==========")

print("Total gambar:", total_images)
print("Total objek:", total_objects)

for scale in ["original", "2x", "4x"]:

    detected = results[scale]["detected"]
    empty = results[scale]["empty"]
    descriptors = total_descriptors[scale]

    percentage = (
        detected / total_objects * 100
        if total_objects else 0
    )

    print(f"\n--- {scale.upper()} ---")
    print("Objek dengan descriptor:", detected)
    print("Objek tanpa descriptor:", empty)
    print("Persentase terdeteksi:", round(percentage, 2), "%")
    print("Total descriptor:", descriptors)

print("\n==========================================")