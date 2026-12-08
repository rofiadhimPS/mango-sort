import cv2
import numpy as np
from pathlib import Path
from collections import defaultdict
from scipy.spatial.distance import cosine

from tracker.mr_sort.surf_extractor import SURFExtractor
from tracker.mr_sort.vlad_encoder import VLADEEncoder


VIDEO_PATH = "videos/vid07(mot-2).mp4"
GT_PATH = "videos/gt-02.txt"
CODEBOOK_PATH = "models/vlad/surf_vlad_k64.npz"

MAX_SAMPLES_PER_ID = 20


def load_gt(path):
    gt = defaultdict(list)

    with open(path) as f:
        for line in f:
            values = line.strip().split(",")

            frame_id = int(float(values[0]))
            track_id = int(float(values[1]))

            x = float(values[2])
            y = float(values[3])
            w = float(values[4])
            h = float(values[5])

            gt[frame_id].append(
                (track_id, [x, y, x + w, y + h])
            )

    return gt


def main():

    extractor = SURFExtractor()
    encoder = VLADEEncoder(CODEBOOK_PATH)

    gt = load_gt(GT_PATH)

    cap = cv2.VideoCapture(VIDEO_PATH)

    if not cap.isOpened():
        raise RuntimeError("Gagal membuka video.")

    features = defaultdict(list)

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print("========== EXTRACTING VLAD FEATURES ==========")

    for frame_id in range(1, frame_count + 1):

        ret, img = cap.read()

        if not ret:
            break

        for track_id, bbox in gt.get(frame_id, []):

            descriptors = extractor.extract(img, bbox)

            if len(descriptors) == 0:
                continue

            feature = encoder.encode(descriptors)

            if np.linalg.norm(feature) < 1e-12:
                continue

            features[track_id].append(feature)

        if frame_id % 50 == 0:
            print(f"Processed frame: {frame_id}/{frame_count}")

    cap.release()

    print("\n========== FEATURE SUMMARY ==========")

    for track_id, vectors in features.items():
        print(
            f"ID {track_id}: {len(vectors)} valid features"
        )

    # =====================================
    # SAME ID DISTANCE
    # =====================================

    same_distances = []

    for track_id, vectors in features.items():

        vectors = vectors[:MAX_SAMPLES_PER_ID]

        for i in range(len(vectors)):
            for j in range(i + 1, len(vectors)):

                distance = cosine(vectors[i], vectors[j])

                if np.isfinite(distance):
                    same_distances.append(distance)

    # =====================================
    # DIFFERENT ID DISTANCE
    # =====================================

    different_distances = []

    ids = list(features.keys())

    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):

            vectors_a = features[ids[i]][:5]
            vectors_b = features[ids[j]][:5]

            for feat_a in vectors_a:
                for feat_b in vectors_b:

                    distance = cosine(feat_a, feat_b)

                    if np.isfinite(distance):
                        different_distances.append(distance)

    def report(name, distances):

        distances = np.asarray(distances)

        if len(distances) == 0:
            print(f"{name}: Tidak ada data")
            return

        print(f"\n{name}")
        print("Samples :", len(distances))
        print("Min     :", round(distances.min(), 4))
        print("Mean    :", round(distances.mean(), 4))
        print("Median  :", round(np.median(distances), 4))
        print("Max     :", round(distances.max(), 4))

    print("\n========== COSINE DISTANCE EVALUATION ==========")

    report("SAME ID", same_distances)
    report("DIFFERENT ID", different_distances)
    # =====================================
    # THRESHOLD EVALUATION
    # =====================================

    same = np.asarray(same_distances)
    different = np.asarray(different_distances)

    print("\n========== THRESHOLD EVALUATION ==========")

    print(
        f"{'Threshold':>10} "
        f"{'Precision':>12} "
        f"{'Recall':>10} "
        f"{'Specificity':>13} "
        f"{'F1-Score':>10}"
    )

    for threshold in np.arange(0.20, 0.81, 0.05):

        raw_threshold = threshold * 2

        tp = np.sum(same <= raw_threshold)
        fn = np.sum(same > raw_threshold)

        fp = np.sum(different <= raw_threshold)
        tn = np.sum(different > raw_threshold)

        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0
        specificity = tn / (tn + fp) if tn + fp else 0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0
        )

        print(
            f"{threshold:10.2f} "
            f"{precision:12.4f} "
            f"{recall:10.4f} "
            f"{specificity:13.4f} "
            f"{f1:10.4f}"
        )

if __name__ == "__main__":
    main()
