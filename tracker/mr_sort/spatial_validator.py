import numpy as np


class SpatialValidator:
    def __init__(self, threshold=25.0):
        self.threshold = threshold

    @staticmethod
    def get_center(bbox):
        x1, y1, x2, y2 = bbox

        return np.array([
            (x1 + x2) / 2.0,
            (y1 + y2) / 2.0
        ], dtype=np.float32)

    @staticmethod
    def get_distance(center_a, center_b):
        return np.linalg.norm(center_a - center_b)

    def validate(self, previous_boxes, current_boxes, matches):
        """
        Memvalidasi kandidat matching berdasarkan
        konsistensi jarak tetangga spasial.

        previous_boxes : bounding box track sebelum matching
        current_boxes  : bounding box detection
        matches        : pasangan indeks (track_idx, detection_idx)

        Return:
            accepted_matches
            rejected_matches
        """

        if len(matches) == 0:
            return [], []

        previous_centers = np.array([
            self.get_center(box) for box in previous_boxes
        ])

        current_centers = np.array([
            self.get_center(box) for box in current_boxes
        ])

        # Mapping track -> detection
        match_map = {
            track_idx: det_idx
            for track_idx, det_idx in matches
        }

        accepted = []
        rejected = []

        for track_idx, det_idx in matches:

            # Cari tetangga spasial terdekat pada frame sebelumnya.
            distances = np.linalg.norm(
                previous_centers - previous_centers[track_idx],
                axis=1
            )

            distances[track_idx] = np.inf

            neighbor_idx = np.argmin(distances)

            # Tetangga harus memiliki pasangan matching.
            if neighbor_idx not in match_map:
                accepted.append((track_idx, det_idx))
                continue

            neighbor_det_idx = match_map[neighbor_idx]

            # Jarak sebelum matching.
            distance_before = self.get_distance(
                previous_centers[track_idx],
                previous_centers[neighbor_idx]
            )

            # Jarak setelah matching.
            distance_after = self.get_distance(
                current_centers[det_idx],
                current_centers[neighbor_det_idx]
            )

            difference = abs(
                distance_before - distance_after
            )

            if difference <= self.threshold:
                accepted.append((track_idx, det_idx))
            else:
                rejected.append((track_idx, det_idx))

        return accepted, rejected