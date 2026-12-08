import numpy as np

class SpatialValidator:
    def __init__(self, threshold=25.0, neighbor_radius=150.0):
        self.threshold = threshold
        self.neighbor_radius = neighbor_radius

    @staticmethod
    def get_center(bbox):
        x1, y1, x2, y2 = bbox

        return np.array([
            (x1 + x2) / 2.0,
            (y1 + y2) / 2.0
        ], dtype=np.float32)

    def validate(self, previous_boxes, current_boxes, matches):

        if len(matches) == 0:
            return [], []

        previous_centers = np.array([
            self.get_center(box) for box in previous_boxes
        ])

        current_centers = np.array([
            self.get_center(box) for box in current_boxes
        ])

        match_map = {
            track_idx: det_idx
            for track_idx, det_idx in matches
        }

        accepted = []
        rejected = []

        isolated = 0
        fallback = 0
        spatial_checked = 0

        for track_idx, det_idx in matches:

            distances = np.linalg.norm(
                previous_centers - previous_centers[track_idx],
                axis=1
            )

            distances[track_idx] = np.inf

            neighbor_idx = np.argmin(distances)
            neighbor_distance = distances[neighbor_idx]

            # Objek terisolasi: cukup menggunakan VLAD.
            if neighbor_distance > self.neighbor_radius:
                accepted.append((track_idx, det_idx))
                isolated += 1
                continue

            # Tetangga belum berhasil di-match:
            # gunakan hasil VLAD sebagai fallback.
            if neighbor_idx not in match_map:
                accepted.append((track_idx, det_idx))
                fallback += 1
                continue

            neighbor_det_idx = match_map[neighbor_idx]

            # Vektor posisi relatif sebelum matching.
            relative_before = (
                previous_centers[neighbor_idx]
                - previous_centers[track_idx]
            )

            # Vektor posisi relatif setelah matching.
            relative_after = (
                current_centers[neighbor_det_idx]
                - current_centers[det_idx]
            )

            error = np.linalg.norm(
                relative_before - relative_after
            )

            spatial_checked += 1

            if error <= self.threshold:
                accepted.append((track_idx, det_idx))
            else:
                rejected.append((track_idx, det_idx))

        print(
            f"[SpatialValidator] "
            f"Accepted: {len(accepted)} | "
            f"Rejected: {len(rejected)} | "
            f"Isolated: {isolated} | "
            f"Fallback: {fallback} | "
            f"Spatial Checked: {spatial_checked}"
        )

        return accepted, rejected