import numpy as np


class SpatialValidator:
    """Validates the spatial consistency of VLAD candidates."""

    def __init__(self, threshold=5.0):
        self.threshold = threshold

    @staticmethod
    def get_center(bbox):
        x1, y1, x2, y2 = bbox

        return np.array([
            (x1 + x2) / 2.0,
            (y1 + y2) / 2.0
        ], dtype=np.float32)

    def validate_vlad_candidates(
        self,
        previous_boxes,
        current_boxes,
        candidate_pairs,
        vlad_distances
    ):

        if len(candidate_pairs) < 2:
            return [], list(candidate_pairs)

        previous_centers = np.array([
            self.get_center(box) for box in previous_boxes
        ])

        current_centers = np.array([
            self.get_center(box) for box in current_boxes
        ])

        accepted = []
        rejected = []

        # Pastikan kandidat valid dan tidak duplikat.
        valid_pairs = []

        for track_idx, det_idx in candidate_pairs:

            if track_idx >= len(previous_centers):
                continue

            if det_idx >= len(current_centers):
                continue

            distance = vlad_distances[track_idx, det_idx]

            if not np.isfinite(distance):
                continue

            valid_pairs.append((track_idx, det_idx))

        # Periksa konsistensi spasial setiap kandidat.
        for track_idx, det_idx in valid_pairs:

            is_supported = False

            for neighbor_track_idx, neighbor_det_idx in valid_pairs:

                # Tidak boleh membandingkan objek dengan dirinya sendiri.
                if neighbor_track_idx == track_idx:
                    continue

                if neighbor_det_idx == det_idx:
                    continue

                # Posisi relatif pada frame sebelumnya.
                relative_before = (
                    previous_centers[neighbor_track_idx]
                    - previous_centers[track_idx]
                )

                # Posisi relatif pada frame sekarang.
                relative_after = (
                    current_centers[neighbor_det_idx]
                    - current_centers[det_idx]
                )

                # Perbedaan perpindahan relatif.
                error = np.linalg.norm(
                    relative_before - relative_after
                )

                print(
                    f"[Spatial Error] Track {track_idx} | "
                    f"Neighbor {neighbor_track_idx} | "
                    f"Error: {error:.2f} px | "
                    f"Threshold: {self.threshold:.2f} px"
                )

                if error <= self.threshold:
                    is_supported = True
                    break

            if is_supported:
                accepted.append((track_idx, det_idx))
            else:
                rejected.append((track_idx, det_idx))

        print(
            f"[Spatial Validation] "
            f"Candidates: {len(valid_pairs)} | "
            f"Accepted: {len(accepted)} | "
            f"Rejected: {len(rejected)}"
        )

        return accepted, rejected