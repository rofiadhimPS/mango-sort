import numpy as np
from pathlib import Path


class VLADEEncoder:
    def __init__(
        self,
        codebook_path,
        intra_normalization=True,
        chunk_size=4096
    ):
        codebook_path = Path(codebook_path)

        if not codebook_path.exists():
            raise FileNotFoundError(
                f"Codebook tidak ditemukan: {codebook_path}"
            )

        data = np.load(codebook_path)

        self.centers = data["centers"].astype(np.float32)
        self.descriptor_size = int(data["descriptor_size"])
        self.clusters = int(data["clusters"])

        self.intra_normalization = intra_normalization
        self.chunk_size = chunk_size

        if self.centers.shape != (
            self.clusters,
            self.descriptor_size
        ):
            raise ValueError("Dimensi codebook tidak valid.")

        self.output_size = self.clusters * self.descriptor_size

    def encode(self, descriptors):
        """
        Mengubah descriptor SURF menjadi VLAD vector.
        """

        if descriptors is None or len(descriptors) == 0:
            return np.zeros(self.output_size, dtype=np.float32)

        descriptors = np.asarray(
            descriptors,
            dtype=np.float32
        )

        if descriptors.ndim != 2:
            raise ValueError("Descriptor harus berupa matriks 2D.")

        if descriptors.shape[1] != self.descriptor_size:
            raise ValueError(
                f"Descriptor harus memiliki "
                f"{self.descriptor_size} dimensi."
            )

        # Cari centroid terdekat untuk setiap descriptor.
        assignments = []

        center_norms = np.sum(
            self.centers ** 2,
            axis=1
        )

        for start in range(0, len(descriptors), self.chunk_size):
            batch = descriptors[
                start:start + self.chunk_size
            ]

            batch_norms = np.sum(
                batch ** 2,
                axis=1,
                keepdims=True
            )

            distances = (
                batch_norms
                + center_norms[None, :]
                - 2 * batch @ self.centers.T
            )

            nearest_centers = np.argmin(
                distances,
                axis=1
            )

            assignments.append(nearest_centers)

        assignments = np.concatenate(assignments)

        # Agregasi residual untuk setiap cluster.
        vlad = np.zeros(
            (self.clusters, self.descriptor_size),
            dtype=np.float32
        )

        for cluster_id in range(self.clusters):
            mask = assignments == cluster_id

            if not np.any(mask):
                continue

            residuals = (
                descriptors[mask]
                - self.centers[cluster_id]
            )

            vlad[cluster_id] = np.sum(
                residuals,
                axis=0
            )

        # Intra-normalization.
        if self.intra_normalization:
            norms = np.linalg.norm(
                vlad,
                axis=1,
                keepdims=True
            )

            vlad = vlad / np.maximum(norms, 1e-12)

        # Gabungkan seluruh cluster.
        vlad = vlad.flatten()

        # Global L2 normalization.
        norm = np.linalg.norm(vlad)

        if norm > 1e-12:
            vlad /= norm

        return vlad.astype(np.float32)