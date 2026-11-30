import cv2
import numpy as np


class SURFExtractor:
    def __init__(
        self,
        hessian_threshold=100,
        n_octaves=4,
        n_octave_layers=3,
        scale_factor=4,
        extended=False,
        upright=False
    ):
        self.scale_factor = scale_factor

        self.surf = cv2.xfeatures2d.SURF_create(
            hessianThreshold=hessian_threshold,
            nOctaves=n_octaves,
            nOctaveLayers=n_octave_layers,
            extended=extended,
            upright=upright
        )

        self.descriptor_size = self.surf.descriptorSize()

    def extract(self, image, bbox):
        x1, y1, x2, y2 = map(int, bbox)

        height, width = image.shape[:2]

        x1 = max(0, min(x1, width))
        y1 = max(0, min(y1, height))
        x2 = max(0, min(x2, width))
        y2 = max(0, min(y2, height))

        if x2 <= x1 or y2 <= y1:
            return np.empty(
                (0, self.descriptor_size),
                dtype=np.float32
            )

        crop = image[y1:y2, x1:x2]

        if crop.size == 0:
            return np.empty(
                (0, self.descriptor_size),
                dtype=np.float32
            )

        # Samakan preprocessing dengan training codebook.
        crop = cv2.resize(
            crop,
            None,
            fx=self.scale_factor,
            fy=self.scale_factor,
            interpolation=cv2.INTER_CUBIC
        )

        gray = cv2.cvtColor(
            crop,
            cv2.COLOR_BGR2GRAY
        )

        _, descriptors = self.surf.detectAndCompute(
            gray,
            None
        )

        if descriptors is None:
            return np.empty(
                (0, self.descriptor_size),
                dtype=np.float32
            )

        return descriptors.astype(np.float32)