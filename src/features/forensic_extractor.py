import cv2
import numpy as np

from scipy.fft import dctn
from skimage.feature import local_binary_pattern

from src.preprocessing.image_processor import (
    load_forensic_image
)


BASE_NAMES = (
    [f"fft_band_{i}" for i in range(8)]
    + [f"dct_energy_{i}" for i in range(4)]
    + [f"dct_magnitude_{i}" for i in range(4)]
    + [
        "noise_std",
        "noise_mean_absolute",
        "noise_q50",
        "noise_q90",
        "noise_q99",
        "noise_high_residual_fraction"
    ]
    + [
        "compression_horizontal_ratio",
        "compression_vertical_ratio",
        "compression_horizontal_difference",
        "compression_vertical_difference"
    ]
    + [f"lbp_bin_{i}" for i in range(10)]
)

FEATURE_NAMES = [
    f"{stat}_{name}"
    for stat in ["mean", "std"]
    for name in BASE_NAMES
]


class ForensicFeatureExtractor:

    def __init__(self, patch_size=128):

        if patch_size < 16 or patch_size % 8 != 0:
            raise ValueError(
                "Patch size must be a multiple of 8"
            )

        self.patch_size = patch_size
        self.feature_dim = len(FEATURE_NAMES)

    def extract_patches(self, image):

        size = self.patch_size

        height, width = image.shape[:2]

        pad_h = max(0, size - height)
        pad_w = max(0, size - width)

        if pad_h or pad_w:

            image = np.pad(
                image,
                ((0, pad_h), (0, pad_w), (0, 0)),
                mode="edge"
            )

        height, width = image.shape[:2]

        max_y = ((height - size) // 8) * 8
        max_x = ((width - size) // 8) * 8

        center_y = (max_y // 16) * 8
        center_x = (max_x // 16) * 8

        positions = [
            (0, 0),
            (0, max_x),
            (center_y, center_x),
            (max_y, 0),
            (max_y, max_x)
        ]

        positions = list(dict.fromkeys(positions))

        return [
            image[y:y + size, x:x + size]
            for y, x in positions
        ]

    def fft_features(self, gray):

        height, width = gray.shape

        window = np.outer(
            np.hanning(height),
            np.hanning(width)
        )

        centered = gray - gray.mean()

        spectrum = np.fft.fft2(
            centered * window
        )

        power = np.abs(spectrum) ** 2

        fy = np.fft.fftfreq(height)
        fx = np.fft.fftfreq(width)

        yy, xx = np.meshgrid(
            fy, fx, indexing="ij"
        )

        radius = np.sqrt(xx**2 + yy**2)

        radius /= np.sqrt(0.5**2 + 0.5**2)

        power[0, 0] = 0

        total = power.sum() + 1e-12

        bins = np.minimum(
            (radius * 8).astype(int),
            7
        )

        return [
            power[bins == i].sum() / total
            for i in range(8)
        ]

    def dct_features(self, gray):

        h, w = gray.shape

        blocks = (
            gray.reshape(h // 8, 8, w // 8, 8)
            .transpose(0, 2, 1, 3)
        )

        coefficients = dctn(
            blocks,
            axes=(-2, -1),
            norm="ortho"
        )

        u, v = np.indices((8, 8))

        frequency = u + v

        bands = [
            (frequency >= 1) & (frequency <= 3),
            (frequency >= 4) & (frequency <= 6),
            (frequency >= 7) & (frequency <= 9),
            (frequency >= 10)
        ]

        energy = coefficients ** 2

        total = (
            energy[..., frequency > 0].sum()
            + 1e-12
        )

        energy_features = [
            energy[..., mask].sum() / total
            for mask in bands
        ]

        magnitude_features = [
            np.abs(coefficients[..., mask]).mean()
            for mask in bands
        ]

        return energy_features + magnitude_features

    def noise_features(self, gray):

        smoothed = cv2.GaussianBlur(
            gray,
            (5, 5),
            sigmaX=1.0
        )

        residual = gray - smoothed

        absolute = np.abs(residual)

        return [
            residual.std(),
            absolute.mean(),
            np.quantile(absolute, 0.50),
            np.quantile(absolute, 0.90),
            np.quantile(absolute, 0.99),
            np.mean(absolute > (2.0 / 255.0))
        ]

    def compression_features(self, gray):

        horizontal = np.abs(
            np.diff(gray, axis=1)
        )

        vertical = np.abs(
            np.diff(gray, axis=0)
        )

        horizontal_mask = (
            (np.arange(horizontal.shape[1]) + 1) % 8
            == 0
        )

        vertical_mask = (
            (np.arange(vertical.shape[0]) + 1) % 8
            == 0
        )

        h_boundary = horizontal[
            :, horizontal_mask
        ].mean()

        h_interior = horizontal[
            :, ~horizontal_mask
        ].mean()

        v_boundary = vertical[
            vertical_mask, :
        ].mean()

        v_interior = vertical[
            ~vertical_mask, :
        ].mean()

        epsilon = 1.0 / 255.0

        return [
            (h_boundary + epsilon)
            / (h_interior + epsilon),

            (v_boundary + epsilon)
            / (v_interior + epsilon),

            h_boundary - h_interior,

            v_boundary - v_interior
        ]

    def lbp_features(self, gray_uint8):

        lbp = local_binary_pattern(
            gray_uint8,
            P=8,
            R=1,
            method="uniform"
        )

        # Remove border pixels.

        lbp = lbp[1:-1, 1:-1]

        histogram = np.bincount(
            lbp.astype(int).ravel(),
            minlength=10
        ).astype(np.float64)

        histogram /= (
            histogram.sum() + 1e-12
        )

        return histogram.tolist()

    def extract_patch_features(self, patch):

        gray_uint8 = cv2.cvtColor(
            patch,
            cv2.COLOR_RGB2GRAY
        )

        gray = (
            gray_uint8.astype(np.float32) / 255.0
        )

        features = (
            self.fft_features(gray)
            + self.dct_features(gray)
            + self.noise_features(gray)
            + self.compression_features(gray)
            + self.lbp_features(gray_uint8)
        )

        return np.asarray(
            features,
            dtype=np.float32
        )

    def extract_single(self, image_path):

        image = load_forensic_image(image_path)

        patches = self.extract_patches(image)

        patch_features = np.stack([
            self.extract_patch_features(patch)
            for patch in patches
        ])

        features = np.concatenate([
            patch_features.mean(axis=0),
            patch_features.std(axis=0)
        ]).astype(np.float32)

        if features.shape != (self.feature_dim,):

            raise RuntimeError(
                "Unexpected forensic feature dimension"
            )

        if not np.isfinite(features).all():

            raise RuntimeError(
                "Invalid forensic feature values"
            )

        return features