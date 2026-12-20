import hashlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy.fft import dctn


def load_semantic_image(path, size=224):

    with Image.open(path) as image:

        image = ImageOps.exif_transpose(image)
        image = image.convert("RGB")

        image = ImageOps.fit(
            image,
            (size, size),
            method=Image.Resampling.BICUBIC
        )

        return image.copy()


def load_forensic_image(path):

    with Image.open(path) as image:

        image.load()
        image = image.convert("RGB")

        return np.asarray(
            image,
            dtype=np.uint8
        ).copy()


def calculate_file_hash(path):

    with open(path, "rb") as file:

        return hashlib.file_digest(
            file,
            "sha256"
        ).hexdigest()


def calculate_pixel_hash(image):

    digest = hashlib.sha256()

    digest.update(
        str(image.shape).encode("utf-8")
    )

    digest.update(image.tobytes())

    return digest.hexdigest()


def calculate_perceptual_hash(image):

    grayscale = image.convert("L")

    grayscale = grayscale.resize(
        (32, 32),
        Image.Resampling.LANCZOS
    )

    pixels = np.asarray(
        grayscale,
        dtype=np.float64
    )

    coefficients = dctn(
        pixels,
        type=2,
        norm="ortho"
    )

    low_frequency = coefficients[:8, :8].flatten()

    # Exclude the DC coefficient.

    values = low_frequency[1:]

    median = np.median(values)

    bits = values > median

    result = 0

    for bit in bits:

        result = (result << 1) | int(bit)

    return result


def hamming_distance(hash1, hash2):

    return (hash1 ^ hash2).bit_count()


def inspect_image(path, minimum_dimension=32):

    path = Path(path)

    # Check image integrity.

    with Image.open(path) as image:

        image.verify()

    # Reopen and fully decode the image.

    with Image.open(path) as image:

        image.load()

        width, height = image.size

        if min(width, height) < minimum_dimension:

            raise ValueError(
                f"Image too small: {width}x{height}"
            )

        image_format = image.format
        image_mode = image.mode

        rgb = image.convert("RGB")

        pixels = np.asarray(
            rgb,
            dtype=np.uint8
        )

        pixel_hash = calculate_pixel_hash(pixels)

        oriented = ImageOps.exif_transpose(image)

        perceptual_hash = (
            calculate_perceptual_hash(oriented)
        )

    return {
        "width": width,
        "height": height,
        "format": image_format,
        "mode": image_mode,
        "file_size": path.stat().st_size,
        "pixel_hash": pixel_hash,
        "perceptual_hash": perceptual_hash
    }