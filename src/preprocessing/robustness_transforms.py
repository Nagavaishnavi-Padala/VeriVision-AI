from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, ImageFilter


CONDITIONS = [
    "original",
    "png_reference",
    "jpeg_95",
    "jpeg_50",
    "resize_50",
    "gaussian_blur",
    "gaussian_noise",
]


def transform_image(
    source,
    destination,
    condition,
    seed=42,
):

    source = Path(source)
    destination = Path(destination)

    if condition not in CONDITIONS:
        raise ValueError(
            f"Unknown condition: {condition}"
        )

    if condition == "original":
        return source

    with Image.open(source) as original:
        image = ImageOps.exif_transpose(
            original
        ).convert("RGB")

    if condition in ["jpeg_95", "jpeg_50"]:

        quality = 95 if condition == "jpeg_95" else 50

        destination = destination.with_suffix(".jpg")

        image.save(
            destination,
            format="JPEG",
            quality=quality,
            subsampling=0
        )

    else:

        destination = destination.with_suffix(".png")

        if condition == "resize_50":

            width, height = image.size

            image = image.resize(
                (
                    max(1, round(width * 0.5)),
                    max(1, round(height * 0.5)),
                ),
                Image.Resampling.LANCZOS
            )

            image = image.resize(
                (width, height),
                Image.Resampling.BICUBIC
            )

        elif condition == "gaussian_blur":

            image = image.filter(
                ImageFilter.GaussianBlur(radius=2.0)
            )

        elif condition == "gaussian_noise":

            rng = np.random.default_rng(seed)

            array = np.asarray(
                image,
                dtype=np.float32
            )

            noise = rng.normal(
                0,
                5.0,
                array.shape
            )

            array = np.clip(
                array + noise,
                0,
                255
            ).astype(np.uint8)

            image = Image.fromarray(array)

        image.save(
            destination,
            format="PNG"
        )

    return destination