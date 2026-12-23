
from pathlib import Path

import numpy as np

from PIL import (
    Image,
    ImageOps,
    ImageFilter,
    ImageEnhance
)


def augment_image(
    source,
    destination,
    condition,
    config,
    seed=42
):

    source = Path(source)
    destination = Path(destination)

    rng = np.random.default_rng(seed)

    with Image.open(source) as original:

        image = ImageOps.exif_transpose(
            original
        ).convert("RGB")

    destination.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    parameters = {}

    if condition == "jpeg_compression":

        settings = config["jpeg"]

        quality = int(rng.integers(
            settings["minimum_quality"],
            settings["maximum_quality"] + 1
        ))

        destination = destination.with_suffix(
            ".jpg"
        )

        image.save(
            destination,
            quality=quality,
            subsampling=2
        )

        parameters["quality"] = quality

    elif condition == "social_media_simulation":

        maximum_side = int(rng.choice(
            [720, 1080, 1280, 1600]
        ))

        image.thumbnail(
            (maximum_side, maximum_side),
            Image.Resampling.LANCZOS
        )

        quality = int(rng.integers(55, 86))

        destination = destination.with_suffix(
            ".jpg"
        )

        image.save(
            destination,
            quality=quality,
            subsampling=2
        )

        parameters = {
            "maximum_side": maximum_side,
            "quality": quality
        }

    else:

        destination = destination.with_suffix(
            ".png"
        )

        if condition == "resize":

            settings = config["resize"]

            scale = float(rng.uniform(
                settings["minimum_scale"],
                settings["maximum_scale"]
            ))

            width, height = image.size

            image = image.resize(
                (
                    max(32, round(width * scale)),
                    max(32, round(height * scale))
                ),
                Image.Resampling.LANCZOS
            )

            parameters["scale"] = scale

        elif condition == "gaussian_blur":

            settings = config["blur"]

            radius = float(rng.uniform(
                settings["minimum_radius"],
                settings["maximum_radius"]
            ))

            image = image.filter(
                ImageFilter.GaussianBlur(
                    radius=radius
                )
            )

            parameters["radius"] = radius

        elif condition == "gaussian_noise":

            settings = config["noise"]

            sigma = float(rng.uniform(
                settings["minimum_sigma"],
                settings["maximum_sigma"]
            ))

            array = np.asarray(
                image,
                dtype=np.float32
            )

            noise = rng.normal(
                0,
                sigma,
                array.shape
            )

            array = np.clip(
                array + noise,
                0,
                255
            ).astype(np.uint8)

            image = Image.fromarray(array)

            parameters["sigma"] = sigma

        elif condition == "brightness":

            settings = config["brightness"]

            factor = float(rng.uniform(
                settings["minimum_factor"],
                settings["maximum_factor"]
            ))

            image = ImageEnhance.Brightness(
                image
            ).enhance(factor)

            parameters["factor"] = factor

        elif condition != "png_conversion":

            raise ValueError(
                f"Unknown condition: {condition}"
            )

        image.save(
            destination,
            format="PNG"
        )

    return destination, parameters
