import numpy as np

from PIL import Image, ImageOps, ImageFilter


def load_explanation_image(path, max_side=1024):

    with Image.open(path) as source:

        image = ImageOps.exif_transpose(
            source
        ).convert("RGB")

    image.thumbnail(
        (max_side, max_side),
        Image.Resampling.LANCZOS
    )

    return image


def calculate_noise_residual(
    image,
    radius=1.0
):

    gray = image.convert("L")

    blurred = gray.filter(
        ImageFilter.GaussianBlur(radius)
    )

    original_array = np.asarray(
        gray,
        dtype=np.float32
    )

    blurred_array = np.asarray(
        blurred,
        dtype=np.float32
    )

    return original_array - blurred_array


def calculate_frequency_spectrum(image):

    gray = np.asarray(
        image.convert("L"),
        dtype=np.float32
    )

    gray = gray - gray.mean()

    transformed = np.fft.fft2(gray)

    centered = np.fft.fftshift(
        transformed
    )

    spectrum = np.log1p(
        np.abs(centered)
    )

    return spectrum.astype(np.float32)


def grid_regions(width, height, grid_size):

    if grid_size < 1:
        raise ValueError("Grid size must be positive")

    if min(width, height) < grid_size:
        raise ValueError("Image is smaller than grid")

    x_edges = np.linspace(
        0,
        width,
        grid_size + 1,
        dtype=int
    )

    y_edges = np.linspace(
        0,
        height,
        grid_size + 1,
        dtype=int
    )

    regions = []

    for row in range(grid_size):

        for column in range(grid_size):

            regions.append({
                "row": row,
                "column": column,
                "x1": int(x_edges[column]),
                "y1": int(y_edges[row]),
                "x2": int(x_edges[column + 1]),
                "y2": int(y_edges[row + 1]),
            })

    return regions


def calculate_patch_energy(
    residual,
    grid_size=8
):

    height, width = residual.shape

    energies = np.zeros(
        (grid_size, grid_size),
        dtype=np.float32
    )

    heatmap = np.zeros_like(
        residual,
        dtype=np.float32
    )

    for region in grid_regions(
        width,
        height,
        grid_size
    ):

        x1 = region["x1"]
        x2 = region["x2"]
        y1 = region["y1"]
        y2 = region["y2"]

        patch = residual[y1:y2, x1:x2]

        energy = float(
            np.sqrt(
                np.mean(np.square(patch))
            )
        )

        energies[
            region["row"],
            region["column"]
        ] = energy

        heatmap[y1:y2, x1:x2] = energy

    return energies, heatmap


def mask_image_region(image, region):

    array = np.array(
        image,
        dtype=np.uint8
    )

    x1 = region["x1"]
    x2 = region["x2"]
    y1 = region["y1"]
    y2 = region["y2"]

    patch = array[y1:y2, x1:x2]

    mean_color = np.rint(
        patch.mean(axis=(0, 1))
    ).astype(np.uint8)

    array[y1:y2, x1:x2] = mean_color

    return Image.fromarray(array)