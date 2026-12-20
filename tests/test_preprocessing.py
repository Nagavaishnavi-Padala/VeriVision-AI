import numpy as np
import pytest

from PIL import Image

from src.preprocessing.image_processor import (
    load_semantic_image,
    load_forensic_image,
    inspect_image,
    calculate_file_hash,
    calculate_perceptual_hash,
    hamming_distance
)


@pytest.fixture
def sample_image(tmp_path):

    rng = np.random.default_rng(42)

    pixels = rng.integers(
        0,
        256,
        size=(300, 400, 3),
        dtype=np.uint8
    )

    path = tmp_path / "sample.png"

    Image.fromarray(pixels).save(path)

    return path


def test_semantic_image_size(sample_image):

    image = load_semantic_image(sample_image)

    assert image.size == (224, 224)

    assert image.mode == "RGB"


def test_forensic_resolution(sample_image):

    pixels = load_forensic_image(sample_image)

    assert pixels.shape == (300, 400, 3)

    assert pixels.dtype == np.uint8


def test_image_metadata(sample_image):

    metadata = inspect_image(sample_image)

    assert metadata["width"] == 400

    assert metadata["height"] == 300

    assert metadata["format"] == "PNG"

    assert metadata["mode"] == "RGB"


def test_corrupted_image(tmp_path):

    path = tmp_path / "corrupted.png"

    path.write_bytes(b"invalid image content")

    with pytest.raises(OSError):

        inspect_image(path)


def test_small_image(tmp_path):

    path = tmp_path / "small.png"

    Image.new(
        "RGB",
        (10, 10)
    ).save(path)

    with pytest.raises(ValueError):

        inspect_image(
            path,
            minimum_dimension=32
        )


def test_perceptual_hash(sample_image):

    with Image.open(sample_image) as image:

        hash1 = calculate_perceptual_hash(image)

        hash2 = calculate_perceptual_hash(
            image.copy()
        )

    assert hamming_distance(hash1, hash2) == 0


def test_hamming_distance():

    assert hamming_distance(0b1010, 0b1110) == 1

    assert hamming_distance(0b0000, 0b1111) == 4


def test_grayscale_conversion(tmp_path):

    path = tmp_path / "grayscale.png"

    Image.new(
        "L",
        (300, 200),
        color=128
    ).save(path)

    semantic = load_semantic_image(path)

    forensic = load_forensic_image(path)

    assert semantic.mode == "RGB"

    assert forensic.shape == (200, 300, 3)


def test_original_image_preserved(sample_image):

    hash_before = calculate_file_hash(
        sample_image
    )

    load_semantic_image(sample_image)

    load_forensic_image(sample_image)

    hash_after = calculate_file_hash(
        sample_image
    )

    assert hash_before == hash_after