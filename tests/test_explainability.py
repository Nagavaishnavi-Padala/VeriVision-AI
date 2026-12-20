import hashlib
import json

from pathlib import Path

import numpy as np
import yaml

from PIL import Image

from src.explainability.forensic_maps import (
    load_explanation_image,
    calculate_noise_residual,
    calculate_frequency_spectrum,
    calculate_patch_energy,
    grid_regions,
    mask_image_region,
)

from src.explainability.image_explainer import (
    ImageExplainer
)


ROOT = Path(__file__).resolve().parents[1]

METRICS = (
    ROOT /
    "results/metrics/explainability"
)


def create_test_image():

    rng = np.random.default_rng(42)

    array = rng.integers(
        0,
        256,
        size=(128, 128, 3),
        dtype=np.uint8
    )

    return Image.fromarray(array)


def test_noise_residual_shape():

    image = create_test_image()

    residual = calculate_noise_residual(
        image
    )

    assert residual.shape == (128, 128)

    assert np.isfinite(residual).all()


def test_constant_image_residual():

    image = Image.new(
        "RGB",
        (128, 128),
        color=(100, 100, 100)
    )

    residual = calculate_noise_residual(
        image
    )

    assert np.allclose(residual, 0)


def test_frequency_spectrum():

    spectrum = calculate_frequency_spectrum(
        create_test_image()
    )

    assert spectrum.shape == (128, 128)

    assert np.isfinite(spectrum).all()

    assert (spectrum >= 0).all()


def test_grid_coverage():

    width = 127
    height = 131

    regions = grid_regions(
        width,
        height,
        3
    )

    coverage = np.zeros(
        (height, width),
        dtype=int
    )

    for region in regions:

        coverage[
            region["y1"]:region["y2"],
            region["x1"]:region["x2"]
        ] += 1

    assert len(regions) == 9

    assert (coverage == 1).all()


def test_patch_energy():

    residual = calculate_noise_residual(
        create_test_image()
    )

    energies, heatmap = (
        calculate_patch_energy(
            residual,
            grid_size=8
        )
    )

    assert energies.shape == (8, 8)

    assert heatmap.shape == (128, 128)

    assert np.isfinite(heatmap).all()

    assert (heatmap >= 0).all()


def test_region_masking():

    image = create_test_image()

    original = np.array(image)

    region = grid_regions(
        128,
        128,
        3
    )[0]

    masked = np.asarray(
        mask_image_region(
            image,
            region
        )
    )

    x2 = region["x2"]
    y2 = region["y2"]

    assert not np.array_equal(
        original[:y2, :x2],
        masked[:y2, :x2]
    )

    assert np.array_equal(
        original[y2:, :],
        masked[y2:, :]
    )

    assert np.array_equal(
        original[:y2, x2:],
        masked[:y2, x2:]
    )

    assert np.array_equal(
        original,
        np.asarray(image)
    )


def test_explanation_image_size(tmp_path):

    path = tmp_path / "large.png"

    Image.new(
        "RGB",
        (1600, 800),
        "gray"
    ).save(path)

    image = load_explanation_image(
        path,
        max_side=1024
    )

    assert max(image.size) == 1024

    assert image.size == (1024, 512)


def test_end_to_end_explanation(tmp_path):

    class DummyPredictor:

        threshold = 0.46

        def predict_image(self, path):

            with Image.open(path) as image:

                array = np.asarray(
                    image.convert("RGB"),
                    dtype=np.float32
                )

            return {
                "anomaly_score": float(
                    0.4 + array.std() / 1000
                )
            }

    source = tmp_path / "input.png"

    create_test_image().save(source)

    original_hash = hashlib.sha256(
        source.read_bytes()
    ).hexdigest()

    config = yaml.safe_load(
        (
            ROOT /
            "configs/explainability.yaml"
        ).read_text(
            encoding="utf-8"
        )
    )

    config["visualization"][
        "figure_dpi"
    ] = 60

    explainer = ImageExplainer(
        DummyPredictor(),
        config,
        tmp_path / "work"
    )

    output = tmp_path / "output"

    report = explainer.explain(
        source,
        output
    )

    assert (
        output /
        "explanation.png"
    ).exists()

    assert (
        output /
        "explanation.json"
    ).exists()

    assert len(report["regions"]) == 9

    assert np.isfinite(
        report["anomaly_score"]
    )

    assert original_hash == hashlib.sha256(
        source.read_bytes()
    ).hexdigest()

    for region in report["regions"]:

        assert np.isclose(
            region["score_change"],
            (
                report["reference_score"]
                - region["masked_score"]
            )
        )


def test_saved_explanations():

    for name, label in [
        ("authentic", 0),
        ("synthetic", 1)
    ]:

        report = json.loads(
            (
                METRICS /
                f"{name}_explanation.json"
            ).read_text(
                encoding="utf-8"
            )
        )

        assert report[
            "ground_truth_label"
        ] == label

        assert len(report["regions"]) == 9

        assert report[
            "model_retrained"
        ] is False

        analysis = report[
            "feature_analysis"
        ]

        assert analysis is not None

        assert analysis[
            "semantic_dimensions"
        ] == 384

        assert analysis[
            "forensic_dimensions"
        ] == 72

        assert np.isclose(
            analysis["semantic_score_change"],
            analysis["full_score"]
            - analysis["semantic_replaced_score"]
        )

        assert np.isclose(
            analysis["forensic_score_change"],
            analysis["full_score"]
            - analysis["forensic_replaced_score"]
        )


def test_frozen_artifact_integrity():

    summary = json.loads(
        (
            ROOT /
            "results/metrics/anomaly_summary.json"
        ).read_text(
            encoding="utf-8"
        )
    )

    model_hash = hashlib.sha256(
        (
            ROOT /
            "artifacts/anomaly/isolation_forest.joblib"
        ).read_bytes()
    ).hexdigest()

    fusion_hash = hashlib.sha256(
        (
            ROOT /
            "artifacts/fusion/fusion_pipeline.joblib"
        ).read_bytes()
    ).hexdigest()

    assert model_hash == summary[
        "model_sha256"
    ]

    assert fusion_hash == summary[
        "fusion_pipeline_sha256"
    ]

    for name in ["authentic", "synthetic"]:

        report = json.loads(
            (
                METRICS /
                f"{name}_explanation.json"
            ).read_text(
                encoding="utf-8"
            )
        )

        assert report["threshold"] == summary[
            "threshold"
        ]