import base64
import io

import pytest

from fastapi.testclient import TestClient

from PIL import Image

from backend.app import create_app


class DummyPredictor:

    threshold = 0.46

    def predict_image(self, path):

        return {
            "anomaly_score": 0.48
        }


def make_image(
    size=(128, 128),
    image_format="PNG"
):

    buffer = io.BytesIO()

    Image.new(
        "RGB",
        size,
        color=(80, 120, 160)
    ).save(
        buffer,
        format=image_format
    )

    return buffer.getvalue()


@pytest.fixture
def client(tmp_path):

    app = create_app(
        predictor_factory=DummyPredictor,
        work_directory=tmp_path
    )

    with TestClient(app) as test_client:

        yield test_client


def test_health_endpoint(client):

    response = client.get(
        "/api/health"
    )

    assert response.status_code == 200

    result = response.json()

    assert result["status"] == "healthy"

    assert result["model_ready"] is True

    assert result["threshold"] == 0.46


def test_valid_prediction(client):

    response = client.post(
        "/api/predict",
        files={
            "file": (
                "test.png",
                make_image(),
                "image/png"
            )
        }
    )

    assert response.status_code == 200

    result = response.json()

    assert result["prediction_label"] == 1

    assert result["anomaly_score"] == 0.48

    assert result["threshold"] == 0.46

    assert (
        result["image"]["format"]
        == "PNG"
    )


def test_missing_file(client):

    response = client.post(
        "/api/predict"
    )

    assert response.status_code == 422


def test_empty_file(client):

    response = client.post(
        "/api/predict",
        files={
            "file": (
                "empty.png",
                b"",
                "image/png"
            )
        }
    )

    assert response.status_code == 400


def test_corrupted_image(client):

    response = client.post(
        "/api/predict",
        files={
            "file": (
                "invalid.jpg",
                b"not an image",
                "image/jpeg"
            )
        }
    )

    assert response.status_code == 400


def test_unsupported_format(client):

    response = client.post(
        "/api/predict",
        files={
            "file": (
                "image.gif",
                make_image(
                    image_format="GIF"
                ),
                "image/gif"
            )
        }
    )

    assert response.status_code == 415


def test_small_image(client):

    response = client.post(
        "/api/predict",
        files={
            "file": (
                "small.png",
                make_image(
                    size=(16, 16)
                ),
                "image/png"
            )
        }
    )

    assert response.status_code == 422


def test_oversized_upload(tmp_path):

    app = create_app(
        predictor_factory=DummyPredictor,
        work_directory=tmp_path,
        upload_config={
            "max_size_mb": 0.0001,
            "min_dimension": 32,
            "max_pixels": 40000000,
            "allowed_formats": [
                "JPEG",
                "PNG",
                "WEBP"
            ],
        }
    )

    with TestClient(app) as client:

        response = client.post(
            "/api/predict",
            files={
                "file": (
                    "large.png",
                    make_image(),
                    "image/png"
                )
            }
        )

    assert response.status_code == 413


def test_filename_safety(client):

    response = client.post(
        "/api/predict",
        files={
            "file": (
                "../../test.png",
                make_image(),
                "image/png"
            )
        }
    )

    assert response.status_code == 200

    assert response.json()[
        "image"
    ]["filename"] == "test.png"


def test_explanation_endpoint(client):

    response = client.post(
        "/api/explain",
        files={
            "file": (
                "test.png",
                make_image(),
                "image/png"
            )
        }
    )

    assert response.status_code == 200

    result = response.json()

    assert result[
        "prediction_label"
    ] == 1

    assert len(
        result["explanation"]["regions"]
    ) == 9

    image = base64.b64decode(
        result["explanation_image_base64"],
        validate=True
    )

    assert image.startswith(
        b"\x89PNG\r\n\x1a\n"
    )

    with Image.open(
        io.BytesIO(image)
    ) as decoded:

        assert decoded.format == "PNG"

        decoded.verify()


def test_temporary_file_cleanup(client):

    response = client.post(
        "/api/predict",
        files={
            "file": (
                "test.png",
                make_image(),
                "image/png"
            )
        }
    )

    assert response.status_code == 200

    work_directory = (
        client.app.state.work_directory
    )

    assert list(
        work_directory.iterdir()
    ) == []


def test_busy_model_handling(client):

    lock = (
        client.app.state.inference_lock
    )

    lock.acquire()

    try:

        response = client.post(
            "/api/predict",
            files={
                "file": (
                    "test.png",
                    make_image(),
                    "image/png"
                )
            }
        )

        assert response.status_code == 503

    finally:

        lock.release()