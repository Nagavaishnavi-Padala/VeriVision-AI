import pytest

from fastapi.testclient import TestClient

from backend.app import create_app


class DummyPredictor:

    threshold = 0.46

    def predict_image(self, path):

        return {
            "anomaly_score": 0.48
        }


@pytest.fixture
def client(tmp_path):

    app = create_app(
        predictor_factory=DummyPredictor,
        work_directory=tmp_path
    )

    with TestClient(app) as test_client:

        yield test_client


def test_frontend_homepage(client):

    response = client.get(
        "/app/"
    )

    assert response.status_code == 200

    assert "VeriVision" in response.text

    assert 'id="file-input"' in response.text

    assert 'id="predict-button"' in response.text

    assert 'id="explain-button"' in response.text


def test_stylesheet_served(client):

    response = client.get(
        "/app/css/style.css"
    )

    assert response.status_code == 200

    assert "text/css" in (
        response.headers["content-type"]
    )

    assert "--background" in response.text

    assert "@media" in response.text


def test_javascript_served(client):

    response = client.get(
        "/app/js/app.js"
    )

    assert response.status_code == 200

    assert "javascript" in (
        response.headers["content-type"]
    )

    assert "/api/predict" in response.text

    assert "/api/explain" in response.text

    assert "/api/health" in response.text


def test_backend_root_preserved(client):

    response = client.get("/")

    assert response.status_code == 200

    assert response.json()[
        "application"
    ] == "VeriVision AI"


def test_health_api_preserved(client):

    response = client.get(
        "/api/health"
    )

    assert response.status_code == 200

    assert response.json()[
        "model_ready"
    ] is True


def test_missing_frontend_file(client):

    response = client.get(
        "/app/nonexistent.js"
    )

    assert response.status_code == 404


def test_private_artifacts_not_served(client):

    response = client.get(
        "/app/artifacts/anomaly/isolation_forest.joblib"
    )

    assert response.status_code == 404