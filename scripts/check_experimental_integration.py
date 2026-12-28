
import hashlib
import json
import math
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from backend.app import app
from backend.experimental_service import MODEL_NAMES


ROOT = Path(__file__).resolve().parents[1]

BASELINE = "original_fusion"

METRICS = (
    ROOT / "results/metrics/website_integration"
)

MODELS = (
    ROOT / "artifacts/alternative_detectors_v2"
)


def model_hashes():

    paths = list(MODELS.glob("*.joblib"))

    paths.extend([
        ROOT / "artifacts/fusion/fusion_pipeline.joblib",
        ROOT / "artifacts/anomaly/isolation_forest.joblib",
        ROOT / "artifacts/anomaly/threshold.json",
    ])

    return {
        str(path.relative_to(ROOT)):
        hashlib.sha256(path.read_bytes()).hexdigest()
        for path in paths
    }


def select_images():

    manifest = pd.read_csv(
        ROOT
        / "artifacts/independent_validation_v2"
        / "independent_manifest.csv"
    )

    images = []

    for label in [0, 1]:

        rows = manifest[
            manifest["label"].eq(label)
            & manifest["condition"].eq("original")
        ]

        for _, row in rows.iterrows():

            path = ROOT / row["image_path"]

            if path.is_file():

                images.append((path, label))
                break

    assert len(images) == 2

    return images


def upload(client, endpoint, path, model):

    content_type = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
    }[path.suffix.lower()]

    with path.open("rb") as image:

        return client.post(
            endpoint,
            params={"model": model},
            files={
                "file": (
                    path.name,
                    image,
                    content_type,
                )
            },
        )


def main():

    print("=" * 65)
    print("VERIVISION AI - WEBSITE INTEGRATION TEST")
    print("=" * 65)

    before = model_hashes()

    images = select_images()

    results = []

    with TestClient(app) as client:

        health = client.get("/api/health")

        assert health.status_code == 200
        assert health.json()["model_ready"] is True

        print("[PASS] Backend health")

        response = client.get("/api/models")

        assert response.status_code == 200

        models = response.json()["models"]

        assert len(models) == 13
        assert all(m["available"] for m in models)

        assert {
            m["id"] for m in models
        } == set(MODEL_NAMES)

        assert all(
            m["approved_for_deployment"] is False
            for m in models
        )

        print("[PASS] All 13 models available")

        for model in models:

            model_id = model["id"]

            for path, actual_label in images:

                response = upload(
                    client,
                    "/api/predict",
                    path,
                    model_id,
                )

                assert response.status_code == 200, (
                    model_id,
                    response.text,
                )

                result = response.json()

                score = result["anomaly_score"]
                threshold = result["threshold"]

                assert math.isfinite(score)
                assert math.isfinite(threshold)

                assert result["model_id"] == model_id

                assert result["prediction_label"] == int(
                    score > threshold
                )

                assert math.isclose(
                    result["threshold_margin"],
                    score - threshold,
                    abs_tol=1e-8,
                )

                assert (
                    result["approved_for_deployment"]
                    is False
                )

                results.append({
                    "model": model_id,
                    "actual_label": actual_label,
                    "predicted_label":
                        result["prediction_label"],
                    "anomaly_score": score,
                    "threshold": threshold,
                    "processing_time_seconds":
                        result["processing_time_seconds"],
                    "api_success": True,
                })

                print(
                    f"[PASS] {model_id} | "
                    f"Actual={actual_label} | "
                    f"Prediction="
                    f"{result['prediction_label']}"
                )

        path = images[0][0]

        response = upload(
            client,
            "/api/explain",
            path,
            BASELINE,
        )

        assert response.status_code == 200, response.text

        explanation = response.json()

        assert explanation["explanation_image_base64"]
        assert explanation["model_id"] == BASELINE

        assert (
            explanation["explanation_image_media_type"]
            == "image/png"
        )

        print("[PASS] Baseline forensic explanation")

        response = upload(
            client,
            "/api/explain",
            path,
            "knn__semantic",
        )

        assert response.status_code == 400

        print("[PASS] Experimental explanation restriction")

        response = upload(
            client,
            "/api/predict",
            path,
            "invalid_model",
        )

        assert response.status_code == 400

        print("[PASS] Invalid model rejection")

        response = client.get("/app/")

        assert response.status_code == 200
        assert 'id="model-select"' in response.text

        print("[PASS] Frontend model selector")

    assert before == model_hashes()

    print("[PASS] Model artifacts unchanged")

    METRICS.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(results).to_csv(
        METRICS / "integration_predictions.csv",
        index=False,
    )

    summary = {
        "module": 22,
        "models_available": 13,
        "models_tested": 13,
        "test_images": 2,
        "prediction_requests": len(results),
        "successful_requests": len(results),
        "baseline_explanation_passed": True,
        "experimental_explanation_restricted": True,
        "invalid_model_rejected": True,
        "frontend_available": True,
        "model_artifacts_unchanged": True,
        "evaluation_type": "functional_integration",
        "fresh_independent_validation": False,
        "approved_for_deployment": False,
    }

    (METRICS / "website_integration_summary.json").write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8",
    )

    print(json.dumps(summary, indent=4))

    print("\nWEBSITE INTEGRATION TEST COMPLETED")


if __name__ == "__main__":
    main()
