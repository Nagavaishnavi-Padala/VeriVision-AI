import base64
import hashlib
import io
import json
import math
import os
import platform
import statistics
import time

from pathlib import Path

import pandas as pd
import psutil
import torch

from fastapi.testclient import TestClient
from PIL import Image

from backend.app import create_app
from src.models.image_predictor import ImagePredictor


ROOT = Path(__file__).resolve().parents[1]

OUTPUT = ROOT / "results/metrics/integration"

WORK = ROOT / "artifacts/integration"

ARTIFACTS = [
    ROOT / "artifacts/anomaly/isolation_forest.joblib",
    ROOT / "artifacts/fusion/fusion_pipeline.joblib",
]


def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


def resource_snapshot():

    process = psutil.Process(os.getpid())

    result = {
        "process_ram_mb": round(
            process.memory_info().rss / 1024**2,
            2
        ),
        "system_ram_percent": (
            psutil.virtual_memory().percent
        ),
        "system_cpu_percent": (
            psutil.cpu_percent(interval=0.2)
        ),
        "cuda_available": (
            torch.cuda.is_available()
        ),
    }

    if torch.cuda.is_available():

        result.update({
            "gpu_name": torch.cuda.get_device_name(0),

            "gpu_allocated_mb": round(
                torch.cuda.memory_allocated()
                / 1024**2,
                2
            ),

            "gpu_reserved_mb": round(
                torch.cuda.memory_reserved()
                / 1024**2,
                2
            ),

            "gpu_peak_allocated_mb": round(
                torch.cuda.max_memory_allocated()
                / 1024**2,
                2
            ),
        })

    return result


def get_score(result):

    if isinstance(result, dict):

        return float(
            result["anomaly_score"]
        )

    return float(
        result.anomaly_score
    )


def upload_image(client, path, endpoint):

    start = time.perf_counter()

    with path.open("rb") as file:

        response = client.post(
            endpoint,
            files={
                "file": (
                    path.name,
                    file,
                    "application/octet-stream"
                )
            }
        )

    elapsed = time.perf_counter() - start

    response.raise_for_status()

    return response.json(), elapsed


def create_format_samples(path):

    samples = []

    with Image.open(path) as image:

        image = image.convert("RGB")

        for image_format, extension in [
            ("JPEG", "jpg"),
            ("PNG", "png"),
            ("WEBP", "webp"),
        ]:

            destination = (
                WORK / f"format_sample.{extension}"
            )

            image.save(
                destination,
                format=image_format
            )

            samples.append(
                (image_format, destination)
            )

    return samples


def main():

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    WORK.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 65)
    print("VERIVISION AI - SYSTEM INTEGRATION")
    print("=" * 65)

    report = {
        "system": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "cpu_cores": psutil.cpu_count(),
            "total_ram_gb": round(
                psutil.virtual_memory().total
                / 1024**3,
                2
            ),
        },
        "checks": {},
        "prediction_consistency": [],
        "format_tests": [],
        "error_tests": [],
        "performance": {},
        "resources": {},
        "artifact_integrity": {},
    }

    hashes_before = {
        str(path.relative_to(ROOT)):
            sha256_file(path)
        for path in ARTIFACTS
    }

    report["resources"]["before_loading"] = (
        resource_snapshot()
    )

    print("Loading existing trained model...")

    load_start = time.perf_counter()

    predictor = ImagePredictor()

    report["performance"]["model_loading_seconds"] = (
        round(
            time.perf_counter() - load_start,
            4
        )
    )

    report["resources"]["after_loading"] = (
        resource_snapshot()
    )

    if torch.cuda.is_available():

        torch.cuda.reset_peak_memory_stats()

    threshold = float(
        predictor.threshold
    )

    report["threshold"] = threshold

    manifest = pd.read_csv(
        ROOT / "data/splits/clean_test.csv"
    )

    authentic = manifest[
        manifest["label"] == 0
    ].sort_values(
        "image_path"
    ).head(5)

    synthetic = manifest[
        manifest["label"] == 1
    ].sort_values(
        "image_path"
    ).head(5)

    samples = pd.concat(
        [authentic, synthetic],
        ignore_index=True
    )

    assert len(samples) == 10

    app = create_app(
        predictor_factory=lambda: predictor,
        work_directory=WORK / "requests"
    )

    latencies = []

    with TestClient(app) as client:

        # Frontend availability

        for route in [
            "/app/",
            "/app/css/style.css",
            "/app/js/app.js",
            "/docs",
        ]:

            response = client.get(route)

            assert response.status_code == 200

        report["checks"]["frontend_available"] = True

        print("[PASS] Frontend and API documentation")


        # Backend health

        response = client.get(
            "/api/health"
        )

        response.raise_for_status()

        health = response.json()

        assert health["model_ready"] is True

        assert health["threshold"] == threshold

        report["checks"]["backend_healthy"] = True

        print("[PASS] Backend health")


        # Prediction consistency

        for index, row in samples.iterrows():

            path = ROOT / row["image_path"]

            direct_result = (
                predictor.predict_image(path)
            )

            direct_score = get_score(
                direct_result
            )

            api_result, elapsed = upload_image(
                client,
                path,
                "/api/predict"
            )

            api_score = float(
                api_result["anomaly_score"]
            )

            difference = abs(
                direct_score - api_score
            )

            consistent = math.isclose(
                direct_score,
                api_score,
                rel_tol=1e-5,
                abs_tol=1e-6
            )

            assert consistent

            assert api_result["threshold"] == threshold

            assert api_result["prediction_label"] == int(
                api_score > threshold
            )

            assert api_result["prediction_label"] == int(
                direct_score > threshold
            )

            latencies.append(elapsed)

            report["prediction_consistency"].append({
                "image": path.name,
                "ground_truth": int(row["label"]),
                "direct_score": direct_score,
                "api_score": api_score,
                "absolute_difference": difference,
                "prediction_label": (
                    api_result["prediction_label"]
                ),
                "consistent": consistent,
                "response_time_seconds": round(
                    elapsed,
                    4
                ),
            })

            print(
                f"[PASS] Sample {index + 1}/10 | "
                f"Difference: {difference:.8f} | "
                f"Time: {elapsed:.3f}s"
            )

        report["checks"]["prediction_consistency"] = True


        # Image format support

        sample_path = (
            ROOT / authentic.iloc[0]["image_path"]
        )

        for image_format, path in (
            create_format_samples(sample_path)
        ):

            result, elapsed = upload_image(
                client,
                path,
                "/api/predict"
            )

            assert result["image"]["format"] == image_format

            assert math.isfinite(
                result["anomaly_score"]
            )

            report["format_tests"].append({
                "format": image_format,
                "status": "passed",
                "anomaly_score": (
                    result["anomaly_score"]
                ),
                "response_time_seconds": round(
                    elapsed,
                    4
                ),
            })

            print(
                f"[PASS] {image_format} format"
            )

        report["checks"]["image_formats"] = True


        # Explainability integration

        explanation_path = (
            ROOT / synthetic.iloc[0]["image_path"]
        )

        explanation, elapsed = upload_image(
            client,
            explanation_path,
            "/api/explain"
        )

        decoded = base64.b64decode(
            explanation[
                "explanation_image_base64"
            ],
            validate=True
        )

        with Image.open(
            io.BytesIO(decoded)
        ) as dashboard:

            assert dashboard.format == "PNG"

            dashboard.verify()

        assert len(
            explanation["explanation"]["regions"]
        ) == 9

        assert explanation["threshold"] == threshold

        assert explanation["prediction_label"] == int(
            explanation["anomaly_score"] > threshold
        )

        direct_score = get_score(
            predictor.predict_image(
                explanation_path
            )
        )

        assert math.isclose(
            direct_score,
            explanation["anomaly_score"],
            rel_tol=1e-5,
            abs_tol=1e-6
        )

        report["checks"]["explainability"] = True

        report["performance"][
            "explanation_seconds"
        ] = round(elapsed, 4)

        print("[PASS] Explainability integration")


        # Invalid input handling

        invalid_cases = [
            (
                "empty_file",
                "empty.jpg",
                b"",
                400
            ),
            (
                "corrupted_image",
                "corrupted.png",
                b"invalid image",
                400
            ),
            (
                "unsupported_document",
                "document.pdf",
                b"%PDF-1.4 invalid document",
                400
            ),
            (
                "oversized_file",
                "large.jpg",
                b"x" * (10 * 1024**2 + 1),
                413
            ),
        ]

        for name, filename, content, expected in (
            invalid_cases
        ):

            response = client.post(
                "/api/predict",
                files={
                    "file": (
                        filename,
                        content,
                        "application/octet-stream"
                    )
                }
            )

            assert response.status_code == expected

            report["error_tests"].append({
                "case": name,
                "expected_status": expected,
                "actual_status": response.status_code,
                "passed": True,
            })

            print(
                f"[PASS] {name}: "
                f"{response.status_code}"
            )

        response = client.post(
            "/api/predict"
        )

        assert response.status_code == 422

        report["error_tests"].append({
            "case": "missing_file",
            "expected_status": 422,
            "actual_status": response.status_code,
            "passed": True,
        })

        report["checks"]["invalid_inputs"] = True


        # Private artifact protection

        response = client.get(
            "/app/artifacts/anomaly/"
            "isolation_forest.joblib"
        )

        assert response.status_code == 404

        report["checks"]["artifact_access_blocked"] = True

        print("[PASS] Private artifact access blocked")


        # Temporary upload cleanup

        request_directory = WORK / "requests"

        assert not any(
            request_directory.iterdir()
        )

        report["checks"]["temporary_cleanup"] = True

        print("[PASS] Temporary upload cleanup")


    # Performance statistics

    report["performance"].update({
        "sample_count": len(latencies),

        "mean_prediction_seconds": round(
            statistics.mean(latencies),
            4
        ),

        "median_prediction_seconds": round(
            statistics.median(latencies),
            4
        ),

        "minimum_prediction_seconds": round(
            min(latencies),
            4
        ),

        "maximum_prediction_seconds": round(
            max(latencies),
            4
        ),
    })

    report["resources"]["after_inference"] = (
        resource_snapshot()
    )


    # Verify model artifacts remain unchanged

    hashes_after = {
        str(path.relative_to(ROOT)):
            sha256_file(path)
        for path in ARTIFACTS
    }

    assert hashes_before == hashes_after

    report["artifact_integrity"] = {
        "before": hashes_before,
        "after": hashes_after,
        "unchanged": True,
    }

    report["checks"]["model_integrity"] = True

    print("[PASS] Frozen model artifact integrity")

    report["model_retrained"] = False

    report["all_checks_passed"] = all(
        report["checks"].values()
    )

    destination = (
        OUTPUT / "integration_summary.json"
    )

    destination.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    pd.DataFrame(
        report["prediction_consistency"]
    ).to_csv(
        OUTPUT / "prediction_consistency.csv",
        index=False
    )

    pd.DataFrame(
        report["format_tests"]
    ).to_csv(
        OUTPUT / "format_tests.csv",
        index=False
    )

    pd.DataFrame(
        report["error_tests"]
    ).to_csv(
        OUTPUT / "error_tests.csv",
        index=False
    )

    print("-" * 65)

    print(
        "Mean prediction time:",
        report["performance"][
            "mean_prediction_seconds"
        ],
        "seconds"
    )

    print(
        "Explanation time:",
        report["performance"][
            "explanation_seconds"
        ],
        "seconds"
    )

    print("SYSTEM INTEGRATION SUCCESSFUL")

    print("Report:", destination)

    print("=" * 65)


if __name__ == "__main__":

    main()