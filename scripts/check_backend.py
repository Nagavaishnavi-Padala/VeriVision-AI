import base64
import json

from pathlib import Path

import httpx
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

BASE_URL = "http://127.0.0.1:8000"


def main():

    print("=" * 60)
    print("VERIVISION AI - BACKEND VERIFICATION")
    print("=" * 60)

    validation = pd.read_csv(
        ROOT / "data/splits/clean_validation.csv"
    )

    testing = pd.read_csv(
        ROOT / "data/splits/clean_test.csv"
    )

    authentic = validation[
        validation["label"] == 0
    ].sort_values(
        "image_path"
    ).iloc[0]

    synthetic = testing[
        testing["label"] == 1
    ].sort_values(
        "image_path"
    ).iloc[0]

    summary = {
        "health": None,
        "predictions": [],
        "explanation": None,
        "invalid_image_status": None,
    }

    with httpx.Client(
        base_url=BASE_URL,
        timeout=180.0,
        trust_env=False
    ) as client:

        response = client.get(
            "/api/health"
        )

        response.raise_for_status()

        health = response.json()

        assert health["model_ready"] is True

        summary["health"] = health

        print("[PASS] Backend health")

        for name, row in [
            ("authentic", authentic),
            ("synthetic", synthetic),
        ]:

            path = ROOT / row["image_path"]

            with path.open("rb") as file:

                response = client.post(
                    "/api/predict",
                    files={
                        "file": (
                            path.name,
                            file,
                            "application/octet-stream"
                        )
                    }
                )

            response.raise_for_status()

            result = response.json()

            assert result[
                "prediction_label"
            ] == int(
                result["anomaly_score"]
                > result["threshold"]
            )

            assert result["threshold"] == (
                health["threshold"]
            )

            result["sample_type"] = name

            result["ground_truth_label"] = (
                int(row["label"])
            )

            summary["predictions"].append(
                result
            )

            print(
                f"[PASS] Prediction API - {name}"
            )

            print(
                f"Prediction: "
                f"{result['prediction']}"
            )

            print(
                f"Score: "
                f"{result['anomaly_score']:.8f}"
            )

        path = ROOT / synthetic["image_path"]

        with path.open("rb") as file:

            response = client.post(
                "/api/explain",
                files={
                    "file": (
                        path.name,
                        file,
                        "application/octet-stream"
                    )
                }
            )

        response.raise_for_status()

        explanation = response.json()

        encoded = explanation.pop(
            "explanation_image_base64"
        )

        decoded = base64.b64decode(
            encoded,
            validate=True
        )

        assert decoded.startswith(
            b"\x89PNG\r\n\x1a\n"
        )

        assert len(
            explanation[
                "explanation"
            ]["regions"]
        ) == 9

        summary["explanation"] = explanation

        print("[PASS] Explainability API")

        response = client.post(
            "/api/predict",
            files={
                "file": (
                    "invalid.jpg",
                    b"invalid image content",
                    "image/jpeg"
                )
            }
        )

        assert response.status_code == 400

        summary["invalid_image_status"] = (
            response.status_code
        )

        print("[PASS] Invalid image handling")

    output = (
        ROOT /
        "results/metrics/backend/backend_smoke_test.json"
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    output.write_text(
        json.dumps(
            summary,
            indent=4
        ),
        encoding="utf-8"
    )

    print("-" * 60)
    print("BACKEND VERIFICATION SUCCESSFUL")
    print(output)
    print("=" * 60)


if __name__ == "__main__":
    main()