
import math
import time
from pathlib import Path

import joblib

from scripts.compare_alternative_detectors import (
    transform,
    anomaly_scores,
)


ROOT = Path(__file__).resolve().parents[1]

MODEL_DIRECTORY = (
    ROOT / "artifacts/alternative_detectors_v2"
)

BASELINE = "original_fusion"

ALGORITHMS = {
    "isolation_forest": "Isolation Forest",
    "one_class_svm": "One-Class SVM",
    "knn": "KNN",
    "mahalanobis": "Mahalanobis",
}

GROUPS = {
    "semantic": "Semantic",
    "forensic": "Forensic",
    "fusion": "Fusion",
}

MODEL_NAMES = {
    BASELINE: "Original Isolation Forest Fusion"
}

for algorithm, algorithm_name in ALGORITHMS.items():
    for group, group_name in GROUPS.items():

        MODEL_NAMES[f"{algorithm}__{group}"] = (
            f"{algorithm_name} - {group_name}"
        )


DISCLAIMER = (
    "Experimental research assessment only. "
    "An anomaly score is not a probability of AI generation. "
    "Images below the threshold may still be AI-generated. "
    "None of the evaluated models detected the AI-generated "
    "images in the final small pilot dataset. "
    "Manual verification is required."
)


class ExperimentalService:

    def __init__(self, predictor):

        self.predictor = predictor
        self.loaded_models = {}

    def available_models(self):

        models = []

        for model_id, name in MODEL_NAMES.items():

            available = (
                model_id == BASELINE
                or (
                    MODEL_DIRECTORY
                    / f"{model_id}.joblib"
                ).is_file()
            )

            models.append({
                "id": model_id,
                "name": name,
                "available": available,
                "experimental": model_id != BASELINE,
                "supports_explanation": (
                    model_id == BASELINE
                ),
                "approved_for_deployment": False,
            })

        return models

    def get_model(self, model_id):

        if model_id not in MODEL_NAMES:
            raise ValueError("Unknown model")

        if model_id == BASELINE:
            raise ValueError("Use baseline service")

        path = MODEL_DIRECTORY / f"{model_id}.joblib"

        if not path.is_file():
            raise FileNotFoundError(
                "Experimental model unavailable"
            )

        if model_id not in self.loaded_models:

            # Load only the requested model.
            # Retain one experimental model in memory.

            self.loaded_models.clear()

            self.loaded_models[model_id] = (
                joblib.load(path)
            )

        return self.loaded_models[model_id]

    def predict(self, path, metadata, model_id):

        start = time.perf_counter()

        artifact = self.get_model(model_id)

        extracted = self.predictor.extract_features(
            path
        )

        features = transform(
            artifact["processor"],
            extracted["semantic"].reshape(1, -1),
            extracted["forensic"].reshape(1, -1),
        )

        scores = anomaly_scores(
            artifact["model"],
            artifact["algorithm"],
            features,
        )

        score = float(scores[0])

        threshold = float(
            artifact["threshold"]
        )

        if not (
            math.isfinite(score)
            and math.isfinite(threshold)
        ):
            raise RuntimeError(
                "Invalid experimental model score"
            )

        label = int(score > threshold)

        return {
            "model_id": model_id,
            "model_name": MODEL_NAMES[model_id],
            "experimental": True,
            "approved_for_deployment": False,
            "prediction_label": label,
            "prediction": (
                "Anomaly detected"
                if label == 1
                else "No anomaly detected"
            ),
            "anomaly_score": score,
            "threshold": threshold,
            "threshold_margin": score - threshold,
            "image": metadata,
            "processing_time_seconds": round(
                time.perf_counter() - start, 4
            ),
            "disclaimer": DISCLAIMER,
        }
