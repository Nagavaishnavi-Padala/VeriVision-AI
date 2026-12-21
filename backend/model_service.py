import base64
import math
import time

from pathlib import Path

from src.explainability.image_explainer import (
    ImageExplainer
)


DISCLAIMER = (
    "Anomaly-based assessment only. "
    "This result is not definitive proof of "
    "AI generation or image authenticity."
)


class ModelService:

    def __init__(
        self,
        predictor,
        explanation_config,
        work_directory
    ):

        self.predictor = predictor

        self.explanation_config = (
            explanation_config
        )

        self.work_directory = Path(
            work_directory
        )

    @property
    def threshold(self):

        return float(
            self.predictor.threshold
        )

    def predict(self, path, metadata):

        start = time.perf_counter()

        result = self.predictor.predict_image(
            path
        )

        if isinstance(result, dict):

            score = float(
                result["anomaly_score"]
            )

        else:

            score = float(
                result.anomaly_score
            )

        if not math.isfinite(score):

            raise RuntimeError(
                "Invalid model score"
            )

        threshold = self.threshold

        label = int(score > threshold)

        return {
            "prediction_label": label,
            "prediction": (
                "Potentially AI-generated"
                if label == 1
                else "Likely authentic"
            ),
            "anomaly_score": score,
            "threshold": threshold,
            "threshold_margin": (
                score - threshold
            ),
            "image": metadata,
            "processing_time_seconds": round(
                time.perf_counter() - start,
                4
            ),
            "disclaimer": DISCLAIMER,
        }

    def explain(
        self,
        path,
        metadata,
        output_directory
    ):

        explainer = ImageExplainer(
            self.predictor,
            self.explanation_config,
            self.work_directory
        )

        report = explainer.explain(
            path,
            output_directory,
            feature_analysis=None
        )

        dashboard = (
            Path(output_directory)
            / "explanation.png"
        )

        encoded_image = base64.b64encode(
            dashboard.read_bytes()
        ).decode("ascii")

        score = float(
            report["anomaly_score"]
        )

        threshold = self.threshold

        label = int(score > threshold)

        report["image_name"] = (
            metadata["filename"]
        )

        return {
            "prediction_label": label,
            "prediction": (
                "Potentially AI-generated"
                if label == 1
                else "Likely authentic"
            ),
            "anomaly_score": score,
            "threshold": threshold,
            "threshold_margin": (
                score - threshold
            ),
            "image": metadata,
            "explanation": report,
            "explanation_image_base64": (
                encoded_image
            ),
            "explanation_image_media_type": (
                "image/png"
            ),
            "processing_time_seconds": (
                report["processing_time_seconds"]
            ),
            "disclaimer": DISCLAIMER,
        }