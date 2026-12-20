import hashlib
import json
import time
from pathlib import Path

import joblib
import numpy as np
import yaml

from PIL import Image

from src.features.semantic_extractor import (
    SemanticFeatureExtractor
)

from src.features.forensic_extractor import (
    ForensicFeatureExtractor
)


ROOT = Path(__file__).resolve().parents[2]


def load_yaml(path, section):

    with open(path, encoding="utf-8") as file:

        return yaml.safe_load(file)[section]


def load_json(path):

    with open(path, encoding="utf-8") as file:

        return json.load(file)


def file_hash(path):

    with open(path, "rb") as file:

        return hashlib.file_digest(
            file,
            "sha256"
        ).hexdigest()


def verify_checksum(path, expected):

    if file_hash(path) != expected:

        raise RuntimeError(
            f"Checksum mismatch: {path}"
        )


def validate_input_image(
    image_path,
    max_image_size_mb=10,
    max_image_pixels=40000000,
    minimum_dimension=32,
    supported_formats=("JPEG", "PNG", "WEBP")
):

    path = Path(image_path)

    if not path.is_file():

        raise FileNotFoundError(
            f"Image not found: {path}"
        )

    file_size = path.stat().st_size

    if file_size > max_image_size_mb * 1024**2:

        raise ValueError(
            "Image exceeds maximum file size"
        )

    try:

        with Image.open(path) as image:

            image_format = image.format

            width, height = image.size

            if image_format not in supported_formats:

                raise ValueError(
                    f"Unsupported format: {image_format}"
                )

            if min(width, height) < minimum_dimension:

                raise ValueError(
                    "Image dimensions are too small"
                )

            if width * height > max_image_pixels:

                raise ValueError(
                    "Image exceeds maximum pixel count"
                )

            if getattr(image, "n_frames", 1) > 1:

                raise ValueError(
                    "Animated images are not supported"
                )

            image.verify()

        with Image.open(path) as image:

            image.load()

    except OSError as error:

        raise ValueError(
            "Corrupted or unreadable image"
        ) from error

    return {
        "image_name": path.name,
        "format": image_format,
        "width": width,
        "height": height,
        "file_size_bytes": file_size
    }


class ImagePredictor:

    def __init__(self, device=None):

        self.config = load_yaml(
            ROOT / "configs/prediction.yaml",
            "prediction"
        )

        semantic_config = load_yaml(
            ROOT / "configs/semantic.yaml",
            "semantic"
        )

        forensic_config = load_yaml(
            ROOT / "configs/forensic.yaml",
            "forensic"
        )

        fusion_path = (
            ROOT / self.config["fusion_pipeline"]
        )

        anomaly_path = (
            ROOT / self.config["anomaly_model"]
        )

        threshold_path = (
            ROOT / self.config["threshold_file"]
        )

        threshold_information = load_json(
            threshold_path
        )

        # Ensure saved model artifacts match.

        verify_checksum(
            fusion_path,
            threshold_information[
                "fusion_pipeline_sha256"
            ]
        )

        verify_checksum(
            anomaly_path,
            threshold_information["model_sha256"]
        )

        print("[PASS] Model artifact integrity")

        # Load only our own locally trained artifacts.

        self.fusion = joblib.load(
            fusion_path
        )

        self.detector = joblib.load(
            anomaly_path
        )

        if (
            self.fusion.output_dim
            != self.detector.feature_dim
        ):

            raise RuntimeError(
                "Incompatible model dimensions"
            )

        if not np.isclose(
            self.detector.threshold,
            threshold_information["threshold"],
            rtol=0,
            atol=1e-12
        ):

            raise RuntimeError(
                "Detection threshold mismatch"
            )

        self.threshold = float(
            self.detector.threshold
        )

        # Verify feature extraction configuration.

        semantic_metadata = load_json(
            ROOT
            / "features_cache/semantic/metadata.json"
        )

        forensic_metadata = load_json(
            ROOT
            / "features_cache/forensic/metadata.json"
        )

        verify_checksum(
            ROOT / "src/features/semantic_extractor.py",
            semantic_metadata["extractor_sha256"]
        )

        verify_checksum(
            ROOT / "src/features/forensic_extractor.py",
            forensic_metadata["extractor_sha256"]
        )

        verify_checksum(
            ROOT / "src/preprocessing/image_processor.py",
            semantic_metadata["preprocessor_sha256"]
        )

        verify_checksum(
            ROOT / "src/preprocessing/image_processor.py",
            forensic_metadata["preprocessor_sha256"]
        )

        verify_checksum(
            ROOT / "configs/forensic.yaml",
            forensic_metadata["config_sha256"]
        )

        if semantic_config["model_name"] != (
            semantic_metadata["model_name"]
        ):

            raise RuntimeError(
                "Semantic model configuration mismatch"
            )

        if semantic_config["image_size"] != (
            semantic_metadata["image_size"]
        ):

            raise RuntimeError(
                "Semantic image size mismatch"
            )

        selected_device = (
            device or self.config["device"]
        )

        self.semantic_extractor = (
            SemanticFeatureExtractor(
                model_name=semantic_config["model_name"],
                device=selected_device,
                image_size=semantic_config["image_size"]
            )
        )

        # Check the pretrained model revision when recorded.

        expected_revision = semantic_metadata.get(
            "model_revision"
        )

        actual_revision = getattr(
            self.semantic_extractor.model.config,
            "_commit_hash",
            None
        )

        if (
            expected_revision is not None
            and expected_revision != actual_revision
        ):

            raise RuntimeError(
                "DINOv2 model revision mismatch"
            )

        self.forensic_extractor = (
            ForensicFeatureExtractor(
                patch_size=forensic_config["patch_size"]
            )
        )

        if (
            self.semantic_extractor.embedding_dim
            != self.fusion.semantic_dim
        ):

            raise RuntimeError(
                "Semantic dimension mismatch"
            )

        if (
            self.forensic_extractor.feature_dim
            != self.fusion.forensic_dim
        ):

            raise RuntimeError(
                "Forensic dimension mismatch"
            )

        print("[PASS] Feature extractor compatibility")
        print("[PASS] Prediction pipeline initialized")

    def extract_features(self, image_path):

        path = Path(image_path)

        metadata = validate_input_image(
            path,
            max_image_size_mb=(
                self.config["max_image_size_mb"]
            ),
            max_image_pixels=(
                self.config["max_image_pixels"]
            ),
            minimum_dimension=(
                self.config["minimum_dimension"]
            ),
            supported_formats=(
                self.config["supported_formats"]
            )
        )

        semantic = (
            self.semantic_extractor.extract_single(path)
        )

        forensic = (
            self.forensic_extractor.extract_single(path)
        )

        fused = self.fusion.transform(
            semantic,
            forensic
        )

        return {
            "metadata": metadata,
            "semantic": semantic,
            "forensic": forensic,
            "fused": fused
        }

    def predict_features(self, fused_features):

        scores = self.detector.anomaly_scores(
            fused_features
        )

        if len(scores) != 1:

            raise ValueError(
                "Expected features for one image"
            )

        score = float(scores[0])

        prediction = int(
            score > self.threshold
        )

        if prediction == 1:

            label = "Potentially AI-generated"

        else:

            label = "Likely authentic"

        return {
            "prediction": prediction,
            "label": label,
            "anomaly_score": score,
            "threshold": self.threshold,
            "score_minus_threshold": (
                score - self.threshold
            ),
            "is_anomalous": bool(prediction),
            "disclaimer": (
                "Anomaly-based prediction, not definitive "
                "proof of AI generation or authenticity."
            )
        }

    def predict_image(self, image_path):

        start_time = time.perf_counter()

        features = self.extract_features(
            image_path
        )

        result = self.predict_features(
            features["fused"]
        )

        return {
            **features["metadata"],
            **result,
            "semantic_dimensions": int(
                features["semantic"].size
            ),
            "forensic_dimensions": int(
                features["forensic"].size
            ),
            "fused_dimensions": int(
                features["fused"].shape[1]
            ),
            "device": str(
                self.semantic_extractor.device
            ),
            "processing_time_seconds": round(
                time.perf_counter() - start_time,
                4
            )
        }