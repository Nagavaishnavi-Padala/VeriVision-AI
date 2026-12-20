import math

import numpy as np

from sklearn.ensemble import IsolationForest


class AnomalyDetector:

    def __init__(
        self,
        n_estimators=200,
        max_samples=256,
        max_features=1.0,
        contamination="auto",
        random_state=42,
        n_jobs=-1
    ):

        self.model = IsolationForest(
            n_estimators=n_estimators,
            max_samples=max_samples,
            max_features=max_features,
            contamination=contamination,
            random_state=random_state,
            n_jobs=n_jobs
        )

        self.fitted = False
        self.threshold = None

    def validate_features(self, features):

        features = np.asarray(
            features,
            dtype=np.float32
        )

        if features.ndim == 1:

            features = features.reshape(1, -1)

        if features.ndim != 2:

            raise ValueError(
                "Features must be two-dimensional"
            )

        if len(features) == 0:

            raise ValueError(
                "Empty feature matrix"
            )

        if not np.isfinite(features).all():

            raise ValueError(
                "Non-finite feature values detected"
            )

        if self.fitted:

            if features.shape[1] != self.feature_dim:

                raise ValueError(
                    "Incorrect feature dimension"
                )

        return features

    def fit(self, train_features):

        self.fitted = False
        self.threshold = None

        train_features = self.validate_features(
            train_features
        )

        self.model.fit(
            train_features
        )

        self.feature_dim = train_features.shape[1]

        self.training_samples = len(
            train_features
        )

        self.fitted = True

        return self

    def anomaly_scores(self, features):

        if not self.fitted:

            raise RuntimeError(
                "Anomaly detector is not trained"
            )

        features = self.validate_features(
            features
        )

        # Higher values indicate greater anomaly.

        scores = -self.model.score_samples(
            features
        )

        if not np.isfinite(scores).all():

            raise RuntimeError(
                "Invalid anomaly scores"
            )

        return scores

    def calibrate(
        self,
        validation_features,
        target_false_positive_rate=0.05
    ):

        if not 0 < target_false_positive_rate < 1:

            raise ValueError(
                "Invalid false positive rate"
            )

        scores = self.anomaly_scores(
            validation_features
        )

        n = len(scores)

        rank = math.ceil(
            (n + 1)
            * (1 - target_false_positive_rate)
        )

        if rank > n:

            raise ValueError(
                "Insufficient calibration samples"
            )

        self.threshold = float(
            np.sort(scores)[rank - 1]
        )

        self.calibration_samples = n

        self.calibration_rank = rank

        self.target_false_positive_rate = (
            target_false_positive_rate
        )

        self.validation_false_positive_rate = float(
            np.mean(scores > self.threshold)
        )

        return self.threshold

    def predict(self, features):

        if self.threshold is None:

            raise RuntimeError(
                "Detection threshold is not calibrated"
            )

        scores = self.anomaly_scores(
            features
        )

        # 0 = likely authentic
        # 1 = anomalous / potentially AI-generated

        return (
            scores > self.threshold
        ).astype(np.int32)

    def model_information(self):

        if not self.fitted or self.threshold is None:

            raise RuntimeError(
                "Model training or calibration incomplete"
            )

        return {
            "algorithm": "Isolation Forest",
            "feature_dim": self.feature_dim,
            "training_samples": self.training_samples,
            "calibration_samples": (
                self.calibration_samples
            ),
            "n_estimators": len(
                self.model.estimators_
            ),
            "max_samples": int(
                self.model.max_samples_
            ),
            "threshold": self.threshold,
            "calibration_rank": self.calibration_rank,
            "target_false_positive_rate": (
                self.target_false_positive_rate
            ),
            "validation_false_positive_rate": (
                self.validation_false_positive_rate
            ),
            "score_direction": "higher_is_more_anomalous",
            "prediction_rule": "score > threshold"
        }