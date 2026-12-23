import math

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest


def calibrated_threshold(scores, alpha=0.05):

    scores = np.asarray(
        scores,
        dtype=np.float64
    ).reshape(-1)

    if len(scores) == 0:

        raise ValueError("Empty calibration scores")

    if not np.isfinite(scores).all():

        raise ValueError("Invalid calibration scores")

    if not 0 < alpha < 1:

        raise ValueError("Invalid false positive rate")

    ordered = np.sort(scores)

    rank = min(
        len(ordered),
        math.ceil(
            (len(ordered) + 1) * (1 - alpha)
        )
    )

    return float(ordered[rank - 1])


class OptimizedDetector:

    def __init__(self, weights, config):

        self.weights = np.asarray(
            weights,
            dtype=np.float64
        )

        self.active = self.weights > 0

        self.config = dict(config)

        self.input_dim = len(self.weights)

        if not self.active.any():

            raise ValueError("No active features")

        self.scaler = StandardScaler()

        self.pca = PCA(
            n_components=config["pca_variance"],
            svd_solver="full"
        )

        self.detector = IsolationForest(

            n_estimators=config["n_estimators"],

            max_samples=config["max_samples"],

            contamination="auto",

            random_state=config["random_seed"],

            n_jobs=config["n_jobs"]
        )

        self.threshold = None

        self.parent_threshold = None

    def validate_features(self, features):

        features = np.asarray(
            features,
            dtype=np.float32
        )

        if features.ndim == 1:

            features = features.reshape(1, -1)

        if (
            features.ndim != 2
            or features.shape[1] != self.input_dim
        ):

            raise ValueError(
                "Unexpected feature dimensions"
            )

        if not np.isfinite(features).all():

            raise ValueError("Invalid feature values")

        return features

    def fit(self, features):

        features = self.validate_features(features)

        selected = features[:, self.active]

        normalized = self.scaler.fit_transform(
            selected
        )

        weighted = (
            normalized *
            self.weights[self.active]
        ).astype(np.float32)

        reduced = self.pca.fit_transform(weighted)

        self.detector.fit(reduced)

        self.training_samples = len(features)

        self.feature_dim = reduced.shape[1]

        return self

    def transform(self, features):

        features = self.validate_features(features)

        normalized = self.scaler.transform(
            features[:, self.active]
        )

        weighted = (
            normalized *
            self.weights[self.active]
        ).astype(np.float32)

        return self.pca.transform(weighted)

    def anomaly_scores(self, features):

        transformed = self.transform(features)

        return -self.detector.score_samples(
            transformed
        )

    def calibrate(self, scores, parent_ids):

        alpha = self.config[
            "target_false_positive_rate"
        ]

        self.threshold = calibrated_threshold(
            scores,
            alpha
        )

        parent_scores = pd.DataFrame({

            "parent_id": parent_ids,

            "score": scores

        }).groupby("parent_id")["score"].max()

        self.parent_threshold = calibrated_threshold(
            parent_scores.to_numpy(),
            alpha
        )

        return self.threshold

    def predict(self, features, policy="image"):

        if policy == "image":

            threshold = self.threshold

        elif policy == "parent":

            threshold = self.parent_threshold

        else:

            raise ValueError("Unknown threshold policy")

        if threshold is None:

            raise RuntimeError(
                "Model threshold is not calibrated"
            )

        return (
            self.anomaly_scores(features) > threshold
        ).astype(np.int64)