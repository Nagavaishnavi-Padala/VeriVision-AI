import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


class FeatureFusion:

    def __init__(
        self,
        semantic_dim=384,
        forensic_dim=72,
        pca_variance=0.95,
        balance_feature_groups=True,
        random_seed=42
    ):

        self.semantic_dim = semantic_dim
        self.forensic_dim = forensic_dim
        self.combined_dim = semantic_dim + forensic_dim

        self.pca_variance = pca_variance
        self.balance_feature_groups = balance_feature_groups

        self.semantic_scaler = StandardScaler()
        self.forensic_scaler = StandardScaler()

        self.pca = PCA(
            n_components=pca_variance,
            svd_solver="full",
            random_state=random_seed
        )

        self.fitted = False

        if balance_feature_groups:

            self.semantic_weight = (
                1.0 / np.sqrt(semantic_dim)
            )

            self.forensic_weight = (
                1.0 / np.sqrt(forensic_dim)
            )

        else:

            self.semantic_weight = 1.0
            self.forensic_weight = 1.0

    def validate_inputs(self, semantic, forensic):

        semantic = np.asarray(
            semantic,
            dtype=np.float64
        )

        forensic = np.asarray(
            forensic,
            dtype=np.float64
        )

        if semantic.ndim == 1:
            semantic = semantic.reshape(1, -1)

        if forensic.ndim == 1:
            forensic = forensic.reshape(1, -1)

        if semantic.ndim != 2 or forensic.ndim != 2:

            raise ValueError(
                "Features must be two-dimensional"
            )

        if semantic.shape[0] != forensic.shape[0]:

            raise ValueError(
                "Semantic and forensic image counts differ"
            )

        if semantic.shape[1] != self.semantic_dim:

            raise ValueError(
                "Invalid semantic feature dimension"
            )

        if forensic.shape[1] != self.forensic_dim:

            raise ValueError(
                "Invalid forensic feature dimension"
            )

        if (
            not np.isfinite(semantic).all()
            or not np.isfinite(forensic).all()
        ):

            raise ValueError(
                "Non-finite feature values detected"
            )

        return semantic, forensic

    def _combine(self, semantic, forensic):

        semantic_scaled = (
            self.semantic_scaler.transform(semantic)
            * self.semantic_weight
        )

        forensic_scaled = (
            self.forensic_scaler.transform(forensic)
            * self.forensic_weight
        )

        return np.concatenate(
            [semantic_scaled, forensic_scaled],
            axis=1
        )

    def fit(self, semantic_train, forensic_train):

        semantic_train, forensic_train = (
            self.validate_inputs(
                semantic_train,
                forensic_train
            )
        )

        self.semantic_scaler.fit(
            semantic_train
        )

        self.forensic_scaler.fit(
            forensic_train
        )

        combined = self._combine(
            semantic_train,
            forensic_train
        )

        self.pca.fit(combined)

        self.training_samples = len(combined)

        self.output_dim = int(
            self.pca.n_components_
        )

        self.fitted = True

        return self

    def transform_before_pca(
        self,
        semantic,
        forensic
    ):

        if not self.fitted:

            raise RuntimeError(
                "Feature fusion pipeline is not fitted"
            )

        semantic, forensic = (
            self.validate_inputs(
                semantic,
                forensic
            )
        )

        return self._combine(
            semantic,
            forensic
        )

    def transform(self, semantic, forensic):

        combined = self.transform_before_pca(
            semantic,
            forensic
        )

        reduced = self.pca.transform(
            combined
        )

        if not np.isfinite(reduced).all():

            raise RuntimeError(
                "Invalid PCA feature values"
            )

        return reduced.astype(
            np.float32
        )

    def model_information(self):

        if not self.fitted:

            raise RuntimeError(
                "Feature fusion pipeline is not fitted"
            )

        return {
            "semantic_dim": self.semantic_dim,
            "forensic_dim": self.forensic_dim,
            "combined_dim": self.combined_dim,
            "reduced_dim": self.output_dim,
            "training_samples": self.training_samples,
            "semantic_weight": float(
                self.semantic_weight
            ),
            "forensic_weight": float(
                self.forensic_weight
            ),
            "group_balancing": (
                self.balance_feature_groups
            ),
            "target_variance": self.pca_variance,
            "retained_variance": float(
                self.pca.explained_variance_ratio_.sum()
            ),
            "dimension_reduction_percent": (
                100.0 * (
                    1.0 - self.output_dim
                    / self.combined_dim
                )
            )
        }