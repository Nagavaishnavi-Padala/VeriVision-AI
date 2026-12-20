import json
import tempfile
import time

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from src.explainability.forensic_maps import (
    load_explanation_image,
    calculate_noise_residual,
    calculate_frequency_spectrum,
    calculate_patch_energy,
    grid_regions,
    mask_image_region,
)


class ImageExplainer:

    def __init__(
        self,
        predictor,
        config,
        work_directory
    ):

        self.predictor = predictor

        self.config = config["visualization"]

        self.work_directory = Path(
            work_directory
        )

        self.work_directory.mkdir(
            parents=True,
            exist_ok=True
        )

    def _score(self, path):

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

        if not np.isfinite(score):

            raise RuntimeError(
                "Invalid anomaly score"
            )

        return score

    def explain(
        self,
        image_path,
        output_directory,
        feature_analysis=None
    ):

        start = time.time()

        image_path = Path(image_path)

        output_directory = Path(
            output_directory
        )

        output_directory.mkdir(
            parents=True,
            exist_ok=True
        )

        threshold = float(
            self.predictor.threshold
        )

        original_score = self._score(
            image_path
        )

        image = load_explanation_image(
            image_path,
            self.config["max_image_side"]
        )

        width, height = image.size

        residual = calculate_noise_residual(
            image,
            self.config[
                "residual_blur_radius"
            ]
        )

        spectrum = calculate_frequency_spectrum(
            image
        )

        patch_energies, patch_heatmap = (
            calculate_patch_energy(
                residual,
                self.config[
                    "patch_grid_size"
                ]
            )
        )

        occlusion_grid = self.config[
            "occlusion_grid_size"
        ]

        sensitivity = np.zeros(
            (height, width),
            dtype=np.float32
        )

        regions = []

        with tempfile.TemporaryDirectory(
            dir=self.work_directory
        ) as temporary:

            temporary = Path(temporary)

            reference_path = (
                temporary / "reference.png"
            )

            image.save(reference_path)

            reference_score = self._score(
                reference_path
            )

            for region in grid_regions(
                width,
                height,
                occlusion_grid
            ):

                masked = mask_image_region(
                    image,
                    region
                )

                masked_path = (
                    temporary / "masked.png"
                )

                masked.save(masked_path)

                masked_score = self._score(
                    masked_path
                )

                score_change = (
                    reference_score - masked_score
                )

                region["masked_score"] = (
                    masked_score
                )

                region["score_change"] = (
                    score_change
                )

                x1 = region["x1"]
                x2 = region["x2"]
                y1 = region["y1"]
                y2 = region["y2"]

                sensitivity[y1:y2, x1:x2] = (
                    score_change
                )

                regions.append(region)

        report = {
            "image_name": image_path.name,
            "prediction": (
                "Potentially AI-generated"
                if original_score > threshold
                else "Likely authentic"
            ),
            "anomaly_score": original_score,
            "threshold": threshold,
            "reference_score": reference_score,
            "reference_width": width,
            "reference_height": height,
            "reference_format": "PNG",
            "occlusion_grid_size": occlusion_grid,
            "patch_grid_size": self.config[
                "patch_grid_size"
            ],
            "noise_residual_rms": float(
                np.sqrt(
                    np.mean(
                        np.square(residual)
                    )
                )
            ),
            "patch_energy": patch_energies.tolist(),
            "regions": regions,
            "feature_analysis": feature_analysis,
            "model_retrained": False,
            "interpretation": (
                "Diagnostic visualizations and "
                "perturbation sensitivity, not "
                "proof of synthetic origin or "
                "pixel-level manipulation."
            ),
        }

        self._render(
            image,
            residual,
            spectrum,
            patch_heatmap,
            sensitivity,
            report,
            output_directory /
            "explanation.png"
        )

        report["processing_time_seconds"] = round(
            time.time() - start,
            3
        )

        (
            output_directory /
            "explanation.json"
        ).write_text(
            json.dumps(
                report,
                indent=4
            ),
            encoding="utf-8"
        )

        return report

    def _render(
        self,
        image,
        residual,
        spectrum,
        patch_heatmap,
        sensitivity,
        report,
        destination
    ):

        fig, axes = plt.subplots(
            2,
            3,
            figsize=(17, 11)
        )

        fig.suptitle(
            "VeriVision AI - Image Explanation",
            fontsize=20,
            fontweight="bold"
        )

        # Panel 1: Reference image

        axes[0, 0].imshow(image)

        axes[0, 0].set_title(
            "Analysis Reference Image"
        )

        # Panel 2: Noise residual magnitude

        noise_plot = axes[0, 1].imshow(
            np.abs(residual),
            cmap="gray"
        )

        axes[0, 1].set_title(
            "Noise Residual Magnitude"
        )

        fig.colorbar(
            noise_plot,
            ax=axes[0, 1],
            fraction=0.046
        )

        # Panel 3: Frequency spectrum

        frequency_plot = axes[0, 2].imshow(
            spectrum,
            cmap="magma"
        )

        axes[0, 2].set_title(
            "Log FFT Magnitude Spectrum"
        )

        fig.colorbar(
            frequency_plot,
            ax=axes[0, 2],
            fraction=0.046
        )

        # Panel 4: Patch energy

        energy_plot = axes[1, 0].imshow(
            patch_heatmap,
            cmap="inferno"
        )

        axes[1, 0].set_title(
            "Patch-Level Residual Energy"
        )

        fig.colorbar(
            energy_plot,
            ax=axes[1, 0],
            fraction=0.046
        )

        # Panel 5: Occlusion sensitivity

        limit = max(
            float(
                np.abs(sensitivity).max()
            ),
            1e-8
        )

        axes[1, 1].imshow(image)

        sensitivity_plot = axes[1, 1].imshow(
            sensitivity,
            cmap="coolwarm",
            vmin=-limit,
            vmax=limit,
            alpha=0.6
        )

        axes[1, 1].set_title(
            "Occlusion Score Sensitivity"
        )

        fig.colorbar(
            sensitivity_plot,
            ax=axes[1, 1],
            fraction=0.046,
            label="Reference - masked score"
        )

        # Panel 6: Feature group analysis

        analysis = report["feature_analysis"]

        if analysis is not None:

            axes[1, 2].barh(
                ["Semantic", "Forensic"],
                [
                    analysis[
                        "semantic_score_change"
                    ],
                    analysis[
                        "forensic_score_change"
                    ],
                ],
                color=[
                    "#2563EB",
                    "#14B8A6"
                ]
            )

            axes[1, 2].axvline(
                0,
                color="black",
                linewidth=1
            )

            axes[1, 2].set_xlabel(
                "Full score - replacement score"
            )

            axes[1, 2].set_title(
                "Feature Group Sensitivity"
            )

        else:

            axes[1, 2].bar(
                [
                    "Original",
                    "Reference"
                ],
                [
                    report["anomaly_score"],
                    report["reference_score"],
                ],
                color=[
                    "#2563EB",
                    "#14B8A6"
                ]
            )

            axes[1, 2].axhline(
                report["threshold"],
                color="#DC2626",
                linestyle="--",
                label="Threshold"
            )

            axes[1, 2].set_title(
                "Prediction Scores"
            )

            axes[1, 2].legend()

        for ax in axes.flatten()[:5]:

            ax.set_xticks([])
            ax.set_yticks([])

        fig.text(
            0.5,
            0.045,
            (
                f"Original anomaly score: "
                f"{report['anomaly_score']:.6f}"
                f" | Threshold: "
                f"{report['threshold']:.6f}"
                f" | {report['prediction']}"
            ),
            ha="center",
            fontsize=12
        )

        fig.text(
            0.5,
            0.015,
            (
                "Diagnostic maps and score sensitivity "
                "do not establish AI-generated origin "
                "or manipulated regions."
            ),
            ha="center",
            fontsize=10,
            color="#555555"
        )

        plt.tight_layout(
            rect=[0, 0.08, 1, 0.95]
        )

        plt.savefig(
            destination,
            dpi=self.config["figure_dpi"],
            bbox_inches="tight"
        )

        plt.close(fig)