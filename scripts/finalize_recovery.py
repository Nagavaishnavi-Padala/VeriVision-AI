
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.models.image_predictor import file_hash

from scripts.recover_detection_sensitivity import (
    protected_hashes
)


ROOT = Path(__file__).resolve().parents[1]

METRICS = ROOT / "results/metrics/recovery_v2"

FIGURES = ROOT / "results/figures/recovery_v2"

ARTIFACTS = ROOT / "artifacts/recovery_v2"

PRIMARY = "expanded_original__late_fusion"

CONTROL = "expanded_original__semantic_only"

POLICY = "original_validation"


def freeze_candidate(summary, comparison):

    candidates = {}

    for role, name in [
        ("primary", PRIMARY),
        ("semantic_control", CONTROL)
    ]:

        path = ARTIFACTS / f"{name}.joblib"

        digest = file_hash(path)

        assert digest == summary[
            "recovery_candidate_checksums"
        ][path.name]

        model = joblib.load(path)

        threshold = float(
            model["thresholds"][POLICY]
        )

        diagnostic = comparison.loc[
            comparison["model"].eq(name)
            & comparison["calibration"].eq(POLICY)
            & comparison["dataset"].eq("Diagnostic")
        ]

        assert len(diagnostic) == 1

        assert np.isclose(
            threshold,
            diagnostic.iloc[0]["threshold"]
        )

        candidates[role] = {
            "model": name,
            "artifact": path.relative_to(ROOT).as_posix(),
            "sha256": digest,
            "calibration": POLICY,
            "threshold": threshold,
            "training_images": model["training_images"]
        }

    source_paths = [
        "scripts/recover_detection_sensitivity.py",
        "src/models/image_predictor.py",
        "src/features/semantic_extractor.py",
        "src/features/forensic_extractor.py",
        "src/preprocessing/image_processor.py"
    ]

    selection = {
        "module": "21 Part 2",
        "status": "frozen_for_independent_validation",
        "selection_basis": "development_results",
        "primary_candidate": PRIMARY,
        "candidates": candidates,
        "baseline_checksums": protected_hashes(),
        "source_checksums": {
            name: file_hash(ROOT / name)
            for name in source_paths
        },
        "authentic_only_training": True,
        "authentic_only_calibration": True,
        "development_labels_informed_selection": True,
        "independent_validation_completed": False,
        "approved_for_deployment": False
    }

    with open(
        METRICS / "frozen_candidate.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(selection, file, indent=4)

    return selection


def create_dashboard(comparison):

    previous = pd.read_csv(
        ROOT
        / "results/metrics/optimization_evaluation"
        / "evaluation_comparison.csv"
    )

    datasets = [
        ("Diagnostic", "original", "Diagnostic"),
        ("COCO_Synthbuster", "original", "Synthbuster"),
        ("COCO_Synthbuster", "jpeg_95", "JPEG 95"),
        ("Tiny_GenImage", "original", "Tiny-GenImage")
    ]

    models = [
        ("Original Fusion", "original_fusion", "#64748b"),
        ("Semantic Only", CONTROL, "#2563eb"),
        ("Late Fusion", PRIMARY, "#14b8a6")
    ]

    metrics = [
        ("balanced_accuracy", "Balanced Accuracy"),
        ("recall", "AI Detection Recall"),
        ("false_positive_rate", "False Positive Rate")
    ]

    fig, axes = plt.subplots(
        1, 3,
        figsize=(19, 7)
    )

    fig.patch.set_facecolor("#f8fafc")

    x = np.arange(len(datasets))

    width = 0.24

    for ax, (metric, title) in zip(axes, metrics):

        for index, (label, name, color) in enumerate(models):

            values = []

            for dataset, condition, _ in datasets:

                if name == "original_fusion":

                    row = previous.loc[
                        previous["model"].eq(name)
                        & previous["dataset"].eq(dataset)
                        & previous["condition"].eq(condition)
                    ]

                else:

                    row = comparison.loc[
                        comparison["model"].eq(name)
                        & comparison["calibration"].eq(POLICY)
                        & comparison["dataset"].eq(dataset)
                        & comparison["condition"].eq(condition)
                    ]

                assert len(row) == 1

                values.append(
                    float(row.iloc[0][metric]) * 100
                )

            bars = ax.bar(
                x + (index - 1) * width,
                values,
                width=width,
                label=label,
                color=color
            )

            ax.bar_label(
                bars,
                fmt="%.1f",
                fontsize=8,
                padding=3
            )

        ax.set_title(
            title,
            fontsize=13,
            fontweight="bold"
        )

        ax.set_xticks(
            x,
            [item[2] for item in datasets],
            rotation=20
        )

        ax.set_ylim(0, 105)

        ax.set_ylabel("Percentage (%)")

        ax.grid(
            axis="y",
            alpha=0.2
        )

        ax.set_axisbelow(True)

    fig.suptitle(
        "VeriVision AI - Detection Sensitivity Recovery",
        fontsize=21,
        fontweight="bold"
    )

    handles, labels = axes[0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.91),
        ncol=3
    )

    fig.text(
        0.5,
        0.02,
        "Development evaluation only. "
        "Independent validation is pending.",
        ha="center",
        fontsize=11
    )

    plt.tight_layout(
        rect=[0, 0.06, 1, 0.85]
    )

    FIGURES.mkdir(
        parents=True,
        exist_ok=True
    )

    output = FIGURES / "recovery_dashboard.png"

    fig.savefig(
        output,
        dpi=220,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"[PASS] Dashboard saved: {output}")


def main():

    with open(
        METRICS / "recovery_summary.json",
        encoding="utf-8"
    ) as file:

        summary = json.load(file)

    comparison = pd.read_csv(
        METRICS / "recovery_comparison.csv"
    )

    assert summary["module17_reproduced"]

    assert summary["trained_candidates"] == 12

    assert len(comparison) == 96

    assert (
        protected_hashes()
        == summary["protected_artifact_checksums"]
    )

    selection = freeze_candidate(
        summary,
        comparison
    )

    create_dashboard(comparison)

    print("\nSELECTED EXPERIMENTAL CANDIDATE")

    print(json.dumps(
        selection["candidates"]["primary"],
        indent=4
    ))

    print("\n[PASS] Existing model artifacts preserved")

    print("[PASS] Independent validation candidate frozen")

    print("RECOVERY FINALIZATION SUCCESSFUL")


if __name__ == "__main__":
    main()
