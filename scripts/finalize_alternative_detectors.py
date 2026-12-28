
import hashlib
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.compare_alternative_detectors import (
    transform,
    anomaly_scores,
    calculate_metrics,
    protected_hashes,
)

ROOT = Path(__file__).resolve().parents[1]

PRIVATE = ROOT / "artifacts/independent_validation_v2"
MODELS = ROOT / "artifacts/alternative_detectors_v2"

METRICS = ROOT / "results/metrics/alternative_detectors_v2"
FIGURES = ROOT / "results/figures/alternative_detectors_v2"

PREVIOUS = ROOT / "results/metrics/independent_validation_v2"


def main():
    print("=" * 65)
    print("VERIVISION AI - FINAL ALTERNATIVE MODEL EVALUATION")
    print("=" * 65)

    before = protected_hashes()

    model_paths = sorted(MODELS.glob("*.joblib"))
    assert len(model_paths) == 12

    model_hashes = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in model_paths
    }

    manifest_path = PRIVATE / "independent_manifest.csv"

    manifest = pd.read_csv(manifest_path)

    semantic = np.load(
        PRIVATE / "semantic_features.npy"
    )

    forensic = np.load(
        PRIVATE / "forensic_features.npy"
    )

    previous_summary = json.loads(
        (PREVIOUS / "independent_summary.json")
        .read_text(encoding="utf-8")
    )

    assert hashlib.sha256(
        manifest_path.read_bytes()
    ).hexdigest() == previous_summary["manifest_sha256"]

    assert semantic.shape == (len(manifest), 384)
    assert forensic.shape == (len(manifest), 72)

    assert np.isfinite(semantic).all()
    assert np.isfinite(forensic).all()

    assert len(manifest) == 28
    assert manifest["parent_id"].nunique() == 14

    labels = manifest["label"].to_numpy()

    results = []

    for path in model_paths:
        artifact = joblib.load(path)

        features = transform(
            artifact["processor"],
            semantic,
            forensic,
        )

        scores = anomaly_scores(
            artifact["model"],
            artifact["algorithm"],
            features,
        )

        threshold = artifact["threshold"]

        for condition in ["original", "whatsapp"]:
            mask = manifest["condition"].eq(
                condition
            ).to_numpy()

            metrics = calculate_metrics(
                labels[mask],
                scores[mask],
                threshold,
            )

            results.append({
                "model": path.stem,
                "condition": condition,
                "threshold": threshold,
                **metrics,
            })

        print(f"[PASS] Evaluated {path.stem}")

    df = pd.DataFrame(results)

    df.to_csv(
        METRICS / "pilot_comparison.csv",
        index=False,
    )

    old = pd.read_csv(
        PREVIOUS / "independent_comparison.csv"
    )

    columns = [
        "model",
        "condition",
        "accuracy",
        "balanced_accuracy",
        "recall",
        "false_positive_rate",
        "roc_auc",
    ]

    combined = pd.concat(
        [old[columns], df[columns]],
        ignore_index=True,
    )

    combined.to_csv(
        METRICS / "final_pilot_comparison.csv",
        index=False,
    )

    ranking = combined.groupby("model").agg(
        mean_balanced_accuracy=(
            "balanced_accuracy", "mean"
        ),
        mean_recall=("recall", "mean"),
        mean_fpr=("false_positive_rate", "mean"),
        mean_auc=("roc_auc", "mean"),
        minimum_recall=("recall", "min"),
        maximum_fpr=("false_positive_rate", "max"),
    ).reset_index()

    ranking = ranking.sort_values(
        ["mean_balanced_accuracy", "mean_auc"],
        ascending=False,
    )

    ranking.to_csv(
        METRICS / "final_pilot_ranking.csv",
        index=False,
    )

    eligible = ranking[
        (ranking["minimum_recall"] >= 0.70)
        & (ranking["maximum_fpr"] <= 0.10)
    ]

    assert before == protected_hashes()

    assert model_hashes == {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in model_paths
    }

    summary = {
        "module": "21 Part 4",
        "alternative_models": len(model_paths),
        "total_models_compared": int(
            combined["model"].nunique()
        ),
        "pilot_images": len(manifest),
        "independent_source_images": 14,
        "authentic_pairs": 10,
        "synthetic_pairs": 4,
        "evaluation_type": "development_comparison",
        "pilot_reused": True,
        "model_retrained": False,
        "threshold_retuned": False,
        "best_pilot_model": ranking.iloc[0]["model"],
        "models_meeting_targets": eligible[
            "model"
        ].tolist(),
        "protected_artifacts_unchanged": True,
        "fresh_independent_validation": False,
        "approved_for_deployment": False,
    }

    (METRICS / "final_assessment.json").write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8",
    )

    fig, axes = plt.subplots(
        2, 2, figsize=(17, 12)
    )

    charts = [
        ("mean_balanced_accuracy", "Balanced Accuracy"),
        ("mean_recall", "AI Detection Recall"),
        ("mean_fpr", "False Positive Rate"),
        ("mean_auc", "ROC-AUC"),
    ]

    for ax, (column, title) in zip(
        axes.flat, charts
    ):
        ax.barh(
            ranking["model"],
            ranking[column] * 100,
            color="#2563eb",
        )

        ax.invert_yaxis()
        ax.set_xlim(0, 105)
        ax.set_xlabel("Percentage")
        ax.set_title(title)
        ax.tick_params(axis="y", labelsize=8)
        ax.grid(axis="x", alpha=0.25)

        if column == "mean_recall":
            ax.axvline(
                70, color="red", linestyle="--"
            )

        if column == "mean_fpr":
            ax.axvline(
                10, color="red", linestyle="--"
            )

    fig.suptitle(
        "VeriVision AI - Final Pilot Model Comparison\n"
        "Reused Development Dataset",
        fontsize=16,
        fontweight="bold",
    )

    fig.tight_layout()

    fig.savefig(
        FIGURES / "final_pilot_dashboard.png",
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(fig)

    documentation = f"""# Alternative Anomaly Detection

## Module 21 Part 4

Four anomaly detection algorithms were compared:

- Isolation Forest
- One-Class SVM
- K-Nearest Neighbors
- Regularized Mahalanobis Distance

Each algorithm was evaluated using semantic,
forensic and fused features.

## Training and Calibration

- Authentic original training images: 4300
- Authentic original calibration images: 700
- COCO/Synthbuster benchmark images: 2000
- Alternative models: 12
- Synthetic training images: 0

## Development Benchmark

KNN semantic achieved:

- Balanced accuracy: 60.60%
- AI recall: 22.70%
- False positive rate: 1.50%
- ROC-AUC: 90.47%

None of the alternative models met both proposed
performance targets on this benchmark.

## Final Pilot Comparison

- Pilot images: 28
- Authentic pairs: 10
- ChatGPT-generated pairs: 4
- Total models compared: 15
- Highest mean pilot balanced accuracy model:
  {summary["best_pilot_model"]}

## Limitations

The previously evaluated pilot dataset was reused
for development comparison. It does not constitute
fresh independent validation of the alternative models.

No model retraining or threshold adjustment was
performed using the pilot images.

External generalization of the alternative models
has not been established.

The small pilot sample does not support reliable
cross-generator performance claims.

## Conclusion

VeriVision AI remains an experimental academic
image authentication prototype.

No evaluated candidate is approved for reliable
real-world deployment.

All previously trained models and frozen artifacts
were preserved.
"""

    (ROOT / "docs/alternative_detectors.md").write_text(
        documentation,
        encoding="utf-8",
    )

    print("\nFINAL PILOT RANKING")
    print(ranking.to_string(index=False))

    print("\nFINAL ASSESSMENT")
    print(json.dumps(summary, indent=4))

    print("\n[PASS] All existing models preserved")
    print("FINAL ALTERNATIVE EVALUATION COMPLETED")


if __name__ == "__main__":
    main()
