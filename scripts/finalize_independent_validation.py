
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]

METRICS = ROOT / "results/metrics/independent_validation_v2"

FIGURES = ROOT / "results/figures/independent_validation_v2"

DOCS = ROOT / "docs"

PRIMARY = "expanded_original__late_fusion"

MODELS = {
    "original_fusion": "Original Fusion",
    "expanded_original__semantic_only": "Semantic Only",
    PRIMARY: "Late Fusion"
}

COLORS = {
    "original": "#2563eb",
    "whatsapp": "#16a34a"
}


def create_dashboard(df):

    fig, axes = plt.subplots(
        2, 2,
        figsize=(15, 10)
    )

    fig.patch.set_facecolor("#f8fafc")

    metrics = [
        ("balanced_accuracy", "Balanced Accuracy"),
        ("recall", "AI Detection Recall"),
        ("false_positive_rate", "False Positive Rate"),
        ("roc_auc", "ROC-AUC")
    ]

    x = np.arange(len(MODELS))

    width = 0.33

    for ax, (metric, title) in zip(
        axes.flat,
        metrics
    ):

        for index, condition in enumerate(
            ["original", "whatsapp"]
        ):

            values = []

            for model in MODELS:

                row = df.loc[
                    df["model"].eq(model)
                    & df["condition"].eq(condition)
                ]

                assert len(row) == 1

                values.append(
                    float(row.iloc[0][metric]) * 100
                )

            bars = ax.bar(
                x + (index - 0.5) * width,
                values,
                width=width,
                color=COLORS[condition],
                label=condition.title()
            )

            ax.bar_label(
                bars,
                fmt="%.1f%%",
                padding=3,
                fontsize=10
            )

        if metric == "recall":

            ax.axhline(
                70,
                linestyle="--",
                color="#dc2626",
                linewidth=1.2
            )

        if metric == "false_positive_rate":

            ax.axhline(
                10,
                linestyle="--",
                color="#dc2626",
                linewidth=1.2
            )

        ax.set_title(
            title,
            fontsize=15,
            fontweight="bold"
        )

        ax.set_xticks(
            x,
            list(MODELS.values())
        )

        ax.set_ylim(0, 110)

        ax.set_ylabel("Percentage (%)")

        ax.grid(
            axis="y",
            alpha=0.2
        )

        ax.set_axisbelow(True)

    fig.suptitle(
        "VeriVision AI - Independent Real-World Validation",
        fontsize=21,
        fontweight="bold"
    )

    handles, labels = (
        axes[0, 0].get_legend_handles_labels()
    )

    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.92),
        ncol=2
    )

    fig.text(
        0.5,
        0.025,
        "Frozen detectors | Authentic-only training | "
        "Dashed lines indicate proposed performance targets",
        ha="center",
        fontsize=11
    )

    plt.tight_layout(
        rect=[0, 0.06, 1, 0.87]
    )

    output = (
        FIGURES
        / "independent_validation_dashboard.png"
    )

    fig.savefig(
        output,
        dpi=220,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"[PASS] Dashboard saved: {output}")


def assess_targets(df):

    primary = df.loc[df["model"].eq(PRIMARY)]

    assessment = {}

    for condition in ["original", "whatsapp"]:

        row = primary.loc[
            primary["condition"].eq(condition)
        ].iloc[0]

        authentic_accuracy = float(
            1 - row["false_positive_rate"]
        )

        recall = float(row["recall"])

        fpr = float(row["false_positive_rate"])

        assessment[condition] = {
            "authentic_accuracy": authentic_accuracy,
            "ai_detection_recall": recall,
            "false_positive_rate": fpr,
            "authentic_target_met": (
                authentic_accuracy >= 0.90 - 1e-12
            ),
            "recall_target_met": recall >= 0.70,
            "fpr_target_met": fpr <= 0.10
        }

    all_met = all(
        result["authentic_target_met"]
        and result["recall_target_met"]
        and result["fpr_target_met"]
        for result in assessment.values()
    )

    return {
        "primary_candidate": PRIMARY,
        "conditions": assessment,
        "all_proposed_targets_met": all_met,
        "approved_for_deployment": False,
        "manual_review_required": True
    }


def write_documentation(df, paired, summary, assessment):

    lines = [
        "# Independent Real-World Validation",
        "",
        "## Module 21 Part 3",
        "",
        "### Objective",
        "",
        "Evaluate frozen anomaly detectors on independent "
        "authentic and AI-generated images, including "
        "paired WhatsApp-shared copies.",
        "",
        "### Dataset",
        "",
        f"- Total image files: {summary['total_images']}",
        f"- Distinct source images: "
        f"{summary['independent_parents']}",
        f"- Detectors evaluated: {summary['models_evaluated']}",
        "- Model retraining: No",
        "- Threshold adjustment: No",
        "",
        "### Independent Results",
        "",
        "| Model | Condition | Accuracy | Balanced accuracy "
        "| Recall | FPR | ROC-AUC |",
        "|---|---|---:|---:|---:|---:|---:|"
    ]

    for row in df.itertuples():

        lines.append(
            f"| {MODELS[row.model]} "
            f"| {row.condition.title()} "
            f"| {row.accuracy:.2%} "
            f"| {row.balanced_accuracy:.2%} "
            f"| {row.recall:.2%} "
            f"| {row.false_positive_rate:.2%} "
            f"| {row.roc_auc:.2%} |"
        )

    lines.extend([
        "",
        "### Paired WhatsApp Analysis",
        "",
        "| Model | Category | Pairs | Both correct "
        "| Correct to incorrect | Incorrect to correct |",
        "|---|---|---:|---:|---:|---:|"
    ])

    for row in paired.itertuples():

        lines.append(
            f"| {MODELS[row.model]} "
            f"| {row.category.title()} "
            f"| {row.pairs} "
            f"| {row.both_correct} "
            f"| {row.correct_to_incorrect} "
            f"| {row.incorrect_to_correct} |"
        )

    lines.extend([
        "",
        "### Proposed Performance Targets",
        "",
        "- Authentic recognition: at least 90%.",
        "- AI detection recall: at least 70%.",
        "- False positive rate: at most 10%.",
        "",
        "All proposed targets met: "
        f"{assessment['all_proposed_targets_met']}.",
        "",
        "### Limitations",
        "",
        "Original and WhatsApp-shared images are paired "
        "observations rather than independent samples.",
        "",
        "The dataset is limited in size and diversity. "
        "Previous external validation also revealed "
        "cross-dataset generalization limitations.",
        "",
        "Meeting performance targets does not establish "
        "universal reliability or approve deployment.",
        "",
        "### Dashboard",
        "",
        "![Independent Validation Dashboard]"
        "(../results/figures/independent_validation_v2/"
        "independent_validation_dashboard.png)",
        ""
    ])

    DOCS.mkdir(parents=True, exist_ok=True)

    path = DOCS / "independent_validation.md"

    path.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    print(f"[PASS] Documentation saved: {path}")


def main():

    FIGURES.mkdir(
        parents=True,
        exist_ok=True
    )

    df = pd.read_csv(
        METRICS / "independent_comparison.csv"
    )

    paired = pd.read_csv(
        METRICS / "paired_comparison.csv"
    )

    with open(
        METRICS / "independent_summary.json",
        encoding="utf-8"
    ) as file:

        summary = json.load(file)

    assert len(df) == 6

    assert set(df["model"]) == set(MODELS)

    assert summary["protected_artifacts_unchanged"]

    assert not summary["model_retrained"]

    assert not summary["threshold_retuned"]

    create_dashboard(df)

    assessment = assess_targets(df)

    with open(
        METRICS / "target_assessment.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            assessment,
            file,
            indent=4
        )

    write_documentation(
        df,
        paired,
        summary,
        assessment
    )

    print("\nTARGET ASSESSMENT")

    print(json.dumps(assessment, indent=4))

    print("\nINDEPENDENT FINALIZATION SUCCESSFUL")


if __name__ == "__main__":
    main()
