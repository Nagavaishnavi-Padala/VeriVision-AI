import json

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]

METRICS = ROOT / "results/metrics/integration"

FIGURES = ROOT / "results/figures/integration"


def main():

    report = json.loads(
        (
            METRICS / "integration_summary.json"
        ).read_text(
            encoding="utf-8"
        )
    )

    FIGURES.mkdir(
        parents=True,
        exist_ok=True
    )

    samples = report["prediction_consistency"]

    direct_scores = [
        row["direct_score"]
        for row in samples
    ]

    api_scores = [
        row["api_score"]
        for row in samples
    ]

    times = [
        row["response_time_seconds"]
        for row in samples
    ]

    labels = [
        "A" + str(i + 1)
        if i < 5
        else "S" + str(i - 4)
        for i in range(len(samples))
    ]

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(15, 10)
    )

    fig.suptitle(
        "VeriVision AI - System Integration Dashboard",
        fontsize=18,
        fontweight="bold"
    )


    # Prediction consistency

    ax = axes[0, 0]

    x = np.arange(len(samples))

    ax.plot(
        x,
        direct_scores,
        marker="o",
        label="Direct pipeline"
    )

    ax.plot(
        x,
        api_scores,
        marker="x",
        linestyle="--",
        label="API prediction"
    )

    ax.axhline(
        report["threshold"],
        linestyle=":",
        color="red",
        label="Detection threshold"
    )

    ax.set_xticks(x)

    ax.set_xticklabels(labels)

    ax.set_title(
        "Direct Pipeline vs API Scores"
    )

    ax.set_ylabel("Anomaly score")

    ax.legend()

    ax.grid(alpha=0.2)


    # Prediction response time

    ax = axes[0, 1]

    ax.bar(
        labels,
        times,
        color="#278b91"
    )

    ax.axhline(
        report["performance"][
            "mean_prediction_seconds"
        ],
        color="red",
        linestyle="--",
        label="Mean response time"
    )

    ax.set_title(
        "Prediction Response Times"
    )

    ax.set_ylabel("Seconds")

    ax.legend()

    ax.grid(
        axis="y",
        alpha=0.2
    )


    # Memory usage

    ax = axes[1, 0]

    resources = report["resources"]

    stages = [
        "Before loading",
        "After loading",
        "After inference",
    ]

    memory = [
        resources["before_loading"][
            "process_ram_mb"
        ],
        resources["after_loading"][
            "process_ram_mb"
        ],
        resources["after_inference"][
            "process_ram_mb"
        ],
    ]

    bars = ax.bar(
        stages,
        memory,
        color="#5277a3"
    )

    ax.bar_label(
        bars,
        fmt="%.1f MB"
    )

    ax.set_title(
        "Python Process RAM Usage"
    )

    ax.set_ylabel("Memory (MiB)")

    ax.set_ylim(
        0,
        max(memory) * 1.2
    )


    # Integration checks

    ax = axes[1, 1]

    checks = report["checks"]

    names = [
        name.replace("_", " ").title()
        for name in checks
    ]

    values = [
        int(value)
        for value in checks.values()
    ]

    ax.barh(
        names,
        values,
        color=[
            "#299c73" if value else "#c94b4b"
            for value in values
        ]
    )

    ax.set_xlim(0, 1.15)

    ax.set_xticks([0, 1])

    ax.set_xticklabels(
        ["Fail", "Pass"]
    )

    ax.set_title(
        "System Integration Checks"
    )

    ax.invert_yaxis()

    fig.tight_layout(
        rect=[0, 0, 1, 0.95]
    )

    destination = (
        FIGURES / "integration_dashboard.png"
    )

    fig.savefig(
        destination,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("[PASS] Integration dashboard generated")

    print(destination)


if __name__ == "__main__":

    main()