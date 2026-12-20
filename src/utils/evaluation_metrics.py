import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix
)


def calculate_metrics(labels, predictions, scores):

    labels = np.asarray(labels)
    predictions = np.asarray(predictions)
    scores = np.asarray(scores)

    if not (
        len(labels)
        == len(predictions)
        == len(scores)
    ):

        raise ValueError(
            "Evaluation array lengths differ"
        )

    if not np.isfinite(scores).all():

        raise ValueError(
            "Invalid anomaly scores"
        )

    if set(np.unique(labels)) != {0, 1}:

        raise ValueError(
            "Evaluation requires both classes"
        )

    if not set(np.unique(predictions)).issubset(
        {0, 1}
    ):

        raise ValueError(
            "Invalid prediction labels"
        )

    tn, fp, fn, tp = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {
        "total_images": int(len(labels)),
        "accuracy": float(
            accuracy_score(labels, predictions)
        ),
        "precision": float(
            precision_score(
                labels, predictions,
                zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                labels, predictions,
                zero_division=0
            )
        ),
        "f1_score": float(
            f1_score(
                labels, predictions,
                zero_division=0
            )
        ),
        "roc_auc": float(
            roc_auc_score(labels, scores)
        ),
        "average_precision": float(
            average_precision_score(labels, scores)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(
                labels, predictions
            )
        ),
        "false_positive_rate": float(
            fp / (fp + tn)
        ),
        "specificity": float(
            tn / (tn + fp)
        ),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp)
    }