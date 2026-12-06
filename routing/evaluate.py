"""Score aligned intent labels without loading data or running a router."""

from collections.abc import Sequence
from typing import TypedDict


class IntentMetrics(TypedDict):
    precision: float
    recall: float
    f1: float
    support: int


def _validate_pairs(y_true: Sequence[str], y_pred: Sequence[str]) -> None:
    if len(y_true) != len(y_pred):
        raise ValueError("Expected one prediction per true label")
    if len(y_true) == 0:
        raise ValueError("Expected at least one labeled example")


def confusion_matrix(
    y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]
) -> list[list[int]]:
    """Count examples with true labels on rows and predictions on columns.

    Both axes follow the supplied label order. Every observed intent must
    belong to that label list so the matrix accounts for every example.
    """
    _validate_pairs(y_true, y_pred)
    index = {label: i for i, label in enumerate(labels)}
    if not index or len(index) != len(labels):
        raise ValueError("Expected a nonempty label list with unique intents")

    matrix = [[0] * len(labels) for _ in labels]
    for actual, predicted in zip(y_true, y_pred):
        try:
            matrix[index[actual]][index[predicted]] += 1
        except KeyError as error:
            raise ValueError(f"Unknown intent: {error.args[0]!r}") from error
    return matrix


def accuracy(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    """Return the fraction of examples routed to the correct intent."""
    _validate_pairs(y_true, y_pred)
    return sum(actual == predicted for actual, predicted in zip(y_true, y_pred)) / len(y_true)


def per_intent_metrics(
    y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]
) -> dict[str, IntentMetrics]:
    """Return precision, recall, F1 and true support for each supplied intent."""
    matrix = confusion_matrix(y_true, y_pred, labels)
    metrics: dict[str, IntentMetrics] = {}
    for i, (label, predicted_counts) in enumerate(zip(labels, zip(*matrix))):
        correct = matrix[i][i]
        predicted = sum(predicted_counts)
        support = sum(matrix[i])
        metrics[label] = {
            "precision": correct / predicted if predicted else 0.0,
            "recall": correct / support if support else 0.0,
            "f1": 2 * correct / (predicted + support) if predicted + support else 0.0,
            "support": support,
        }
    return metrics


def macro_f1(
    y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]
) -> float:
    """Average F1 equally over all supplied intents, with undefined F1 set to zero."""
    metrics = per_intent_metrics(y_true, y_pred, labels)
    return sum(row["f1"] for row in metrics.values()) / len(metrics)


def most_confused_pairs(
    y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str], top_n: int = 10
) -> list[tuple[str, str, int]]:
    """Return (true intent, predicted intent, count) for the top directed errors.

    Rank by descending count, then alphabetically by true and predicted intent.
    """
    if top_n < 0:
        raise ValueError("top_n must be nonnegative")
    matrix = confusion_matrix(y_true, y_pred, labels)
    errors = [
        (labels[i], labels[j], count)
        for i, row in enumerate(matrix)
        for j, count in enumerate(row)
        if i != j and count
    ]
    return sorted(errors, key=lambda pair: (-pair[2], pair[0], pair[1]))[:top_n]
