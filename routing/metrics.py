"""Shared evaluation definitions for validation and the final test evaluation."""
from collections.abc import Sequence

from sklearn.metrics import f1_score


def macro_f1(y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]) -> float:
    """Give every supplied intent equal weight, including intents absent in a run."""
    return float(f1_score(y_true, y_pred, labels=list(labels), average="macro", zero_division=0))
