"""Phase 2 baselines: majority class and TF-IDF + logistic regression.

Both follow the team contract: ``fit(texts, labels)`` then ``predict(texts)``, which
returns a list of intent names. All tuning uses ``splits.val``; the test set is never read.

Run ``python -m routing.baselines`` to choose ``C`` and print the validation results.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from routing.data import FEWSHOT_SEEDS, Splits, load_splits

# Fixed before looking at any results: log-spaced, wide enough to cover both conditions.
C_GRID = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
CONDITIONS = ("fewshot", "full")


def macro_f1(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    """Validation score. Swap for ``routing.evaluate.macro_f1`` once that module exists."""
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


# ------------------------------------------------------------------------ models

class MajorityClass:
    """Always predicts the most frequent fitting label; ties go to the alphabetically first.

    Alphabetical ignores case: BANKING77 has one capitalized intent (``Refund_not_showing_up``)
    that plain string order would put ahead of every lowercase one.
    """

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> "MajorityClass":
        counts = Counter(labels)
        top = max(counts.values())
        self.label_ = min((label for label, n in counts.items() if n == top),
                          key=lambda label: (label.lower(), label))
        return self

    def predict(self, texts: Sequence[str]) -> list[str]:
        return [self.label_] * len(texts)


class TfidfLogReg:
    """TF-IDF over word unigrams and bigrams, then multinomial logistic regression.

    The vectorizer's vocabulary and IDF weights are learned in ``fit`` from the fitting
    texts only, so nothing from validation or test leaks into the features.
    """

    def __init__(self, C: float = 1.0, max_iter: int = 5000):
        self.C = C
        self.max_iter = max_iter

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> "TfidfLogReg":
        self.vectorizer_ = TfidfVectorizer(ngram_range=(1, 2))
        features = self.vectorizer_.fit_transform(list(texts))
        self.classifier_ = LogisticRegression(C=self.C, max_iter=self.max_iter)
        self.classifier_.fit(features, list(labels))
        return self

    def predict(self, texts: Sequence[str]) -> list[str]:
        return self.classifier_.predict(self.vectorizer_.transform(list(texts))).tolist()


# --------------------------------------------------------------------- experiments

def fitting_sets(splits: Splits) -> list[tuple[str, int | None, pd.DataFrame]]:
    """(condition, seed, frame) for every fitting set: five few-example seeds, then full data."""
    sets: list[tuple[str, int | None, pd.DataFrame]] = [
        ("fewshot", seed, splits.fewshot(seed)) for seed in FEWSHOT_SEEDS
    ]
    sets.append(("full", None, splits.train))
    return sets


def _score(model, frame: pd.DataFrame, val: pd.DataFrame) -> float:
    model.fit(frame["text"].tolist(), frame["label"].tolist())
    return macro_f1(val["label"].tolist(), model.predict(val["text"].tolist()))


def tune_tfidf(splits: Splits, grid: Sequence[float] = C_GRID) -> pd.DataFrame:
    """Validation macro-F1 of TF-IDF logistic regression for every fitting set and every C."""
    rows = [
        {"condition": condition, "seed": seed, "C": C,
         "val_macro_f1": _score(TfidfLogReg(C=C), frame, splits.val)}
        for condition, seed, frame in fitting_sets(splits)
        for C in grid
    ]
    return pd.DataFrame(rows).astype({"seed": "Int64"})


def choose_C(tuning: pd.DataFrame) -> dict[str, float]:
    """One C per condition: highest validation macro-F1, averaged over the five seeds for
    the few-example condition. An exact tie goes to the smaller C (stronger regularization)."""
    mean = tuning.groupby(["condition", "C"])["val_macro_f1"].mean().reset_index()
    best = mean.sort_values(["condition", "val_macro_f1", "C"], ascending=[True, False, True])
    return {condition: float(group["C"].iloc[0]) for condition, group in best.groupby("condition")}


def validation_results(splits: Splits, tuning: pd.DataFrame, chosen: dict[str, float]) -> pd.DataFrame:
    """One row per (method, condition, seed) with its validation macro-F1."""
    rows = []
    for condition, seed, frame in fitting_sets(splits):
        rows.append({"method": "majority", "condition": condition, "seed": seed, "C": None,
                     "val_macro_f1": _score(MajorityClass(), frame, splits.val)})
    picked = tuning[tuning["C"] == tuning["condition"].map(chosen)]
    rows += [{"method": "tfidf_logreg", **row} for row in picked.to_dict("records")]
    return pd.DataFrame(rows).astype({"seed": "Int64"})


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation over seeds per method and condition (std is NaN for full data)."""
    return (results.groupby(["method", "condition"], sort=False)["val_macro_f1"]
            .agg(mean="mean", std="std", runs="count").reset_index())


def run(splits: Splits | None = None) -> dict:
    """Tune C, then score both baselines in both conditions on validation."""
    splits = splits or load_splits()
    tuning = tune_tfidf(splits)
    chosen = choose_C(tuning)
    results = validation_results(splits, tuning, chosen)
    return {"tuning": tuning, "chosen_C": chosen, "results": results, "summary": summarize(results)}


if __name__ == "__main__":
    out = run()
    pd.set_option("display.width", 120)
    grid = out["tuning"].pivot_table(index="C", columns="condition", values="val_macro_f1", aggfunc="mean")
    print("Validation macro-F1 of TF-IDF logistic regression by C (few-example: mean of 5 seeds)")
    print(grid.round(4).to_string(), "\n")
    print("Chosen C:", out["chosen_C"], "\n")
    print("Per run:")
    print(out["results"].round(4).to_string(index=False), "\n")
    print("Summary:")
    print(out["summary"].round(4).to_string(index=False))
