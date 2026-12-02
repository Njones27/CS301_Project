"""Phase 2 baselines: majority class and TF-IDF + logistic regression.

Both follow the team contract: ``fit(texts, labels)`` then ``predict(texts)``, which
returns a list of intent names. All tuning uses ``splits.val``; the test set is never read.

Run ``python -m routing.baselines`` to choose ``C`` on validation and save the choice to
``results/phase2/selection.json`` (same layout as ``results/phase3/selection.json``).
A saved run is reused while the data and settings are unchanged; ``--force`` recomputes it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from collections.abc import Sequence
from importlib.metadata import version
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from routing.data import FEWSHOT_SEEDS, ROOT, SPLITS_PATH, Splits, load_splits

# Fixed before looking at any results: log-spaced, wide enough to cover both conditions.
C_GRID = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
CONDITIONS = ("fewshot", "full")
FULL_SEED = -1  # seed recorded for the single full-data run, as in results/phase3
RESULTS_DIR = ROOT / "results" / "phase2"
SCHEMA_VERSION = 1


def macro_f1(y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]) -> float:
    """Macro-F1 with every intent in ``labels`` weighted equally; same definition as
    ``routing.phase3.macro_f1``. Swap for ``routing.evaluate.macro_f1`` once that exists."""
    return float(f1_score(y_true, y_pred, labels=list(labels), average="macro", zero_division=0))


# ------------------------------------------------------------------------ models

class MajorityClass:
    """Always predicts the most frequent fitting label; ties go to the alphabetically first.

    Alphabetical ignores case: BANKING77 has one capitalized intent (``Refund_not_showing_up``)
    that plain string order would put ahead of every lowercase one. (The kNN vote in
    ``routing.knn`` breaks its ties in plain string order instead.)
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

def fitting_sets(splits: Splits) -> list[tuple[str, int, pd.DataFrame]]:
    """(condition, seed, frame) for every fitting set: five few-example seeds, then full data."""
    sets = [("fewshot", seed, splits.fewshot(seed)) for seed in FEWSHOT_SEEDS]
    sets.append(("full", FULL_SEED, splits.train))
    return sets


def _score(model, frame: pd.DataFrame, splits: Splits) -> float:
    model.fit(frame["text"].tolist(), frame["label"].tolist())
    return macro_f1(splits.val["label"].tolist(), model.predict(splits.val["text"].tolist()), splits.labels)


def score_candidates(splits: Splits, grid: Sequence[float] = C_GRID) -> pd.DataFrame:
    """Validation macro-F1 for every fitting set: majority once, TF-IDF LR for every C.

    Columns match ``results/phase3``: condition, seed, method, parameter, macro_f1.
    """
    rows = []
    for condition, seed, frame in fitting_sets(splits):
        rows.append({"condition": condition, "seed": seed, "method": "majority", "parameter": None,
                     "macro_f1": _score(MajorityClass(), frame, splits)})
        rows += [{"condition": condition, "seed": seed, "method": "tfidf_logreg", "parameter": C,
                  "macro_f1": _score(TfidfLogReg(C=C), frame, splits)} for C in grid]
    return pd.DataFrame(rows)


def choose_C(scores: pd.DataFrame) -> dict[str, float]:
    """One C per condition: highest mean validation macro-F1 over that condition's fitting
    sets (the five seeds for few-example). An exact tie goes to the smaller C."""
    tfidf = scores[scores["method"] == "tfidf_logreg"]
    mean = tfidf.groupby(["condition", "parameter"])["macro_f1"].mean().reset_index()
    best = mean.sort_values(["condition", "macro_f1", "parameter"], ascending=[True, False, True])
    return {condition: float(group["parameter"].iloc[0]) for condition, group in best.groupby("condition")}


def validation_results(scores: pd.DataFrame, chosen: dict[str, float]) -> pd.DataFrame:
    """One row per (method, condition, seed): majority, and TF-IDF LR at the chosen C."""
    majority = scores["method"] == "majority"
    picked = (scores["method"] == "tfidf_logreg") & (scores["parameter"] == scores["condition"].map(chosen))
    return scores[majority | picked].sort_values(["method", "condition", "seed"]).reset_index(drop=True)


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation over seeds per method and condition (std is NaN for full data)."""
    return (results.groupby(["method", "condition"])["macro_f1"]
            .agg(mean="mean", std="std", runs="count").reset_index())


# -------------------------------------------------------------- saved selection

def _identity(splits: Splits, grid: Sequence[float] = C_GRID) -> dict:
    """Fingerprint of everything the selection depends on; never includes the test set.

    ``split_sha256`` and ``data_sha256`` are computed exactly as in ``routing.phase3``.
    """
    fitting = splits.train.reset_index().to_dict(orient="records")
    validation = splits.val.reset_index().to_dict(orient="records")
    return {
        "schema_version": SCHEMA_VERSION,
        "features": "TfidfVectorizer(ngram_range=(1, 2)), fitted on each fitting set only",
        "classifier": f"LogisticRegression(C, max_iter={TfidfLogReg().max_iter}), L2, multinomial",
        "C_grid": list(grid),
        "seeds": list(FEWSHOT_SEEDS),
        "sklearn": version("scikit-learn"),
        "split_sha256": hashlib.sha256(SPLITS_PATH.read_bytes()).hexdigest(),
        "data_sha256": hashlib.sha256(json.dumps(
            {"train": fitting, "val": validation}, sort_keys=True,
        ).encode()).hexdigest(),
        "metric": "macro-F1 over all 77 intents (labels=splits.labels, zero_division=0)",
        "selection_rule": "mean validation macro-F1 (few-example: over the five seeds); smaller C on ties",
        "majority_tie_break": "alphabetical, ignoring case",
    }


def run_validation(*, splits: Splits | None = None, results_dir: Path = RESULTS_DIR, force: bool = False) -> dict:
    """Score every candidate on validation, choose C per condition, and save the choice.

    An existing ``selection.json`` is returned as is when its fingerprint matches; a stale
    one raises unless ``force`` is set, so the frozen choice cannot drift silently.
    """
    splits = splits or load_splits()
    identity = json.loads(json.dumps(_identity(splits)))
    path = Path(results_dir) / "selection.json"
    if path.exists() and not force:
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["identity"] != identity:
            raise ValueError(f"{path} is stale. Rerun python -m routing.baselines --force.")
        return saved

    scores = score_candidates(splits)
    chosen = choose_C(scores)
    mean = validation_results(scores, chosen).groupby(["condition", "method"])["macro_f1"].mean()
    conditions = {
        condition: {
            "tfidf_logreg_C": chosen[condition],
            "tfidf_logreg_validation_macro_f1": float(mean[(condition, "tfidf_logreg")]),
            "majority_validation_macro_f1": float(mean[(condition, "majority")]),
        }
        for condition in CONDITIONS
    }
    saved = {
        "identity": identity, "validation_only": True,
        "train_messages": len(splits.train), "validation_messages": len(splits.val),
        "conditions": conditions,
        "scores": [
            {"condition": row["condition"], "seed": int(row["seed"]), "method": row["method"],
             "parameter": None if pd.isna(row["parameter"]) else float(row["parameter"]),
             "macro_f1": float(row["macro_f1"])}
            for row in scores.to_dict(orient="records")
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(saved, indent=2) + "\n", encoding="utf-8")
    return saved


def load_selection(results_dir: Path = RESULTS_DIR) -> dict[str, float]:
    """The frozen C per condition, for Phase 4's single test run. Refuses a stale file."""
    saved = run_validation(results_dir=results_dir)
    return {condition: choice["tfidf_logreg_C"] for condition, choice in saved["conditions"].items()}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Choose C on validation and save results/phase2/selection.json.")
    parser.add_argument("--force", action="store_true", help="recompute even if a matching saved run exists")
    args = parser.parse_args(argv)
    saved = run_validation(force=args.force)
    scores = pd.DataFrame(saved["scores"])
    chosen = {condition: c["tfidf_logreg_C"] for condition, c in saved["conditions"].items()}
    pd.set_option("display.width", 120)
    grid = scores[scores["method"] == "tfidf_logreg"].pivot_table(
        index="parameter", columns="condition", values="macro_f1", aggfunc="mean")
    print("Validation macro-F1 of TF-IDF logistic regression by C (few-example: mean of 5 seeds)")
    print(grid.rename_axis("C").round(4).to_string(), "\n")
    print("Chosen C:", chosen, "\n")
    results = validation_results(scores, chosen)
    print("Per run (seed -1 is the full-data run):")
    print(results.round(4).to_string(index=False), "\n")
    print("Summary:")
    print(summarize(results).round(4).to_string(index=False))
    print(f"\nSaved to {(RESULTS_DIR / 'selection.json').relative_to(ROOT)}; validation only, test set untouched.")


if __name__ == "__main__":
    main()
