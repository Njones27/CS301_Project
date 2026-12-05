import json
from pathlib import Path

import pandas as pd

from routing.baselines import MajorityClass, TfidfLogReg, fitting_sets
from routing.data import load_splits
from routing.evaluate import accuracy, macro_f1
from routing.knn import FrozenEncoder
from routing.phase3 import build_router

PROPOSED_METHODS = ("selected",)
OUTPUT_DIR = Path("results/phase4")


def main():
    if OUTPUT_DIR.exists():
        raise SystemExit(f"{OUTPUT_DIR} already exists. Check the saved run before proceeding.")

    baseline_settings = json.loads(
        Path("results/phase2/selection.json").read_text(encoding="utf-8")
    )["conditions"]
    splits = load_splits()
    encoder = FrozenEncoder()

    # Fit all frozen configurations before starting test predictions.
    runs = []
    for condition, seed, train in fitting_sets(splits):
        baseline_models = {
            "majority": MajorityClass(),
            "tfidf_logreg": TfidfLogReg(
                C=baseline_settings[condition]["tfidf_logreg_C"]
            ),
        }
        for method, model in baseline_models.items():
            model.fit(train["text"].tolist(), train["label"].tolist())
            runs.append((condition, seed, method, model))

        for method in PROPOSED_METHODS:
            model = build_router(
                condition=condition, seed=seed, method=method, encoder=encoder
            )
            runs.append((condition, seed, method, model))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)
    test = splits.test
    actual = test["label"].tolist()
    test_text = test["text"].tolist()
    scores = []
    predictions = []

    for condition, seed, method, model in runs:
        print(f"Evaluating {condition}, seed {seed}, {method}", flush=True)
        predicted = model.predict(test_text)
        run = {"condition": condition, "seed": seed, "method": method}
        scores.append({
            **run,
            "macro_f1": macro_f1(actual, predicted, splits.labels),
            "accuracy": accuracy(actual, predicted),
        })
        predictions.append(pd.DataFrame({
            **run,
            "id": test.index,
            "text": test_text,
            "true_label": actual,
            "predicted_label": predicted,
        }))

    pd.concat(predictions, ignore_index=True).to_csv(
        OUTPUT_DIR / "predictions.csv", index=False
    )
    pd.DataFrame(scores).to_csv(OUTPUT_DIR / "run_scores.csv", index=False)


if __name__ == "__main__":
    main()