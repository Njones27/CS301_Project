import argparse
from pathlib import Path

import pandas as pd

from routing.baselines import (
    RESULTS_DIR,
    MajorityClass,
    TfidfLogReg,
    fitting_sets,
    load_selection,
)
from routing.data import load_splits
from routing.evaluate import accuracy, macro_f1
from routing.knn import FrozenEncoder
from routing.phase3 import build_router

OUTPUT_DIR = Path("results/phase4")
KNN_METHODS = ("knn", "knn_1", "knn_multi")
PROPOSED_METHODS = ("selected", *KNN_METHODS)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--knn-only",
        action="store_true",
        help="Save the missing kNN runs alongside the original evaluation.",
    )
    args = parser.parse_args()

    output_dir = OUTPUT_DIR / "knn_supplement" if args.knn_only else OUTPUT_DIR
    if output_dir.exists():
        raise SystemExit(f"{output_dir} already exists. Check the saved results.")

    if args.knn_only:
        for filename in ("run_scores.csv", "predictions.csv"):
            if not (OUTPUT_DIR / filename).is_file():
                raise SystemExit(f"Missing original evaluation file: {filename}")

    if not (RESULTS_DIR / "selection.json").is_file():
        raise SystemExit("The frozen baseline selection is missing.")

    baseline_settings = load_selection()
    splits = load_splits()
    encoder = FrozenEncoder()
    proposed_methods = KNN_METHODS if args.knn_only else PROPOSED_METHODS

    # Fit the frozen configurations before generating test predictions.
    runs = []
    for condition, seed, train in fitting_sets(splits):
        if not args.knn_only:
            baselines = {
                "majority": MajorityClass(),
                "tfidf_logreg": TfidfLogReg(C=baseline_settings[condition]),
            }
            for method, model in baselines.items():
                model.fit(train["text"].tolist(), train["label"].tolist())
                runs.append((condition, seed, method, model))

        for method in proposed_methods:
            model = build_router(
                condition=condition,
                seed=seed,
                method=method,
                encoder=encoder,
            )
            runs.append((condition, seed, method, model))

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
            "id": test.index,  # join to splits.test for the message text
            "true_label": actual,
            "predicted_label": predicted,
        }))

    output_dir.mkdir(parents=True, exist_ok=False)
    pd.concat(predictions, ignore_index=True).to_csv(
        output_dir / "predictions.csv", index=False
    )
    pd.DataFrame(scores).to_csv(output_dir / "run_scores.csv", index=False)
    print(f"Saved {len(scores)} runs to {output_dir}")


if __name__ == "__main__":
    main()