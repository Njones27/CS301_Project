"""Validation-only Phase 3 experiment and handoff to the final evaluator.

Run with ``python -m routing.phase3``. No test predictions are made by this module.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
from tempfile import mkdtemp

import pandas as pd
from threadpoolctl import threadpool_limits

from routing.data import FEWSHOT_SEEDS, ROOT, load_splits, splits_sha256
from routing.metrics import macro_f1
from routing.knn import (
    C_GRID, K_GRID, EmbeddingLogisticRouter, FrozenEncoder, NearestNeighborRouter,
)

RESULTS_DIR = ROOT / "results/phase3"
SCHEMA_VERSION = 1
DEMO_MESSAGES = (
    "My card still hasn't arrived after two weeks. Where is it?",
    "I don't recognize a card payment on my account.",
    "How do I change my personal details in the app?",
)


def _identity(splits, encoder):
    # Deliberately exclude test texts and labels from the tuning fingerprint.
    fitting = splits.train.reset_index().to_dict(orient="records")
    validation = splits.val.reset_index().to_dict(orient="records")
    spec = {
        "schema_version": SCHEMA_VERSION, "encoder": encoder.signature,
        "k_grid": K_GRID, "C_grid": C_GRID, "seeds": FEWSHOT_SEEDS,
        "sklearn": version("scikit-learn"),
        "split_sha256": splits_sha256(),
        "data_sha256": hashlib.sha256(json.dumps(
            {"train": fitting, "val": validation}, sort_keys=True,
        ).encode()).hexdigest(),
        "selection_rule": "mean validation macro-F1; smaller parameter on ties; kNN on method ties",
        "voting": "sum max(cosine, 0); alphabetical vote ties; nearest if all weights zero",
    }
    return spec


def summarize_scores(scores):
    """One setting per condition; few-example settings average all five seeds."""
    return (scores.groupby(["condition", "method", "parameter"], as_index=False)
            .agg(mean_macro_f1=("macro_f1", "mean"),
                 std_macro_f1=("macro_f1", lambda values: float(values.std(ddof=1)) if len(values) > 1 else 0.0),
                 runs=("macro_f1", "size")))


def choose_settings(scores):
    summary = summarize_scores(scores)
    chosen = {}
    for condition in ("fewshot", "full"):
        rows = summary[summary["condition"] == condition]
        knn = rows[rows["method"] == "knn"].sort_values(
            ["mean_macro_f1", "parameter"], ascending=[False, True],
        ).iloc[0]
        multi = rows[(rows["method"] == "knn") & (rows["parameter"] > 1)].sort_values(
            ["mean_macro_f1", "parameter"], ascending=[False, True],
        ).iloc[0]
        backup = rows[rows["method"] == "embedding_logreg"].sort_values(
            ["mean_macro_f1", "parameter"], ascending=[False, True],
        ).iloc[0]
        use_backup = bool(backup["mean_macro_f1"] > knn["mean_macro_f1"])
        chosen[condition] = {
            "knn_k": int(knn["parameter"]), "multi_k": int(multi["parameter"]),
            "logreg_C": float(backup["parameter"]),
            "knn_validation_macro_f1": float(knn["mean_macro_f1"]),
            "logreg_validation_macro_f1": float(backup["mean_macro_f1"]),
            "selected_method": "embedding_logreg" if use_backup else "knn",
            "backup_used": use_backup,
        }
    return chosen


def ablation_table(scores, settings):
    rows = []
    for condition, choice in settings.items():
        candidates = scores[(scores["condition"] == condition) & (scores["method"] == "knn")]
        for seed, group in candidates.groupby("seed"):
            single = float(group.loc[group["parameter"] == 1, "macro_f1"].iloc[0])
            multi = float(group.loc[group["parameter"] == choice["multi_k"], "macro_f1"].iloc[0])
            rows.append({
                "condition": condition, "seed": int(seed), "multi_k": choice["multi_k"],
                "k1_macro_f1": single, "multi_macro_f1": multi,
                "delta_macro_f1": multi - single,
            })
    return pd.DataFrame(rows)


def _score_candidates(splits, encoder):
    # Encode training and validation once; every seed indexes the same training matrix.
    print("Encoding fitting partition (never the test set)...", flush=True)
    train_embeddings = encoder.encode(splits.train["text"])
    print("Encoding validation partition...", flush=True)
    val_embeddings = encoder.encode(splits.val["text"])
    records = []
    conditions = [("fewshot", seed, splits.fewshot(seed)) for seed in FEWSHOT_SEEDS]
    conditions.append(("full", -1, splits.train))
    for condition, seed, frame in conditions:
        fitting = train_embeddings[splits.train.index.get_indexer(frame.index)]
        router = NearestNeighborRouter(k=max(K_GRID), encoder=encoder).fit_embeddings(
            fitting, frame["label"], texts=frame["text"], ids=frame.index,
        )
        indices, similarities = router.neighbors_embeddings(val_embeddings)
        for k in K_GRID:
            predictions = router.vote(indices[:, :k], similarities[:, :k])
            records.append({
                "condition": condition, "seed": seed, "method": "knn", "parameter": k,
                "macro_f1": macro_f1(splits.val["label"], predictions, splits.labels),
            })
        for C in C_GRID:
            backup = EmbeddingLogisticRouter(C=C, encoder=encoder).fit_embeddings(fitting, frame["label"])
            predictions = backup.predict_embeddings(val_embeddings)
            records.append({
                "condition": condition, "seed": seed, "method": "embedding_logreg", "parameter": C,
                "macro_f1": macro_f1(splits.val["label"], predictions, splits.labels),
            })
        print(f"Validated {condition}, seed {seed} (k grid and backup C grid)", flush=True)
    return pd.DataFrame(records)


def run_validation(*, encoder=None, results_dir=RESULTS_DIR, force=False):
    """Save all candidate scores and model choices before any Phase 4 test run.

    Reuse the saved run only when the data, model revision, package versions and
    experiment specification match. Use force=True to recompute validation scores;
    when a saved selection exists, write to a new reruns/run-* directory instead
    of replacing frozen scores or choices. build_router keeps using the frozen run.
    """
    encoder = encoder if encoder is not None else FrozenEncoder()
    splits = load_splits()
    identity = _identity(splits, encoder)
    results_dir = Path(results_dir)
    path = results_dir / "selection.json"
    if path.exists() and not force:
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["identity"] != json.loads(json.dumps(identity)):
            raise ValueError(
                "Saved Phase 3 settings are stale. Restore the frozen data/model/package "
                "configuration, or use python -m routing.phase3 --force to save a separate "
                "validation rerun for review; this will not replace the frozen settings."
            )
        return saved
    # Limit CPU oversubscription on large-core machines, including PyTorch's OpenMP pool.
    import torch  # load before threadpoolctl enumerates native libraries

    with threadpool_limits(limits=4):
        scores = _score_candidates(splits, encoder)
    settings = choose_settings(scores)
    ablation = ablation_table(scores, settings)
    saved = {
        "identity": identity, "validation_only": True,
        "train_messages": len(splits.train), "validation_messages": len(splits.val),
        "conditions": settings, "scores": scores.to_dict(orient="records"),
        "ablation": ablation.to_dict(orient="records"),
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    if path.exists():
        # Numerical variation can change a winning parameter. A rerun is evidence
        # for comparison, never authorization to replace the frozen experiment.
        reruns = results_dir / "reruns"
        reruns.mkdir(exist_ok=True)
        results_dir = Path(mkdtemp(prefix="run-", dir=reruns))
        path = results_dir / "selection.json"
    scores.to_csv(results_dir / "validation_scores.csv", index=False)
    ablation.to_csv(results_dir / "ablation.csv", index=False)
    path.write_text(json.dumps(saved, indent=2) + "\n", encoding="utf-8")
    print(f"Saved Phase 3 results to {results_dir}", flush=True)
    return saved


def build_router(*, condition="fewshot", seed=0, method="selected", encoder=None, results_dir=RESULTS_DIR):
    """Fit a frozen choice for Artie's evaluator or the demo; never retune here.

    method: selected, knn, knn_1, knn_multi, or embedding_logreg.
    Full-data uses the training partition only; it never adds validation labels.
    """
    if condition not in ("fewshot", "full"):
        raise ValueError("condition must be 'fewshot' or 'full'.")
    if condition == "fewshot" and seed not in FEWSHOT_SEEDS:
        raise ValueError(f"seed must be one of {FEWSHOT_SEEDS}.")
    encoder = encoder if encoder is not None else FrozenEncoder()
    saved = json.loads((Path(results_dir) / "selection.json").read_text(encoding="utf-8"))
    splits = load_splits()
    if saved["identity"] != json.loads(json.dumps(_identity(splits, encoder))):
        raise ValueError("Saved settings do not match the current data/encoder/experiment.")
    choice = saved["conditions"][condition]
    method = choice["selected_method"] if method == "selected" else method
    frame = splits.train if condition == "full" else splits.fewshot(seed)
    # Reuse the full fitting cache; do not re-encode each of the five samples.
    embeddings = encoder.encode(splits.train["text"])[splits.train.index.get_indexer(frame.index)]
    if method == "embedding_logreg":
        return EmbeddingLogisticRouter(C=choice["logreg_C"], encoder=encoder).fit_embeddings(
            embeddings, frame["label"],
        )
    choices = {"knn": choice["knn_k"], "knn_1": 1, "knn_multi": choice["multi_k"]}
    if method not in choices:
        raise ValueError(f"Unknown method {method!r}.")
    return NearestNeighborRouter(k=choices[method], encoder=encoder).fit_embeddings(
        embeddings, frame["label"], texts=frame["text"], ids=frame.index,
    )


def demo_routes(messages=DEMO_MESSAGES, *, condition="fewshot", seed=0, n_neighbors=3, results_dir=RESULTS_DIR):
    """Route new inputs; retrieved examples always come from the chosen fitting set."""
    messages = list(messages)
    encoder = FrozenEncoder()
    router = build_router(condition=condition, seed=seed, encoder=encoder, results_dir=results_dir)
    retrieval = router if isinstance(router, NearestNeighborRouter) else build_router(
        condition=condition, seed=seed, method="knn_1", encoder=encoder, results_dir=results_dir,
    )
    explanations = retrieval.explain(messages, n_neighbors=n_neighbors)
    predictions = router.predict(messages)
    for row, prediction in zip(explanations, predictions):
        row["prediction"] = prediction
        row["method"] = "knn" if isinstance(router, NearestNeighborRouter) else "embedding_logreg"
        row["neighbors_explain_vote"] = isinstance(router, NearestNeighborRouter)
    return explanations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help=(
        "Recompute validation scores, reusing embeddings; preserve existing frozen "
        "results and save the rerun under results/phase3/reruns/run-*."
    ))
    args = parser.parse_args()
    saved = run_validation(force=args.force)
    print(summarize_scores(pd.DataFrame(saved["scores"])).to_string(index=False))
    print(json.dumps(saved["conditions"], indent=2))
    print("Saved validation-only results; the official test set has not been evaluated.")


if __name__ == "__main__":
    main()
