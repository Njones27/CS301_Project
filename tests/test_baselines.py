"""Checks on the Phase 2 baselines. Small synthetic data; never touches the test set."""

import json
from types import SimpleNamespace

import pandas as pd
import pytest

from routing import baselines
from routing.baselines import MajorityClass, TfidfLogReg, choose_C, macro_f1
from routing.data import FEWSHOT_SEEDS, ROOT


# ------------------------------------------------------------------ majority class

def test_majority_predicts_most_frequent_label_for_every_message():
    model = MajorityClass().fit(["x"] * 4, ["b", "a", "b", "c"])
    assert model.predict(["one", "two", "three"]) == ["b", "b", "b"]


def test_majority_tie_break_is_alphabetical_ignoring_case():
    # Every count ties, as in the few-example sets. Plain string order would pick the capital.
    labels = ["card_arrival", "Refund_not_showing_up", "activate_my_card"]
    assert MajorityClass().fit([""] * 3, labels).label_ == "activate_my_card"
    assert MajorityClass().fit([""] * 2, ["Refund_not_showing_up", "top_up_failed"]).label_ == "Refund_not_showing_up"
    # A strict majority still wins over alphabetical order.
    assert MajorityClass().fit([""] * 3, ["zebra", "zebra", "apple"]).label_ == "zebra"


# ----------------------------------------------------------------------- choose_C

def scores(rows):
    return pd.DataFrame(rows, columns=["condition", "seed", "method", "parameter", "macro_f1"])


def test_choose_C_uses_mean_over_seeds_and_smaller_C_on_ties():
    table = scores([
        # Few-example: C=1 wins seed 0, but C=10 has the higher mean (0.55 vs 0.50).
        ("fewshot", 0, "tfidf_logreg", 1.0, 0.90), ("fewshot", 0, "tfidf_logreg", 10.0, 0.50),
        ("fewshot", 1, "tfidf_logreg", 1.0, 0.10), ("fewshot", 1, "tfidf_logreg", 10.0, 0.60),
        # Full data: exact tie between C=100 and C=10 goes to the smaller C.
        ("full", -1, "tfidf_logreg", 100.0, 0.70), ("full", -1, "tfidf_logreg", 10.0, 0.70),
        ("full", -1, "tfidf_logreg", 1.0, 0.60),
        # Majority rows are ignored even with a higher score.
        ("fewshot", 0, "majority", None, 0.99), ("full", -1, "majority", None, 0.99),
    ])
    assert choose_C(table) == {"fewshot": 10.0, "full": 10.0}


# ------------------------------------------------------------------------- metric

def test_macro_f1_weights_every_listed_intent():
    # "b" never occurs, but it is one of the listed intents, so it counts as an F1 of 0.
    assert macro_f1(["a", "a"], ["a", "a"], labels=["a", "b"]) == 0.5
    assert macro_f1(["a", "b"], ["a", "b"], labels=["a", "b"]) == 1.0


# ------------------------------------------------------------- TF-IDF + logistic regression

def test_tfidf_vectorizer_is_fitted_on_fitting_texts_only():
    model = TfidfLogReg(C=10.0).fit(["lost card", "card lost now", "top up failed", "failed top up"],
                                    ["lost", "lost", "top_up", "top_up"])
    assert "unseen" not in model.vectorizer_.vocabulary_
    assert "lost card" in model.vectorizer_.vocabulary_  # bigrams are features
    assert model.predict(["my card is lost", "top up failed again"]) == ["lost", "top_up"]


# --------------------------------------------------------------- saved selection

def tiny_splits(val_labels=("lost", "top_up", "lost", "top_up")):
    """Just the attributes Phase 2 needs. There is no ``test`` attribute, so any read fails."""
    train = pd.DataFrame(
        {"text": ["lost card", "card lost now", "my card is gone", "top up failed",
                  "failed top up", "top up did not work"],
         "label": ["lost", "lost", "lost", "top_up", "top_up", "top_up"]},
        index=pd.Index([10, 11, 12, 13, 14, 15], name="id"))
    val = pd.DataFrame({"text": ["lost my card", "top up failed today", "card lost", "top up broken"],
                        "label": list(val_labels)}, index=pd.Index([20, 21, 22, 23], name="id"))
    ids = {seed: [10, 11, 13, 14] for seed in FEWSHOT_SEEDS}
    return SimpleNamespace(train=train, val=val, labels=["lost", "top_up"],
                           fewshot=lambda seed: train.loc[ids[seed]])


def test_selection_is_saved_in_phase3_layout_reused_and_checked(tmp_path, monkeypatch):
    saved = baselines.run_validation(splits=tiny_splits(), results_dir=tmp_path)
    on_disk = json.loads((tmp_path / "selection.json").read_text(encoding="utf-8"))
    assert on_disk == saved
    assert set(saved) == {"identity", "validation_only", "train_messages", "validation_messages",
                          "conditions", "scores"}
    assert saved["validation_only"] is True
    assert set(saved["conditions"]) == {"fewshot", "full"}
    for choice in saved["conditions"].values():
        assert choice["tfidf_logreg_C"] in baselines.C_GRID

    # Score records have exactly the columns Phase 3 uses, with seed -1 for full data.
    phase3 = ROOT / "results" / "phase3" / "selection.json"
    if phase3.exists():
        expected = set(json.loads(phase3.read_text(encoding="utf-8"))["scores"][0])
        assert all(set(row) == expected for row in saved["scores"])
    assert {row["seed"] for row in saved["scores"] if row["condition"] == "full"} == {-1}
    assert len(saved["scores"]) == 6 * (1 + len(baselines.C_GRID))

    # Unchanged data: the saved run is returned without rescoring.
    monkeypatch.setattr(baselines, "score_candidates", lambda *a, **k: pytest.fail("should reuse"))
    assert baselines.run_validation(splits=tiny_splits(), results_dir=tmp_path) == saved

    # Changed validation data: the saved choice is stale and refused.
    stale = tiny_splits(val_labels=("top_up", "lost", "lost", "top_up"))
    with pytest.raises(ValueError, match="stale"):
        baselines.run_validation(splits=stale, results_dir=tmp_path)
