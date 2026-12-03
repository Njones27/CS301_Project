"""Checks on the frozen splits. Run with: python -m pytest"""

import json

import pandas as pd
import pytest

from routing import data
from routing.data import match_key


@pytest.fixture(scope="module")
def splits():
    return data.load_splits()


@pytest.fixture(scope="module")
def raw():
    return data.load_raw()


def keys(frame):
    return set(frame["text"].map(match_key))


def test_match_key():
    assert match_key("  My card payment was reverted.  Why?\n") == "my card payment was reverted why"
    assert match_key("How can i reset my passcode ?") == match_key("How can I reset my passcode?")
    assert match_key("My top-up didn't work.") == match_key("my top up didnt work")
    assert match_key("Why  ME?", ignore_punctuation=False) == "why me?"


def test_raw_release_matches_proposal_statistics(raw):
    train, test = raw
    assert (len(train), len(test)) == (10003, 3080)
    assert train["label"].nunique() == test["label"].nunique() == 77
    assert (train["label"].value_counts().min(), train["label"].value_counts().max()) == (35, 187)
    assert (test["label"].value_counts() == 40).all()
    proposal_key = lambda s: match_key(s, ignore_punctuation=False)
    assert len(set(train["text"].map(proposal_key)) & set(test["text"].map(proposal_key))) == 7
    assert train["text"].map(proposal_key).duplicated().sum() == 4
    assert test["text"].map(proposal_key).duplicated().sum() == 1


def test_partition_of_training_release(splits, raw):
    parts = [set(splits.train.index), set(splits.val.index), set(splits.excluded.index)]
    assert sum(len(p) for p in parts) == len(raw[0]) == len(set.union(*parts))


def test_official_test_set_is_untouched(splits, raw):
    assert splits.test.index.equals(raw[1].index)
    assert (splits.test["label"] == raw[1]["label"]).all()


def test_no_matching_text_crosses_a_split(splits):
    train, val, test = keys(splits.train), keys(splits.val), keys(splits.test)
    assert not train & val and not train & test and not val & test
    assert keys(splits.excluded) <= test


def test_validation_is_about_20_percent_per_intent(splits):
    n_val = splits.val["label"].value_counts()
    n_all = n_val + splits.train["label"].value_counts()
    assert len(n_val) == 77
    assert ((n_val / n_all).between(0.18, 0.22)).all()


def test_fewshot_samples(splits):
    assert tuple(splits.fewshot_ids) == data.FEWSHOT_SEEDS
    for seed in data.FEWSHOT_SEEDS:
        sample = splits.fewshot(seed)
        assert len(sample) == 770
        assert (sample["label"].value_counts() == 10).all() and sample["label"].nunique() == 77
        assert sample["text"].map(match_key).is_unique
    assert len({tuple(ids) for ids in splits.fewshot_ids.values()}) == len(data.FEWSHOT_SEEDS)


def test_audit_sample(splits):
    assert len(splits.audit) == 154
    assert (splits.audit["label"].value_counts() == 2).all()
    assert set(splits.audit.index) <= set(splits.train.index) | set(splits.val.index)


def test_frozen_file_is_reproducible(raw):
    assert data.build_splits(*raw) == json.loads(data.SPLITS_PATH.read_text())


def test_splits_fingerprint_ignores_line_endings(tmp_path):
    lf = data.SPLITS_PATH.read_bytes().replace(b"\r\n", b"\n")
    for name, content in (("lf.json", lf), ("crlf.json", lf.replace(b"\n", b"\r\n"))):
        (tmp_path / name).write_bytes(content)
    # Git for Windows may write CRLF; saved tuning results must not look stale because of it.
    assert data.splits_sha256(tmp_path / "lf.json") == data.splits_sha256(tmp_path / "crlf.json")
    assert data.splits_sha256() == data.splits_sha256(tmp_path / "lf.json")


def test_similar_pairs():
    a = pd.DataFrame({"text": ["where is my card", "top up failed"], "label": ["x", "y"]})
    b = pd.DataFrame({"text": ["my card where is", "where is my new card", "hello"], "label": ["x", "x", "z"]})
    pairs = data.similar_pairs(a, b, threshold=0.8)
    assert pairs[["id_a", "id_b", "jaccard"]].values.tolist() == [[0, 0, 1.0], [0, 1, 0.8]]


def test_audit_summary(splits, tmp_path):
    data.write_audit_sheets(splits, tmp_path)
    assert data.audit_summary(tmp_path) == {"messages": 154, "reviewed": {"A": 0, "B": 0}, "complete": False}
    for reviewer, flip in (("A", 0), ("B", 2)):
        sheet = pd.read_csv(data.audit_sheet_path(reviewer, tmp_path), index_col="id", keep_default_na=False)
        sheet["verdict"] = "correct"
        sheet.iloc[:flip, sheet.columns.get_loc("verdict")] = "wrong"
        sheet.to_csv(data.audit_sheet_path(reviewer, tmp_path))
    summary = data.audit_summary(tmp_path)
    assert summary["complete"] and summary["agreement"] == round(152 / 154, 4)
    assert len(summary["disagreements"]) == 2 and summary["both_wrong"] == 0
    assert data.write_audit_sheets(splits, tmp_path) == []  # filled sheets are not overwritten
