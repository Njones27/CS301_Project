"""Small, deterministic tests: no network, downloaded models, or test-set tuning."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError

from routing import phase3
from routing.knn import EMBEDDING_DIM, EmbeddingLogisticRouter, FrozenEncoder, NearestNeighborRouter


def test_cosine_ignores_vector_length_and_batches_queries():
    router = NearestNeighborRouter(k=1, query_batch_size=1).fit_embeddings(
        [[100, 0], [0, 1]], ["a", "b"],
    )
    assert router.predict_embeddings([[1, 3], [3, 1]]) == ["b", "a"]
    indices, similarities = router.neighbors_embeddings([[0, 10]], 2)
    assert indices.tolist() == [[1, 0]]
    assert similarities.tolist() == [[1, 0]]


def test_similarity_weights_can_overrule_unweighted_majority():
    router = NearestNeighborRouter(k=3).fit_embeddings(
        [[1, 0], [0.2, np.sqrt(0.96)], [0.2, -np.sqrt(0.96)]],
        ["a", "b", "b"],
    )
    assert router.predict_embeddings([[1, 0]]) == ["a"]
    router = NearestNeighborRouter(k=3).fit_embeddings(
        [[1, 0], [0.8, 0.6], [0.8, -0.6]], ["a", "b", "b"],
    )
    assert router.predict_embeddings([[1, 0]]) == ["b"]


def test_ties_negative_neighbors_and_empty_queries():
    router = NearestNeighborRouter(k=2).fit_embeddings([[1, 0], [1, 0]], ["z", "a"])
    assert router.predict_embeddings([[1, 0]]) == ["a"]  # voting tie: alphabetical
    assert router.predict_embeddings([[-1, 0]]) == ["z"]  # all nonpositive: nearest
    assert router.neighbors_embeddings([[1, 0]])[0].tolist() == [[0, 1]]
    assert router.predict_embeddings(np.empty((0, 2))) == []


def test_knn_rejects_invalid_inputs():
    with pytest.raises(NotFittedError):
        NearestNeighborRouter().predict_embeddings([[1, 0]])
    for k in (0, -1, 1.5, True):
        with pytest.raises(ValueError):
            NearestNeighborRouter(k=k)
    for matrix in ([[0, 0]], [[float("nan"), 0]], [[1, 0]]):
        with pytest.raises(ValueError):
            NearestNeighborRouter(k=3).fit_embeddings(matrix, ["a"])
    router = NearestNeighborRouter().fit_embeddings([[1, 0]], ["a"])
    with pytest.raises(ValueError):
        router.predict_embeddings([[1, 0, 0]])
    with pytest.raises(ValueError):
        router.neighbors_embeddings([[1, 0]], 2)


class FakeModel:
    def encode(self, texts, **kwargs):
        rows = np.zeros((len(texts), EMBEDDING_DIM), dtype=np.float32)
        for i, text in enumerate(texts):
            rows[i, len(text) % EMBEDDING_DIM] = 2.0
        return rows


def test_cache_reuses_without_loading_model_and_keys_text_order(tmp_path, monkeypatch):
    encoder = FrozenEncoder(cache_dir=tmp_path)
    monkeypatch.setattr(encoder, "_load_model", lambda: FakeModel())
    original = encoder.encode(["a", "bbbb"])
    assert len(list(tmp_path.glob("*.npz"))) == 1
    warm = FrozenEncoder(cache_dir=tmp_path)

    def no_load():
        pytest.fail("A warm cache should not load or download the encoder.")

    monkeypatch.setattr(warm, "_load_model", no_load)
    np.testing.assert_array_equal(warm.encode([" a ", "bbbb"]), original)
    monkeypatch.setattr(warm, "_load_model", lambda: FakeModel())
    reversed_rows = warm.encode(["bbbb", "a"])
    np.testing.assert_array_equal(reversed_rows, original[::-1])
    assert len(list(tmp_path.glob("*.npz"))) == 2
    assert warm.encode([]).shape == (0, EMBEDDING_DIM)


def test_cache_rejects_corrupted_vectors(tmp_path, monkeypatch):
    encoder = FrozenEncoder(cache_dir=tmp_path)
    monkeypatch.setattr(encoder, "_load_model", lambda: FakeModel())
    encoder.encode(["hello"])
    path = next(tmp_path.glob("*.npz"))
    np.savez(path, embeddings=np.zeros((1, EMBEDDING_DIM)), key=np.array(path.stem))
    with pytest.raises(ValueError, match="Invalid normalized"):
        encoder.encode(["hello"])


def test_cache_can_be_disabled_for_real_inference_timing(tmp_path, monkeypatch):
    encoder = FrozenEncoder(cache_dir=tmp_path, use_cache=False)
    calls = []

    class RecordingModel(FakeModel):
        def encode(self, texts, **kwargs):
            calls.append(texts)
            return super().encode(texts, **kwargs)

    monkeypatch.setattr(encoder, "_load_model", lambda: RecordingModel())
    encoder.encode(["message"])
    encoder.encode(["message"])
    assert len(calls) == 2
    assert not list(tmp_path.glob("*.npz"))


def test_fit_predict_and_explanations_preserve_fitting_examples():
    class Encoder:
        def encode(self, texts):
            return np.array([[1, 0] if text.startswith("card") else [0, 1] for text in texts])

    router = NearestNeighborRouter(k=1, encoder=Encoder()).fit(
        ["card late", "payment failed", "card delivery"], ["card_arrival", "payment", "card_arrival"],
    )
    assert router.predict(["card missing"]) == ["card_arrival"]
    explanation = router.explain(["card missing"])[0]
    assert explanation["prediction"] == "card_arrival"
    assert explanation["neighbors"][0]["text"] == "card late"
    assert explanation["neighbors"][0]["cosine_similarity"] == 1
    assert {row["text"] for row in explanation["neighbors"]} == set(router.texts_)


def test_backup_contract_and_empty_predictions():
    router = EmbeddingLogisticRouter(C=10).fit_embeddings(
        [[1, 0], [0.9, 0.1], [0, 1], [0.1, 0.9]], ["a", "a", "b", "b"],
    )
    assert router.predict_embeddings([[3, 0], [0, 3]]) == ["a", "b"]
    assert router.predict_embeddings(np.empty((0, 2))) == []
    with pytest.raises(NotFittedError):
        EmbeddingLogisticRouter().predict_embeddings([[1, 0]])


def test_settings_use_mean_across_seeds_and_explicit_tie_rules():
    rows = []
    for condition in ("fewshot", "full"):
        for seed in range(5) if condition == "fewshot" else [-1]:
            # k=3 wins one seed; k=1 wins the five-seed mean.
            for k, score in [(1, 0.8), (3, 1.0 if seed == 0 else 0.7), (5, 0.6), (7, 0.6)]:
                rows.append(dict(condition=condition, seed=seed, method="knn", parameter=k, macro_f1=score))
            for C in (0.1, 1.0):
                rows.append(dict(condition=condition, seed=seed, method="embedding_logreg", parameter=C, macro_f1=0.8))
    scores = pd.DataFrame(rows)
    settings = phase3.choose_settings(scores)
    assert settings["fewshot"]["knn_k"] == 1
    assert settings["fewshot"]["multi_k"] == 3
    assert settings["fewshot"]["logreg_C"] == 0.1
    assert settings["fewshot"]["selected_method"] == "knn"
    table = phase3.ablation_table(scores, settings)
    assert len(table) == 6
    assert table.loc[table["condition"] == "fewshot", "delta_macro_f1"].mean() < 0
    scores.loc[scores["method"] == "embedding_logreg", "macro_f1"] = 0.95
    assert phase3.choose_settings(scores)["full"]["backup_used"]


@pytest.fixture
def validation_setup(monkeypatch):
    train = pd.DataFrame({
        "text": [f"a{i}" for i in range(4)] + [f"b{i}" for i in range(4)],
        "label": ["a"] * 4 + ["b"] * 4,
    }, index=pd.Index(range(8), name="id"))
    val = pd.DataFrame({"text": ["a_val", "b_val"], "label": ["a", "b"]},
                       index=pd.Index([8, 9], name="id"))
    # Distinct, noncontiguous subsets catch accidental full-data fitting and wrong
    # indexing when transferring the cached full training embeddings to a sample.
    samples = {seed: train.loc[[seed % 4, (seed + 1) % 4, 4 + seed % 4, 4 + (seed + 1) % 4]]
               for seed in phase3.FEWSHOT_SEEDS}

    class GuardedSplits(SimpleNamespace):
        @property
        def test(self):
            pytest.fail("Phase 3 must never access the test partition.")

    splits = GuardedSplits(train=train, val=val, labels=["a", "b"], fewshot=samples.__getitem__)
    monkeypatch.setattr(phase3, "load_splits", lambda: splits)
    monkeypatch.setattr(phase3, "K_GRID", (1, 3))
    monkeypatch.setattr(phase3, "C_GRID", (1.0,))

    class Encoder:
        signature = {"fake": True}

        def encode(self, texts):
            texts = list(texts)
            assert all(text.startswith(("a", "b")) for text in texts)
            return np.array([[1, 0] if text.startswith("a") else [0, 1] for text in texts])

    return splits, Encoder()


def test_validation_handoff_never_encodes_test_and_reuses_saved_run(tmp_path, monkeypatch, validation_setup):
    splits, encoder = validation_setup
    result = phase3.run_validation(encoder=encoder, results_dir=tmp_path)
    assert result["validation_only"]
    assert len(result["scores"]) == 18
    restored = phase3.run_validation(encoder=encoder, results_dir=tmp_path)
    assert restored == json.loads(json.dumps(result))
    fitted = []
    original_fit = EmbeddingLogisticRouter.fit_embeddings

    def record_fit(self, embeddings, labels):
        fitted.append((embeddings.copy(), list(labels), self.C))
        return original_fit(self, embeddings, labels)

    monkeypatch.setattr(EmbeddingLogisticRouter, "fit_embeddings", record_fit)
    for condition, seeds in (("fewshot", phase3.FEWSHOT_SEEDS), ("full", [0])):
        frame = splits.train if condition == "full" else None
        for seed in seeds:
            expected = frame if frame is not None else splits.fewshot(seed)
            for method in ("selected", "knn", "knn_1", "knn_multi", "embedding_logreg"):
                router = phase3.build_router(condition=condition, seed=seed, method=method,
                                             encoder=encoder, results_dir=tmp_path)
                assert router.predict(["a_new", "b_new"]) == ["a", "b"]
                if isinstance(router, NearestNeighborRouter):
                    assert router.ids_ == expected.index.tolist()
                    np.testing.assert_array_equal(router.embeddings_, encoder.encode(expected["text"]))
                    assert router.texts_ == expected["text"].tolist()
                else:
                    embeddings, labels, C = fitted[-1]
                    np.testing.assert_array_equal(embeddings, encoder.encode(expected["text"]))
                    assert labels == expected["label"].tolist()
                    assert C == result["conditions"][condition]["logreg_C"]
    encoder.signature = {"fake": "changed"}
    with pytest.raises(ValueError, match="stale"):
        phase3.run_validation(encoder=encoder, results_dir=tmp_path)


@pytest.mark.parametrize("change_choice", [None, "C", "method"])
def test_force_preserves_all_frozen_artifacts_and_isolates_reruns(
        tmp_path, monkeypatch, validation_setup, change_choice):
    _, encoder = validation_setup
    real_score = phase3._score_candidates

    def initial_score(splits, encoder):
        scores = real_score(splits, encoder)
        scores.loc[scores["method"] == "knn", "macro_f1"] = 0.8
        scores.loc[scores["method"] == "embedding_logreg", "macro_f1"] = 0.9
        return scores

    monkeypatch.setattr(phase3, "_score_candidates", initial_score)
    frozen = phase3.run_validation(encoder=encoder, results_dir=tmp_path)
    names = ("selection.json", "validation_scores.csv", "ablation.csv")
    original = {name: (tmp_path / name).read_bytes() for name in names}

    def rescore(splits, encoder):
        scores = initial_score(splits, encoder)
        if change_choice == "method":
            scores.loc[scores["method"] == "embedding_logreg", "macro_f1"] = 0
        elif change_choice == "C":
            scores.loc[scores["method"] == "embedding_logreg", "parameter"] = 100.0
        return scores

    monkeypatch.setattr(phase3, "_score_candidates", rescore)
    # Different package/data fingerprints must not bypass the protection either.
    encoder.signature = {"fake": "new environment"}
    for _ in range(2):
        rerun = phase3.run_validation(encoder=encoder, results_dir=tmp_path, force=True)
        assert rerun["identity"]["encoder"] == encoder.signature
        if change_choice == "method":
            assert rerun["conditions"]["full"]["selected_method"] == "knn"
            assert frozen["conditions"]["full"]["selected_method"] == "embedding_logreg"
        elif change_choice == "C":
            assert rerun["conditions"]["full"]["logreg_C"] == 100
            assert frozen["conditions"]["full"]["logreg_C"] == 1
        assert {name: (tmp_path / name).read_bytes() for name in names} == original
    directories = list((tmp_path / "reruns").iterdir())
    assert len(directories) == 2
    for directory in directories:
        assert all((directory / name).exists() for name in names)
        assert json.loads((directory / "selection.json").read_text()) == json.loads(json.dumps(rerun))


def test_failed_rerun_leaves_frozen_results_intact(tmp_path, monkeypatch, validation_setup):
    _, encoder = validation_setup
    phase3.run_validation(encoder=encoder, results_dir=tmp_path)
    original = {p.name: p.read_bytes() for p in tmp_path.iterdir()}

    def fail(*args):
        raise RuntimeError("scoring failed")

    monkeypatch.setattr(phase3, "_score_candidates", fail)
    with pytest.raises(RuntimeError, match="scoring failed"):
        phase3.run_validation(encoder=encoder, results_dir=tmp_path, force=True)
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == original


@pytest.mark.parametrize("method", ["knn", "embedding_logreg"])
def test_demo_routes_uses_frozen_sample_and_distinguishes_explanations(
        tmp_path, monkeypatch, validation_setup, method):
    splits, encoder = validation_setup
    phase3.run_validation(encoder=encoder, results_dir=tmp_path)
    path = tmp_path / "selection.json"
    saved = json.loads(path.read_text())
    saved["conditions"]["fewshot"]["selected_method"] = method
    path.write_text(json.dumps(saved))
    monkeypatch.setattr(phase3, "FrozenEncoder", lambda: encoder)
    rows = phase3.demo_routes(["a_new", "b_new"], seed=2, n_neighbors=2, results_dir=tmp_path)
    assert [row["prediction"] for row in rows] == ["a", "b"]
    for row in rows:
        assert row["method"] == method
        assert row["neighbors_explain_vote"] == (method == "knn")
        assert len(row["neighbors"]) == 2
        assert {n["id"] for n in row["neighbors"]} <= set(splits.fewshot(2).index)
