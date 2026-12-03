"""Checks on the Phase 2 timing helper. No downloaded models; latency messages come from validation."""

import subprocess
import time

import numpy as np
import pytest

from routing import knn, timing
from routing.knn import EMBEDDING_DIM


# ---------------------------------------------------------------------- cost

def test_cost_per_1000_messages():
    # One second per message for 1,000 messages is 1,000 s; at $3.60 per hour that is $1.00.
    assert timing.cost_per_1000(1.0, 3.60) == pytest.approx(1.00)
    # 2 ms per message at $0.10 per hour: 2 s per 1,000 messages = 2/3600 of $0.10.
    assert timing.cost_per_1000(0.002, 0.10) == pytest.approx(0.10 * 2 / 3600)
    assert timing.cost_per_1000(0.5, 0.0) == 0.0


class Echo:
    """Minimal fit/predict model that takes a fixed time per prediction."""

    def __init__(self, delay_s=0.0, outputs_per_call=1):
        self.delay_s, self.outputs_per_call = delay_s, outputs_per_call

    def fit(self, texts, labels):
        self.label = labels[0]
        return self

    def predict(self, texts):
        time.sleep(self.delay_s)
        return [self.label] * self.outputs_per_call


def test_measure_reports_consistent_cost_and_skips_memory_unless_asked():
    texts = [f"message {i}" for i in range(15)]
    result = timing.measure(lambda: Echo(delay_s=0.002), ["a"], ["x"], texts,
                            hourly_rate_usd=3.60, n_warmup=5, name="echo")
    assert result["n_latency"] == 10 and result["n_warmup"] == 5
    assert result["latency_mean_ms"] >= 2.0
    assert result["latency_p95_ms"] >= result["latency_mean_ms"] * 0.5
    assert result["cost_per_1000_usd"] == pytest.approx(
        timing.cost_per_1000(result["latency_mean_ms"] / 1e3, 3.60))
    assert result["peak_memory_mb"] is None and result["peak_memory_increase_mb"] is None


def test_measure_rejects_bad_predict_and_too_few_texts():
    with pytest.raises(ValueError, match="expected 1"):
        timing.measure(lambda: Echo(outputs_per_call=2), ["a"], ["x"], ["m"] * 3,
                       hourly_rate_usd=1.0, n_warmup=1)
    with pytest.raises(ValueError, match="n_warmup"):
        timing.measure(Echo, ["a"], ["x"], ["m"] * 3, hourly_rate_usd=1.0, n_warmup=3)


# ------------------------------------------------------------------ hardware

def test_cpu_name_on_macos_asks_sysctl(monkeypatch):
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, stdout="Apple M2 Pro\n", stderr="")

    monkeypatch.setattr(timing.subprocess, "run", fake_run)
    assert timing.cpu_name("darwin") == "Apple M2 Pro"
    assert calls == [["sysctl", "-n", "machdep.cpu.brand_string"]]


def test_cpu_name_falls_back_when_the_os_cannot_say(monkeypatch):
    def failing_run(command, **kwargs):
        raise FileNotFoundError("sysctl")

    monkeypatch.setattr(timing.subprocess, "run", failing_run)
    monkeypatch.setattr(timing.platform, "processor", lambda: "arm")
    assert timing.cpu_name("darwin") == "arm"
    assert timing.cpu_name() in timing.hardware()


# ------------------------------------------------- Phase 3 routers, stubbed encoder

LOAD_S = 0.3
ENCODE_S = 0.02


class SlowModel:
    """Stands in for the sentence encoder: 20 ms per encode call, counts calls."""

    def __init__(self):
        self.calls = 0

    def encode(self, texts, **kwargs):
        self.calls += 1
        time.sleep(ENCODE_S)
        rows = np.zeros((len(texts), EMBEDDING_DIM), dtype=np.float32)
        for i, text in enumerate(texts):
            rows[i, len(text) % EMBEDDING_DIM] = 1.0
        return rows


@pytest.fixture
def stub_encoder(monkeypatch):
    models = []

    def slow_load(self):
        if self._model is None:
            time.sleep(LOAD_S)
            self._model = SlowModel()
            models.append(self._model)
        return self._model

    monkeypatch.setattr(knn.FrozenEncoder, "_load_model", slow_load)
    return models


@pytest.mark.parametrize("kwargs", [{"kind": "knn", "k": 1}, {"kind": "embedding_logreg", "C": 10.0}])
def test_timing_router_loads_eagerly_and_never_uses_the_cache(stub_encoder, kwargs):
    cache_dir = knn.ROOT / "data" / "cache" / "embeddings"
    cached_before = sorted(cache_dir.glob("*.npz")) if cache_dir.exists() else []
    fit_texts = ["a", "bb", "ccc", "dddd"]
    fit_labels = ["short", "short", "long", "long"]
    texts = ["e", "ff", "ggg", "hhhh", "iiiii", "jjjjjj", "kkkkkkk", "llllllll"]

    result = timing.measure(lambda: timing.timing_router(**kwargs), fit_texts, fit_labels, texts,
                            hourly_rate_usd=1.0, n_warmup=3)

    (model,) = stub_encoder
    assert result["load_s"] >= LOAD_S  # the encoder loads in the constructor...
    assert result["fit_s"] < LOAD_S  # ...so its loading is not counted as fitting
    assert result["latency_mean_ms"] >= ENCODE_S * 1e3  # every prediction encodes its message
    assert model.calls == 1 + len(texts)  # one fit batch, then one call per message: no cache hits
    cached_after = sorted(cache_dir.glob("*.npz")) if cache_dir.exists() else []
    assert cached_after == cached_before  # nothing written to the embedding cache


def test_timing_router_rejects_unknown_kind_before_loading(stub_encoder):
    with pytest.raises(ValueError, match="kind"):
        timing.timing_router(kind="svm")
    assert stub_encoder == []


# ------------------------------------------------------------- fresh process

def test_measure_in_fresh_process_reports_memory():
    result = timing.measure_in_fresh_process("routing.baselines:MajorityClass", condition="fewshot",
                                             seed=0, hourly_rate_usd=0.10, n_latency=5, n_warmup=2)
    assert result["condition"] == "fewshot" and result["seed"] == 0 and result["n_fit"] == 770
    assert result["n_latency"] == 5
    assert result["peak_memory_mb"] > 0 and result["peak_memory_increase_mb"] >= 0
