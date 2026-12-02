"""Phase 2 efficiency measurements for any method with the fit/predict contract.

For each method this records:

- model-loading time: constructing the model (and, in a fresh process, importing its module),
  which is where pretrained weights such as a sentence encoder should be loaded;
- fit time: one ``fit(texts, labels)`` call on the whole fitting set (for nearest neighbors,
  encoding and indexing the labeled messages; turn any embedding cache off when timing);
- latency per message: ``predict([text])`` one message at a time, the way a router sees
  traffic, after a few warm-up calls that are not counted; mean and 95th percentile;
- peak memory: the highest resident memory of the process across loading, fitting and
  predicting, and how far it rose above the level before loading the model. For a model
  whose fitting needs more memory than serving (full-data TF-IDF LR's solver, for one) this
  is a fit-time peak. Only meaningful in a process that has run nothing else, so
  ``measure`` leaves these empty unless asked, and ``measure_in_fresh_process`` fills them;
- cost per 1,000 messages: mean latency times 1,000, at the stated hourly hardware rate,
  assuming the machine handles messages one after another and does nothing else.

Latency messages come from the validation set, never the test set.

Typical use from the notebook::

    from routing.timing import measure_in_fresh_process
    measure_in_fresh_process("routing.baselines:TfidfLogReg", {"C": 100.0},
                             condition="full", hourly_rate_usd=0.10)

Phase 3 routers go through ``timing_router``, which turns the embedding cache off and
loads the encoder up front::

    measure_in_fresh_process("routing.timing:timing_router", {"kind": "knn", "k": 1},
                             condition="fewshot", seed=0, hourly_rate_usd=0.10)

or from a shell::

    python -m routing.timing routing.baselines:TfidfLogReg --kwargs '{"C": 100}' \\
        --condition full --hourly-rate 0.10
"""

from __future__ import annotations

import argparse
import gc
import importlib
import json
import os
import platform
import subprocess
import sys
import time
from collections.abc import Callable, Sequence

import numpy as np

from routing.data import FEWSHOT_SEEDS, ROOT, Splits, load_splits

N_WARMUP = 20
N_LATENCY = 300
LATENCY_SAMPLE_SEED = 301


# ------------------------------------------------------------------------ memory

def peak_rss_bytes() -> int:
    """Highest resident memory this process has used since it started (standard library only)."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):  # PROCESS_MEMORY_COUNTERS
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in (
                    "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                    "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                    "PagefileUsage", "PeakPagefileUsage")
            ]

        kernel32, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        counters = Counters(cb=ctypes.sizeof(Counters))
        if not psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            raise OSError(ctypes.get_last_error(), "GetProcessMemoryInfo failed")
        return int(counters.PeakWorkingSetSize)

    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak) if sys.platform == "darwin" else int(peak) * 1024  # Linux reports KiB


def cpu_name(system: str = sys.platform) -> str:
    """Marketing name of the CPU, e.g. "Apple M2 Pro" or "AMD Ryzen 7 ...".

    ``platform.processor()`` gives only "arm" on Apple Silicon and a family/model code on
    Windows, so ask the operating system and fall back to that when it cannot say.
    """
    try:
        if system == "darwin":
            done = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                  capture_output=True, text=True, timeout=5)
            if done.returncode == 0 and done.stdout.strip():
                return done.stdout.strip()
        elif system == "win32":
            import winreg

            key_path = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key_path) as key:
                return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        elif system.startswith("linux"):
            with open("/proc/cpuinfo", encoding="utf-8") as stream:
                for line in stream:
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return platform.processor() or platform.machine()


def hardware() -> str:
    """Short description of the machine, to state next to the hourly rate."""
    return (f"{cpu_name()} ({platform.machine()}); {os.cpu_count()} logical CPUs; "
            f"{platform.system()} {platform.release()}; Python {platform.python_version()}")


def cost_per_1000(mean_latency_s: float, hourly_rate_usd: float) -> float:
    """USD to route 1,000 messages one after another at ``hourly_rate_usd`` per machine-hour."""
    return mean_latency_s * 1000 / 3600 * hourly_rate_usd


# ------------------------------------------------------------------------- data

def fitting_set(splits: Splits, condition: str, seed: int | None = None) -> tuple[list[str], list[str]]:
    """Texts and labels for ``condition`` "full" (no seed) or "fewshot" (a seed in FEWSHOT_SEEDS)."""
    if condition == "full":
        frame = splits.train
    elif condition == "fewshot":
        if seed not in FEWSHOT_SEEDS:
            raise ValueError(f"fewshot needs a seed from {FEWSHOT_SEEDS}, got {seed!r}")
        frame = splits.fewshot(seed)
    else:
        raise ValueError(f"condition must be 'full' or 'fewshot', got {condition!r}")
    return frame["text"].tolist(), frame["label"].tolist()


def latency_texts(splits: Splits, n: int = N_WARMUP + N_LATENCY) -> list[str]:
    """A fixed random sample of validation messages for timing predictions."""
    return splits.val.sample(n=n, random_state=LATENCY_SAMPLE_SEED)["text"].tolist()


# ---------------------------------------------------------------------- measuring

def measure(
    factory: Callable[[], object],
    fit_texts: Sequence[str],
    fit_labels: Sequence[str],
    texts: Sequence[str],
    *,
    hourly_rate_usd: float,
    n_warmup: int = N_WARMUP,
    name: str | None = None,
    record_memory: bool = False,
) -> dict:
    """Time loading, fitting, and per-message prediction for one method, in this process.

    ``factory()`` must return an unfitted model with ``fit`` and ``predict``. The first
    ``n_warmup`` of ``texts`` warm the model up; the rest are timed one at a time.
    Set ``record_memory`` only in a process that has run nothing else (see the module docstring).
    """
    if len(texts) <= n_warmup:
        raise ValueError(f"need more than n_warmup={n_warmup} texts, got {len(texts)}")
    gc.collect()
    rss_before = peak_rss_bytes()

    start = time.perf_counter()
    model = factory()
    load_s = time.perf_counter() - start

    start = time.perf_counter()
    model.fit(list(fit_texts), list(fit_labels))
    fit_s = time.perf_counter() - start

    for text in texts[:n_warmup]:
        model.predict([text])
    latencies = []
    for text in texts[n_warmup:]:
        start = time.perf_counter()
        prediction = model.predict([text])
        latencies.append(time.perf_counter() - start)
        if len(prediction) != 1:
            raise ValueError(f"predict([text]) returned {len(prediction)} labels, expected 1")
    rss_peak = peak_rss_bytes()

    mean_s = float(np.mean(latencies))
    mib = 2 ** 20
    return {
        "method": name or getattr(factory, "__name__", repr(factory)),
        "n_fit": len(fit_texts),
        "load_s": load_s,
        "fit_s": fit_s,
        "latency_mean_ms": mean_s * 1e3,
        "latency_p95_ms": float(np.percentile(latencies, 95)) * 1e3,
        "n_latency": len(latencies),
        "n_warmup": n_warmup,
        "peak_memory_mb": rss_peak / mib if record_memory else None,
        "peak_memory_increase_mb": (rss_peak - rss_before) / mib if record_memory else None,
        "hourly_rate_usd": hourly_rate_usd,
        "cost_per_1000_usd": cost_per_1000(mean_s, hourly_rate_usd),
        "hardware": hardware(),
    }


ROUTER_KINDS = ("knn", "embedding_logreg")


def timing_router(kind: str = "knn", k: int = 1, C: float = 10.0):
    """A Phase 3 router built for timing, without changing ``routing.knn``.

    - ``FrozenEncoder(use_cache=False)``: fitting encodes every fitting message and each
      prediction encodes its message, instead of reading or writing the disk cache.
    - The sentence encoder is loaded here rather than on first use, so its loading time is
      counted as model loading, not as fit time.

    ``kind`` is "knn" (uses ``k``) or "embedding_logreg" (uses ``C``), as in results/phase3.
    """
    if kind not in ROUTER_KINDS:
        raise ValueError(f"kind must be one of {ROUTER_KINDS}, got {kind!r}")
    # Imported here so that, in a fresh process, importing torch counts as loading.
    from routing.knn import EmbeddingLogisticRouter, FrozenEncoder, NearestNeighborRouter

    encoder = FrozenEncoder(use_cache=False)
    encoder._load_model()  # FrozenEncoder only loads lazily; it has no public eager hook.
    if kind == "knn":
        return NearestNeighborRouter(k=k, encoder=encoder)
    return EmbeddingLogisticRouter(C=C, encoder=encoder)


def _resolve(spec: str) -> Callable[..., object]:
    """``"package.module:Name"`` -> the object it names."""
    module, _, attr = spec.partition(":")
    if not attr:
        raise ValueError(f"expected 'module:Name', got {spec!r}")
    return getattr(importlib.import_module(module), attr)


def measure_spec(
    spec: str,
    kwargs: dict | None = None,
    *,
    condition: str,
    seed: int | None = None,
    hourly_rate_usd: float,
    n_latency: int = N_LATENCY,
    n_warmup: int = N_WARMUP,
    record_memory: bool = False,
    splits: Splits | None = None,
) -> dict:
    """``measure`` for a method named by import path. Importing its module counts as loading."""
    kwargs = kwargs or {}
    splits = splits or load_splits()
    fit_texts, fit_labels = fitting_set(splits, condition, seed)
    texts = latency_texts(splits, n_warmup + n_latency)
    result = measure(lambda: _resolve(spec)(**kwargs), fit_texts, fit_labels, texts,
                     hourly_rate_usd=hourly_rate_usd, n_warmup=n_warmup,
                     name=spec.partition(":")[2], record_memory=record_memory)
    return {**result, "kwargs": kwargs, "condition": condition, "seed": seed}


def measure_in_fresh_process(
    spec: str,
    kwargs: dict | None = None,
    *,
    condition: str,
    seed: int | None = None,
    hourly_rate_usd: float,
    n_latency: int = N_LATENCY,
    n_warmup: int = N_WARMUP,
) -> dict:
    """``measure_spec`` in a new Python process, so peak memory belongs to this method alone.

    The method must be importable, e.g. ``"routing.knn:KNNClassifier"`` with its keyword
    arguments in ``kwargs`` (JSON-serializable).
    """
    command = [sys.executable, "-m", "routing.timing", spec, "--kwargs", json.dumps(kwargs or {}),
               "--condition", condition, "--hourly-rate", str(hourly_rate_usd),
               "--n-latency", str(n_latency), "--n-warmup", str(n_warmup)]
    if seed is not None:
        command += ["--seed", str(seed)]
    done = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"timing {spec} failed:\n{done.stderr}")
    return json.loads(done.stdout.strip().splitlines()[-1])


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Time one fit/predict method in this (fresh) process.")
    parser.add_argument("spec", help="module:Name of the model class or factory")
    parser.add_argument("--kwargs", default="{}", help="JSON keyword arguments for the factory")
    parser.add_argument("--condition", choices=("full", "fewshot"), required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--hourly-rate", type=float, required=True, help="hardware cost in USD per hour")
    parser.add_argument("--n-latency", type=int, default=N_LATENCY)
    parser.add_argument("--n-warmup", type=int, default=N_WARMUP)
    args = parser.parse_args(argv)
    result = measure_spec(args.spec, json.loads(args.kwargs), condition=args.condition, seed=args.seed,
                          hourly_rate_usd=args.hourly_rate, n_latency=args.n_latency,
                          n_warmup=args.n_warmup, record_memory=True)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
