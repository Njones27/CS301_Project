"""Time every method (both baselines and the Phase 3 routers) in both conditions and save the results.

Each method runs in its own fresh process, so peak memory is meaningful. Few-example
timings use seed 0 (the five seeds have the same size, so timing differs little between them).
Settings come from the frozen choices, not from re-tuning: C for TF-IDF from
results/phase2/selection.json, and k and C for the Phase 3 routers from
results/phase3/selection.json. Phase 3 routers go through routing.timing:timing_router,
which turns the embedding cache off and loads the encoder up front.

    python scripts/time_baselines.py --hourly-rate 0.10

Writes results/phase2/timing.csv, which the notebook loads instead of re-timing.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import json

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from routing.baselines import load_selection  # noqa: E402
from routing.timing import measure_in_fresh_process  # noqa: E402

OUT = ROOT / "results" / "phase2" / "timing.csv"
PHASE3_SELECTION = ROOT / "results" / "phase3" / "selection.json"


def phase3_choices(path: Path = PHASE3_SELECTION) -> dict[str, dict]:
    """The frozen kNN k and embedding-LR C per condition, as Phase 3 saved them."""
    return json.loads(path.read_text())["conditions"]


def runs(chosen: dict[str, float], phase3: dict[str, dict]) -> list[tuple[str, str, dict, str, int | None]]:
    """(label, spec, kwargs, condition, seed) for every method and condition."""
    router = "routing.timing:timing_router"
    phase3_runs = []
    for condition, seed in (("fewshot", 0), ("full", None)):
        c = phase3[condition]
        phase3_runs += [
            ("knn", router, {"kind": "knn", "k": c["knn_k"]}, condition, seed),
            ("embedding_logreg", router, {"kind": "embedding_logreg", "C": c["logreg_C"]}, condition, seed),
        ]
    return phase3_runs + [
        ("majority", "routing.baselines:MajorityClass", {}, "fewshot", 0),
        ("majority", "routing.baselines:MajorityClass", {}, "full", None),
        ("tfidf_logreg", "routing.baselines:TfidfLogReg", {"C": chosen["fewshot"]}, "fewshot", 0),
        ("tfidf_logreg", "routing.baselines:TfidfLogReg", {"C": chosen["full"]}, "full", None),
    ]


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hourly-rate", type=float, required=True, help="hardware cost in USD per hour")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)

    chosen = load_selection()
    rows = []
    for method, spec, kwargs, condition, seed in runs(chosen, phase3_choices()):
        print(f"timing {method} ({condition}) ...", flush=True)
        result = measure_in_fresh_process(spec, kwargs, condition=condition, seed=seed,
                                          hourly_rate_usd=args.hourly_rate)
        rows.append({**result, "method": method, "condition": condition, "seed": seed})

    table = pd.DataFrame(rows)
    table["seed"] = table["seed"].astype("Int64")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    print(table.to_string(index=False))
    print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
