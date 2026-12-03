"""Time both Phase 2 baselines in both conditions and save the results.

Each method runs in its own fresh process, so peak memory is meaningful. Few-example
timings use seed 0 (the five seeds have the same size, so timing differs little between them).
The C values come from results/phase2/selection.json, not from re-tuning.

    python scripts/time_baselines.py --hourly-rate 0.10

Writes results/phase2/timing.csv, which the notebook loads instead of re-timing.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from routing.baselines import load_selection  # noqa: E402
from routing.timing import measure_in_fresh_process  # noqa: E402

OUT = ROOT / "results" / "phase2" / "timing.csv"


def runs(chosen: dict[str, float]) -> list[tuple[str, str, dict, str, int | None]]:
    """(label, spec, kwargs, condition, seed) for every baseline and condition."""
    return [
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
    for method, spec, kwargs, condition, seed in runs(chosen):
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
