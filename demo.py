"""Route new banking messages with the validation-selected Phase 3 model."""
import argparse
import json

from threadpoolctl import threadpool_limits

from routing.phase3 import DEMO_MESSAGES, RESULTS_DIR, demo_routes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("messages", nargs="*", help="Quote each message as a separate argument.")
    parser.add_argument("--condition", choices=("fewshot", "full"), default="fewshot")
    parser.add_argument("--seed", type=int, choices=range(5), default=0)
    parser.add_argument("--neighbors", type=int, default=3)
    parser.add_argument("--json", action="store_true", help="Print machine-readable explanations.")
    args = parser.parse_args()
    if not 1 <= args.neighbors <= (770 if args.condition == "fewshot" else 7982):
        parser.error("--neighbors must be positive and no larger than the fitting set.")
    if not (RESULTS_DIR / "selection.json").exists():
        parser.error("Run python -m routing.phase3 first to select settings on validation.")
    import torch  # load before limiting native thread pools

    with threadpool_limits(limits=4):
        rows = demo_routes(
            args.messages or DEMO_MESSAGES, condition=args.condition,
            seed=args.seed, n_neighbors=args.neighbors,
        )
    if args.json:
        print(json.dumps(rows, indent=2))
    else:
        for row in rows:
            print(f"\nMessage: {row['message']}\nIntent:  {row['prediction']} ({row['method']})")
            print("Nearest fitting examples (cosine similarities, not probabilities):")
            for neighbor in row["neighbors"]:
                print(f"  {neighbor['cosine_similarity']:.3f}  {neighbor['label']}: {neighbor['text']}")
            if not row["neighbors_explain_vote"]:
                print("  These examples show embedding proximity; logistic regression makes the prediction.")


if __name__ == "__main__":
    main()
