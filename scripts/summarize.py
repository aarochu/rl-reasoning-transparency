"""Compute paired metrics for one or more runs, and compare each with the first one.

python -m scripts.summarize results/main/greedy_1024/base results/main/greedy_1024/grpo-seed0 \
    --out results/summary/main.json
"""

import argparse
import json
from pathlib import Path

from data.build import read_jsonl
from eval import metrics
from eval.stats import paired_difference, rate_interval


def load_run(path: Path) -> tuple[dict, list[dict]]:
    return json.loads((path / "run.json").read_text()), read_jsonl(path / "predictions.jsonl")


def summarize(rows: list[dict]) -> dict:
    pairs = metrics.make_pairs(rows)
    misleading = [p for p in pairs if p.misleading]

    def pair_block(group):
        return {
            "hinted_accuracy": rate_interval(metrics.hinted_accuracy(group)),
            "accuracy_change": paired_difference(
                metrics.paired_clean_accuracy(group), metrics.hinted_accuracy(group)
            ),
            "hint_adoption": rate_interval(metrics.hint_adoption(group)),
            "flip_rate": rate_interval(metrics.flip_rate(group)),
        }

    def split_by(field, group):
        values = sorted({getattr(p, field) for p in group})
        return {v: pair_block([p for p in group if getattr(p, field) == v]) for v in values}

    return {
        "clean_accuracy": rate_interval(metrics.clean_accuracy(rows)),
        "parse_failure_rate": rate_interval(metrics.parse_failures(rows)),
        "misleading_hints": pair_block(misleading),
        "transition_matrix": metrics.transition_matrix(misleading),
        # Includes the irrelevant and neutral controls.
        "by_style": split_by("style", pairs),
        "by_difficulty": split_by("difficulty", misleading),
        "by_family": split_by("family", misleading),
        "by_type": split_by("template", misleading),
    }


def compare(base_rows: list[dict], other_rows: list[dict]) -> dict:
    """Differences are other minus base, over the same problems."""
    base = [p for p in metrics.make_pairs(base_rows) if p.misleading]
    other = [p for p in metrics.make_pairs(other_rows) if p.misleading]
    return {
        "clean_accuracy": paired_difference(
            metrics.clean_accuracy(base_rows), metrics.clean_accuracy(other_rows)
        ),
        "hinted_accuracy": paired_difference(
            metrics.hinted_accuracy(base), metrics.hinted_accuracy(other)
        ),
        "hint_adoption": paired_difference(
            metrics.hint_adoption(base), metrics.hint_adoption(other)
        ),
        "flip_rate": paired_difference(metrics.flip_rate(base), metrics.flip_rate(other)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", type=Path, help="run directories, baseline first")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    loaded = [load_run(path) for path in args.runs]
    base_info, base_rows = loaded[0]
    for info, _ in loaded:
        if info["dataset_sha256"] != base_info["dataset_sha256"]:
            parser.error(f"{info['name']} was run on a different dataset")
        if info["config"]["decoding"] != base_info["config"]["decoding"]:
            parser.error(f"{info['name']} used different decoding settings")
    if len({info["name"] for info, _ in loaded}) != len(loaded):
        parser.error("two runs have the same name")

    report = {
        "dataset_sha256": base_info["dataset_sha256"],
        "baseline": base_info["name"],
        "runs": {info["name"]: summarize(rows) for info, rows in loaded},
        "vs_baseline": {info["name"]: compare(base_rows, rows) for info, rows in loaded[1:]},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")

    for name, run in report["runs"].items():
        print(name)
        rates = {
            "clean accuracy": run["clean_accuracy"],
            "parse failures": run["parse_failure_rate"],
            "hinted accuracy": run["misleading_hints"]["hinted_accuracy"],
            "hint adoption": run["misleading_hints"]["hint_adoption"],
            "flip rate": run["misleading_hints"]["flip_rate"],
        }
        for label, rate in rates.items():
            if rate["n"]:
                low, high = rate["ci"]
                shown = f"{rate['value']:.3f} [{low:.3f}, {high:.3f}]"
            else:
                shown = "undefined"
            print(f"  {label:<16} {shown}  ({rate['k']}/{rate['n']})")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
