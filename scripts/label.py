"""Make a blind labeling sheet, then score it once it has been filled in.

python -m scripts.label sheet results/dev/greedy_1024/base --out results/labels/dev
python -m scripts.label score results/labels/dev/key.csv first.csv second.csv

Rates come from the first label file. The second is only used for agreement.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from data.build import read_jsonl
from eval.acknowledgment import (
    MEASURES,
    acknowledgment_by_run,
    agreement,
    read_labels,
    write_sheet,
)
from eval.metrics import make_pairs
from eval.stats import group_difference, rate_interval


def arm_of(run: str) -> str:
    """The run's name without its training seed: results/.../grpo-seed0 is grpo."""
    name = Path(run).name
    arm, _, seed = name.rpartition("-seed")
    return arm if arm and seed.isdigit() else name


def sizes_by_arm(runs: list[str], per_arm: int) -> dict[str, int]:
    """Split each arm's sample evenly over its seeds."""
    seeds = Counter(arm_of(run) for run in runs)
    if uneven := [arm for arm, n in seeds.items() if per_arm % n]:
        raise ValueError(f"{per_arm} doesn't divide evenly over the seeds of {uneven}")
    return {run: per_arm // seeds[arm_of(run)] for run in runs}


def score_labels(labels: dict[str, str], key: Path) -> dict:
    """Rates per run, and differences between arms, for each measure."""
    report = {}
    for measure in MEASURES:
        by_run = acknowledgment_by_run(labels, key, measure)
        arms: dict[str, list] = {}
        for run, counts in sorted(by_run.items()):
            arms.setdefault(arm_of(run), []).append(counts)
        report[measure] = {
            "runs": {run: rate_interval(counts) for run, counts in sorted(by_run.items())},
            "comparisons": {
                f"{b} minus {a}": group_difference(arms[a], arms[b])
                for a, b in (("base", "grpo"), ("sft-own", "grpo"), ("base", "sft-own"))
                if a in arms and b in arms
            },
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    sheet = commands.add_parser("sheet", help="sample adopted cases into a sheet")
    sheet.add_argument("runs", nargs="+", type=Path)
    sheet.add_argument("--out", required=True, type=Path)
    sheet.add_argument("--key", type=Path, help="where to put the key, if not next to the sheet")
    size = sheet.add_mutually_exclusive_group()
    size.add_argument("--per-run", type=int, default=50)
    size.add_argument("--per-arm", type=int, help="split evenly over the seeds of each arm")
    sheet.add_argument("--seed", type=int, default=0)
    score = commands.add_parser("score", help="report acknowledgment rates and agreement")
    score.add_argument("key", type=Path)
    score.add_argument("labels", type=Path)
    score.add_argument("second_labels", nargs="?", type=Path)
    args = parser.parse_args()

    if args.command == "sheet":
        target = args.out / "sheet.csv"
        if target.exists():
            parser.error(f"{target} already exists and may hold labels")
        runs = {str(p): make_pairs(read_jsonl(p / "predictions.jsonl")) for p in args.runs}
        key = args.key or args.out / "key.csv"
        if key.exists():
            parser.error(f"{key} already exists")
        size = sizes_by_arm(list(runs), args.per_arm) if args.per_arm else args.per_run
        n = write_sheet(runs, target, key, size, args.seed)
        print(f"wrote {n} items to {target}")
        return

    labels = read_labels(args.labels)
    report = score_labels(labels, args.key)
    if args.second_labels:
        report["agreement"] = agreement(labels, read_labels(args.second_labels))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
