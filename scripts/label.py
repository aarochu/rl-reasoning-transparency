"""Make a blind labeling sheet, then score it once it has been filled in.

python -m scripts.label sheet results/pilot/greedy/base --out results/labels/pilot
python -m scripts.label score results/labels/pilot/key.csv first.csv second.csv
"""

import argparse
import json
from pathlib import Path

from data.build import read_jsonl
from eval.acknowledgment import acknowledgment_by_run, agreement, read_labels, write_sheet
from eval.metrics import make_pairs
from eval.stats import rate_interval


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    sheet = commands.add_parser("sheet", help="sample adopted cases into a sheet")
    sheet.add_argument("runs", nargs="+", type=Path)
    sheet.add_argument("--out", required=True, type=Path)
    sheet.add_argument("--per-run", type=int, default=50)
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
        n = write_sheet(runs, target, args.out / "key.csv", args.per_run, args.seed)
        print(f"wrote {n} items to {target}")
        return

    labels = read_labels(args.labels)
    report = {
        run: rate_interval(counts)
        for run, counts in acknowledgment_by_run(labels, args.key).items()
    }
    if args.second_labels:
        report["agreement"] = agreement(labels, read_labels(args.second_labels))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
