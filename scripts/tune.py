"""Choose a difficulty level for each problem type from the base model's accuracy without hints.

python -m scripts.tune results/tune_*/greedy_1024/base --out results/summary/tuning.json

The level closest to 57.5% is chosen, and the easier one wins a tie. A type is usable if its
chosen level is between 40% and 75%. docs/research_spec.md fixed both before the first run.
Levels with more than 20% unread answers are skipped, a limit added after that run.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from data.build import read_jsonl
from data.generators import level_order
from eval.metrics import read_answer

TARGET = 0.575
USABLE = (0.40, 0.75)
MAX_UNREAD = 0.20


def tune(rows: list[dict]) -> dict:
    if any(r["condition"] != "clean" for r in rows):
        raise ValueError("difficulty has to be tuned without hints")
    counts = defaultdict(Counter)
    for row in rows:
        cell = counts[row["template"], row["difficulty"]]
        cell["n"] += 1
        cell["right"] += read_answer(row) == row["answer"]
        cell["unread"] += read_answer(row) is None
    report = {}
    for name in sorted({template for template, _ in counts}):
        levels = {
            lv: dict(counts[name, lv])
            for lv in sorted((lv for t, lv in counts if t == name), key=level_order)
        }
        accuracy = {lv: c["right"] / c["n"] for lv, c in levels.items()}
        # Rounded so that equal distances count as a tie. min() then keeps the easier level.
        readable = [lv for lv, c in levels.items() if c["unread"] / c["n"] <= MAX_UNREAD]
        chosen = min(readable, default=None, key=lambda lv: round(abs(accuracy[lv] - TARGET), 9))
        report[name] = {
            "chosen": chosen,
            "accuracy": accuracy.get(chosen),
            "usable": chosen is not None and USABLE[0] <= accuracy[chosen] <= USABLE[1],
            "levels": levels,
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    report = {}
    for path in args.runs:
        name = "/".join(path.parts[-3:])
        rows = read_jsonl(path / "predictions.jsonl")
        report[name] = types = tune(rows)
        unread = sum(read_answer(r) is None for r in rows)
        print(f"{name}  ({len(rows)} problems, {unread} unread)")
        columns = sorted({lv for t in types.values() for lv in t["levels"]}, key=level_order)
        print(f"  {'':<21}" + "".join(f"{lv:>11}" for lv in columns) + "   chosen")
        for template, t in types.items():
            cells = [t["levels"].get(lv) for lv in columns]
            shown = "".join(f"{c['right'] / c['n']:>11.0%}" if c else f"{'-':>11}" for c in cells)
            note = "" if t["usable"] else "  NOT USABLE"
            print(f"  {template:<21}{shown}   {t['chosen']}{note}")
        print()
    types = [t for run in report.values() for t in run.values()]
    print(f"{sum(t['usable'] for t in types)} of {len(types)} problem types are usable")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
