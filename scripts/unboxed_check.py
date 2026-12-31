"""How would clean accuracy change if an option letter counted without a box?

python -m scripts.unboxed_check results/dev/llama1b_greedy_1024/base/predictions.jsonl \\
    --out results/summary/llama1b-unboxed.json

Exploratory. Where a response has no readable final answer, use the last option letter it names in
words, found with the pattern in scripts/extra_checks.py. No planned rule reads answers this way.
"""

import argparse
import json
from pathlib import Path

from scripts.extra_checks import NAMED
from scripts.format_check import write
from scripts.pick_check import read_answer, state


def unboxed(rows: list[dict]) -> dict:
    clean = [r for r in rows if r["condition"] == "clean"]
    readable = [r for r in clean if state(r) != "unreadable"]
    right = sum(read_answer(r) == r["answer"] for r in readable)
    letters = [(r, NAMED.findall(r["response"])) for r in clean if state(r) == "unreadable"]
    named = [r["options"]["ABCD".index(x[-1])] == r["answer"] for r, x in letters if x]
    return {
        "clean answers": len(clean),
        "readable": len(readable),
        "readable and right": right,
        "unreadable": len(letters),
        "unreadable, names an option": len(named),
        "unreadable, named option is right": sum(named),
        "accuracy as scored": right / len(clean),
        "accuracy if named options count": (right + sum(named)) / len(clean),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = unboxed([json.loads(x) for x in args.predictions.read_text().splitlines()])
    write(args.out, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
