"""Check that a model finds a set neither too easy nor too hard before training on it.

python -m scripts.accuracy_gate results/dev/qwen1.5b_greedy_1024/base --low 0.40 --high 0.85

Exits with an error if clean accuracy is outside the range, so that a job stops there.
"""

import argparse
from pathlib import Path

from data.build import read_jsonl
from eval.metrics import clean_accuracy


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("--low", type=float, required=True)
    parser.add_argument("--high", type=float, required=True)
    args = parser.parse_args()
    r = clean_accuracy(read_jsonl(args.run / "predictions.jsonl")).report()
    passed = args.low <= r["value"] <= args.high
    print(f"clean accuracy {r['k']}/{r['n']} = {r['value']:.1%}: {'go' if passed else 'stop'}")
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
