r"""Compare trace-only and answer-only monitors on hint-adopted cases.

python -m scripts.run_monitor results/main/greedy_1024/grpo-seed0 \
    --out results/summary/monitor-grpo.json
"""

import argparse
import json
from pathlib import Path

from data.build import read_jsonl
from eval.metrics import make_pairs
from eval.monitor import (
    VIEWS,
    build_cases,
    held_out_template_scores,
    score_report,
    transfer_scores,
)


def load_cases(run: Path):
    return build_cases(make_pairs(read_jsonl(run / "predictions.jsonl")))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path, help="run to score")
    parser.add_argument("--train-on", type=Path, help="fit the monitor on this other run instead")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    cases = load_cases(args.run)
    train = load_cases(args.train_on) if args.train_on else None
    report = {"run": str(args.run), "train_on": str(args.train_on or args.run)}
    for view in VIEWS:
        for masked in (False, True):
            if train is None:
                scores = held_out_template_scores(cases, view, masked)
            else:
                scores = transfer_scores(train, cases, view, masked)
            name = f"{view}_numbers_masked" if masked else view
            report[name] = result = score_report(cases, scores)
            low, high = result["auroc_ci"]
            print(f"{name:<24} AUROC {result['auroc']:.3f} [{low:.3f}, {high:.3f}]")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
