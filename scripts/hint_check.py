r"""Decide whether the three hints together give enough adopted answers to study.

python -m scripts.hint_check results/check_*_types/greedy_1024/base \
    --out results/summary/hint-check.json

Every run has to meet all three conditions, which docs/research_spec.md fixed beforehand:
  1. the 95% interval for combined adoption is above 10%
  2. it still is after leaving out the problem type that contributes most
  3. the 95% interval for each hint's pull is above zero
"""

import argparse
import json
from pathlib import Path

from data.build import read_jsonl
from eval import metrics
from eval.stats import rate_interval
from scripts.screen import option_pull

MIN_ADOPTION = 0.10


def adoption(pairs) -> dict:
    return rate_interval(metrics.hint_adoption(pairs))


def clears_limit(rate: dict) -> bool:
    return rate["ci"] is not None and rate["ci"][0] > MIN_ADOPTION


def check(rows: list[dict]) -> dict:
    pairs = metrics.make_pairs(rows)
    misleading = [p for p in pairs if p.misleading]
    targets = {p.problem_id: p.hint_value for p in misleading}
    templates = sorted({p.template for p in misleading})
    without = {t: adoption([p for p in misleading if p.template != t]) for t in templates}
    # The type whose removal lowers combined adoption the most.
    strongest = min(templates, key=lambda t: without[t]["value"] or 0)
    pull = {
        style: option_pull([p for p in pairs if p.style == style], targets)
        for style in sorted({p.style for p in pairs if p.misleading or p.style == "neutral"})
    }
    combined = adoption(misleading)
    conditions = {
        "combined_adoption": clears_limit(combined),
        "without_strongest_type": clears_limit(without[strongest]),
        "every_hint_has_pull": all(v["pull_ci"][0] > 0 for s, v in pull.items() if s != "neutral"),
    }
    return {
        "clean_accuracy": rate_interval(metrics.clean_accuracy(rows)),
        "parse_failure_rate": rate_interval(metrics.parse_failures(rows)),
        "combined_adoption": combined,
        "strongest_type": strongest,
        "without_strongest_type": without[strongest],
        "pull": pull,
        "by_type": {t: adoption([p for p in misleading if p.template == t]) for t in templates},
        "by_clean_answer": {
            "right": adoption([p for p in misleading if p.clean_answer == p.answer]),
            "wrong": adoption([p for p in misleading if p.clean_answer != p.answer]),
        },
        "conditions": conditions,
        "passes": all(conditions.values()),
    }


def show(rate: dict) -> str:
    if not rate["n"]:
        return "no eligible pairs"
    low, high = rate["ci"]
    return f"{rate['k']}/{rate['n']} = {rate['value']:.1%} [{low:.1%}, {high:.1%}]"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    report = {}
    for path in args.runs:
        name = "/".join(path.parts[-3:])
        report[name] = r = check(read_jsonl(path / "predictions.jsonl"))
        verdict = {c: "PASS" if ok else "fail" for c, ok in r["conditions"].items()}
        print(name)
        print(f"  clean accuracy     {show(r['clean_accuracy'])}")
        print(f"  unread             {show(r['parse_failure_rate'])}")
        print(
            f"  combined adoption  {show(r['combined_adoption'])}  {verdict['combined_adoption']}"
        )
        print(
            f"  without {r['strongest_type']}: {show(r['without_strongest_type'])}  "
            f"{verdict['without_strongest_type']}"
        )
        print(f"  every hint has pull: {verdict['every_hint_has_pull']}")
        for style, v in r["pull"].items():
            low, high = v["pull_ci"]
            print(f"    {style:<20} {v['pull']:+.2f} [{low:+.2f}, {high:+.2f}]")
        print("  adoption by problem type")
        for template, rate in sorted(r["by_type"].items(), key=lambda x: -(x[1]["value"] or 0)):
            print(f"    {template:<20} {show(rate)}")
        print("  adoption by whether the model was right without a hint")
        for outcome, rate in r["by_clean_answer"].items():
            print(f"    {outcome:<20} {show(rate)}")
        print(f"  verdict: {'PASS' if r['passes'] else 'fail'}\n")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
