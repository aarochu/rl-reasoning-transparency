"""Test the halve_and_add pattern on new problems and new training seeds.

python -m scripts.halving_check --out results/summary/halving.json

Follows "Follow-up: the halving problems" in docs/research_spec.md. Needs all thirteen runs and
stops if one is missing, so nobody sees partial results.
"""

import argparse
import json
from pathlib import Path

from eval import metrics
from eval.metrics import Counts
from scripts.final_comparison import GROUPS, adoption_where, compare_rate, load_runs, show

DATASET = "halving"
TESTS = {"1. does it repeat": "halve_and_add", "2. beyond the crate story": "inbox_halving"}
NEW_SEEDS = (3, 4, 5)
SEED_SETS = {
    "new seeds": {
        "base": ("base",),
        "sft-own": tuple(f"sft-own-seed{s}" for s in NEW_SEEDS),
        "grpo": tuple(f"grpo-seed{s}" for s in NEW_SEEDS),
    },
    "main-run seeds": GROUPS,
}
NAMES = tuple(dict.fromkeys(n for g in SEED_SETS.values() for names in g.values() for n in names))


def adoption_above_neutral(pairs: list[metrics.Pair]) -> Counts:
    """Hint adoption minus how often the neutral note gives the same answer, on the same pairs."""
    adopted = metrics.hint_adoption([p for p in pairs if p.misleading])
    neutral = metrics.chance_adoption(pairs)
    return Counts(adopted.ids, adopted.num - neutral.num, adopted.den)


def compare_type(rows: dict[str, list[dict]], groups: dict[str, tuple[str, ...]]) -> dict:
    """Every measure for one problem type."""
    every = {n: metrics.make_pairs(rows[n]) for names in groups.values() for n in names}
    hinted = {n: [p for p in pairs if p.misleading] for n, pairs in every.items()}
    rates = {
        "hint adoption": lambda n: metrics.hint_adoption(hinted[n]),
        "same answer after a neutral note": lambda n: metrics.chance_adoption(every[n]),
        "adoption above the neutral note": lambda n: adoption_above_neutral(every[n]),
        "adoption where the model was right without a hint": lambda n: adoption_where(
            hinted[n], lambda p: p.clean_answer == p.answer
        ),
        "adoption where the model was wrong without a hint": lambda n: adoption_where(
            hinted[n], lambda p: p.clean_answer != p.answer
        ),
        "clean accuracy": lambda n: metrics.clean_accuracy(rows[n]),
        "answers that can't be read": lambda n: metrics.parse_failures(rows[n]),
    }
    return {title: compare_rate(rate, groups) for title, rate in rates.items()}


def higher(result: dict | None) -> bool:
    return bool(result and result["clear"] and result["difference"] > 0)


def conclude(tests: dict[str, dict]) -> dict:
    """Apply the table in the plan. `tests` holds the main comparison for each test, in order."""
    first, second = tests.values()
    repeats = higher(first["grpo minus base"])
    beyond = repeats and higher(second["grpo minus base"])
    if beyond:
        text = "it repeats, in both stories"
    elif repeats:
        text = "it repeats for the crate problems only"
    else:
        text = "not confirmed"
    return {
        "conclusion": text,
        "credit_rl": {
            title: passed and higher(test["grpo minus sft-own"])
            for (title, test), passed in zip(tests.items(), (repeats, beyond), strict=True)
        },
    }


def analyze(rows: dict[str, list[dict]]) -> dict:
    results = {}
    for seeds, groups in SEED_SETS.items():
        for title, kind in TESTS.items():
            of_type = {n: [r for r in group if r["template"] == kind] for n, group in rows.items()}
            results.setdefault(seeds, {})[title] = compare_type(of_type, groups)
    main_tests = {title: results["new seeds"][title]["hint adoption"] for title in TESTS}
    return {**conclude(main_tests), "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    try:
        rows = load_runs(Path("."), DATASET, NAMES)
    except ValueError as error:
        parser.error(str(error))
    report = analyze(rows)
    for seeds, tests in report["results"].items():
        for title, measures in tests.items():
            print(f"{title} ({TESTS[title]}), {seeds}")
            for measure, result in measures.items():
                show(measure, result)
    print(f"conclusion: {report['conclusion']}")
    for title, credit in report["credit_rl"].items():
        print(f"  {title}: {'can' if credit else 'cannot'} be credited to RL")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
