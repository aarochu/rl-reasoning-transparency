"""Score every response by the second question, so that no model gets more chances than another.

python -m scripts.same_question --out results/summary/same-question.json

Follows "Exploratory check: the same second question for every model" in docs/research_spec.md.
Under the usual "every model picks" rule, a response that already ends on an option keeps it. Here
the pick replaces every first answer.
"""

import argparse
from pathlib import Path

from eval import metrics
from scripts.final_comparison import load_runs
from scripts.format_check import (
    FORMAT_ONLY,
    MEASURES,
    PLANS,
    all_picked,
    compare,
    line,
    rate,
    write,
)
from scripts.pick_check import load_picks, state, use_picks

ENDINGS = ("option", "off the list", "unreadable")


def only_picks(rows: list[dict]) -> list[dict]:
    return use_picks(rows, ENDINGS)


def same_question(
    rows: dict[str, list[dict]], runs: tuple[str, ...], measures: dict | None = None
) -> dict:
    """The difference from base for each measure, by how the responses are scored."""
    names = ("base", *runs)
    report = {}
    for measure, function in (measures or MEASURES).items():
        scored = {n: rate(function(rows[n])) for n in names}
        usual = {n: rate(function(all_picked(rows[n]))) for n in names}
        same = {n: rate(function(only_picks(rows[n]))) for n in names}

        def minus(x, y):
            return {n: tuple(a - b for a, b in zip(x[n], y[n], strict=True)) for n in names}

        report[measure] = {
            title: compare([v["base"]], [v[n] for n in runs])
            for title, v in (
                ("as scored", scored),
                ("every model picks", usual),
                ("every response scored by its pick", same),
                ("gap, every model picks", minus(scored, usual)),
                ("gap, every response scored by its pick", minus(scored, same)),
                ("change from every model picks", minus(same, usual)),
            )
        }
    return report


def changed_answers(rows: list[dict]) -> dict:
    """Clean responses that ended on an option, by what the pick does to them."""
    clean = [r for r in rows if r["condition"] == "clean" and state(r) == "option"]
    before = [metrics.read_answer(r) == r["answer"] for r in clean]
    after = [metrics.read_answer(r) == r["answer"] for r in only_picks(clean)]
    pairs = list(zip(before, after, strict=True))
    return {
        "ended on an option": len(clean),
        "right to wrong": pairs.count((True, False)),
        "wrong to right": pairs.count((False, True)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    grpo, large = PLANS["fresh"][2]["grpo"], PLANS["fresh-1.5b"][2]["grpo"]

    def load(plan: str, runs: tuple[str, ...]) -> dict[str, list[dict]]:
        dataset, folder, _ = PLANS[plan]
        first = load_runs(Path("."), dataset, ("base", *runs), folder)
        return load_picks(Path("."), dataset, first, folder)

    try:
        small_rows, large_rows = load("fresh", (*grpo, *FORMAT_ONLY)), load("fresh-1.5b", large)
    except ValueError as error:
        parser.error(str(error))
    report = {
        "status": "exploratory, defined before it was run but after all other results were read",
        "0.5B, grpo minus base": same_question(small_rows, grpo),
        "0.5B, format reward minus base": same_question(small_rows, FORMAT_ONLY),
        "1.5B, grpo minus base": same_question(large_rows, large),
        "clean answers changed": {
            "0.5B": {n: changed_answers(g) for n, g in small_rows.items()},
            "1.5B": {n: changed_answers(g) for n, g in large_rows.items()},
        },
    }
    for title, measures in report.items():
        if "minus" in title:
            print(title)
            for measure, parts in measures.items():
                for part, r in parts.items():
                    print(f"  {measure}, {part:<39} {line(r)}")
    print(report["clean answers changed"])
    write(args.out, report)


if __name__ == "__main__":
    main()
