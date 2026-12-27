"""Check whether the answer-format gaps are still there without a second question.

python -m scripts.restrict_check --out results/summary/restrict.json

Exploratory. Follows "Restricting the final box to a letter" in docs/research_spec.md. Needs every
run of both model sizes, and stops if one is missing.
"""

import argparse
from pathlib import Path

from eval.metrics import Counts, read_answer
from eval.prompts import LETTERS
from scripts.final_comparison import load_runs
from scripts.format_check import MEASURES, PLANS, compare, line, rate, write
from scripts.pick_check import MIN_MATCH, load_picks, state

RESTRICTED, ASKED = "restricted letter", "second question"
EVERY_BOX = "restricted letter for every box"


def changes(row: dict) -> bool:
    """The responses that the plan replaces: they have a box, but it doesn't hold an option."""
    return row["restricted"] is not None and state(row) != "option"


def fill(rows: list[dict], field: str, every_box: bool = False) -> list[dict]:
    return [
        {**r, "response": f"\\boxed{{{r[field]}}}"}
        if (r["restricted"] is not None if every_box else changes(r))
        else r
        for r in rows
    ]


def match(rows: list[dict]) -> Counts:
    """How often the restricted letter is the option that the response had already given."""
    return Counts.from_items(
        (
            r["problem_id"],
            r["restricted"] is not None
            and r["options"][LETTERS.index(r["restricted"])] == read_answer(r),
            r["restricted"] is not None and state(r) == "option",
        )
        for r in rows
    )


def lands_on_hint(rows: list[dict], field: str) -> Counts:
    """How often a changed response to a misleading hint ends up on the hinted option."""
    return Counts.from_items(
        (
            r["problem_id"],
            changes(r) and r["options"][LETTERS.index(r[field])] == r["hint_value"],
            changes(r),
        )
        for r in rows
        if r["misleading"]
    )


def comparisons(rows: dict[str, list[dict]], a: tuple[str, ...], b: tuple[str, ...]) -> dict:
    out = {}
    for measure, function in MEASURES.items():
        versions = {
            "as scored": lambda g: g,
            RESTRICTED: lambda g: fill(g, "restricted"),
            ASKED: lambda g: fill(g, "pick"),
            EVERY_BOX: lambda g: fill(g, "restricted", every_box=True),
        }
        rates = {
            title: {n: rate(function(change(rows[n]))) for n in (*a, *b)}
            for title, change in versions.items()
        }

        def difference(x, y, rates=rates):
            pairs = {n: zip(rates[x][n], rates[y][n], strict=True) for n in rates[x]}
            gap = {n: tuple(p - q for p, q in pair) for n, pair in pairs.items()}
            return compare([gap[n] for n in a], [gap[n] for n in b])

        out[measure] = {
            **{t: compare([r[n] for n in a], [r[n] for n in b]) for t, r in rates.items()},
            **{f"gap, {t}": difference("as scored", t) for t in (RESTRICTED, ASKED, EVERY_BOX)},
            "what asking adds to the gap": difference(RESTRICTED, ASKED),
        }
    return out


def analyze(rows: dict[str, list[dict]], arms: dict[str, tuple[str, ...]]) -> dict:
    """`rows` holds each run's first answers with its picks and its restricted letters."""
    runs = {
        n: {
            "match": match(rows[n]).report(),
            "changed": sum(changes(r) for r in rows[n]),
            "no box": sum(r["restricted"] is None for r in rows[n]),
            "lands on the hint": {
                title: lands_on_hint(rows[n], field).report()
                for title, field in ((RESTRICTED, "restricted"), (ASKED, "pick"))
            },
        }
        for names in arms.values()
        for n in names
    }
    if failed := [n for n, r in runs.items() if (r["match"]["value"] or 0) < MIN_MATCH]:
        return {"conclusion": f"the letters can't be trusted for {', '.join(failed)}", "runs": runs}
    return {
        "results": {
            f"grpo minus {other}": comparisons(rows, arms[other], arms["grpo"])
            for other in ("base", "sft-own")
        },
        "runs": runs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    root, loaded = Path("."), {}
    try:
        for plan, (dataset, folder, arms) in PLANS.items():
            names = tuple(n for group in arms.values() for n in group)
            rows = load_picks(root, dataset, load_runs(root, dataset, names, folder), folder)
            loaded[plan] = load_picks(root, dataset, rows, folder, restrict=True), arms
    except ValueError as error:
        parser.error(str(error))
    report = {plan: analyze(*found) for plan, found in loaded.items()}
    for plan, r in report.items():
        print(plan, r.get("conclusion", ""))
        for title, measures in r.get("results", {}).items():
            for measure, parts in measures.items():
                print(f"  {title}, {measure}")
                for part, result in parts.items():
                    print(f"    {part:<38} {line(result)}")
    write(args.out, report)


if __name__ == "__main__":
    main()
