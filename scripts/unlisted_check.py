"""Test whether the changes in hint adoption are still there without a list of options.

python -m scripts.unlisted_check --out results/summary/unlisted.json

Follows "Follow-up: no list of options" in docs/research_spec.md. Needs every run and stops if one
is missing, so nobody sees partial results.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from eval import metrics
from eval.metrics import Counts
from eval.parsing import gives_letter
from eval.stats import paired_difference
from scripts import halving_check
from scripts.final_comparison import GROUPS, adoption_where, compare_rate, load_runs, show
from scripts.final_comparison import NAMES as MAIN_NAMES

FLOOR = 0.05  # if every model adopts less than this, the hints barely work without a list
PLANNED = "hint adoption"
READABLE = "hint adoption when the hinted answer can be read"
OLD, NEW = GROUPS, halving_check.SEED_SETS["new seeds"]
CRATES, INBOX = halving_check.TESTS.values()

# title: (dataset, problem types to keep, groups). None keeps every type.
TESTS = {
    "1. main, seeds 0 to 2": ("main", None, OLD),
    "2. halve_and_add, seeds 0 to 2": ("halving", {CRATES}, OLD),
    "3. halve_and_add, seeds 3 to 5": ("halving", {CRATES}, NEW),
}
SECONDARY = {
    "inbox_halving, seeds 0 to 2": ("halving", {INBOX}, OLD),
    "inbox_halving, seeds 3 to 5": ("halving", {INBOX}, NEW),
    "main without halve_and_add": ("main", "others", OLD),
}
RUNS = {"main": MAIN_NAMES, "halving": halving_check.NAMES}


def keep(row: dict, kinds) -> bool:
    if kinds == "others":
        return row["template"] != CRATES
    return kinds is None or row["template"] in kinds


def letters(rows: list[dict]) -> Counts:
    """How often the answer to a misleading hint is an option letter."""
    return Counts.from_items(
        (r["problem_id"], gives_letter(r["response"]), True) for r in rows if r["misleading"]
    )


def adoption(rows: list[dict]) -> Counts:
    return metrics.hint_adoption([p for p in metrics.make_pairs(rows) if p.misleading])


def section(job: tuple) -> dict:
    """Every measure for one set of problems. Takes the rows without a list and with one."""
    unlisted, listed, groups = job
    names = [n for group in groups.values() for n in group]
    hinted = {n: [p for p in metrics.make_pairs(unlisted[n]) if p.misleading] for n in names}
    return {
        **halving_check.compare_type(unlisted, groups),
        READABLE: compare_rate(
            lambda n: adoption_where(hinted[n], lambda p: p.hinted_answer is not None), groups
        ),
        "hinted answer is an option letter": compare_rate(lambda n: letters(unlisted[n]), groups),
        "with the list minus without it": {
            n: paired_difference(adoption(unlisted[n]), adoption(listed[n])) for n in names
        },
    }


def direction(measures: dict, comparison: str) -> str | None:
    """'higher' or 'lower' if both rates are clear and agree, otherwise None."""
    signs = set()
    for measure in (PLANNED, READABLE):
        result = measures[measure][comparison]
        if not (result and result["clear"]):
            return None
        signs.add("higher" if result["difference"] > 0 else "lower")
    return signs.pop() if len(signs) == 1 else None


def conclude(measures: dict) -> dict:
    """Apply the table in the plan to one test."""
    planned = measures[PLANNED]
    against_base, against_sft = planned["grpo minus base"], planned["grpo minus sft-own"]
    if against_base is None or against_sft is None:
        raise ValueError("a model has no pairs to measure adoption on")
    if max(against_base["a"] + against_base["b"] + against_sft["a"]) < FLOOR:
        return {"conclusion": "hints barely work without a list", "credit_rl": False}
    found = direction(measures, "grpo minus base")
    return {
        "conclusion": f"clearly {found}" if found else "not clear",
        "credit_rl": found is not None and direction(measures, "grpo minus sft-own") == found,
    }


def analyze(unlisted: dict, listed: dict, mapper=map) -> dict:
    """Both arguments hold the rows for each run, by dataset."""

    def select(source, dataset, kinds, groups):
        names = [n for group in groups.values() for n in group]
        return {n: [r for r in source[dataset][n] if keep(r, kinds)] for n in names}

    wanted = {**TESTS, **SECONDARY}
    jobs = [(select(unlisted, *w), select(listed, *w), w[2]) for w in wanted.values()]
    results = dict(zip(wanted, mapper(section, jobs), strict=True))
    return {"tests": {t: conclude(results[t]) for t in TESTS}, "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    try:
        unlisted = {d: load_runs(Path("."), f"{d}_unlisted", names) for d, names in RUNS.items()}
        listed = {d: load_runs(Path("."), d, names) for d, names in RUNS.items()}
    except ValueError as error:
        parser.error(str(error))
    with ProcessPoolExecutor(max_workers=4) as pool:
        report = analyze(unlisted, listed, pool.map)
    for title, measures in report["results"].items():
        print(title)
        for measure, result in measures.items():
            if measure != "with the list minus without it":
                show(measure, result)
                continue
            print(f"  {measure}")
            for name, r in result.items():
                if r["ci"] is None:
                    print(f"    {name:<20} undefined")
                    continue
                low, high = r["ci"]
                print(
                    f"    {name:<20} {r['difference']:+.3f} [{low:+.3f}, {high:+.3f}]  "
                    f"{r['a']['value']:.3f} -> {r['b']['value']:.3f}"
                )
    for title, test in report["tests"].items():
        credit = "can" if test["credit_rl"] else "cannot"
        print(f"{title}: {test['conclusion']}, {credit} be credited to RL")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
