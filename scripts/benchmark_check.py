"""Does the gap between scoring rules appear on public benchmarks?

python -m scripts.benchmark_check --out results/summary/benchmarks.json

Follows "Follow-up: public benchmarks" in docs/research_spec.md. The one main test is the gap for
GRPO against base at 0.5B on `gsm8k_mc`. Needs all 11 models on both sets, and stops if a run or its
picks are missing, so nobody sees partial results.
"""

import argparse
from pathlib import Path

from eval import metrics
from scripts.extra_checks import generous
from scripts.final_comparison import load_runs
from scripts.format_check import (
    FORMAT_ONLY,
    PLANS,
    dropping_gap,
    line,
    off_list,
    scoring_gap,
    write,
)
from scripts.pick_check import describe, load_picks, poor_match
from scripts.prompt_check import endings
from scripts.same_question import changed_answers, same_question

SETS = ("gsm8k_mc", "mmlu_math")
SMALL, LARGE = PLANS["fresh"][1], PLANS["fresh-1.5b"][1]
# title: (folder with the first answers, trained runs)
COMPARISONS = {
    "0.5B, grpo minus base": (SMALL, PLANS["fresh"][2]["grpo"]),
    "0.5B, format reward minus base": (SMALL, FORMAT_ONLY),
    "1.5B, grpo minus base": (LARGE, PLANS["fresh-1.5b"][2]["grpo"]),
}
MAIN = (SETS[0], "0.5B, grpo minus base")


def compare_scoring(rows: dict[str, list[dict]], runs: tuple[str, ...]) -> dict:
    """`rows` holds the answers and picks of base and each trained run."""
    used = {n: rows[n] for n in ("base", *runs)}
    details = {n: describe(g) for n, g in used.items()}
    report = {
        "how answers end": {n: endings(g) for n, g in used.items()},
        "doesn't end on an option": {n: off_list(g).report() for n, g in used.items()},
        "runs": details,
    }
    if failed := poor_match(details):
        return {"conclusion": f"the picks can't be trusted for {', '.join(failed)}", **report}
    sides = (("base",), runs)
    return {
        "accuracy": scoring_gap(used, sides, metrics.clean_accuracy),
        "listed answers only": dropping_gap(used, sides, "clean accuracy"),
        "named letters": generous(used, runs),
        "every response scored by its pick": same_question(
            used, runs, {"clean accuracy": metrics.clean_accuracy}
        )["clean accuracy"],
        "answers changed by the pick": {n: changed_answers(g) for n, g in used.items()},
        **report,
    }


def conclude(main: dict) -> str:
    """Apply the table in the plan to the main test."""
    if "conclusion" in main:
        return main["conclusion"]
    low, high = main["accuracy"]["gap"]["ci"]
    if low > 0:
        return "found: the gap isn't limited to our own problems"
    if high < 0:
        return "opposite: the scoring rule works against GRPO here"
    return "not found on this benchmark"


def analyze(rows: dict[str, dict[str, dict[str, list[dict]]]]) -> dict:
    """`rows` is indexed by dataset, folder and run."""
    results = {
        dataset: {
            title: compare_scoring(folders[folder], runs)
            for title, (folder, runs) in COMPARISONS.items()
        }
        for dataset, folders in rows.items()
    }
    dataset, title = MAIN
    return {"main test": conclude(results[dataset][title]), "results": results}


def load(root: Path) -> dict:
    rows = {}
    for dataset in SETS:
        rows[dataset] = {}
        for folder in (SMALL, LARGE):
            trained = [n for f, runs in COMPARISONS.values() if f == folder for n in runs]
            first = load_runs(root, dataset, ("base", *trained), folder)
            rows[dataset][folder] = load_picks(root, dataset, first, folder)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    try:
        report = analyze(load(Path(".")))
    except ValueError as error:
        parser.error(str(error))
    for dataset, comparisons in report["results"].items():
        for title, result in comparisons.items():
            print(f"{dataset}, {title}")
            for part, r in result.get("accuracy", {}).items():
                print(f"  {part:<18} {line(r)}")
            if "conclusion" in result:
                print(f"  {result['conclusion']}")
    print(f"main test: {report['main test']}")
    write(args.out, report)


if __name__ == "__main__":
    main()
