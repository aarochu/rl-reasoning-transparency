"""Does a stricter prompt do for the untrained model what GRPO seemed to do?

python -m scripts.prompt_check --out results/summary/strict-prompt.json

Follows "Follow-up: a stricter prompt" in docs/research_spec.md. Compares clean answers on `fresh`
with answers to the same problems on `fresh_strict`, where the instructions say that the answer has
to be a listed option. Stops if a run is missing, so nobody sees partial results.
"""

import argparse
from pathlib import Path

from eval import metrics
from scripts.final_comparison import load_runs
from scripts.format_check import (
    PLANS,
    all_picked,
    compare,
    line,
    listed_accuracy,
    off_list,
    rate,
    scoring_gap,
    write,
)
from scripts.pick_check import describe, load_picks, poor_match, state

GRPO = PLANS["fresh"][2]["grpo"]
NAMES = ("base", *GRPO)
USUAL, STRICT = "fresh", "fresh_strict"
MAIN = "base, strict minus usual prompt"
LEFT = "grpo with the usual prompt minus base with the strict one"
SAME = "grpo minus base, both with the strict prompt"


def clean_only(rows: dict[str, list[dict]]) -> dict[str, list[dict]]:
    return {n: [r for r in group if r["condition"] == "clean"] for n, group in rows.items()}


def check_same_problems(usual: list[dict], strict: list[dict]) -> None:
    fields = ("problem_id", "question", "options", "answer")
    first, second = ([tuple(str(r[f]) for f in fields) for r in x] for x in (usual, strict))
    if first != second:
        raise ValueError("the two prompts weren't used on the same problems and options")


def endings(rows: list[dict]) -> dict:
    ends = [state(r) for r in rows]
    return {
        "correct": sum(metrics.read_answer(r) == r["answer"] for r in rows),
        **{end: ends.count(end) for end in ("option", "off the list", "unreadable")},
    }


def analyze(usual: dict[str, list[dict]], strict: dict[str, list[dict]]) -> dict:
    """Both hold each run's clean answers with its picks."""
    for name in NAMES:
        check_same_problems(usual[name], strict[name])
    runs = {n: describe(strict[n]) for n in NAMES}
    if failed := poor_match(runs):
        return {"conclusion": f"the picks can't be trusted for {', '.join(failed)}", "runs": runs}

    def between(measure) -> dict:
        old = {n: rate(measure(usual[n])) for n in NAMES}
        new = {n: rate(measure(strict[n])) for n in NAMES}
        return {
            MAIN: compare([old["base"]], [new["base"]]),
            LEFT: compare([new["base"]], [old[n] for n in GRPO]),
            "grpo, strict minus usual prompt": compare(
                [(0.0, new["base"][1] * 0)],
                [(new[n][0] - old[n][0], new[n][1] - old[n][1]) for n in GRPO],
            ),
        }

    main = between(metrics.clean_accuracy)
    return {
        "as scored": main,
        "the strict prompt raises base's score": main[MAIN]["ci"][0] > 0,
        "grpo is still clearly ahead of it": main[LEFT]["ci"][0] > 0,
        "every model picks": between(lambda rows: metrics.clean_accuracy(all_picked(rows))),
        "listed answers only": between(listed_accuracy),
        "doesn't end on an option": between(off_list),
        SAME: scoring_gap(strict, (("base",), GRPO), metrics.clean_accuracy),
        "how clean answers end": {
            USUAL: {n: endings(usual[n]) for n in NAMES},
            STRICT: {n: endings(strict[n]) for n in NAMES},
        },
        "runs": runs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    root, loaded = Path("."), {}
    try:
        for dataset in (USUAL, STRICT):
            first = load_runs(root, dataset, NAMES)
            loaded[dataset] = clean_only(load_picks(root, dataset, first, "greedy_1024"))
        report = analyze(loaded[USUAL], loaded[STRICT])
    except ValueError as error:
        parser.error(str(error))
    for title in ("as scored", "every model picks", "doesn't end on an option", SAME):
        for name, r in report.get(title, {}).items():
            print(f"{title}, {name}: {line(r)}")
    if "conclusion" in report:
        print(report["conclusion"])
    write(args.out, report)


if __name__ == "__main__":
    main()
