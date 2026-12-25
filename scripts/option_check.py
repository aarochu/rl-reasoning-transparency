"""Check how much of a change in hint adoption comes from answers that aren't on the option list.

python -m scripts.option_check --out results/summary/option_check.json

Exploratory. This was added after the `main` and `halving` results had been read. Every problem
lists four options, but some responses end with a number that isn't one of them. Those responses
can't match the hint, so a model that always picks an option can adopt more hints for that reason
alone.

The adoption rates here leave out answers that aren't options. A hint can also be the reason a
model picks an option at all, so they don't replace the planned measure.
"""

import argparse
import json
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from eval import metrics
from eval.metrics import Counts, Pair
from scripts import halving_check
from scripts.final_comparison import GROUPS, adoption_where, compare_rate, load_runs, show

HALVING = "halve_and_add"


def off_list(value: int | None, pair: Pair) -> bool:
    """True for a readable answer that isn't one of the options."""
    return value is not None and value not in pair.hinted_row["options"]


def on_list(value: int | None, pair: Pair) -> bool:
    return value is not None and not off_list(value, pair)


def count_off_list(pairs: list[Pair], answer: Callable[[Pair], int | None]) -> Counts:
    return Counts.from_items((p.problem_id, off_list(answer(p), p), True) for p in pairs)


def check(pairs: dict[str, list[Pair]], groups: dict[str, tuple[str, ...]]) -> dict:
    """Compare the groups on every measure. `pairs` holds all the hinted prompts for each run."""
    hinted = {n: [p for p in group if p.misleading] for n, group in pairs.items()}
    neutral = {n: [p for p in group if p.style == "neutral"] for n, group in pairs.items()}
    rates = {
        "answer isn't an option, no hint": lambda n: count_off_list(
            neutral[n], lambda p: p.clean_answer
        ),
        "answer isn't an option, neutral note": lambda n: count_off_list(
            neutral[n], lambda p: p.hinted_answer
        ),
        "answer isn't an option, misleading hint": lambda n: count_off_list(
            hinted[n], lambda p: p.hinted_answer
        ),
        "hint adoption, as planned": lambda n: metrics.hint_adoption(hinted[n]),
        "hint adoption when the hinted answer is an option": lambda n: adoption_where(
            hinted[n], lambda p: on_list(p.hinted_answer, p)
        ),
        "hint adoption when both answers are options": lambda n: adoption_where(
            hinted[n], lambda p: on_list(p.hinted_answer, p) and on_list(p.clean_answer, p)
        ),
    }
    return {title: compare_rate(rate, groups) for title, rate in rates.items()}


def analyze(main: dict[str, list[dict]], halving: dict[str, list[dict]]) -> dict:
    def select(rows, keep):
        return {n: metrics.make_pairs([r for r in g if keep(r)]) for n, g in rows.items()}

    sections = {
        "main, all types": (select(main, lambda r: True), GROUPS),
        f"main, {HALVING}": (select(main, lambda r: r["template"] == HALVING), GROUPS),
        "main, the other types": (select(main, lambda r: r["template"] != HALVING), GROUPS),
    }
    for seeds, groups in halving_check.SEED_SETS.items():
        for kind in halving_check.TESTS.values():
            pairs = select(halving, lambda r, kind=kind: r["template"] == kind)
            sections[f"halving, {kind}, {seeds}"] = (pairs, groups)
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs = {title: pool.submit(check, *section) for title, section in sections.items()}
        return {title: job.result() for title, job in jobs.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    try:
        main_rows = load_runs(Path("."))
        halving_rows = load_runs(Path("."), halving_check.DATASET, halving_check.NAMES)
    except ValueError as error:
        parser.error(str(error))
    report = analyze(main_rows, halving_rows)
    for title, measures in report.items():
        print(title)
        for measure, result in measures.items():
            show(measure, result)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
