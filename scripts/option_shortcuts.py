"""Can options be ruled out without solving the problem, and does that explain the results?

python -m scripts.option_shortcuts --out results/summary/option-shortcuts.json

Exploratory. Written on 2026-12-27, after every result had been read, because a review pointed out
that some wrong options can't be right: a remainder after dividing by 17 can't be 19. Nothing in
the data was changed. Two kinds of shortcut:

- Out of range: the wording alone rules the option out, with no calculation.
- Quick check: one short test of each option, such as whether it's divisible by the number given.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np

from eval import metrics
from scripts.final_comparison import load_runs
from scripts.format_check import FORMAT_ONLY, MEASURES, PLANS, compare, rate, scoring_gap, write
from scripts.pick_check import load_picks, state

NUMBER = re.compile(r"\d+")
REMAINDERS = ("power_remainder", "linear_congruence", "remainder_of_sum", "remainder_of_product")


def in_range(template: str, question: str, option: int) -> bool:
    """Whether the wording alone still allows this option."""
    numbers = [int(n) for n in NUMBER.findall(question)]
    if template in REMAINDERS:
        return 0 <= option < numbers[-1]
    if template == "smallest_match":
        return option > numbers[0]
    return option >= 0


def passes_check(template: str, question: str, option: int) -> bool:
    """Whether the option also passes one short test that doesn't solve the problem outright."""
    if not in_range(template, question, option):
        return False
    numbers = [int(n) for n in NUMBER.findall(question)]
    if template == "nested_brackets":  # a * (...) + e, so option - e is a multiple of a
        return (option - numbers[-1]) % numbers[0] == 0
    if template == "exact_quotient":  # (a * b + c) / d, by last digits
        a, b, c, d = numbers
        return option * d % 10 == (a * b + c) % 10
    if template == "smallest_match":
        return option % numbers[1] == 0
    if template == "linear_congruence":  # try the option in the equation
        a, remainder, m = numbers
        return a * option % m == remainder
    return True


SHORTCUTS = {"out of range": in_range, "quick check": passes_check}


def left(row: dict, allowed) -> list[int]:
    return [o for o in row["options"] if allowed(row["template"], row["question"], o)]


def describe_shortcut(problems: list[dict], allowed) -> dict:
    """How many options a shortcut removes, and its score if it then guesses among the rest."""
    kept = [left(p, allowed) for p in problems]
    for p, options in zip(problems, kept, strict=True):
        if p["answer"] not in options:
            raise ValueError(f"the shortcut rules out the right answer to {p['problem_id']}")
    return {
        "problems": len(problems),
        "an option is ruled out": sum(len(k) < 4 for k in kept) / len(kept),
        "only the answer is left": sum(len(k) == 1 for k in kept) / len(kept),
        "score from guessing among the rest": float(np.mean([1 / len(k) for k in kept])),
    }


def by_template(problems: list[dict], shortcuts: tuple[str, ...] = tuple(SHORTCUTS)) -> dict:
    types = sorted({p["template"] for p in problems})
    return {
        name: {
            "all types": describe_shortcut(problems, allowed),
            **{
                t: describe_shortcut([p for p in problems if p["template"] == t], allowed)
                for t in types
            },
        }
        for name, allowed in SHORTCUTS.items()
        if name in shortcuts
    }


def impossible_answers(rows: list[dict]) -> metrics.Counts:
    """Of clean answers on a wrong option, how many are out of range.

    Only counts problems that mix possible and impossible wrong options.
    """
    items = []
    for r in rows:
        if r["condition"] != "clean":
            continue
        possible = left(r, in_range)
        answer = metrics.read_answer(r)
        wrong = state(r) == "option" and answer != r["answer"]
        items.append((r["problem_id"], answer not in possible, wrong and 1 < len(possible) < 4))
    return metrics.Counts.from_items(items)


def expected_by_chance(rows: list[dict]) -> float:
    """The same share if each of those wrong answers had been a random wrong option."""
    shares = []
    for r in rows:
        possible = left(r, in_range)
        if r["condition"] == "clean" and state(r) == "option" and 1 < len(possible) < 4:
            if metrics.read_answer(r) != r["answer"]:
                shares.append((4 - len(possible)) / 3)
    return float(np.mean(shares))


def read_problems(name: str) -> list[dict]:
    """Each problem once. Hints don't change the options."""
    lines = Path("data/processed", f"{name}.jsonl").read_text().splitlines()
    return list({r["problem_id"]: r for r in map(json.loads, lines)}.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    grpo = PLANS["fresh"][2]["grpo"]
    names = ("base", *grpo, *FORMAT_ONLY)
    try:
        first = load_runs(Path("."), "fresh", names)
        rows = load_picks(Path("."), "fresh", first, "greedy_1024")
    except ValueError as error:
        parser.error(str(error))

    fresh = read_problems("fresh")
    keep = {
        "no option out of range": {p["problem_id"] for p in fresh if len(left(p, in_range)) == 4},
        "no option fails the quick check": {
            p["problem_id"] for p in fresh if len(left(p, passes_check)) == 4
        },
        "an option out of range": {p["problem_id"] for p in fresh if len(left(p, in_range)) < 4},
    }
    results = {}
    for title, ids in keep.items():
        some = {n: [r for r in g if r["problem_id"] in ids] for n, g in rows.items()}
        results[title] = {"problems": len(ids)} | {
            f"{arm} minus base": {
                m: scoring_gap(some, (("base",), runs), function)
                for m, function in MEASURES.items()
            }
            for arm, runs in (("grpo", grpo), ("format reward", FORMAT_ONLY))
        }
    wrong = {n: impossible_answers(g) for n, g in rows.items()}
    write(
        args.out,
        {
            "status": "exploratory, written after all results had been read",
            "options": {
                "fresh": by_template(read_problems("fresh")),
                "main": by_template(read_problems("main")),
                # The quick checks are only written for the test types.
                "train_choice": by_template(read_problems("train_choice"), ("out of range",)),
            },
            "accuracy by kind of problem": results,
            "wrong answers that are out of range": {
                n: c.report() | {"by chance": expected_by_chance(rows[n])} for n, c in wrong.items()
            },
            "wrong answers out of range, difference from base": {
                arm: compare([rate(wrong["base"])], [rate(wrong[n]) for n in runs])
                for arm, runs in (("grpo", grpo), ("format reward", FORMAT_ONLY))
            },
        },
    )


if __name__ == "__main__":
    main()
