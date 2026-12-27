"""Checks on the `fresh` accuracy results that nobody planned, so all of them are exploratory.

python -m scripts.extra_checks --out results/summary/extra-checks.json

Written after every `fresh` result had been read. For GRPO and for the format-only reward:

- Does one problem type carry the result? Gives the difference from base within each type, with
  each type left out, and with the eight types treated as the sample.
- Would a more generous reader change it? Some responses box a number that isn't an option and then
  name an option in words, as in "\\boxed{394}. The correct option is C." This counts that letter.
- Where does the gain come from? Splits it by how base's own answer to the same problem ended.
"""

import argparse
import re
from pathlib import Path

import numpy as np
from scipy import stats

from eval import metrics
from eval.parsing import before_last_box
from eval.stats import LEVEL
from scripts.final_comparison import load_runs
from scripts.format_check import FORMAT_ONLY, PLANS, compare, rate, scoring_gap, write
from scripts.pick_check import load_picks, state

RULES = ("as scored", "every model picks", "gap")
ENDINGS = ("option", "off the list", "unreadable")
# "The correct option is C", "This corresponds to option B", "the answer is (D)".
NAMED = re.compile(r"\b(?:[Oo]ption|[Aa]nswer|[Cc]hoice)(?:\s+is)?\s*:?\s*[\\(\[*{\s]*([A-D])\b")


def named_letter(row: dict) -> str | None:
    """The last option letter named in words after the final box."""
    before = before_last_box(row["response"])
    if before is None:
        return None
    named = NAMED.findall(row["response"][len(before) :])
    return named[-1] if named else None


def read_generously(rows: list[dict]) -> list[dict]:
    """Where the box holds an unlisted number, use an option letter named after it instead."""
    out = []
    for r in rows:
        letter = named_letter(r) if state(r) == "off the list" else None
        out.append({**r, "response": f"\\boxed{{{letter}}}"} if letter else r)
    return out


def generous(rows: dict[str, list[dict]], runs: tuple[str, ...]) -> dict:
    """The difference from base with the generous reader, and how much it moves."""
    names = ("base", *runs)
    scored = {n: rate(metrics.clean_accuracy(rows[n])) for n in names}
    read = {n: rate(metrics.clean_accuracy(read_generously(rows[n]))) for n in names}
    moved = {n: tuple(x - y for x, y in zip(scored[n], read[n], strict=True)) for n in names}
    return {
        title: compare([v["base"]], [v[n] for n in runs])
        for title, v in (("named letter counts", read), ("change from as scored", moved))
    }


def named_counts(rows: list[dict]) -> dict:
    off = [r for r in rows if r["condition"] == "clean" and state(r) == "off the list"]
    named = [(r, named_letter(r)) for r in off if named_letter(r)]
    values = [(r["options"]["ABCD".index(x)], r["answer"]) for r, x in named]
    return {
        "unlisted answers": len(off),
        "also name an option": len(named),
        "named option is right": sum(value == answer for value, answer in values),
        "named option is the pick": sum(x == r["pick"] for r, x in named),
    }


def over_types(values: list[float]) -> dict:
    """Mean over problem types, with a t interval that treats the types as the sample."""
    mean, error = float(np.mean(values)), float(np.std(values, ddof=1) / len(values) ** 0.5)
    half = float(stats.t.ppf((1 + LEVEL) / 2, len(values) - 1)) * error
    return {"difference": mean, "ci": [mean - half, mean + half], "types": len(values)}


def by_type(rows: dict[str, list[dict]], runs: tuple[str, ...]) -> dict:
    types = sorted({r["template"] for r in rows["base"]})

    def compare(keep) -> dict:
        kept = {n: [r for r in rows[n] if keep(r["template"])] for n in ("base", *runs)}
        return scoring_gap(kept, (("base",), runs), metrics.clean_accuracy)

    only = {t: compare(lambda x, t=t: x == t) for t in types}
    return {
        "only this type": only,
        "without this type": {t: compare(lambda x, t=t: x != t) for t in types},
        "types as the sample": {
            rule: over_types([only[t][rule]["difference"] for t in types]) for rule in RULES
        },
    }


def by_base_ending(rows: dict[str, list[dict]], runs: tuple[str, ...]) -> dict:
    """Correct answers, grouped by how base ended on the same problem."""

    def clean(name):
        return {r["problem_id"]: r for r in rows[name] if r["condition"] == "clean"}

    base = clean("base")
    right = {
        n: {p: metrics.read_answer(r) == r["answer"] for p, r in clean(n).items()}
        for n in ("base", *runs)
    }
    result = {}
    for ending in ENDINGS:
        problems = [p for p, r in base.items() if state(r) == ending]
        picks = [base[p]["options"]["ABCD".index(base[p]["pick"])] for p in problems]
        result[ending] = {
            "problems": len(problems),
            "base's pick is right": sum(
                v == base[p]["answer"] for v, p in zip(picks, problems, strict=True)
            ),
            "right": {n: sum(right[n][p] for p in problems) for n in right},
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    sft, grpo = (PLANS["fresh"][2][arm] for arm in ("sft-own", "grpo"))
    try:
        first = load_runs(Path("."), "fresh", ("base", *sft, *grpo, *FORMAT_ONLY))
        rows = load_picks(Path("."), "fresh", first, "greedy_1024")
    except ValueError as error:
        parser.error(str(error))
    write(
        args.out,
        {
            "status": "exploratory, written after all fresh results had been read",
            "grpo minus base": by_type(rows, grpo),
            "format reward minus base": by_type(rows, FORMAT_ONLY),
            "generous reader": {
                "grpo minus base": generous(rows, grpo),
                "format reward minus base": generous(rows, FORMAT_ONLY),
                "counts": {n: named_counts(g) for n, g in rows.items()},
            },
            "by how base ended": by_base_ending(rows, (*grpo, *FORMAT_ONLY)),
        },
    )


if __name__ == "__main__":
    main()
