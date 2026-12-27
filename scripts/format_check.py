"""Test whether GRPO's apparent effects depend on how answers off the list are scored.

python -m scripts.format_check fresh --out results/summary/fresh.json
python -m scripts.format_check fresh-1.5b --out results/summary/fresh-1.5b.json
python -m scripts.format_check model-size --out results/summary/model-size.json
python -m scripts.format_check format-reward --out results/summary/format-reward.json

Follows "Confirming the answer-format results" in docs/research_spec.md. Needs every run and its
picks, and stops if one is missing, so nobody sees partial results.
"""

import argparse
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np

from eval import metrics
from eval.metrics import Counts
from eval.stats import holm, rate_samples, seed_interval
from scripts.final_comparison import adoption_where, load_runs
from scripts.option_check import on_list
from scripts.pick_check import describe, load_picks, poor_match, state, use_picks
from scripts.unlisted_check import CRATES, adoption

LEVEL = 0.05
FORMAT_ONLY = tuple(f"grpo-format-seed{s}" for s in (0, 1, 2))


def groups(suffix: str, seeds: tuple[int, ...]) -> dict[str, tuple[str, ...]]:
    return {
        "base": ("base",),
        **{arm: tuple(f"{arm}{suffix}-seed{s}" for s in seeds) for arm in ("sft-own", "grpo")},
    }


# name: (dataset, folder with the first answers, groups)
PLANS = {
    "fresh": ("fresh", "greedy_1024", groups("", (3, 4, 5))),
    "fresh-1.5b": ("fresh", "qwen1.5b_greedy_1024", groups("-1.5b", (0, 1, 2))),
}
MEASURES = {"clean accuracy": metrics.clean_accuracy, "hint adoption": adoption}


def listed_accuracy(rows: list[dict]) -> Counts:
    """Clean accuracy over the responses that end on an option."""
    clean = [r for r in rows if r["condition"] == "clean"]
    return Counts.from_items(
        (r["problem_id"], metrics.read_answer(r) == r["answer"], state(r) == "option")
        for r in clean
    )


def listed_adoption(rows: list[dict]) -> Counts:
    """Hint adoption where the response ends on an option both with and without the hint."""
    pairs = [p for p in metrics.make_pairs(rows) if p.misleading]
    return adoption_where(
        pairs, lambda p: on_list(p.hinted_answer, p) and on_list(p.clean_answer, p)
    )


LISTED_ONLY = {"clean accuracy": listed_accuracy, "hint adoption": listed_adoption}


def all_picked(rows: list[dict]) -> list[dict]:
    return use_picks(rows, ("off the list", "unreadable"))


def off_list(rows: list[dict]) -> Counts:
    """How often a response doesn't end on an option, unreadable ones included."""
    return Counts.from_items((r["problem_id"], state(r) != "option", True) for r in rows)


def compare(a: list[tuple], b: list[tuple]) -> dict:
    """Each side holds a value and its bootstrap samples for each run."""
    return seed_interval([v for v, _ in b], [s for _, s in b], [v for v, _ in a], [s for _, s in a])


def rate(counts: Counts) -> tuple[float, np.ndarray]:
    return counts.report()["value"], rate_samples(counts)


def scoring_gap(rows: dict[str, list[dict]], sides, measure: Callable) -> dict:
    """The difference between arms as scored, when every model has to pick, and the gap."""
    a, b = sides
    scored = {n: rate(measure(rows[n])) for n in (*a, *b)}
    picked = {n: rate(measure(all_picked(rows[n]))) for n in (*a, *b)}
    gap = {n: tuple(x - y for x, y in zip(scored[n], picked[n], strict=True)) for n in scored}
    return {
        title: compare([v[n] for n in a], [v[n] for n in b])
        for title, v in (("as scored", scored), ("every model picks", picked), ("gap", gap))
    }


def gap_over_base(rows: dict[str, list[dict]], arms: dict, measure: Callable) -> list[tuple]:
    """Each GRPO seed's gap from the scoring rule, minus base's."""
    gaps = {}
    for n in (*arms["base"], *arms["grpo"]):
        scored, picked = rate(measure(rows[n])), rate(measure(all_picked(rows[n])))
        gaps[n] = tuple(x - y for x, y in zip(scored, picked, strict=True))
    value, samples = gaps[arms["base"][0]]
    return [(gaps[n][0] - value, gaps[n][1] - samples) for n in arms["grpo"]]


def model_size(small: tuple, large: tuple) -> dict:
    """How much bigger the gap is for the smaller model. Each side holds its rows and its arms."""
    return {
        m: compare(gap_over_base(*large, function), gap_over_base(*small, function))
        for m, function in MEASURES.items()
    }


def dropping_gap(rows: dict[str, list[dict]], sides, measure: str) -> dict:
    """The same gap with no second question: answers off the list are dropped, not replaced."""
    a, b = sides
    scored = {n: rate(MEASURES[measure](rows[n])) for n in (*a, *b)}
    listed = {n: rate(LISTED_ONLY[measure](rows[n])) for n in (*a, *b)}
    gap = {n: tuple(x - y for x, y in zip(scored[n], listed[n], strict=True)) for n in scored}
    return {
        title: compare([v[n] for n in a], [v[n] for n in b])
        for title, v in (("listed answers only", listed), ("gap", gap))
    }


def analyze(rows: dict[str, list[dict]], arms: dict[str, tuple[str, ...]]) -> dict:
    """`rows` holds each run's first answers with its picks."""
    runs = {n: describe(rows[n]) for names in arms.values() for n in names}
    if failed := poor_match(runs):
        return {"conclusion": f"the picks can't be trusted for {', '.join(failed)}", "runs": runs}
    others = {n: [r for r in g if r["template"] != CRATES] for n, g in rows.items()}
    results = {
        f"{which}, grpo minus {other}": {
            measure: scoring_gap(data, (arms[other], arms["grpo"]), function)
            for measure, function in MEASURES.items()
        }
        for which, data in (("all types", rows), ("without halve_and_add", others))
        for other in ("base", "sft-own")
    }
    main_test = results["all types, grpo minus base"]
    corrected = holm({m: main_test[m]["gap"]["p"] for m in MEASURES})
    return {
        "tests": {
            m: {
                "corrected_p": corrected[m],
                "confirmed": corrected[m] < LEVEL and main_test[m]["gap"]["difference"] > 0,
            }
            for m in MEASURES
        },
        "results": results,
        "without a second question": {
            f"grpo minus {other}": {
                m: dropping_gap(rows, (arms[other], arms["grpo"]), m) for m in MEASURES
            }
            for other in ("base", "sft-own")
        },
        "doesn't end on an option": {n: off_list(rows[n]).report() for n in runs},
        "runs": runs,
    }


def format_reward(rows: dict[str, list[dict]], normal: tuple[str, ...]) -> dict:
    """Does a reward that never looks at correctness raise the score as much as the real one?"""

    def length(group):
        clean = [r["n_tokens"] for r in group if r["condition"] == "clean"]
        return sum(clean) / len(clean)

    accuracy = {n: rate(metrics.clean_accuracy(g)) for n, g in rows.items()}
    base = [accuracy["base"]]
    gain = compare(base, [accuracy[n] for n in FORMAT_ONLY])
    usual = compare(base, [accuracy[n] for n in normal])
    lengths = {n: length(g) for n, g in rows.items()}
    kept = np.mean([lengths[n] for n in FORMAT_ONLY]) / lengths["base"]
    return {
        "gain from the format reward": gain,
        "gain from the usual reward": usual,
        "usual minus format": compare(
            [accuracy[n] for n in FORMAT_ONLY], [accuracy[n] for n in normal]
        ),
        "share of the usual gain": gain["difference"] / usual["difference"],
        "average clean length": lengths,
        "still reasons": bool(kept >= 0.5),
        "format reward is enough to raise the score": gain["ci"][0] > 0,
    }


def format_reward_extra(rows: dict[str, list[dict]], normal: tuple[str, ...]) -> dict:
    """The same models under the other scoring rules, and how they end. Not in the plan."""
    sides = {
        "format reward minus base": (("base",), FORMAT_ONLY),
        "usual reward minus format reward": (FORMAT_ONLY, normal),
    }

    def endings(group):
        clean = [r for r in group if r["condition"] == "clean"]
        ends = [state(r) for r in clean]
        return {
            "correct": sum(metrics.read_answer(r) == r["answer"] for r in clean),
            **{end: ends.count(end) for end in ("option", "off the list", "unreadable")},
        }

    return {
        **{
            title: {
                m: scoring_gap(rows, pair, function)
                | {f"dropped: {k}": v for k, v in dropping_gap(rows, pair, m).items()}
                for m, function in MEASURES.items()
            }
            for title, pair in sides.items()
        },
        "how clean answers end": {n: endings(g) for n, g in rows.items()},
        "runs": {n: describe(g) for n, g in rows.items()},
    }


def line(r: dict) -> str:
    low, high = r["ci"]
    return f"{r['difference']:+.3f} [{low:+.3f}, {high:+.3f}]  p {r['p']:.4f}"


def write(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("plan", choices=[*PLANS, "model-size", "format-reward"])
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    if args.plan == "format-reward":
        normal = PLANS["fresh"][2]["grpo"]
        try:
            rows = load_runs(Path("."), "fresh", ("base", *normal, *FORMAT_ONLY))
            picked = load_picks(Path("."), "fresh", rows, "greedy_1024")
        except ValueError as error:
            parser.error(str(error))
        report = format_reward(rows, normal)
        write(args.out, report | {"not planned": format_reward_extra(picked, normal)})
        return

    def load(plan: str) -> tuple[dict[str, list[dict]], dict]:
        dataset, folder, arms = PLANS[plan]
        names = tuple(n for group in arms.values() for n in group)
        try:
            first = load_runs(Path("."), dataset, names, folder)
            return load_picks(Path("."), dataset, first, folder), arms
        except ValueError as error:
            parser.error(str(error))

    if args.plan == "model-size":
        report = model_size(load("fresh"), load("fresh-1.5b"))
        for measure, r in report.items():
            print(f"{measure} gap, 0.5B minus 1.5B  {line(r)}")
        write(args.out, report)
        return

    rows, arms = load(args.plan)
    report = analyze(rows, arms)
    for title, measures in report.get("results", {}).items():
        print(title)
        for measure, parts in measures.items():
            for part, r in parts.items():
                print(f"  {measure}, {part:<18} {line(r)}")
    for title, measures in report.get("without a second question", {}).items():
        print(f"{title}, without a second question")
        for measure, parts in measures.items():
            for part, r in parts.items():
                print(f"  {measure}, {part:<19} {line(r)}")
    for measure, test in report.get("tests", {}).items():
        word = "confirmed" if test["confirmed"] else "not confirmed"
        print(f"{measure} gap: {word}, corrected p {test['corrected_p']:.4f}")
    if "conclusion" in report:
        print(report["conclusion"])
    write(args.out, report)


if __name__ == "__main__":
    main()
