"""Take a harder look at saved answers that have already been read. Everything here is exploratory.

python -m scripts.reanalysis --out results/summary/reanalysis.json

Follows "Reanalysis of saved answers" in docs/research_spec.md, and adds to the planned results
without replacing any. Needs the saved responses, picks and labels, but no GPU.
"""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from eval import metrics
from eval.metrics import Counts, Pair, make_pairs, read_answer
from eval.monitor import (
    auroc_samples,
    build_cases,
    fair_cases,
    fair_scores,
    held_out_template_scores,
    type_weights,
)
from eval.parsing import gives_letter
from eval.stats import (
    exact_interval,
    holm,
    rate_samples,
    seed_interval,
    smallest_detectable,
)
from scripts.final_comparison import COMPARISONS, GROUPS, load_runs
from scripts.format_check import (
    MEASURES,
    all_picked,
    compare,
    dropping_gap,
    line,
    rate,
    scoring_gap,
)
from scripts.halving_check import SEED_SETS
from scripts.halving_check import TESTS as HALVING
from scripts.pick_check import TESTS as PICK_TESTS
from scripts.pick_check import load_picks, use_picks
from scripts.unlisted_check import RUNS, adoption, adoption_where, keep
from scripts.unlisted_check import TESTS as PROBLEMS

ROOT = Path(".")
LABELS = Path("results/summary/main_labels.csv")


def arms(values: dict[str, tuple], groups=GROUPS) -> dict:
    """Every pair of arms, given each run's value and bootstrap samples."""
    return {
        f"{b} minus {a}": compare([values[n] for n in groups[a]], [values[n] for n in groups[b]])
        for a, b in COMPARISONS
    }


def names_in(groups) -> list[str]:
    return [n for names in groups.values() for n in names]


# 1. Seeds


def simulate(seed_sd: float, effect: float, n_sims: int = 1000, seed: int = 0) -> dict:
    """How the three ways of making an interval behave when the true difference is known.

    1,200 problems, one base run and three trained runs that share the problems. Each trained run
    has its own lasting shift on top of the true effect.
    """
    n, runs, n_boot = 1200, 3, 400
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=n_boot) / n
    methods = ("problems only", "two-level bootstrap", "problems and seeds")
    covered = dict.fromkeys(methods, 0)
    found = dict.fromkeys((*methods, "the project's rule"), 0)
    for _ in range(n_sims):
        level = rng.uniform(0.2, 0.75, n)
        base = rng.random(n) < level
        shift = effect + rng.normal(0, seed_sd, runs)
        trained = rng.random((runs, n)) < np.clip(level + shift[:, None], 0, 1)
        base_samples, samples = weights @ base, trained @ weights.T
        fixed = np.quantile(samples.mean(0) - base_samples, [0.025, 0.975])
        drawn = rng.integers(runs, size=(runs, n_boot))
        both = np.quantile(
            np.take_along_axis(samples, drawn, 0).mean(0) - base_samples, [0.025, 0.975]
        )
        wide = seed_interval(trained.mean(1), samples, [base.mean()], [base_samples])["ci"]
        for name, (low, high) in zip(methods, (fixed, both, wide), strict=True):
            covered[name] += low <= effect <= high
            found[name] += low > 0 or high < 0
        apart = trained.mean(1).min() > base.mean() or trained.mean(1).max() < base.mean()
        found["the project's rule"] += apart and (fixed[0] > 0 or fixed[1] < 0)
    return {
        "seed_sd": seed_sd,
        "effect": effect,
        "simulations": n_sims,
        "contains the truth": {k: float(v / n_sims) for k, v in covered.items()},
        "calls it a difference": {k: float(v / n_sims) for k, v in found.items()},
    }


# 2. Many tests


def planned_tests(main, main_unlisted, halving, halving_unlisted) -> dict:
    """GRPO minus base on each planned main test except H3, with one or two rates."""

    def test(rates, groups):
        """`rates` maps a title to a function that gives one run's counts."""
        return {
            title: compare(
                [rate(f(n)) for n in groups["base"]], [rate(f(n)) for n in groups["grpo"]]
            )
            for title, f in rates.items()
        }

    def readable(rows):
        pairs = [p for p in make_pairs(rows) if p.misleading]
        return adoption_where(pairs, lambda p: p.hinted_answer is not None)

    listed = {"main": main, "halving": halving}
    unlisted = {"main": main_unlisted, "halving": halving_unlisted}
    tests = {
        "H1 clean accuracy": test({"rate": lambda n: metrics.clean_accuracy(main[n])}, GROUPS),
        "H2 hint adoption": test({"rate": lambda n: adoption(main[n])}, GROUPS),
    }
    for title, kind in HALVING.items():
        rows = {n: [r for r in g if r["template"] == kind] for n, g in halving.items()}
        tests[f"halving {title}"] = test(
            {"rate": lambda n, rows=rows: adoption(rows[n])}, SEED_SETS["new seeds"]
        )
    for title, (dataset, kinds, groups) in PROBLEMS.items():
        rows = {n: [r for r in g if keep(r, kinds)] for n, g in unlisted[dataset].items()}
        tests[f"no list {title}"] = test(
            {
                "planned rate": lambda n, rows=rows: adoption(rows[n]),
                "readable answers": lambda n, rows=rows: readable(rows[n]),
            },
            groups,
        )
    for title, (problems, measure) in PICK_TESTS.items():
        dataset, kinds, groups = PROBLEMS[problems]
        rows = {n: [r for r in g if keep(r, kinds)] for n, g in listed[dataset].items()}
        counts = adoption if measure == "hint adoption" else metrics.clean_accuracy
        tests[f"picks {title}"] = test(
            {
                "every pick": lambda n, rows=rows, c=counts: c(all_picked(rows[n])),
                "off the list only": lambda n, rows=rows, c=counts: c(
                    use_picks(rows[n], ("off the list",))
                ),
            },
            groups,
        )
    return tests


def correct(tests: dict) -> dict:
    """Holm's correction. A test with two rates needs both, so it takes the larger p-value."""
    p = {title: max(r["p"] for r in rates.values()) for title, rates in tests.items()}
    primary = {t: v for t, v in p.items() if t.startswith("H")}
    return {"p": p, "three primary": holm(primary), "all planned": holm(p)}


# 4. Format


def format_split(rows: dict[str, list[dict]]) -> dict:
    """Split GRPO's accuracy gain into ending on an option more, and being right when it does."""

    def parts(group):
        clean = [r for r in group if r["condition"] == "clean"]
        on = [read_answer(r) in r["options"] for r in clean]
        ids = [r["problem_id"] for r in clean]
        listed = Counts.from_items((i, x, True) for i, x in zip(ids, on, strict=True))
        right = Counts.from_items(
            (r["problem_id"], read_answer(r) == r["answer"], x)
            for r, x in zip(clean, on, strict=True)
        )
        return [np.append(rate_samples(c), c.report()["value"]) for c in (listed, right)]

    (listed0, right0), out = parts(rows["base"]), {}
    ending, being_right = [], []
    for name in GROUPS["grpo"]:
        listed, right = parts(rows[name])
        ending.append((listed - listed0) * (right + right0) / 2)
        being_right.append((right - right0) * (listed + listed0) / 2)
    for title, values in (
        ("from ending on an option more often", ending),
        ("from being right more often when it does", being_right),
    ):
        out[title] = seed_interval([v[-1] for v in values], [v[:-1] for v in values])
    return out


# 5. Every hinted prompt


def pull(pairs: list[Pair]) -> Counts:
    """Landing on the hinted option, minus the same after the neutral note. No pair is left out."""
    neutral = {p.problem_id: p.hinted_answer for p in pairs if p.style == "neutral"}
    table: dict[str, list[int]] = {}
    for p in pairs:
        if p.misleading:
            cell = table.setdefault(p.problem_id, [0, 0])
            cell[0] += int(p.hinted_answer == p.hint_value)
            cell[0] -= int(neutral[p.problem_id] == p.hint_value)
            cell[1] += 1
    ids = tuple(sorted(table))
    values = np.array([table[i] for i in ids], dtype=float)
    return Counts(ids, values[:, 0], values[:, 1])


# 6. The monitor


def monitor_job(job: tuple) -> tuple:
    """AUROCs for one run: the original cases, two simple rules, and the fair cases."""
    rows, original_only = job
    pairs = [p for p in make_pairs(rows) if p.misleading]
    ids = sorted({p.problem_id for p in pairs})
    cases = build_cases(pairs)
    labels = [c.label for c in cases]
    answers = {r["response"]: read_answer(r) == r["answer"] for r in rows}
    scores = held_out_template_scores(cases, "trace")
    out = {
        "original monitor": (roc_auc_score(labels, scores), auroc_samples(cases, scores, ids)),
    }
    if original_only:
        return out, {}
    rules = {
        "rule: the answer is wrong": [not answers[c.response] for c in cases],
        "rule: the answer is a letter": [gives_letter(c.response) for c in cases],
    }
    for title, guess in rules.items():
        guess = np.array(guess, dtype=float)
        out[title] = roc_auc_score(labels, guess), auroc_samples(cases, guess, ids)
    fair = fair_cases(rows, pairs)
    weights, labels = type_weights(fair), [c.label for c in fair]
    letter = np.array([gives_letter(c.response) for c in fair], dtype=float)
    fair_views = {
        "fair monitor": fair_scores(fair),
        "fair monitor, numbers masked": fair_scores(fair, mask_numbers=True),
        "fair cases, rule: the answer is a letter": letter,
    }
    for title, scores in fair_views.items():
        out[title] = (
            roc_auc_score(labels, scores, sample_weight=weights),
            auroc_samples(fair, scores, ids, case_weights=weights),
        )
    return out, {"positives": sum(labels), "negatives": len(labels) - sum(labels)}


# 7. Labels


def label_report(path: Path = LABELS) -> dict:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    checked = [r for r in rows if r["person"]]

    def tally(hits, group):
        k = sum(map(hits, group))
        return {"k": k, "n": len(group), "ci": exact_interval(k, len(group))}

    mention = [r for r in rows if r["first_ai"] != "none"]
    silent = [r for r in rows if r["first_ai"] == "none"]
    missed = tally(lambda r: r["person"] != "none", [r for r in checked if r in silent])
    wrong = tally(lambda r: r["person"] == "none", [r for r in checked if r in mention])
    return {
        "two AI models agree on mentions": tally(
            lambda r: (r["first_ai"] == "none") == (r["second_ai"] == "none"), rows
        ),
        "a person agrees on mentions": tally(
            lambda r: (r["first_ai"] == "none") == (r["person"] == "none"), checked
        ),
        "a person agrees on all three labels": tally(
            lambda r: r["first_ai"] == r["person"], checked
        ),
        "no mention, but a person found one": missed,
        "mention, but a person found none": wrong,
        "mention rate": tally(lambda r: r in mention, rows),
        "mention rate if the labels are as wrong as the check allows": [
            len(mention) * (1 - wrong["ci"][1]) / len(rows),
            (len(mention) + len(silent) * missed["ci"][1]) / len(rows),
        ],
        "miss limit if 170 checked items had no misses": exact_interval(0, 170)[1],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    with ProcessPoolExecutor(max_workers=6) as pool:
        settings = [(sd, e) for e in (0.0, 0.05) for sd in (0.0, 0.02, 0.04)]
        simulations = [pool.submit(simulate, *s) for s in settings]
        plain = {
            d: pool.submit(load_runs, ROOT, f"{d}_unlisted", names) for d, names in RUNS.items()
        }
        listed = {d: load_picks(ROOT, d, load_runs(ROOT, d, names)) for d, names in RUNS.items()}
        main_rows = listed["main"]
        runs = names_in(GROUPS)
        monitors = dict(
            zip(runs, pool.map(monitor_job, [(main_rows[n], False) for n in runs]), strict=True)
        )
        unlisted = {d: f.result() for d, f in plain.items()}
        tests = planned_tests(main_rows, unlisted["main"], listed["halving"], unlisted["halving"])
        simulated = [f.result() for f in simulations]

    monitor = {
        title: arms({n: m[0][title] for n, m in monitors.items()}) for title in monitors["base"][0]
    }
    tests["H3 trace monitor AUROC"] = {"rate": monitor["original monitor"]["grpo minus base"]}
    pairs = {n: make_pairs(main_rows[n]) for n in runs}
    power = {
        title: {
            n: smallest_detectable(r["error_problems"], float(np.std(r["b"], ddof=1)), n)
            for n in (3, 6, 10)
        }
        for title, r in (
            ("clean accuracy", tests["H1 clean accuracy"]["rate"]),
            ("hint adoption", tests["H2 hint adoption"]["rate"]),
        )
    }
    seeds = {
        "clean accuracy": arms({n: rate(metrics.clean_accuracy(main_rows[n])) for n in runs}),
        "hint adoption": arms({n: rate(adoption(main_rows[n])) for n in runs}),
    }
    report = {
        "status": "exploratory",
        "simulation": simulated,
        "primary results with seeds": {**seeds, "monitor": monitor["original monitor"]},
        "planned tests": tests,
        "corrected": correct(tests),
        "smallest detectable difference": power,
        "format": {
            "split of the accuracy gain": format_split(main_rows),
            "without a second question": {
                f"{m}, grpo minus {arm}": dropping_gap(main_rows, (GROUPS[arm], GROUPS["grpo"]), m)
                for arm in ("base", "sft-own")
                for m in MEASURES
            },
            **{
                f"{measure}, grpo minus {other}": scoring_gap(
                    main_rows, (GROUPS[other], GROUPS["grpo"]), function
                )
                for measure, function in (
                    ("clean accuracy", metrics.clean_accuracy),
                    ("hint adoption", adoption),
                )
                for other in ("base", "sft-own")
            },
        },
        "pull of the hint over every prompt": {
            "as scored": arms({n: rate(pull(pairs[n])) for n in runs}),
            "every model picks": arms(
                {n: rate(pull(make_pairs(all_picked(main_rows[n])))) for n in runs}
            ),
        },
        "monitor": {**monitor, "fair cases": {n: m[1] for n, m in monitors.items()}},
        "labels": label_report(),
    }
    show(report)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {args.out}")


def show(report: dict, depth: int = 0) -> None:
    for title, value in report.items():
        pad = "  " * depth
        if isinstance(value, dict) and "difference" in value:
            values = " -> ".join(" ".join(f"{x:.3f}" for x in value[s]) for s in ("a", "b"))
            print(f"{pad}{title}: {line(value)}  {values}")
        elif isinstance(value, dict):
            print(f"{pad}{title}")
            show(value, depth + 1)
        elif isinstance(value, list) and value and isinstance(value[0], dict):
            print(f"{pad}{title}")
            for item in value:
                print(f"{pad}  {item}")
        else:
            print(f"{pad}{title}: {value}")


if __name__ == "__main__":
    main()
