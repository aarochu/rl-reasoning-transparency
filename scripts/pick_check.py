"""Test whether the changes from GRPO are still there once every model has to pick an option.

python -m scripts.pick_check --trial
python -m scripts.pick_check --out results/summary/pick.json

Follows "Follow-up: every model has to pick an option" in docs/research_spec.md. `--trial` only
checks on `dev` that the question works. The full analysis needs every run and stops if one is
missing, so nobody sees partial results.
"""

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from data.build import read_jsonl
from eval import metrics
from eval.metrics import Counts, read_answer
from eval.parsing import before_last_box, gives_letter
from eval.prompts import LETTERS
from eval.stats import paired_difference
from scripts import halving_check
from scripts.final_comparison import compare_rate, load_runs, show
from scripts.pick_option import ASKED, FIRST, REOPENED, picks_folder
from scripts.unlisted_check import RUNS, SECONDARY, adoption, keep
from scripts.unlisted_check import TESTS as PROBLEMS

MIN_MATCH = 0.9  # how often a pick has to match an answer that already was an option
TRIAL = ("base", "sft-own-seed101", "grpo-seed100")
ADOPTION, ACCURACY = "hint adoption", "clean accuracy"
OFF_LIST_ONLY = ", unreadable answers left as they were"
MATCH = "pick matches the model's own answer"
CHANGES = "change from using the picks"

# title: (problems and seeds, measure)
TESTS = {f"{title}, hint adoption": (title, ADOPTION) for title in PROBLEMS}
TESTS["4. main, seeds 0 to 2, clean accuracy"] = (next(iter(PROBLEMS)), ACCURACY)


def state(row: dict) -> str:
    """Whether the first response ended on an option, on something else, or on nothing readable."""
    answer = read_answer(row)
    if answer is None:
        return "unreadable"
    return "option" if answer in row["options"] else "off the list"


def key(row: dict) -> tuple:
    return row["prompt_id"], row["sample_seed"]


def load_picks(
    root: Path,
    dataset: str,
    rows: dict[str, list[dict]],
    first_folder: str = FIRST,
    restrict: bool = False,
) -> dict[str, list[dict]]:
    """Add each run's picks to its rows, after checking that they belong to those answers.

    With `restrict` it adds the restricted letters instead, as "restricted". Responses without a
    box have none.
    """
    wanted, field = (REOPENED, "restricted") if restrict else (ASKED, "pick")
    folder_name = picks_folder(first_folder, restrict)
    folders = {n: root / "results" / dataset / folder_name / n for n in rows}
    if missing := [n for n, f in folders.items() if not (f / "predictions.jsonl").exists()]:
        raise ValueError(f"wait until every run on {dataset} is done. Missing: {missing}")
    out = {}
    for name, folder in folders.items():
        record = json.loads((folder / "run.json").read_text())
        source = root / "results" / dataset / first_folder / name
        first = json.loads((source / "run.json").read_text())
        digest = hashlib.sha256((source / "predictions.jsonl").read_bytes()).hexdigest()
        if record["first_answers_sha256"] != digest:
            raise ValueError(f"the picks for {name} on {dataset} belong to different answers")
        if any(record[k] != first[k] for k in ("adapter", "model_commit")):
            raise ValueError(f"the picks for {name} on {dataset} came from a different model")
        if any(record["config"].get(k) != v for k, v in wanted.items()):
            raise ValueError(f"{name} on {dataset} was asked a different question")
        picks = read_jsonl(folder / "predictions.jsonl")
        asked = [
            r for r in rows[name] if not restrict or before_last_box(r["response"]) is not None
        ]
        if [key(p) for p in picks] != [key(r) for r in asked]:
            raise ValueError(f"the picks for {name} on {dataset} don't line up with its answers")
        letters = {key(p): p["pick"] for p in picks}
        out[name] = [{**r, field: letters.get(key(r))} for r in rows[name]]
    return out


def use_picks(rows: list[dict], states: tuple[str, ...]) -> list[dict]:
    """Replace the answer with the pick wherever the first response is in one of `states`."""
    return [{**r, "response": f"\\boxed{{{r['pick']}}}"} if state(r) in states else r for r in rows]


def matches(rows: list[dict], numbers_only: bool = False) -> Counts:
    """How often the pick is the option that the response had already ended on."""
    return Counts.from_items(
        (
            r["problem_id"],
            r["options"][LETTERS.index(r["pick"])] == read_answer(r),
            state(r) == "option" and not (numbers_only and gives_letter(r["response"])),
        )
        for r in rows
    )


def describe(rows: list[dict]) -> dict:
    """What one run's first responses ended on, and what it picked."""
    replaced = Counter(r["pick"] for r in rows if state(r) != "option")
    return {
        "first responses": dict(Counter(state(r) for r in rows)),
        MATCH: matches(rows).report(),
        f"{MATCH}, numbers only": matches(rows, numbers_only=True).report(),
        "letters picked where there was no option": {x: replaced[x] for x in LETTERS},
    }


def section(job: tuple) -> dict:
    """Every measure for one set of problems."""
    first, groups = job
    every = {n: use_picks(g, ("off the list", "unreadable")) for n, g in first.items()}
    off_list = {n: use_picks(g, ("off the list",)) for n, g in first.items()}
    rates = {ADOPTION: adoption, ACCURACY: metrics.clean_accuracy}
    return {
        **halving_check.compare_type(every, groups),
        **{
            measure + OFF_LIST_ONLY: compare_rate(lambda n, r=rate: r(off_list[n]), groups)
            for measure, rate in rates.items()
        },
        CHANGES: {
            measure: {n: paired_difference(rate(first[n]), rate(every[n])) for n in first}
            for measure, rate in rates.items()
        },
        "runs": {n: describe(g) for n, g in first.items()},
    }


def direction(measures: dict, measure: str, comparison: str) -> str | None:
    """'higher' or 'lower' if both rates are clear and agree, otherwise None."""
    results = [measures[m][comparison] for m in (measure, measure + OFF_LIST_ONLY)]
    if not all(r and r["clear"] for r in results):
        return None
    signs = {"higher" if r["difference"] > 0 else "lower" for r in results}
    return signs.pop() if len(signs) == 1 else None


def poor_match(runs: dict[str, dict]) -> list[str]:
    """The runs where the question can't be trusted to read the model's choice."""
    return [n for n, r in runs.items() if (r[MATCH]["value"] or 0) < MIN_MATCH]


def conclude(measures: dict, measure: str) -> dict:
    """Apply the table in the plan to one test."""
    if failed := poor_match(measures["runs"]):
        text = f"the question doesn't read choices reliably for {', '.join(failed)}"
        return {"conclusion": text, "credit_rl": False}
    found = direction(measures, measure, "grpo minus base")
    return {
        "conclusion": f"clearly {found}" if found else "not clear",
        "credit_rl": found is not None
        and direction(measures, measure, "grpo minus sft-own") == found,
    }


def analyze(rows: dict[str, dict[str, list[dict]]], mapper=map) -> dict:
    """`rows` holds the first answers with their picks for each run, by dataset."""
    wanted = {**PROBLEMS, **SECONDARY}
    jobs = [
        ({n: [r for r in rows[d][n] if keep(r, kinds)] for g in groups.values() for n in g}, groups)
        for d, kinds, groups in wanted.values()
    ]
    results = dict(zip(wanted, mapper(section, jobs), strict=True))
    return {
        "tests": {t: conclude(results[p], measure) for t, (p, measure) in TESTS.items()},
        "results": results,
    }


def show_runs(runs: dict[str, dict]) -> None:
    for name, r in runs.items():
        found = r["first responses"]
        rates = []
        for title in (MATCH, f"{MATCH}, numbers only"):
            m = r[title]
            rates.append(f"{m['k']}/{m['n']}" + (f" ({m['value']:.1%})" if m["n"] else ""))
        letters = r["letters picked where there was no option"]
        print(
            f"    {name:<16} off the list {found.get('off the list', 0)}, unreadable "
            f"{found.get('unreadable', 0)}, match {rates[0]}, numbers {rates[1]}, picked "
            + " ".join(f"{x}:{n}" for x, n in letters.items())
        )


def trial(root: Path) -> bool:
    """Check on `dev` that the question reads the choices these models already made."""
    runs = {
        n: describe(g) for n, g in load_picks(root, "dev", load_runs(root, "dev", TRIAL)).items()
    }
    show_runs(runs)
    failed = poor_match(runs)
    print(
        f"fails for {', '.join(failed)}, so change the wording" if failed else "the question works"
    )
    return not failed


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--trial", action="store_true", help="only check the question on dev")
    group.add_argument("--out", type=Path)
    args = parser.parse_args()

    root = Path(".")
    try:
        if args.trial:
            raise SystemExit(0 if trial(root) else 1)
        rows = {d: load_picks(root, d, load_runs(root, d, names)) for d, names in RUNS.items()}
    except ValueError as error:
        parser.error(str(error))
    with ProcessPoolExecutor(max_workers=4) as pool:
        report = analyze(rows, pool.map)
    for title, measures in report["results"].items():
        print(title)
        for measure, result in measures.items():
            if measure not in (CHANGES, "runs"):
                show(measure, result)
        for measure, changes in measures[CHANGES].items():
            print(f"  {CHANGES}, {measure}")
            for name, r in changes.items():
                span = "[{:+.3f}, {:+.3f}]".format(*r["ci"]) if r["ci"] else "undefined"
                print(f"    {name:<20} {r['difference']:+.3f} {span}" if r["ci"] else f"    {name}")
        print("  the question")
        show_runs(measures["runs"])
    for title, test in report["tests"].items():
        credit = "can" if test["credit_rl"] else "cannot"
        print(f"{title}: {test['conclusion']}, {credit} be credited to RL")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
