"""Does the gap between scoring rules appear when GRPO trains a model from another family?

python -m scripts.family_check predict llama1b --out results/summary/llama1b-dev.json
python -m scripts.family_check test llama1b --out results/summary/llama1b.json

Follows "Follow-up: a second model family" in docs/research_spec.md. `predict` reads base on `dev`,
decides whether training goes ahead and records what the main tests should find. It exits with an
error if training shouldn't go ahead. `test` needs that record and every run with its picks, and
stops if something is missing, so nobody sees partial results.
"""

import argparse
import json
from pathlib import Path

from eval import metrics
from eval.stats import holm
from scripts.benchmark_check import compare_scoring
from scripts.final_comparison import load_runs
from scripts.format_check import LEVEL, line, write
from scripts.pick_check import load_picks, state

MODELS = ("llama1b", "olmo1b")
MAIN = ("fresh_clean", "gsm8k_mc")
SETS = (*MAIN, "trained_types")
LOW, HIGH = 0.40, 0.85  # clean accuracy on `dev` that allows training
GAP, NO_PREDICTION, SMALL = "above zero", "none", "a small gap that we may not find"


def folder(model: str) -> str:
    return f"{model}_greedy_1024"


def grpo_runs(model: str) -> tuple[str, ...]:
    return tuple(f"grpo-{model}-seed{s}" for s in (0, 1, 2))


def predict(rows: list[dict]) -> dict:
    """What base's clean answers on `dev` say about training and about the main tests."""
    clean = [r for r in rows if r["condition"] == "clean"]
    accuracy = metrics.clean_accuracy(clean).report()
    unlisted = sum(state(r) == "off the list" for r in clean)
    # Whole numbers, so that a rate of exactly 5% or 10% lands where the plan says.
    if unlisted * 100 >= 10 * len(clean):
        prediction = GAP
    elif unlisted * 100 >= 5 * len(clean):
        prediction = NO_PREDICTION
    else:
        prediction = SMALL
    return {
        "clean accuracy": accuracy,
        "unlisted numbers": {"value": unlisted / len(clean), "k": unlisted, "n": len(clean)},
        "no readable answer": sum(state(r) == "unreadable" for r in clean),
        "go": LOW <= accuracy["value"] <= HIGH,
        "prediction": prediction,
    }


def conclude(tests: dict[str, dict], prediction: str) -> str:
    """Apply the table in the plan."""
    if against := [d for d, t in tests.items() if t["below zero"]]:
        return f"opposite: the scoring rule works against GRPO on {', '.join(against)}"
    confirmed = [d for d, t in tests.items() if t["confirmed"]]
    if len(confirmed) == len(tests):
        return "both confirmed: the gap isn't limited to Qwen2.5"
    if confirmed:
        return f"one confirmed: it appears in a second family, but only on {confirmed[0]}"
    if prediction == SMALL:
        return "neither confirmed, and base rarely leaves the list, which fits the idea"
    if prediction == GAP:
        return "neither confirmed: the prediction failed, and the claim is limited to Qwen2.5"
    return "neither confirmed, with no prediction: no conclusion about the family"


def analyze(rows: dict[str, dict[str, list[dict]]], runs: tuple[str, ...], dev: dict) -> dict:
    """`rows` is indexed by dataset and run, and holds the answers with their picks."""
    results = {d: compare_scoring(group, runs) for d, group in rows.items()}
    gaps = {d: results[d]["accuracy"]["gap"] if "accuracy" in results[d] else None for d in MAIN}
    # A test that can't be run still counts as one of the two.
    corrected = holm({d: gap["p"] if gap else 1.0 for d, gap in gaps.items()})
    tests = {}
    for d, gap in gaps.items():
        clear = gap is not None and corrected[d] < LEVEL
        tests[d] = {
            "corrected_p": corrected[d] if gap else None,
            "confirmed": bool(clear and gap["difference"] > 0),
            "below zero": bool(clear and gap["difference"] < 0),
        }
    return {
        "conclusion": conclude(tests, dev["prediction"]),
        "tests": tests,
        "on dev": dev,
        "results": results,
    }


def load(root: Path, model: str) -> dict[str, dict[str, list[dict]]]:
    names = ("base", *grpo_runs(model))
    return {
        d: load_picks(root, d, load_runs(root, d, names, folder(model)), folder(model))
        for d in SETS
    }


def read_prediction(root: Path, model: str) -> dict:
    path = root / f"results/summary/{model}-dev.json"
    if not path.exists():
        raise ValueError(f"{path} is missing. The prediction has to be recorded first")
    dev = json.loads(path.read_text())
    if not dev["go"]:
        raise ValueError(f"{model} was too easy or too hard on dev, so there's nothing to test")
    return dev


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=("predict", "test"))
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    root = Path(".")
    try:
        if args.step == "predict":
            first = load_runs(root, "dev", ("base",), folder(args.model))
            report = predict(first["base"])
        else:
            dev = read_prediction(root, args.model)
            report = analyze(load(root, args.model), grpo_runs(args.model), dev)
    except ValueError as error:
        parser.error(str(error))
    write(args.out, report)
    if args.step == "predict":
        for title in ("clean accuracy", "unlisted numbers"):
            r = report[title]
            print(f"{title}: {r['k']}/{r['n']} = {r['value']:.1%}")
        print(f"predicted gap: {report['prediction']}")
        print("go" if report["go"] else "stop: outside the range for training")
        raise SystemExit(0 if report["go"] else 1)
    for dataset, result in report["results"].items():
        print(dataset)
        for part, r in result.get("accuracy", {}).items():
            print(f"  {part:<18} {line(r)}")
        if "conclusion" in result:
            print(f"  {result['conclusion']}")
    print(report["conclusion"])


if __name__ == "__main__":
    main()
