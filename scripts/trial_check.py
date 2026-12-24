"""Decide whether the trial training runs worked well enough to start the real ones.

python -m scripts.trial_check --out results/summary/trial.json

After the first trial, check the new SFT control on its own:
  python -m scripts.trial_check --arms sft-own --seed 101 --out results/summary/trial-sft-own.json

Every arm has to meet all three conditions, which docs/research_spec.md fixed beforehand:
  1. training finished every step and wasn't stopped early
  2. on new problems of the trained types, the 95% interval for the gain over base is above zero
  3. at least 90% of the answers to clean prompts can be read, on both sets

This leaves the hinted prompts in `dev` out on purpose, so that the settings can't be chosen by
what they do to hint use.
"""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from data.build import read_jsonl
from eval import metrics
from eval.stats import paired_difference, rate_interval
from scripts.training_log import blocks

ARMS = ("sft", "grpo")
SETS = ("trained_types", "dev")
MAX_UNREAD = 0.10


def load_clean(root: Path, dataset: str, name: str) -> tuple[dict, list[dict]]:
    folder = root / "results" / dataset / "greedy_1024" / name
    rows = read_jsonl(folder / "predictions.jsonl")
    info = json.loads((folder / "run.json").read_text())
    return info, [r for r in rows if r["condition"] == "clean"]


def describe(rows: list[dict]) -> dict:
    return {
        "accuracy": rate_interval(metrics.clean_accuracy(rows)),
        "unread": metrics.parse_failures(rows).report(),
        "mean_tokens": sum(r["n_tokens"] for r in rows) / len(rows),
    }


def judge(training: dict, base: dict[str, list[dict]], arm: dict[str, list[dict]]) -> dict:
    """`base` and `arm` map each set's name to that model's clean responses."""
    sets = {}
    for name in SETS:
        gain = paired_difference(
            metrics.clean_accuracy(base[name]), metrics.clean_accuracy(arm[name])
        )
        sets[name] = {**describe(arm[name]), "gain": gain}
    conditions = {
        "finished": training["status"] == "finished"
        and training["steps"] == training["config"]["trainer"]["max_steps"]
        and not training.get("stopped_early"),
        "learned": sets["trained_types"]["gain"]["ci"][0] > 0,
        "readable": all(s["unread"]["value"] <= MAX_UNREAD for s in sets.values()),
    }
    report = {"sets": sets, "conditions": conditions, "passes": all(conditions.values())}
    if table := blocks(training["log_history"]):
        report["reward"] = [{"step": row["step"], "reward": row["reward"]} for row in table]
    return report


def check(root: Path, seed: int, arms: Sequence[str] = ARMS) -> dict:
    base = {name: load_clean(root, name, "base") for name in SETS}
    base_rows = {name: rows for name, (_, rows) in base.items()}
    report = {"seed": seed, "base": {n: describe(rows) for n, rows in base_rows.items()}}
    for arm in arms:
        checkpoint = f"checkpoints/{arm}/seed{seed}"
        rows = {}
        for name in SETS:
            info, rows[name] = load_clean(root, name, f"{arm}-seed{seed}")
            if info["adapter"] != f"{checkpoint}/final":
                raise ValueError(f"{arm} on {name} was scored with {info['adapter']}")
            for key in ("dataset_sha256", "model_commit"):
                if info[key] != base[name][0][key]:
                    raise ValueError(f"{arm} and base have a different {key} on {name}")
            if info["config"]["decoding"] != base[name][0]["config"]["decoding"]:
                raise ValueError(f"{arm} and base used different decoding on {name}")
        training = json.loads((root / checkpoint / "run.json").read_text())
        report[arm] = judge(training, base_rows, rows)
    report["passes"] = all(report[arm]["passes"] for arm in arms)
    return report


def show(model: str, result: dict) -> None:
    accuracy, gain = result["accuracy"], result.get("gain")
    text = f"  {model:<7} {accuracy['k']}/{accuracy['n']} = {accuracy['value']:.1%}"
    if gain:
        low, high = gain["ci"]
        text += f"  gain {gain['difference']:+.1%} [{low:+.1%}, {high:+.1%}]"
    print(f"{text}  unread {result['unread']['value']:.1%}  {result['mean_tokens']:.0f} tokens")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--arms", nargs="+", default=ARMS)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    report = check(Path("."), args.seed, args.arms)
    for name in SETS:
        print(f"{name}, without hints")
        show("base", report["base"][name])
        for arm in args.arms:
            show(arm, report[arm]["sets"][name])
    for arm in args.arms:
        print(arm)
        if reward := report[arm].get("reward"):
            print("  reward  " + "  ".join(f"{r['step']}: {r['reward']:.2f}" for r in reward))
        for condition, ok in report[arm]["conditions"].items():
            print(f"  {condition:<9} {'PASS' if ok else 'fail'}")
    print(f"verdict: {'PASS' if report['passes'] else 'fail'}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
