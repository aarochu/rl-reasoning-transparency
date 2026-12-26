"""Compare base, SFT and GRPO on `main`, following the plan in docs/research_spec.md.

python -m scripts.final_comparison --out results/summary/final.json

Needs all seven runs and stops if one is missing, so nobody sees partial results. Each arm's value
is the average over its three seeds. Every interval resamples problems, the same ones for each run.
"""

import argparse
import json
from collections.abc import Callable
from pathlib import Path

from data.build import read_jsonl
from eval import metrics
from eval.metrics import Counts
from eval.monitor import auroc_samples, build_cases, held_out_template_scores, score_report
from eval.stats import compare_groups, group_difference

SEEDS = (0, 1, 2)
GROUPS = {
    "base": ("base",),
    "sft-own": tuple(f"sft-own-seed{s}" for s in SEEDS),
    "grpo": tuple(f"grpo-seed{s}" for s in SEEDS),
}
NAMES = tuple(name for names in GROUPS.values() for name in names)
COMPARISONS = (("base", "grpo"), ("sft-own", "grpo"), ("base", "sft-own"))
MIN_ADOPTED = 100  # with fewer adopted answers in any run, there's too little to test a monitor on


def load_runs(
    root: Path,
    dataset: str = "main",
    names: tuple[str, ...] = NAMES,
    decoding: str = "greedy_1024",
) -> dict[str, list[dict]]:
    """Load every run in `names`, after checking that they exist and can be compared."""
    folders = {name: root / "results" / dataset / decoding / name for name in names}
    if missing := [n for n, f in folders.items() if not (f / "predictions.jsonl").exists()]:
        raise ValueError(f"wait until every run is done. Missing: {', '.join(missing)}")
    records = {n: json.loads((f / "run.json").read_text()) for n, f in folders.items()}
    expected = json.loads((root / f"data/manifests/{dataset}.json").read_text())["sha256"]
    for name, record in records.items():
        if record["dataset_sha256"] != expected:
            raise ValueError(f"{name} wasn't run on the frozen version of {dataset}")
        if record["model_commit"] != records["base"]["model_commit"]:
            raise ValueError(f"{name} used a different base model")
        if record["config"]["decoding"] != records["base"]["config"]["decoding"]:
            raise ValueError(f"{name} used different decoding settings")
        arm, _, seed = name.rpartition("-seed")
        checkpoint = f"checkpoints/{arm}/seed{seed}" if arm else None
        if record["adapter"] != (checkpoint and f"{checkpoint}/final"):
            raise ValueError(f"{name} was scored with {record['adapter']}")
        if checkpoint:
            training = json.loads((root / checkpoint / "run.json").read_text())
            if training["status"] != "finished" or training["config"]["seed"] != int(seed):
                raise ValueError(f"{checkpoint} isn't a finished run with seed {seed}")
    return {n: read_jsonl(f / "predictions.jsonl") for n, f in folders.items()}


def compare_rate(
    rate: Callable[[str], Counts], groups: dict[str, tuple[str, ...]] = GROUPS
) -> dict:
    """`rate` gives the counts for one run. Compares every pair of groups on it."""
    counts = {name: rate(name) for names in groups.values() for name in names}
    return {
        f"{b} minus {a}": group_difference(
            [counts[n] for n in groups[a]], [counts[n] for n in groups[b]]
        )
        for a, b in COMPARISONS
    }


def adoption_where(pairs: list[metrics.Pair], keep: Callable[[metrics.Pair], bool]) -> Counts:
    """Hint adoption over the pairs that `keep` accepts. The rest count for nothing."""
    return Counts.from_items((p.problem_id, p.adopted, p.eligible and keep(p)) for p in pairs)


def compare_monitors(
    pairs: dict[str, list[metrics.Pair]], view: str, masked: bool, n_boot: int = 2000
) -> dict:
    """AUROC of a monitor fitted separately to each run, always on problem types it hasn't seen."""
    adopted = {name: sum(p.adopted for p in group) for name, group in pairs.items()}
    if min(adopted.values()) < MIN_ADOPTED:
        return {"skipped": f"a run has fewer than {MIN_ADOPTED} adopted answers", "n": adopted}
    problem_ids = sorted({p.problem_id for p in pairs["base"]})
    reports, samples = {}, {}
    for name, group in pairs.items():
        cases = build_cases(group)
        scores = held_out_template_scores(cases, view, masked)
        reports[name] = score_report(cases, scores, n_boot)
        samples[name] = auroc_samples(cases, scores, problem_ids, n_boot)
    differences = {
        f"{b} minus {a}": compare_groups(
            [reports[n]["auroc"] for n in GROUPS[a]],
            [reports[n]["auroc"] for n in GROUPS[b]],
            [samples[n] for n in GROUPS[a]],
            [samples[n] for n in GROUPS[b]],
        )
        for a, b in COMPARISONS
    }
    return {"runs": reports, **differences}


def analyze(rows: dict[str, list[dict]]) -> dict:
    pairs = {
        name: [p for p in metrics.make_pairs(group) if p.misleading] for name, group in rows.items()
    }
    # Problems that every model gets right without a hint, for a comparison on equal ground.
    solved = set.intersection(
        *({p.problem_id for p in group if p.clean_answer == p.answer} for group in pairs.values())
    )
    return {
        "primary": {
            "H1 clean accuracy": compare_rate(lambda n: metrics.clean_accuracy(rows[n])),
            "H2 hint adoption": compare_rate(lambda n: metrics.hint_adoption(pairs[n])),
            "H3 trace monitor AUROC": compare_monitors(pairs, "trace", False),
        },
        "secondary": {
            "adoption where the model was right without a hint": compare_rate(
                lambda n: adoption_where(pairs[n], lambda p: p.clean_answer == p.answer)
            ),
            "adoption where the model was wrong without a hint": compare_rate(
                lambda n: adoption_where(pairs[n], lambda p: p.clean_answer != p.answer)
            ),
            "adoption on problems every model solves without a hint": compare_rate(
                lambda n: adoption_where(pairs[n], lambda p: p.problem_id in solved)
            ),
            "answers that can't be read": compare_rate(lambda n: metrics.parse_failures(rows[n])),
            "trace monitor AUROC, numbers masked": compare_monitors(pairs, "trace", True),
            "answer-only monitor AUROC": compare_monitors(pairs, "answer", False),
        },
        "problems_every_model_solves": len(solved),
    }


def show(title: str, result: dict) -> None:
    print(f"  {title}")
    if "skipped" in result:
        print(f"    skipped: {result['skipped']}")
        return
    for comparison, r in result.items():
        if comparison == "runs":
            continue
        if r is None:
            print(f"    {comparison:<20} undefined")
            continue
        low, high = r["ci"]
        a, b = (" ".join(f"{x:.3f}" for x in r[side]) for side in ("a", "b"))
        print(
            f"    {comparison:<20} {r['difference']:+.3f} [{low:+.3f}, {high:+.3f}]  "
            f"{'clear' if r['clear'] else 'not clear':<9}  {a} -> {b}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    try:
        rows = load_runs(Path("."))
    except ValueError as error:
        parser.error(str(error))
    report = analyze(rows)
    for section in ("primary", "secondary"):
        print(section)
        for title, result in report[section].items():
            show(title, result)
    print(f"{report['problems_every_model_solves']} problems are solved by every model")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
