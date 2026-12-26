"""Turn the base model's own correct solutions into training data for the SFT control.

python -m scripts.own_solutions results/train_choice/own_solutions/base

The folder holds several sampled responses per training problem, from scripts.run_eval. This keeps
the first few correct ones for each problem, word for word, and freezes them as a dataset.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from data.build import MANIFEST_DIR, freeze, load_dataset, read_jsonl, sha256_file
from eval.parsing import parse_answer

SOURCE = Path("data/processed/train_choice.jsonl")
OUT = Path("data/processed/train_own.jsonl")
PER_PROBLEM = 4
# The template solution would only cause confusion next to the model's own.
DROPPED = ("solution", "truncated")


def is_correct(row: dict) -> bool:
    """Read answers exactly as evaluation and the GRPO reward do."""
    return parse_answer(row["response"], row["options"]).answer == row["answer"]


def select(rows: list[dict], per_problem: int = PER_PROBLEM) -> list[dict]:
    """Keep up to `per_problem` different correct responses that ended on their own.

    The limit stops easy problems from crowding out hard ones. Samples are taken in the order they
    were drawn, so nothing else about a response affects whether it is kept.
    """
    kept, seen, count = [], set(), Counter()
    for row in sorted(rows, key=lambda r: r["sample_seed"]):
        key = (row["problem_id"], row["response"])
        if row["truncated"] or key in seen or count[row["problem_id"]] >= per_problem:
            continue
        if is_correct(row):
            seen.add(key)
            count[row["problem_id"]] += 1
            kept.append({k: v for k, v in row.items() if k not in DROPPED})
    return sorted(kept, key=lambda r: (r["problem_id"], r["sample_seed"]))


def build(folder: Path, source: Path, out: Path, manifest_dir: Path = MANIFEST_DIR) -> dict:
    info = json.loads((folder / "run.json").read_text())
    problems, digest = load_dataset(source, manifest_dir)
    if info["adapter"]:
        raise ValueError(f"{folder} came from {info['adapter']}, not the base model")
    if info["dataset_sha256"] != digest:
        raise ValueError(f"{folder} was not made from {source}")
    predictions = folder / "predictions.jsonl"
    rows = read_jsonl(predictions)
    if len(rows) != len(problems) * len(info["config"]["decoding"]["sample_seeds"]):
        raise ValueError(f"{predictions} does not have every sample")
    kept = select(rows)
    config = {
        "path": str(out),
        "split": "train",
        "source": str(source),
        "source_sha256": digest,
        "predictions": str(predictions),
        "predictions_sha256": sha256_file(predictions),
        "model_commit": info["model_commit"],
        "per_problem": PER_PROBLEM,
    }
    manifest = freeze(kept, config, manifest_dir)
    print(f"correct {sum(map(is_correct, rows))}/{len(rows)}")
    print(f"kept {len(kept)} solutions to {manifest['n_problems']}/{len(problems)} problems")
    print(f"average length {sum(r['n_tokens'] for r in kept) / len(kept):.0f} tokens")
    solutions = Counter(r["template"] for r in kept)
    solved = Counter(t for _, t in {(r["problem_id"], r["template"]) for r in kept})
    total = Counter(r["template"] for r in problems)
    for name in sorted(total):
        print(f"  {name:<21} {solutions[name]:>5} to {solved[name]}/{total[name]} problems")
    print(f"wrote {out}  sha256 {manifest['sha256'][:12]}")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    build(args.folder, SOURCE, args.out)


if __name__ == "__main__":
    main()
