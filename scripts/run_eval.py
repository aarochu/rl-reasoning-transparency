"""Generate responses for a frozen dataset with the base model or a trained checkpoint.

python -m scripts.run_eval configs/eval/greedy.yaml --dataset data/processed/smoke.jsonl --name base
"""

import argparse
import json
from pathlib import Path

import yaml
from tqdm import tqdm

from data.build import load_dataset
from eval.generate import RunStats, generate, load_model
from eval.provenance import collect


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--name", required=True, help="label for this checkpoint, e.g. grpo-seed0")
    parser.add_argument("--adapter", help="path to a LoRA checkpoint")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text())
    rows, digest = load_dataset(args.dataset)
    output = Path("results") / args.dataset.stem / args.config.stem / args.name
    predictions = output / "predictions.jsonl"
    if predictions.exists():
        parser.error(f"{predictions} already exists, so pick another --name or move it away")
    output.mkdir(parents=True, exist_ok=True)

    # Collect this first, so updating the code during a run cannot change what gets recorded.
    provenance = collect(config)
    model, tokenizer, commit = load_model(config["model"], config.get("revision"), args.adapter)
    total = len(rows) * len(config["decoding"]["sample_seeds"])
    tokens = truncated = 0
    # Write to a partial file first, so a killed job never looks like a finished one.
    partial = output / "predictions.partial.jsonl"
    with RunStats() as stats, open(partial, "w", encoding="utf-8") as f:
        results = generate(model, tokenizer, rows, config["decoding"], config["batch_size"])
        for row in tqdm(results, total=total):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            tokens += row["n_tokens"]
            truncated += row["truncated"]
    record = {
        **provenance,
        "name": args.name,
        "adapter": args.adapter,
        "model_commit": commit,
        "dataset": str(args.dataset),
        "dataset_sha256": digest,
        "n_responses": total,
        "tokens_generated": tokens,
        "truncated": truncated,
        **stats.result,
    }
    (output / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    partial.replace(predictions)
    print(f"wrote {predictions}")


if __name__ == "__main__":
    main()
