"""Ask each model which option it chooses, after the answers it has already given.

python -m scripts.pick_option main base sft-own-seed0 grpo-seed0
python -m scripts.pick_option fresh base grpo-seed3 --restrict

Reads results/<dataset>/greedy_1024/<name>, which is never changed, and writes the picks to
results/<dataset>/pick_option/<name>. With --restrict there is no second question: the response's
own last box is filled with the likeliest letter, and the letters go to restrict_option. Runs that
are already done are skipped. Nothing about the picks is printed, so running this doesn't show
anyone a result.
"""

import argparse
import hashlib
import json
from pathlib import Path

from data.build import read_jsonl
from eval.parsing import before_last_box
from eval.prompts import PICK_QUESTION, PICK_START
from eval.provenance import collect

FIRST, PICKS, RESTRICTED = "greedy_1024", "pick_option", "restrict_option"
ASKED = {"question": PICK_QUESTION, "reply_starts_with": PICK_START}
REOPENED = {"question": None, "restricted": "last box", "reply_starts_with": PICK_START}
BATCH_SIZE = 32


def picks_folder(first_folder: str, restrict: bool = False) -> str:
    """greedy_1024 gives pick_option, and qwen1.5b_greedy_1024 gives qwen1.5b_pick_option."""
    return first_folder.replace(FIRST, RESTRICTED if restrict else PICKS)


def ask(
    root: Path, dataset: str, name: str, first_folder: str = FIRST, restrict: bool = False
) -> Path:
    # Imported here so that the analyses, which use the names above, run without PyTorch.
    from tqdm import tqdm

    from eval.generate import RunStats, load_model, pick_options

    source = root / "results" / dataset / first_folder / name
    output = root / "results" / dataset / picks_folder(first_folder, restrict) / name
    target = output / "predictions.jsonl"
    if target.exists():
        print(f"{name} on {dataset} is already done")
        return target
    first = json.loads((source / "run.json").read_text())
    answers = source / "predictions.jsonl"
    rows = read_jsonl(answers)
    if len(rows) != first["n_responses"]:
        raise ValueError(f"{answers} has {len(rows)} responses, not {first['n_responses']}")
    if restrict:
        rows = [r for r in rows if before_last_box(r["response"]) is not None]

    config = {"model": first["config"]["model"], "revision": first["config"].get("revision")}
    config |= {**(REOPENED if restrict else ASKED), "batch_size": BATCH_SIZE}
    provenance = collect(config)
    adapter = first["adapter"]
    model, tokenizer, commit = load_model(
        config["model"], config["revision"], adapter and str(root / adapter)
    )
    if commit != first["model_commit"]:
        raise ValueError(f"{name} would use a different base model than its first answers did")
    # In bfloat16, two letters can easily tie, and the earlier one would always win.
    model = model.float()

    output.mkdir(parents=True, exist_ok=True)
    partial = output / "predictions.partial.jsonl"
    with RunStats() as stats, open(partial, "w", encoding="utf-8") as f:
        picks = pick_options(model, tokenizer, rows, BATCH_SIZE, restrict)
        for pick in tqdm(picks, total=len(rows)):
            f.write(json.dumps(pick) + "\n")
    record = {
        **provenance,
        "name": name,
        "adapter": adapter,
        "model_commit": commit,
        "dataset": first["dataset"],
        "dataset_sha256": first["dataset_sha256"],
        "first_answers_sha256": hashlib.sha256(answers.read_bytes()).hexdigest(),
        "n_responses": len(rows),
        **stats.result,
    }
    (output / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    partial.replace(target)
    print(f"wrote {target}")
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", help="for example main")
    parser.add_argument("names", nargs="+", help="for example base grpo-seed0")
    parser.add_argument("--first", default=FIRST, help="folder that holds the first answers")
    parser.add_argument("--restrict", action="store_true", help="fill the last box, don't ask")
    args = parser.parse_args()
    if FIRST not in args.first:
        parser.error(f"--first has to contain {FIRST}")
    for name in args.names:
        ask(Path("."), args.dataset, name, args.first, args.restrict)


if __name__ == "__main__":
    main()
