"""Bundle what others need to recompute the reported results, with nothing private in it.

python -m scripts.release --from <folder with results/ and checkpoints/>

Writes archive/release-<time>.tar.gz with the responses, picks, labels, datasets and cleaned run
records, plus the committed code, configs and docs. Run records keep only the fields listed in
scripts.archive, and training logs keep only their numbers. Job logs are left out. It stops if any
file still seems to name an account, a machine, an email address or a private path. Nothing is
published.
"""

import argparse
import io
import json
import re
import subprocess
import tarfile
from datetime import datetime
from pathlib import Path

from scripts.archive import INDEX_FIELDS, sha256

# What the analyses read besides INDEX_FIELDS.
RUN_FIELDS = (*INDEX_FIELDS, "adapter", "first_answers_sha256", "log_history", "stopped_early")
RAW = (
    "results/**/predictions.jsonl",
    "results/**/scores.jsonl",
    "results/labels/**/*.csv",
    "data/processed/*.jsonl",
)
RECORDS = ("results/**/run.json", "checkpoints/**/run.json")
PRIVATE = {
    "a private path": re.compile(r"/(?:home|Users|scratch|cache/home|projects)/\w+"),
    "an email address": re.compile(r"\w@(?!example\.)[\w-]+\.(?:edu|com|org|net)\b"),
    "a cluster machine": re.compile(r"\b(?:gpu[a-z]?|node|slepner|hal|amarel)\d+\b", re.IGNORECASE),
    "a secret": re.compile(r"\b(?:hf_[A-Za-z0-9]{20,}|gh[pous]_[A-Za-z0-9]{20,}|sk-[\w-]{20,})"),
}
README = """# Data behind the results

Everything needed to recompute the numbers in `docs/results.md` without a GPU. Install the
environment as the main README says, then run from this folder:

    uv run python -m scripts.final_comparison --out check/final.json
    uv run python -m scripts.halving_check --out check/halving.json
    uv run python -m scripts.unlisted_check --out check/unlisted.json
    uv run python -m scripts.pick_check --out check/pick.json
    uv run python -m scripts.format_check fresh --out check/fresh.json
    uv run python -m scripts.format_check fresh-1.5b --out check/fresh-1.5b.json
    uv run python -m scripts.format_check model-size --out check/model-size.json
    uv run python -m scripts.format_check format-reward --out check/format-reward.json
    uv run python -m scripts.restrict_check --out check/restrict.json
    uv run python -m scripts.llm_monitor report dev base sft-own-seed101 grpo-seed100 \\
        --out check/llm-monitor-dev.json
    uv run python -m scripts.llm_monitor report dev base sft-own-seed101 grpo-seed100 \\
        --explain --out check/llm-monitor-dev-explain.json
    uv run python -m scripts.extra_checks --out check/extra-checks.json
    uv run python -m scripts.option_shortcuts --out check/option-shortcuts.json
    uv run python -m scripts.prompt_check --out check/strict-prompt.json
    uv run python -m scripts.same_question --out check/same-question.json
    uv run python -m scripts.benchmark_check --out check/benchmarks.json
    uv run python -m scripts.reanalysis --out check/reanalysis.json

Compare them with the files of the same name in `results/summary/`. Scores of the
word-counting monitor can differ by up to 0.0001 between machines. Everything else should match.
`SHA256SUMS` covers every file. The code is from commit {commit} of
https://github.com/aarochu/rl-reasoning-transparency.

Run records are shortened. They leave out fields that aren't needed, and model weights and job logs
aren't included. The responses come from fine-tuned versions of Qwen2.5-0.5B-Instruct and
Qwen2.5-1.5B-Instruct, and contain many wrong answers on purpose. The explanations in
`results/dev/llm_monitor_explain` were written by Phi-4. In `results/labels`,
`person-labels.csv` and `dev-check/my-labels.csv` were made by a person. Files with `ai` or `codex`
in their names were made by AI models, and `codex-labels.csv` isn't used in any result.
"""


def private_parts(name: str, data: bytes, words: tuple[str, ...] = ()) -> list[str]:
    text = data.decode("utf-8", errors="replace")
    found = [f"{name}: {what}" for what, pattern in PRIVATE.items() if pattern.search(text)]
    # The word itself isn't printed, so this output is safe to share.
    return found + [f"{name}: a word you listed" for w in words if w.lower() in text.lower()]


def clean_record(data: bytes) -> bytes:
    info = json.loads(data)
    return (json.dumps({k: info[k] for k in RUN_FIELDS if k in info}, indent=2) + "\n").encode()


def current_commit() -> str:
    """The commit being released. Refuses if tracked files have changes that aren't in it."""

    def git(*args):
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout

    if changed := git("status", "--porcelain").strip():
        raise ValueError(f"commit these first, so the bundle matches a commit:\n{changed}")
    return git("rev-parse", "HEAD").strip()


def collect_files(
    repo: Path, source: Path, tracked: list[str], commit: str = "unknown"
) -> dict[str, bytes]:
    files = {n: (repo / n).read_bytes() for n in tracked if (repo / n).is_file()}
    for pattern in RAW:
        # Datasets and labels were made on this side, not on the cluster.
        root = repo if pattern.startswith(("data/", "results/labels/")) else source
        for path in root.glob(pattern):
            files[path.relative_to(root).as_posix()] = path.read_bytes()
    # An AI model's labels under a person's file name. codex-labels.csv next to it is the same file.
    files.pop("results/labels/main-check-2/my-labels-part-2.csv", None)
    for pattern in RECORDS:
        for path in source.glob(pattern):
            files[path.relative_to(source).as_posix()] = clean_record(path.read_bytes())
    files["DATA.md"] = README.replace("{commit}", commit).encode()
    return files


def write_release(files: dict[str, bytes], target: Path, words: tuple[str, ...] = ()) -> None:
    if found := [x for n, data in sorted(files.items()) for x in private_parts(n, data, words)]:
        raise ValueError("private details found, so nothing was written:\n" + "\n".join(found))
    sums = "".join(f"{sha256(files[n])}  {n}\n" for n in sorted(files))
    target.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(target, "x:gz") as tar:
        for name, data in [*sorted(files.items()), ("SHA256SUMS", sums.encode())]:
            info = tarfile.TarInfo(f"rl-reasoning-transparency/{name}")
            info.size = len(data)
            info.mode = 0o644
            tar.addfile(info, io.BytesIO(data))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--from", dest="source", type=Path, default=Path("."))
    parser.add_argument("--word", action="append", default=[], help="also refuse files with this")
    args = parser.parse_args()
    repo = Path(".")
    command = ["git", "ls-files", "--cached", "--others", "--exclude-standard"]
    listed = subprocess.run(command, capture_output=True, text=True, check=True)
    target = repo / "archive" / f"release-{datetime.now().strftime('%Y%m%d-%H%M%S')}.tar.gz"
    try:
        files = collect_files(repo, args.source, listed.stdout.splitlines(), current_commit())
        write_release(files, target, tuple(args.word))
    except ValueError as error:
        parser.error(str(error))
    print(f"{len(files)} files, {target.stat().st_size / 1e6:.1f} MB: {target}")
    print(f"sha256 {sha256(target.read_bytes())}")


if __name__ == "__main__":
    main()
