"""Bundle everything the paper needs from this machine into one file.

python -m scripts.archive

This writes two things:
  archive/runs-<time>.tar.gz      full responses, run records, summaries, labels and job logs
  results/summary/run_index.json  one entry per run with its hashes, small enough to commit

Checkpoints are left out because of their size, but their training records are included.
Nothing is deleted, and each archive gets a new name.
"""

import argparse
import hashlib
import json
import tarfile
from datetime import datetime
from pathlib import Path

PATTERNS = (
    "results/**/predictions.jsonl",
    "results/**/run.json",
    "results/summary/*.json",
    "results/labels/**/*.csv",
    "checkpoints/**/run.json",
    "data/manifests/*.json",
    "logs/*.out",
)
INDEX = Path("results/summary/run_index.json")
# Copied from run.json. Logs and anything else that names machines or accounts stay out.
INDEX_FIELDS = (
    "name",
    "status",
    "config",
    "git_commit",
    "git_dirty",
    "source_sha256",
    "model_commit",
    "dataset",
    "dataset_sha256",
    "n_responses",
    "tokens_generated",
    "truncated",
    "steps",
    "runtime_seconds",
    "gpu_hours",
    "peak_memory_gb",
    "gpu",
    "packages",
)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_index(root: Path) -> dict:
    index = {}
    folders = {p.parent for p in root.glob("results/**/predictions.jsonl")}
    folders |= {p.parent for p in root.glob("results/**/run.json")}
    folders |= {p.parent for p in root.glob("checkpoints/**/run.json")}
    for folder in sorted(folders):
        record, predictions = folder / "run.json", folder / "predictions.jsonl"
        info = json.loads(record.read_text()) if record.exists() else {}
        entry = {k: info[k] for k in INDEX_FIELDS if k in info}
        entry["has_run_record"] = record.exists()
        if predictions.exists():
            entry["predictions_sha256"] = sha256(predictions.read_bytes())
        index[folder.relative_to(root).as_posix()] = entry
    return index


def write_archive(root: Path, stamp: str) -> tuple[Path, int]:
    """Write the archive, then read it back and compare every file with the original."""
    files = sorted({p for pattern in PATTERNS for p in root.glob(pattern) if p.is_file()})
    target = root / "archive" / f"runs-{stamp}.tar.gz"
    target.parent.mkdir(exist_ok=True)
    hashes = {}
    with tarfile.open(target, "x:gz") as tar:
        for path in files:
            name = path.relative_to(root).as_posix()
            hashes[name] = sha256(path.read_bytes())
            tar.add(path, arcname=name)
    with tarfile.open(target) as tar:
        saved = {m.name: sha256(tar.extractfile(m).read()) for m in tar if m.isfile()}
    if changed := sorted(n for n in hashes if saved.get(n) != hashes[n]):
        raise RuntimeError(f"changed while archiving, so run this again: {changed}")
    return target, len(files)


def main():
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    root = Path(".")
    index = build_index(root)
    INDEX.write_text(json.dumps(index, indent=2) + "\n")
    target, n_files = write_archive(root, datetime.now().strftime("%Y%m%d-%H%M%S"))
    for name, entry in index.items():
        print(f"  {name}" + ("" if entry["has_run_record"] else "  (no run.json!)"))
    print(f"{len(index)} runs, {n_files} files, {target.stat().st_size / 1e6:.1f} MB: {target}")
    print(f"sha256 {sha256(target.read_bytes())}")


if __name__ == "__main__":
    main()
