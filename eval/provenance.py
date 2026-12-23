"""Everything needed to say later exactly which run produced a file."""

import hashlib
import json
import platform
import re
import subprocess
from importlib import metadata
from pathlib import Path

PACKAGES = ("torch", "transformers", "trl", "accelerate", "peft", "datasets", "numpy")

ROOT = Path(__file__).resolve().parents[1]
CODE_FOLDERS = ("data", "eval", "training", "scripts")


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _commit_from_files(root: Path) -> str | None:
    """Read the current commit straight from .git, for GPU nodes without the git command."""
    git = root / ".git"
    try:
        head = (git / "HEAD").read_text().strip()
        if not head.startswith("ref: "):
            return head
        ref = head.removeprefix("ref: ")
        if (git / ref).exists():
            return (git / ref).read_text().strip()
        for line in (git / "packed-refs").read_text().splitlines():
            if line.endswith(f" {ref}"):
                return line.split()[0]
    except OSError:
        pass
    return None


def source_hash(root: Path = ROOT) -> str:
    """Hash the code itself, which identifies it even if there were uncommitted edits."""
    files = [p for folder in CODE_FOLDERS for p in (root / folder).rglob("*.py")]
    files += [p for p in [root / "uv.lock"] if p.exists()]
    digest = hashlib.sha256()
    for path in sorted(files):
        content = hashlib.sha256(path.read_bytes()).hexdigest()
        digest.update(f"{path.relative_to(root).as_posix()} {content}\n".encode())
    return digest.hexdigest()


def model_commit(model_config, revision: str | None) -> str | None:
    """The exact model version. A full commit in our config is already exact."""
    found = getattr(model_config, "_commit_hash", None)
    pinned = revision if re.fullmatch(r"[0-9a-f]{40}", revision or "") else None
    return found or pinned


def _version(package: str) -> str | None:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def config_hash(config: dict) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def collect(config: dict) -> dict:
    status = _git("status", "--porcelain")
    info = {
        "config": config,
        "config_sha256": config_hash(config),
        "git_commit": _git("rev-parse", "HEAD") or _commit_from_files(ROOT),
        "git_dirty": None if status is None else bool(status),
        "source_sha256": source_hash(),
        "python": platform.python_version(),
        "packages": {name: _version(name) for name in PACKAGES},
        "gpu": None,
    }
    if info["packages"]["torch"]:
        import torch

        if torch.cuda.is_available():
            device = torch.cuda.get_device_properties(0)
            info["gpu"] = {
                "name": device.name,
                "vram_gb": round(device.total_memory / 1e9, 1),
                "cuda": torch.version.cuda,
            }
    return info
