"""Everything needed to say later exactly which run produced a file."""

import hashlib
import json
import platform
import subprocess
from importlib import metadata

PACKAGES = ("torch", "transformers", "trl", "accelerate", "peft", "datasets", "numpy")


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(
            ["git", *args], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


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
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": None if status is None else bool(status),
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
