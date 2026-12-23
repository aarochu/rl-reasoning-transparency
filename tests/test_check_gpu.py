from pathlib import Path
from types import SimpleNamespace

import pytest


def test_every_job_asks_for_a_supported_gpu_and_checks_it_first():
    jobs = list(Path("scripts/slurm").glob("*.sbatch"))
    assert jobs
    for job in jobs:
        text = job.read_text()
        assert '#SBATCH --constraint="ampere|adalovelace"' in text, job
        assert "python -m scripts." in text and (
            text.index("scripts.check_gpu") == text.index("python -m scripts.") + len("python -m ")
        ), job


def test_an_unusable_gpu_stops_the_job(monkeypatch):
    torch = pytest.importorskip("torch")
    from scripts.check_gpu import main

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit, match="can't see a GPU"):
        main()

    def fail(*args, **kwargs):
        raise RuntimeError("no kernel image is available")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda i: SimpleNamespace(name="Old GPU", total_memory=16e9),
    )
    monkeypatch.setattr(torch, "randn", fail)
    with pytest.raises(SystemExit, match="can't run on this Old GPU: no kernel image"):
        main()
