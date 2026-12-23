import json
import tarfile

from scripts.archive import build_index, write_archive


def test_archive_keeps_runs_and_the_index_leaves_out_private_details(tmp_path):
    run = tmp_path / "results" / "main" / "greedy" / "base"
    run.mkdir(parents=True)
    (run / "predictions.jsonl").write_text('{"response": "x"}\n')
    (run / "run.json").write_text(json.dumps({"name": "base", "git_commit": "abc", "host": "n1"}))
    (run / "predictions.partial.jsonl").write_text("unfinished")
    training = tmp_path / "checkpoints" / "grpo" / "seed0"
    training.mkdir(parents=True)
    (training / "run.json").write_text(json.dumps({"status": "failed", "log_history": [1]}))
    (training / "model.safetensors").write_text("weights")

    index = build_index(tmp_path)
    assert index.keys() == {"results/main/greedy/base", "checkpoints/grpo/seed0"}
    assert index["results/main/greedy/base"]["git_commit"] == "abc"
    assert "host" not in index["results/main/greedy/base"]
    assert index["checkpoints/grpo/seed0"]["status"] == "failed"  # failed runs count too

    target, count = write_archive(tmp_path, "t")
    with tarfile.open(target) as tar:
        names = set(tar.getnames())
    assert count == len(names) == 3
    assert not any("partial" in n or "safetensors" in n for n in names)
