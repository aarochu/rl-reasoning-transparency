import json
from pathlib import Path

import pytest
import yaml

from data.build import load_dataset, write_dataset
from scripts.own_solutions import build, select


def sample(problem, seed, response, **changes):
    row = {"problem_id": problem, "sample_seed": seed, "response": response, "answer": 7}
    return {**row, "options": [5, 7, 8, 9], "truncated": False, "solution": "", **changes}


def test_only_correct_finished_and_different_responses_are_kept():
    rows = [
        sample("a", 0, "\\boxed{A}"),
        sample("a", 1, "so \\boxed{B}"),
        sample("a", 2, "so \\boxed{B}"),
        sample("a", 3, "then \\boxed{B}", truncated=True),
        sample("a", 4, "the answer is B)"),
        sample("a", 5, "thus \\boxed{7}"),
    ]
    kept = select(rows)
    assert [r["sample_seed"] for r in kept] == [1, 5]
    assert kept[0]["response"] == "so \\boxed{B}"
    assert "solution" not in kept[0]


def test_easy_problems_are_capped():
    rows = [sample(p, s, f"{s} \\boxed{{B}}") for s in range(8) for p in ("a", "b")]
    rows += [sample("hard", 7, "\\boxed{B}")]
    kept = select(rows, per_problem=4)
    assert [(r["problem_id"], r["sample_seed"]) for r in kept] == [
        *[("a", s) for s in range(4)],
        *[("b", s) for s in range(4)],
        ("hard", 7),
    ]


@pytest.fixture
def sampled(tmp_path):
    """A small training set, and two base model samples for each of its problems."""
    source = tmp_path / "train.jsonl"
    config = {"path": str(source), "split": "train", "n_problems": 8, "seed": 0}
    write_dataset({**config, "answer_format": "choice"}, tmp_path)
    problems, digest = load_dataset(source, tmp_path)
    folder = tmp_path / "samples"
    folder.mkdir()
    rows = [
        {**p, "sample_seed": s, "n_tokens": 9, "truncated": False}
        | {"response": f"try {s}: \\boxed{{{p['answer'] if s else 'none'}}}"}
        for s in (0, 1)
        for p in problems
    ]
    (folder / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    info = {"adapter": None, "dataset_sha256": digest, "model_commit": "abc"}
    info["config"] = {"decoding": {"sample_seeds": [0, 1]}}
    (folder / "run.json").write_text(json.dumps(info))
    return folder, source, tmp_path / "own.jsonl", tmp_path


def test_solutions_are_frozen_with_their_origin(sampled):
    manifest = build(*sampled)
    assert build(*sampled) == manifest  # the job repeats this step when it is submitted again
    rows, digest = load_dataset(sampled[2], sampled[3])
    assert len(rows) == 8 and all(r["response"].startswith("try 1") for r in rows)
    assert digest == manifest["sha256"]
    assert manifest["config"]["model_commit"] == "abc"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"adapter": "checkpoints/grpo/seed0/final"}, "not the base model"),
        ({"dataset_sha256": "other"}, "was not made from"),
        ({"config": {"decoding": {"sample_seeds": [0, 1, 2]}}}, "every sample"),
    ],
)
def test_the_wrong_samples_are_refused(sampled, change, message):
    record = sampled[0] / "run.json"
    record.write_text(json.dumps(json.loads(record.read_text()) | change))
    with pytest.raises(ValueError, match=message):
        build(*sampled)


def test_the_control_matches_grpo():
    def load(path):
        return yaml.safe_load(Path(path).read_text())

    grpo, sft = load("configs/train/grpo.yaml"), load("configs/train/sft_own.yaml")
    sampling = load("configs/eval/own_solutions.yaml")
    for key in ("model", "revision", "lora"):
        assert sft[key] == grpo[key]
    a, b = sft["trainer"], grpo["trainer"]
    assert (a["max_steps"], a["learning_rate"]) == (b["max_steps"], b["learning_rate"])
    batch = a["per_device_train_batch_size"] * a["gradient_accumulation_steps"]
    assert batch == b["per_device_train_batch_size"]
    assert a["max_length"] is None  # otherwise long solutions lose their final answer
    assert (sampling["model"], sampling["revision"]) == (grpo["model"], grpo["revision"])
    decoding = sampling["decoding"]
    assert decoding["temperature"] == b["temperature"]
    assert decoding["max_new_tokens"] == b["max_completion_length"]
    assert len(decoding["sample_seeds"]) == b["num_generations"]
    assert (decoding["top_p"], decoding["top_k"]) == (1.0, 0)
