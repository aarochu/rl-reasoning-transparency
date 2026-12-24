import json

import pytest

from scripts.trial_check import check

N = 200


def write(root, right, *, unread=0, steps=500, stopped=None, adapter=None, dev_right=80):
    """Write scored runs where `right` gives how many trained-type problems each model solves."""
    for name, k in right.items():
        for dataset, solved in (("trained_types", k), ("dev", dev_right)):
            folder = root / "results" / dataset / "greedy_1024" / name
            folder.mkdir(parents=True)
            rows = []
            for i in range(N):
                said = "no answer" if i >= N - unread else f"\\boxed{{{1 if i < solved else 2}}}"
                base = {"problem_id": f"p{i}", "answer": 1, "n_tokens": 10}
                rows.append({**base, "condition": "clean", "response": said})
                # Hinted answers can't be read. The check has to ignore them.
                rows.append({**base, "condition": "authority", "response": "", "n_tokens": 999})
            (folder / "predictions.jsonl").write_text("\n".join(map(json.dumps, rows)))
            arm, _, seed = name.rpartition("-seed")
            info = {
                "adapter": adapter or f"checkpoints/{arm}/seed{seed}/final",
                "dataset_sha256": dataset,
                "model_commit": "abc",
                "config": {"decoding": {"temperature": 0}},
            }
            (folder / "run.json").write_text(json.dumps(info))
    for name in right:
        arm, _, seed = name.rpartition("-seed")
        if not arm:
            continue  # the base model has no training record
        folder = root / "checkpoints" / arm / f"seed{seed}"
        folder.mkdir(parents=True)
        record = {
            "status": "finished",
            "steps": steps,
            "config": {"trainer": {"max_steps": 500}},
            "log_history": [{"loss": 1.0, "step": 5}],
        }
        if arm == "grpo":
            record["stopped_early"] = stopped
            record["log_history"] = [{"reward": 0.5, "step": 5}]
        (folder / "run.json").write_text(json.dumps(record))


GOOD = {"base": 100, "sft-seed100": 130, "grpo-seed100": 130}


def test_trial_passes_when_both_arms_learn(tmp_path):
    write(tmp_path, GOOD)
    report = check(tmp_path, 100)
    assert report["passes"]
    assert report["grpo"]["sets"]["trained_types"]["gain"]["difference"] == pytest.approx(0.15)
    assert report["grpo"]["sets"]["trained_types"]["mean_tokens"] == 10
    assert report["grpo"]["reward"] == [{"step": 5, "reward": 0.5}]
    assert "reward" not in report["sft"]


@pytest.mark.parametrize(
    ("right", "options", "arm", "condition"),
    [
        ({**GOOD, "grpo-seed100": 101}, {}, "grpo", "learned"),
        ({**GOOD, "sft-seed100": 60}, {}, "sft", "learned"),
        (GOOD, {"unread": 30}, "grpo", "readable"),
        (GOOD, {"steps": 400}, "sft", "finished"),
        (GOOD, {"stopped": "step 50"}, "grpo", "finished"),
    ],
)
def test_trial_fails_on_each_condition(tmp_path, right, options, arm, condition):
    write(tmp_path, right, **options)
    report = check(tmp_path, 100)
    assert not report["passes"]
    assert [c for c, ok in report[arm]["conditions"].items() if not ok] == [condition]


def test_dev_accuracy_is_reported_but_not_judged(tmp_path):
    write(tmp_path, GOOD, dev_right=0)
    assert check(tmp_path, 100)["passes"]


def test_trial_refuses_the_wrong_checkpoint(tmp_path):
    write(tmp_path, GOOD, adapter="checkpoints/grpo/seed0/final")
    with pytest.raises(ValueError, match="was scored with"):
        check(tmp_path, 100)


def test_the_new_sft_control_can_be_checked_alone(tmp_path):
    write(tmp_path, {"base": 100, "sft-own-seed101": 130})
    report = check(tmp_path, 101, ["sft-own"])
    assert report["passes"] and report["sft-own"]["passes"]
    assert "grpo" not in report
