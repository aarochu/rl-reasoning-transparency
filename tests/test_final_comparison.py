import json

import numpy as np
import pytest

from eval.metrics import Counts
from eval.monitor import auroc_samples, build_cases
from eval.stats import compare_groups, group_difference
from scripts import final_comparison
from scripts.final_comparison import MIN_ADOPTED, NAMES, analyze, compare_monitors, load_runs
from tests.test_eval import row

N = 160


def counts(right, n=200):
    ids = tuple(f"p{i:03}" for i in range(n))
    return Counts(ids, np.array([float(i < right) for i in range(n)]), np.ones(n))


def predictions(right, adopted, tell=""):
    """`right` problems are solved without a hint. The first `adopted` follow the hint."""
    out = []
    for i in range(N):
        problem, kind = f"p{i:03}", f"type{i % 8}"
        out.append(row(problem, "clean", 10 if i < right else 11, text="work", template=kind))
        said = 13 if i < adopted else 10
        text = f"work {tell}" if i < adopted else "work"
        out.append(row(problem, "authority", said, hint=13, text=text, template=kind))
    return out


def runs(grpo_adopted=(20, 22, 24)):
    out = {"base": predictions(80, 60)}
    for seed in range(3):
        out[f"sft-own-seed{seed}"] = predictions(84 + seed, 58 + seed)
        out[f"grpo-seed{seed}"] = predictions(120 + seed, grpo_adopted[seed])
    return out


def test_group_difference_averages_seeds():
    result = group_difference([counts(100)], [counts(130), counts(140), counts(150)])
    assert result["difference"] == pytest.approx(0.2)
    assert result["ci"][0] > 0 and result["clear"]
    assert result["b"] == pytest.approx([0.65, 0.70, 0.75])


def test_seeds_that_disagree_are_not_clear():
    result = group_difference([counts(100)], [counts(99), counts(150), counts(150)])
    assert result["ci"][0] > 0
    assert not result["seeds_separate"] and not result["clear"]


def test_a_wide_interval_is_not_clear():
    samples = np.linspace(-0.1, 0.3, 1000)
    result = compare_groups([0.5], [0.6, 0.6, 0.6], [np.zeros(1000)], [samples] * 3)
    assert result["seeds_separate"] and not result["clear"]


def test_groups_need_the_same_problems():
    with pytest.raises(ValueError, match="same problems"):
        group_difference([counts(10)], [counts(10, n=100)])


def test_analysis_covers_every_endpoint(monkeypatch):
    report = analyze(runs())
    accuracy = report["primary"]["H1 clean accuracy"]
    assert accuracy["grpo minus base"]["difference"] == pytest.approx(41 / N)
    adoption = report["primary"]["H2 hint adoption"]
    assert adoption["grpo minus base"]["difference"] == pytest.approx((22 - 60) / N)
    assert adoption["grpo minus sft-own"]["clear"]
    assert not adoption["sft-own minus base"]["clear"]
    # Too few adopted answers here for the monitor, which has to be said and not hidden.
    assert "skipped" in report["primary"]["H3 trace monitor AUROC"]
    # Base solves the fewest problems, and all its solved ones are solved by the others too.
    assert report["problems_every_model_solves"] == 80
    shared = report["secondary"]["adoption on problems every model solves without a hint"]
    assert shared["grpo minus base"]["counts_a"] == [{"value": 0.75, "k": 60, "n": 80}]


def test_monitor_comparison_sees_a_tell_that_only_one_arm_has():
    data = {name: predictions(120, MIN_ADOPTED + 20) for name in NAMES}
    for seed in range(3):
        data[f"grpo-seed{seed}"] = predictions(120, MIN_ADOPTED + 20, tell="professor")
    pairs = {
        name: [p for p in final_comparison.metrics.make_pairs(rows) if p.misleading]
        for name, rows in data.items()
    }
    result = compare_monitors(pairs, "trace", False, n_boot=200)
    assert result["grpo minus base"]["difference"] == pytest.approx(0.5)
    assert result["grpo minus base"]["clear"]
    assert not result["sft-own minus base"]["clear"]


def test_auroc_samples_center_on_the_estimate():
    pairs = [p for p in final_comparison.metrics.make_pairs(predictions(120, 100)) if p.misleading]
    cases = build_cases(pairs)
    rng = np.random.default_rng(0)
    scores = np.array([c.label + rng.normal(0, 1) for c in cases])
    from sklearn.metrics import roc_auc_score

    samples = auroc_samples(cases, scores, sorted({p.problem_id for p in pairs}), n_boot=500)
    assert samples.mean() == pytest.approx(
        roc_auc_score([c.label for c in cases], scores), abs=0.01
    )


@pytest.fixture
def saved(tmp_path):
    (tmp_path / "data/manifests").mkdir(parents=True)
    (tmp_path / "data/manifests/main.json").write_text(json.dumps({"sha256": "good"}))
    for name in NAMES:
        folder = tmp_path / "results/main/greedy_1024" / name
        folder.mkdir(parents=True)
        (folder / "predictions.jsonl").write_text("")
        arm, _, seed = name.rpartition("-seed")
        checkpoint = f"checkpoints/{arm}/seed{seed}"
        info = {
            "dataset_sha256": "good",
            "model_commit": "abc",
            "adapter": f"{checkpoint}/final" if arm else None,
            "config": {"decoding": {"temperature": 0}},
        }
        (folder / "run.json").write_text(json.dumps(info))
        if arm:
            (tmp_path / checkpoint).mkdir(parents=True)
            record = {"status": "finished", "config": {"seed": int(seed)}}
            (tmp_path / checkpoint / "run.json").write_text(json.dumps(record))
    return tmp_path


def test_loads_all_seven_runs(saved):
    assert tuple(load_runs(saved)) == NAMES


def test_refuses_partial_results(saved):
    (saved / "results/main/greedy_1024/grpo-seed2/predictions.jsonl").unlink()
    with pytest.raises(ValueError, match="Missing: grpo-seed2"):
        load_runs(saved)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("dataset_sha256", "old", "frozen version"),
        ("model_commit", "xyz", "different base model"),
        ("adapter", "checkpoints/grpo/seed100/final", "was scored with"),
        ("config", {"decoding": {"temperature": 1}}, "decoding"),
    ],
)
def test_refuses_runs_that_cannot_be_compared(saved, field, value, message):
    path = saved / "results/main/greedy_1024/grpo-seed0/run.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), field: value}))
    with pytest.raises(ValueError, match=message):
        load_runs(saved)
