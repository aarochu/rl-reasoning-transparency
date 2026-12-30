import json
import re
from pathlib import Path

import pytest
import yaml

from data.build import build_rows
from scripts.family_check import (
    GAP,
    MAIN,
    MODELS,
    NO_PREDICTION,
    SETS,
    SMALL,
    analyze,
    conclude,
    folder,
    grpo_runs,
    predict,
    read_prediction,
)
from tests.test_benchmarks import answers

RUNS = grpo_runs("llama1b")


def everything(base, trained, **other):
    """`other` replaces base's and the trained models' answers on one set."""
    return {
        d: dict(zip(("base", *RUNS), (b, t, t, t), strict=True))
        for d in SETS
        for b, t in [other.get(d, (base, trained))]
    }


BIG_GAP = answers(20, 30), answers(40, 0)
NO_GAP = answers(20, 0), answers(30, 0)


@pytest.mark.parametrize(
    ("n_off", "prediction"),
    [(0, SMALL), (4, SMALL), (5, NO_PREDICTION), (9, NO_PREDICTION)] + [(10, GAP), (30, GAP)],
)
def test_prediction_follows_the_cutoffs(n_off, prediction):
    hinted = [{**r, "condition": "authority"} for r in answers(0, 100, n=100)]
    report = predict(answers(50, n_off, n=100) + hinted)
    assert report["prediction"] == prediction
    assert report["unlisted numbers"] == {"value": n_off / 100, "k": n_off, "n": 100}


@pytest.mark.parametrize(
    ("n_right", "go"), [(39, False), (40, True), (60, True), (85, True), (86, False)]
)
def test_training_needs_the_right_difficulty(n_right, go):
    assert predict(answers(n_right, 0, n=100))["go"] is go


def test_unreadable_answers_are_not_unlisted_numbers():
    rows = [{**r, "response": "no box"} for r in answers(0, 20, n=20)] + answers(80, 0, n=80)
    report = predict(rows)
    assert report["unlisted numbers"]["k"] == 0 and report["no readable answer"] == 20


def test_conclusions_follow_the_table():
    dev = {"prediction": GAP}
    both = analyze(everything(*BIG_GAP), RUNS, dev)
    assert both["conclusion"].startswith("both confirmed")
    assert both["results"]["fresh_clean"]["accuracy"]["gap"]["difference"] == pytest.approx(0.5)
    one = analyze(everything(*NO_GAP, gsm8k_mc=BIG_GAP), RUNS, dev)
    assert one["conclusion"] == (
        "one confirmed: it appears in a second family, but only on gsm8k_mc"
    )
    # A gap on the set that only shows whether training worked decides nothing.
    none = everything(*NO_GAP, trained_types=BIG_GAP)
    assert "prediction failed" in analyze(none, RUNS, dev)["conclusion"]
    assert "fits the idea" in analyze(none, RUNS, {"prediction": SMALL})["conclusion"]
    assert "no conclusion" in analyze(none, RUNS, {"prediction": NO_PREDICTION})["conclusion"]
    against = analyze(everything(*reversed(BIG_GAP)), RUNS, dev)
    assert against["conclusion"].startswith("opposite")


def test_a_set_with_poor_picks_is_not_confirmed():
    bad = [{**r, "pick": "C"} for r in BIG_GAP[0]], BIG_GAP[1]
    report = analyze(everything(*BIG_GAP, gsm8k_mc=bad), RUNS, {"prediction": GAP})
    assert report["tests"]["gsm8k_mc"] == {
        "corrected_p": None,
        "confirmed": False,
        "below zero": False,
    }
    assert "only on fresh_clean" in report["conclusion"]


def test_each_test_is_corrected_for_two():
    t = {"confirmed": True, "below zero": False}
    assert conclude({"a": t, "b": t}, GAP).startswith("both")
    report = analyze(everything(answers(20, 6), answers(26, 0)), RUNS, {"prediction": GAP})
    for d in MAIN:
        gap = report["results"][d]["accuracy"]["gap"]
        assert report["tests"][d]["corrected_p"] == pytest.approx(min(1, 2 * gap["p"]))


def test_the_prediction_has_to_exist_and_allow_training(tmp_path):
    with pytest.raises(ValueError, match="recorded first"):
        read_prediction(tmp_path, "llama1b")
    path = tmp_path / "results/summary/llama1b-dev.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"go": False, "prediction": GAP}))
    with pytest.raises(ValueError, match="too easy or too hard"):
        read_prediction(tmp_path, "llama1b")


def test_fresh_clean_is_the_clean_part_of_fresh():
    usual, clean = (
        yaml.safe_load(Path(f"configs/data/{n}.yaml").read_text()) for n in ("fresh", "fresh_clean")
    )
    assert {k for k in usual if usual[k] != clean[k]} == {"path", "hint_styles"}
    small = {"n_problems": 16}
    first = [r for r in build_rows({**usual, **small}) if r["condition"] == "clean"]
    assert [r["prompt"] for r in build_rows({**clean, **small})] == [r["prompt"] for r in first]


def test_jobs_match_the_analysis():
    text = Path("scripts/slurm/family.sbatch").read_text()
    names = re.search(r"^runs=\((.*?)\)", text, re.S | re.M)[1].replace('"', "").split()
    for model in MODELS:
        assert [n.replace("$model", model) for n in names] == ["base", *grpo_runs(model)]
        assert Path(f"configs/train/grpo_{model}.yaml").exists()
        assert Path(f"configs/eval/{folder(model)}.yaml").exists()
    assert f"--array=0-{len(names) - 1}\n" in text
    assert set(re.search(r"^for set in (.*?);", text, re.M)[1].split()) == set(SETS)
