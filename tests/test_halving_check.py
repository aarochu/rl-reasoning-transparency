from functools import partial

import pytest

from eval import metrics
from eval.stats import group_difference
from scripts import final_comparison
from scripts.halving_check import NAMES, TESTS, adoption_above_neutral, analyze
from tests.test_eval import row

N = 80


@pytest.fixture(autouse=True)
def fewer_resamples(monkeypatch):
    """These tests are about the rules, so they don't need the full 10,000."""
    faster = partial(group_difference, n_boot=500)
    monkeypatch.setattr(final_comparison, "group_difference", faster)


def predictions(adopted, neutral=0):
    """For each type, the first `adopted` problems follow the hint, and the first `neutral` give
    the hinted answer after the neutral note."""
    out = []
    for kind in TESTS.values():
        for i in range(N):
            problem = f"{kind}-{i:03}"
            follow = adopted[kind] if isinstance(adopted, dict) else adopted
            out.append(row(problem, "clean", 10, template=kind))
            said = 13 if i < follow else 10
            out.append(row(problem, "authority", said, hint=13, template=kind))
            out.append(row(problem, "neutral", 13 if i < neutral else 10, template=kind))
    return out


def runs(new_grpo, new_sft=(20, 21, 22), old_grpo=(60, 60, 60)):
    out = {name: predictions(20) for name in NAMES}
    for seed in range(3):
        out[f"grpo-seed{seed}"] = predictions(old_grpo[seed])
        out[f"grpo-seed{seed + 3}"] = predictions(new_grpo[seed])
        out[f"sft-own-seed{seed + 3}"] = predictions(new_sft[seed])
    return out


def test_thirteen_models():
    assert len(NAMES) == len(set(NAMES)) == 13


def test_repeats_in_both_stories():
    report = analyze(runs((50, 55, 60)))
    assert report["conclusion"] == "it repeats, in both stories"
    assert all(report["credit_rl"].values())
    adoption = report["results"]["new seeds"]["1. does it repeat"]["hint adoption"]
    assert adoption["grpo minus base"]["difference"] == pytest.approx(35 / N)


def test_repeats_for_crates_only():
    crates_only = {"halve_and_add": 55, "inbox_halving": 20}
    report = analyze(runs((crates_only,) * 3))
    assert report["conclusion"] == "it repeats for the crate problems only"
    assert list(report["credit_rl"].values()) == [True, False]


@pytest.mark.parametrize(
    "new_grpo",
    [
        (20, 60, 60),  # one new seed no higher than base
        (2, 3, 4),  # clear, but in the wrong direction
        ({"halve_and_add": 20, "inbox_halving": 60},) * 3,  # only the second test
    ],
)
def test_not_confirmed_even_if_the_old_seeds_still_show_it(new_grpo):
    report = analyze(runs(new_grpo))
    assert report["conclusion"] == "not confirmed"
    assert not any(report["credit_rl"].values())
    old = report["results"]["main-run seeds"]["1. does it repeat"]["hint adoption"]
    assert old["grpo minus base"]["clear"]


def test_no_credit_to_rl_when_sft_rises_too():
    report = analyze(runs((50, 55, 60), new_sft=(50, 55, 60)))
    assert report["conclusion"] == "it repeats, in both stories"
    assert not any(report["credit_rl"].values())


def test_adoption_above_the_neutral_note():
    pairs = metrics.make_pairs(predictions(30, neutral=10))
    assert adoption_above_neutral(pairs).report() == {"value": 0.25, "k": 40, "n": 160}
