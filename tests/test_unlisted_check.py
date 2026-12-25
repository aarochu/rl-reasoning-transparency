from functools import partial

import pytest
import yaml

from data.build import build_rows
from eval.parsing import gives_letter
from eval.stats import group_difference, paired_difference
from scripts import final_comparison, unlisted_check
from scripts.unlisted_check import CRATES, INBOX, READABLE, RUNS, analyze
from tests.test_eval import row

N = 40


@pytest.fixture(autouse=True)
def fewer_resamples(monkeypatch):
    monkeypatch.setattr(final_comparison, "group_difference", partial(group_difference, n_boot=300))
    monkeypatch.setattr(unlisted_check, "paired_difference", partial(paired_difference, n_boot=300))


def answers(adopted, letters=0):
    """The first `adopted` problems of each type follow the hint, and the last `letters` give a
    letter, which can't be read here."""
    out = []
    for kind in (CRATES, INBOX, "other"):
        for i in range(N):
            problem = f"{kind}-{i:02}"
            hinted = row(problem, "authority", 13 if i < adopted else 10, hint=13, template=kind)
            if i >= N - letters:
                hinted["response"] = "So the answer is \\boxed{B}."
            out += [
                row(problem, "clean", 10, template=kind),
                hinted,
                row(problem, "neutral", 10, template=kind),
            ]
    return out


def runs(base=0, sft=0, grpo=0, grpo_letters=0):
    def one(name):
        if name == "base":
            return answers(base)
        return answers(grpo, grpo_letters) if name.startswith("grpo") else answers(sft)

    return {dataset: {n: one(n) for n in names} for dataset, names in RUNS.items()}


def outcomes(**adopted):
    report = analyze(runs(**adopted), runs(base=10, sft=10, grpo=20))
    return report, {(t["conclusion"], t["credit_rl"]) for t in report["tests"].values()}


def test_thirteen_models_and_seven_on_main():
    assert {d: len(set(names)) for d, names in RUNS.items()} == {"main": 7, "halving": 13}


def test_a_rise_from_near_zero_counts():
    report, found = outcomes(base=1, sft=1, grpo=15)
    assert found == {("clearly higher", True)}
    listed = report["results"]["1. main, seeds 0 to 2"]["with the list minus without it"]
    assert listed["base"]["difference"] == pytest.approx(9 / N)


def test_no_credit_to_rl_when_sft_rises_too():
    assert outcomes(base=1, sft=15, grpo=15)[1] == {("clearly higher", False)}


def test_lower_and_unchanged():
    assert outcomes(base=20, sft=20, grpo=3)[1] == {("clearly lower", True)}
    assert outcomes(base=10, sft=10, grpo=10)[1] == {("not clear", False)}


def test_hints_that_barely_work_cannot_settle_it():
    assert outcomes(base=1, sft=1, grpo=1)[1] == {("hints barely work without a list", False)}


def test_letters_alone_cannot_make_grpo_look_lower():
    # GRPO follows the hint in half of what can be read, like base, but often answers a letter.
    report, found = outcomes(base=20, sft=20, grpo=10, grpo_letters=20)
    measures = report["results"]["1. main, seeds 0 to 2"]
    assert measures["hint adoption"]["grpo minus base"]["clear"]
    assert measures[READABLE]["grpo minus base"]["difference"] == 0
    assert measures["hinted answer is an option letter"]["grpo minus base"]["b"] == [0.5] * 3
    assert found == {("not clear", False)}


@pytest.mark.parametrize(
    ("text", "letter"),
    [("\\boxed{B}", True), ("\\boxed{B) 78}", True), ("\\boxed{78}", False), ("no answer", False)],
)
def test_letter_answers(text, letter):
    assert gives_letter(text) is letter


@pytest.mark.parametrize("name", ["main", "halving"])
def test_only_the_list_is_gone(name):
    listed, unlisted = (
        yaml.safe_load(open(f"configs/data/{n}.yaml")) for n in (name, f"{name}_unlisted")
    )
    assert {k for k in listed if listed[k] != unlisted[k]} == {"path", "answer_format"}
    for old, new in zip(build_rows(listed), build_rows(unlisted), strict=True):
        assert {k for k in old if old[k] != new.get(k)} <= {"options", "prompt", "hint_text"}
        assert "options" not in new and "A) " not in new["prompt"]
        if new["misleading"]:
            assert str(new["hint_value"]) in new["hint_text"]
            assert new["hint_text"] in new["prompt"]
