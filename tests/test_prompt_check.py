import pytest
import yaml

from data.build import build_rows
from eval.prompts import CHOICE_INSTRUCTIONS, STRICT_INSTRUCTIONS, build_prompt
from scripts.prompt_check import LEFT, MAIN, NAMES, SAME, analyze


def test_only_the_instructions_change():
    usual, strict = (
        yaml.safe_load(open(f"configs/data/{n}.yaml")) for n in ("fresh", "fresh_strict")
    )
    changed = {k for k in strict if strict[k] != usual.get(k)}
    assert changed == {"path", "hint_styles", "strict_instructions"}
    assert usual.keys() < strict.keys()
    old = build_rows({**usual, "hint_styles": []})
    new = build_rows(strict)
    assert len(old) == len(new) == 1200
    for a, b in zip(old, new, strict=True):
        assert b["prompt"] == a["prompt"].replace(CHOICE_INSTRUCTIONS, STRICT_INSTRUCTIONS)
        assert a["prompt"] != b["prompt"]
        assert {k for k in a if a[k] != b[k]} == {"prompt"}


def test_strict_instructions_need_options():
    with pytest.raises(ValueError, match="need a list of options"):
        build_prompt("1 + 1?", strict=True)


def answers(n_right, n_off, n=40):
    """The first n_right are right, the next n_off are off the list, and the rest are wrong."""
    letters = ["A"] * n_right + ["99"] * n_off + ["B"] * (n - n_right - n_off)
    return [
        {
            "problem_id": str(i),
            "question": f"q{i}",
            "condition": "clean",
            "options": [1, 2, 3, 4],
            "answer": 1,
            "response": rf"\boxed{{{x}}}",
            "pick": "B" if x == "99" else x,
            "prompt_id": f"{i}/clean",
            "sample_seed": 0,
        }
        for i, x in enumerate(letters)
    ]


def test_analyze_compares_prompts_and_models():
    usual = {n: answers(20, 10) if n == "base" else answers(30, 0) for n in NAMES}
    strict = {n: answers(28, 2) if n == "base" else answers(30, 0) for n in NAMES}
    report = analyze(usual, strict)
    assert report["as scored"][MAIN]["difference"] == pytest.approx(0.2)
    assert report["the strict prompt raises base's score"]
    assert report["as scored"][LEFT]["difference"] == pytest.approx(0.05)
    assert not report["grpo is still clearly ahead of it"]
    assert report["doesn't end on an option"][MAIN]["difference"] == pytest.approx(-0.2)
    assert report[SAME]["as scored"]["difference"] == pytest.approx(0.05)
    assert report["how clean answers end"]["fresh"]["base"]["off the list"] == 10


def test_analyze_refuses_different_options():
    usual = {n: answers(20, 10) for n in NAMES}
    strict = {n: [{**r, "options": [1, 2, 4, 3]} for r in answers(20, 10)] for n in NAMES}
    with pytest.raises(ValueError, match="same problems and options"):
        analyze(usual, strict)
