import pytest

from scripts.tune import tune


def rows(template, **right_out_of_20):
    return [
        {
            "template": template,
            "difficulty": level,
            "condition": "clean",
            "answer": 7,
            "options": [7, 8, 9, 10],
            "response": "\\boxed{A}" if i < right else "\\boxed{B}",
        }
        for level, right in right_out_of_20.items()
        for i in range(20)
    ]


def test_picks_the_level_closest_to_the_target():
    report = tune(
        rows("a", easy=20, medium=16, hard=12, very_hard=5)
        + rows("b", easy=20, extreme=19)
        + rows("c", easy=12, medium=11)
    )
    assert report["a"]["chosen"] == "hard" and report["a"]["usable"]
    assert report["b"]["chosen"] == "extreme" and not report["b"]["usable"]
    assert report["c"]["chosen"] == "easy"  # 60% and 55% are equally close


def test_refuses_hinted_rows():
    with pytest.raises(ValueError, match="without hints"):
        tune([{**rows("a", easy=1)[0], "condition": "authority"}])
