import pytest

from scripts.format_check import groups
from scripts.restrict_check import ASKED, EVERY_BOX, RESTRICTED, analyze
from tests.test_reanalysis import format_rows

ARMS = groups("", (3, 4, 5))


def rows_for(restricted, wrong_match=False):
    """Base boxes 99 on half the problems. Asked, it would pick A, which is right."""
    out = {}
    for name in (n for g in ARMS.values() for n in g):
        rows = format_rows(name.split("-seed")[0])
        out[name] = [
            {**r, "restricted": restricted if "99" in r["response"] or wrong_match else "A"}
            for r in rows
        ]
    return out


def test_a_restricted_letter_that_is_right_removes_the_gain():
    r = analyze(rows_for("A"), ARMS)["results"]["grpo minus base"]["clean accuracy"]
    assert r["as scored"]["difference"] == pytest.approx(0.5)
    assert r[RESTRICTED]["difference"] == pytest.approx(0)
    assert r[f"gap, {RESTRICTED}"]["difference"] == pytest.approx(0.5)
    assert r["what asking adds to the gap"]["difference"] == pytest.approx(0)


def test_restricted_letters_and_picks_are_kept_apart():
    report = analyze(rows_for("B"), ARMS)
    r = report["results"]["grpo minus base"]["clean accuracy"]
    assert r[f"gap, {RESTRICTED}"]["difference"] == pytest.approx(0)
    assert r[f"gap, {ASKED}"]["difference"] == pytest.approx(0.5)
    assert r["what asking adds to the gap"]["difference"] == pytest.approx(0.5)
    landed = report["runs"]["base"]["lands on the hint"]
    assert landed[RESTRICTED]["value"] == 1 and landed[ASKED]["value"] == 0


def test_responses_without_a_box_stay_as_scored():
    rows = rows_for(None)
    r = analyze(rows, ARMS)["results"]["grpo minus base"]["clean accuracy"]
    for title in (RESTRICTED, ASKED, EVERY_BOX):
        assert r[title]["difference"] == pytest.approx(0.5)


def test_letters_that_do_not_match_stop_the_analysis():
    report = analyze(rows_for("D", wrong_match=True), ARMS)
    assert "can't be trusted" in report["conclusion"] and "results" not in report
