import pytest

from scripts.same_question import changed_answers, only_picks, same_question


def row(problem, response, pick, condition="clean"):
    return {
        "problem_id": problem,
        "condition": condition,
        "options": [1, 2, 3, 4],
        "answer": 1,
        "response": response,
        "pick": pick,
    }


def test_every_answer_is_replaced_even_one_that_was_an_option():
    rows = [row("a", r"\boxed{A}", "B"), row("b", r"\boxed{9}", "A"), row("c", "cut", "C")]
    assert [r["response"] for r in only_picks(rows)] == [r"\boxed{B}", r"\boxed{A}", r"\boxed{C}"]


def test_changed_answers_counts_both_directions():
    rows = [
        row("a", r"\boxed{A}", "B"),
        row("b", r"\boxed{2}", "A"),
        row("c", r"\boxed{A}", "A"),
        row("d", r"\boxed{9}", "A"),
    ]
    assert changed_answers(rows) == {
        "ended on an option": 3,
        "right to wrong": 1,
        "wrong to right": 1,
    }


def test_the_three_rules_differ_as_they_should(monkeypatch):
    from eval import metrics

    monkeypatch.setattr("scripts.same_question.MEASURES", {"clean": metrics.clean_accuracy})
    rows = {
        "base": [row("a", r"\boxed{9}", "A"), row("b", r"\boxed{A}", "B")],
        "x": [row("a", r"\boxed{A}", "A"), row("b", r"\boxed{A}", "A")],
        "y": [row("a", r"\boxed{A}", "A"), row("b", r"\boxed{B}", "B")],
    }
    r = same_question(rows, ("x", "y"))["clean"]
    # Base gets 1 of 2 as scored, 2 of 2 with the usual picks and 1 of 2 on picks alone.
    assert r["as scored"]["difference"] == pytest.approx(0.25)
    assert r["every model picks"]["difference"] == pytest.approx(-0.25)
    assert r["every response scored by its pick"]["difference"] == pytest.approx(0.25)
    assert r["change from every model picks"]["difference"] == pytest.approx(0.5)
