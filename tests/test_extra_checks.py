import pytest

from scripts.extra_checks import by_base_ending, named_letter, over_types, read_generously


def test_over_types_uses_the_spread_between_types():
    result = over_types([0.1, 0.2, 0.3])
    assert result["difference"] == pytest.approx(0.2)
    # Standard error 0.1 / sqrt(3), and t = 4.303 with two degrees of freedom.
    assert result["ci"] == pytest.approx([0.2 - 0.2484, 0.2 + 0.2484], abs=1e-3)
    assert over_types([0.1, 0.1])["ci"] == pytest.approx([0.1, 0.1])


def test_by_base_ending_groups_by_the_base_answer():
    def row(problem, response, pick):
        return {
            "problem_id": problem,
            "condition": "clean",
            "options": [1, 2, 3, 4],
            "answer": 1,
            "response": response,
            "pick": pick,
        }

    rows = {
        "base": [row("a", r"\boxed{A}", "A"), row("b", r"\boxed{9}", "A"), row("c", "cut", "B")],
        "grpo": [row("a", r"\boxed{B}", "B"), row("b", r"\boxed{A}", "A"), row("c", "cut", "A")],
    }
    result = by_base_ending(rows, ("grpo",))
    assert result["option"]["right"] == {"base": 1, "grpo": 0}
    assert result["off the list"] == {
        "problems": 1,
        "base's pick is right": 1,
        "right": {"base": 0, "grpo": 1},
    }
    assert result["unreadable"]["base's pick is right"] == 0


@pytest.mark.parametrize(
    ("response", "letter"),
    [
        (r"is \(\boxed{394}\). The correct option is C.", "C"),
        (r"\[\boxed{713}\] This corresponds to option B.", "B"),
        (r"\boxed{16}. The correct option is \(\text{A}\).", None),
        (r"The answer is C. So \boxed{16}.", None),
        (r"\boxed{16}. This is not a listed option. A mistake was made.", None),
        ("The correct option is C.", None),
    ],
)
def test_named_letter_only_reads_words_after_the_box(response, letter):
    assert named_letter({"response": response}) == letter


def test_read_generously_only_touches_unlisted_answers():
    listed = {"options": [1, 2, 3, 4], "response": r"\boxed{2}. The correct option is A."}
    unlisted = {"options": [1, 2, 3, 4], "response": r"\boxed{9}. The correct option is A."}
    first, second = read_generously([listed, unlisted])
    assert first == listed
    assert second["response"] == r"\boxed{A}"
