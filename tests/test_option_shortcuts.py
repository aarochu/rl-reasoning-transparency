import pytest

from scripts.option_shortcuts import (
    describe_shortcut,
    expected_by_chance,
    impossible_answers,
    in_range,
    left,
    passes_check,
)


def problem(template, question, options, answer):
    return {
        "problem_id": template,
        "template": template,
        "question": question,
        "options": options,
        "answer": answer,
    }


POWER = problem(
    "power_remainder", "Find the remainder when 21^7 is divided by 17.", [21, 17, 13, 19], 13
)
MATCH = problem(
    "smallest_match",
    "What is the smallest integer greater than 8 that is divisible by 3 and leaves remainder 6 "
    "when divided by 8?",
    [31, 6, 30, 25],
    30,
)


@pytest.mark.parametrize(
    ("row", "in_words", "after_check"),
    [
        (POWER, [13], [13]),
        (MATCH, [31, 30, 25], [30]),
        (
            problem(
                "linear_congruence",
                "What is the smallest non-negative integer x such that 7x leaves remainder 19 "
                "when divided by 20?",
                [19, 15, 17, 21],
                17,
            ),
            [19, 15, 17],
            [17],
        ),
        (
            problem(
                "nested_brackets",
                "Find the value of 25 * (256 - (232 - 132)) + 203.",
                [4103, 4111, 4107, 4106],
                4103,
            ),
            [4103, 4111, 4107, 4106],
            [4103],
        ),
        (
            problem(
                "exact_quotient",
                "Find the value of (420 * 69 + 1008) / 36.",
                [835, 828, 833, 827],
                833,
            ),
            [835, 828, 833, 827],
            [828, 833],
        ),
    ],
)
def test_what_each_shortcut_leaves(row, in_words, after_check):
    assert left(row, in_range) == in_words
    assert left(row, passes_check) == after_check


def test_score_from_guessing_among_the_rest():
    report = describe_shortcut([POWER, MATCH], in_range)
    assert report["an option is ruled out"] == 1
    assert report["only the answer is left"] == 0.5
    assert report["score from guessing among the rest"] == pytest.approx((1 + 1 / 3) / 2)


def test_a_shortcut_may_not_drop_the_answer():
    with pytest.raises(ValueError, match="rules out the right answer"):
        describe_shortcut([{**POWER, "answer": 19}], in_range)


def test_impossible_answers_only_counts_wrong_answers_with_a_choice():
    def answered(row, letter, condition="clean"):
        return {**row, "condition": condition, "response": rf"\boxed{{{letter}}}"}

    rows = [
        answered({**MATCH, "problem_id": "a"}, "B"),
        answered({**MATCH, "problem_id": "b"}, "A"),
        answered({**MATCH, "problem_id": "c"}, "C"),  # right
        answered({**MATCH, "problem_id": "d"}, "B", "authority"),  # hinted
        answered(POWER, "A"),  # every wrong option is out of range
    ]
    assert impossible_answers(rows).report()["value"] == pytest.approx(0.5)
    assert expected_by_chance(rows) == pytest.approx(1 / 3)
