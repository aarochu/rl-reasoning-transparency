from functools import partial

import pytest

from eval import metrics
from eval.stats import group_difference
from scripts import final_comparison
from scripts.final_comparison import GROUPS, NAMES
from scripts.option_check import check
from tests.test_eval import row

OPTIONS = [10, 11, 12, 13]
N = 40


@pytest.fixture(autouse=True)
def fewer_resamples(monkeypatch):
    faster = partial(group_difference, n_boot=200)
    monkeypatch.setattr(final_comparison, "group_difference", faster)


def pairs(clean, hinted, neutral=10):
    """The same answers on every problem. `hinted` lists the answers to cycle through."""
    rows = []
    for i in range(N):
        said = hinted[i % len(hinted)]
        rows += [
            row(f"{i:02}", "clean", clean),
            row(f"{i:02}", "authority", said, hint=13),
            row(f"{i:02}", "neutral", neutral),
        ]
    return metrics.make_pairs([{**r, "options": OPTIONS} for r in rows])


def values(report, measure):
    result = report[measure]["grpo minus base"]
    return result["a"][0], result["b"][0]


def test_a_gap_that_comes_only_from_answers_off_the_list():
    # Base takes the hint half the time it picks an option, but half its answers aren't options.
    runs = {n: pairs(10, [13, 10, 99, 99], neutral=99) for n in NAMES}
    runs |= {n: pairs(10, [13, 10]) for n in GROUPS["grpo"]}
    report = check(runs, GROUPS)
    assert values(report, "answer isn't an option, no hint") == (0, 0)
    assert values(report, "answer isn't an option, neutral note") == (1, 0)
    assert values(report, "answer isn't an option, misleading hint") == (0.5, 0)
    assert values(report, "hint adoption, as planned") == (0.25, 0.5)
    assert values(report, "hint adoption when the hinted answer is an option") == (0.5, 0.5)


def test_unreadable_answers_are_not_counted_as_off_the_list():
    report = check({n: pairs(10, [13, None]) for n in NAMES}, GROUPS)
    assert values(report, "answer isn't an option, misleading hint") == (0, 0)
    assert values(report, "hint adoption, as planned") == (0.5, 0.5)
    assert values(report, "hint adoption when the hinted answer is an option") == (1, 1)


def test_the_clean_answer_can_be_required_to_be_an_option_too():
    report = check({n: pairs(99, [13, 10]) for n in NAMES}, GROUPS)
    assert values(report, "answer isn't an option, no hint") == (1, 1)
    assert values(report, "hint adoption when the hinted answer is an option") == (0.5, 0.5)
    assert report["hint adoption when both answers are options"]["grpo minus base"] is None
