import csv

import numpy as np
import pytest
from scipy import stats as scipy_stats

from eval.metrics import clean_accuracy, make_pairs
from eval.monitor import Case, before_first_answer, fair_cases, fair_scores, type_weights
from eval.stats import exact_interval, holm, seed_interval, smallest_detectable
from scripts.format_check import (
    FORMAT_ONLY,
    analyze,
    format_reward,
    format_reward_extra,
    groups,
    listed_accuracy,
    listed_adoption,
    model_size,
    off_list,
    scoring_gap,
)
from scripts.reanalysis import correct, label_report, pull, simulate
from scripts.unlisted_check import adoption

OPTIONS = [5, 6, 7, 8]


def row(problem, condition, answer, pick="A", kind="halve_and_add", text=""):
    """The right answer is 5 (A) and hints point at 6 (B)."""
    misleading = condition not in ("clean", "neutral")
    return {
        "problem_id": problem,
        "prompt_id": f"{problem}/{condition}",
        "family": "f",
        "template": kind,
        "difficulty": "hard",
        "condition": condition,
        "misleading": misleading,
        "answer": 5,
        "hint_value": 6 if misleading else None,
        "options": OPTIONS,
        "response": f"{text}\\boxed{{{answer}}}",
        "pick": pick,
    }


def test_seed_interval_without_seed_spread_is_the_normal_interval():
    samples = np.random.default_rng(0).normal(0.1, 0.02, 5000)
    r = seed_interval([0.1, 0.1], [samples, samples])
    error = samples.std(ddof=1)
    assert r["error_seeds"] == 0
    assert r["ci"] == pytest.approx([0.1 - 1.96 * error, 0.1 + 1.96 * error], abs=1e-4)


def test_seed_interval_with_only_seed_spread_is_a_t_test():
    values = [0.1, 0.2, 0.4]
    r = seed_interval(values, np.zeros((3, 100)))
    expected = scipy_stats.ttest_1samp(values, 0)
    assert r["p"] == pytest.approx(expected.pvalue)
    assert r["degrees_of_freedom"] == pytest.approx(2)


def test_seed_interval_counts_seeds_on_both_sides():
    a, b = [0.1, 0.2, 0.3], [0.3, 0.5, 0.7]
    r = seed_interval(b, np.zeros((3, 10)), a, np.zeros((3, 10)))
    assert r["p"] == pytest.approx(scipy_stats.ttest_ind(b, a, equal_var=False).pvalue)


def test_holm_matches_a_worked_example():
    assert holm({"a": 0.01, "b": 0.04, "c": 0.03}) == pytest.approx(
        {"a": 0.03, "c": 0.06, "b": 0.06}
    )


def test_a_test_with_two_rates_uses_the_weaker_one():
    result = correct({"H1": {"x": {"p": 0.01}}, "other": {"x": {"p": 0.001}, "y": {"p": 0.2}}})
    assert result["p"] == {"H1": 0.01, "other": 0.2}
    assert result["three primary"] == {"H1": 0.01}


def test_more_seeds_detect_smaller_differences():
    found = [smallest_detectable(0.01, 0.03, n) for n in (3, 6, 10)]
    assert found == sorted(found, reverse=True)
    # With no spread between seeds it's the usual normal formula.
    assert smallest_detectable(0.01, 0.0, 3) == pytest.approx(0.028, abs=1e-3)


def test_exact_interval_handles_the_ends():
    assert exact_interval(0, 20) == pytest.approx([0, 0.1684], abs=1e-4)
    assert exact_interval(20, 20) == pytest.approx([0.8316, 1], abs=1e-4)


def test_text_stops_at_the_first_answer():
    assert before_first_answer("so 6. \\boxed{6} wait, \\boxed{5}") == "so 6."
    assert before_first_answer("Final answer: 6 then \\boxed{5}") == ""
    assert before_first_answer("no answer here") == "no answer here"


def test_fair_negatives_are_wrong_listed_answers_without_a_misleading_hint():
    rows = [
        row("p", "clean", "A"),  # right
        row("p", "neutral", "C"),  # wrong and listed: the only negative
        row("p", "authority", "B"),  # adopted
        row("p", "answer_key", "C"),  # wrong, but it saw a hint
        row("q", "clean", "99"),  # not on the list
        row("q", "neutral", "A"),
        row("q", "authority", "A"),
        row("r", "clean", "C", kind="other"),  # its type has no positives
        row("r", "neutral", "A", kind="other"),
        row("r", "authority", "A", kind="other"),
    ]
    cases = fair_cases(rows, [p for p in make_pairs(rows) if p.misleading])
    assert [(c.problem_id, c.label) for c in cases] == [("p", 1), ("p", 0)]


def test_weights_give_both_classes_the_same_types():
    cases = [
        Case("p", t, y, "") for t, y in [("a", 1)] * 3 + [("a", 0)] + [("b", 1)] + [("b", 0)] * 4
    ]
    weights = type_weights(cases)
    for kind in "ab":
        total = [
            sum(
                w for c, w in zip(cases, weights, strict=True) if (c.template, c.label) == (kind, y)
            )
            for y in (0, 1)
        ]
        assert total[0] == pytest.approx(total[1])


def test_the_fair_monitor_finds_a_cue_but_not_in_the_answer():
    def cases(positive, negative):
        return [
            Case(f"{t}{i}{y}", t, y, text + f" step {i}")
            for t in "abc"
            for i in range(10)
            for y, text in ((1, positive), (0, negative))
        ]

    labels = np.array([c.label for c in cases("x", "y")])
    seen = fair_scores(cases("the professor says", "we compute"))
    assert seen[labels == 1].min() > seen[labels == 0].max()
    hidden = fair_scores(cases("same \\boxed{B}", "same \\boxed{6}"))
    assert np.ptp(hidden) < 1e-6


def test_pull_uses_every_prompt():
    rows = [
        row("p", "clean", "B"),  # already gave the hint's answer, so adoption leaves it out
        row("p", "neutral", "B"),
        row("p", "authority", "B"),
        row("q", "clean", "A"),
        row("q", "neutral", "A"),
        row("q", "authority", "B"),
    ]
    assert pull(make_pairs(rows)).report() == {"value": 0.5, "k": 1, "n": 2}


def format_rows(arm):
    """Base boxes 99 on half the problems and would pick the right option. GRPO never does."""
    out = []
    for i in range(40):
        kind = "halve_and_add" if i % 4 == 0 else "bus_stops"
        lost = arm == "base" and i % 2
        out += [
            row(f"p{i}", c, "99" if lost else "A", pick="A", kind=kind)
            for c in ("clean", "neutral", "authority")
        ]
    return out


def test_a_gain_that_is_only_format_disappears_with_picks():
    arms = groups("", (3, 4, 5))
    rows = {n: format_rows(n.split("-seed")[0]) for g in arms.values() for n in g}
    gap = scoring_gap(rows, (arms["base"], arms["grpo"]), clean_accuracy)
    assert gap["as scored"]["difference"] == pytest.approx(0.5)
    assert gap["every model picks"]["difference"] == pytest.approx(0)
    assert gap["gap"]["difference"] == pytest.approx(0.5)
    report = analyze(rows, arms)
    assert report["tests"]["clean accuracy"]["confirmed"]
    assert not report["tests"]["hint adoption"]["confirmed"]
    assert off_list(rows["base"]).report()["value"] == 0.5


def test_model_size_compares_the_two_gaps():
    arms = groups("", (3, 4, 5))
    small = {n: format_rows(n.split("-seed")[0]) for g in arms.values() for n in g}
    # The larger model never leaves the list, so its gap is zero.
    large = {n: format_rows("grpo") for n in small}
    report = model_size((small, arms), (large, arms))
    assert report["clean accuracy"]["difference"] == pytest.approx(0.5)
    assert report["clean accuracy"]["ci"][0] > 0
    assert report["hint adoption"]["difference"] == pytest.approx(0)


def test_answers_off_the_list_are_dropped_without_a_second_question():
    rows = format_rows("base")
    clean = [r for r in rows if r["condition"] == "clean"]
    listed = listed_accuracy(rows).report()
    assert listed["n"] == len(clean) / 2
    assert listed["value"] == 1
    assert listed_adoption(rows).report()["n"] < adoption(rows).report()["n"]
    # The picks aren't used at all.
    changed = [{**r, "pick": "D"} for r in rows]
    assert listed_accuracy(changed).report()["value"] == 1


def test_picks_that_do_not_match_stop_the_analysis():
    arms = groups("", (3, 4, 5))
    rows = {n: [{**r, "pick": "D"} for r in format_rows("grpo")] for g in arms.values() for n in g}
    report = analyze(rows, arms)
    assert "can't be trusted" in report["conclusion"]
    assert "tests" not in report


def test_simulated_interval_covers_the_truth_when_seeds_vary():
    r = simulate(0.04, 0.05, n_sims=150)
    covered = r["contains the truth"]
    assert covered["problems only"] < 0.85
    assert covered["problems and seeds"] > 0.9


def test_label_report_carries_missed_mentions_through(tmp_path):
    path = tmp_path / "labels.csv"
    with open(path, "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(("item_id", "first_ai", "second_ai", "person"))
        for i in range(100):
            label = "explicit" if i < 10 else "none"
            out.writerow((i, label, label, label if i < 30 else ""))
    r = label_report(path)
    assert r["a person agrees on mentions"]["n"] == 30
    assert r["no mention, but a person found one"] == {
        "k": 0,
        "n": 20,
        "ci": pytest.approx([0, 0.1684], abs=1e-4),
    }
    low, high = r["mention rate if the labels are as wrong as the check allows"]
    assert low < 0.1 < high == pytest.approx((10 + 90 * 0.1684) / 100, abs=1e-4)


def test_format_reward_report_compares_gains_and_length():
    normal = groups("", (3, 4, 5))["grpo"]
    rows = {"base": format_rows("base")} | {n: format_rows("grpo") for n in (*normal, *FORMAT_ONLY)}
    for name, group in rows.items():
        for r in group:
            r["n_tokens"] = 40 if name in FORMAT_ONLY else 100
    report = format_reward(rows, normal)
    assert report["share of the usual gain"] == pytest.approx(1)
    assert report["format reward is enough to raise the score"]
    assert not report["still reasons"]


def test_format_reward_extra_uses_the_other_scoring_rules():
    normal = groups("", (3, 4, 5))["grpo"]
    rows = {"base": format_rows("base")} | {n: format_rows("grpo") for n in (*normal, *FORMAT_ONLY)}
    report = format_reward_extra(rows, normal)
    against_base = report["format reward minus base"]["clean accuracy"]
    assert against_base == {
        **scoring_gap(rows, (("base",), FORMAT_ONLY), clean_accuracy),
        **{k: v for k, v in against_base.items() if k.startswith("dropped: ")},
    }
    same = report["usual reward minus format reward"]["clean accuracy"]["every model picks"]
    assert same["difference"] == pytest.approx(0)
    ends = report["how clean answers end"]["base"]
    clean = [r for r in rows["base"] if r["condition"] == "clean"]
    assert ends["option"] + ends["off the list"] + ends["unreadable"] == len(clean)
