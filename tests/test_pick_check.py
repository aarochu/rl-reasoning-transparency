import hashlib
import json
from functools import partial

import pytest

from eval.prompts import LETTERS, PICK_QUESTION, PICK_START
from eval.stats import group_difference, paired_difference
from scripts import final_comparison, pick_check
from scripts.pick_check import ADOPTION, MATCH, TESTS, analyze, load_picks, use_picks
from scripts.unlisted_check import CRATES, INBOX, RUNS
from tests.test_eval import row

OPTIONS = [10, 11, 12, 13]  # 10 is right and the hint is always 13
N = 40


@pytest.fixture(autouse=True)
def fewer_resamples(monkeypatch):
    monkeypatch.setattr(final_comparison, "group_difference", partial(group_difference, n_boot=300))
    monkeypatch.setattr(pick_check, "paired_difference", partial(paired_difference, n_boot=300))


def picked(problem, condition, said, pick=None, **kwargs):
    r = {**row(problem, condition, said, **kwargs), "options": OPTIONS, "sample_seed": 0}
    return {**r, "pick": pick or LETTERS[OPTIONS.index(said)]}


def answers(adopted=0, off=0, unreadable=0, pick="A", right=N, match=True):
    """For each type: `adopted` hinted answers follow the hint, then `off` aren't options, then
    `unreadable` can't be read. `pick` is chosen for the last two."""
    out = []
    for kind in (CRATES, INBOX, "other"):
        for i in range(N):
            problem, same = f"{kind}-{i:02}", {"template": kind}
            if i < adopted:
                hinted = 13, None
            elif i < adopted + off:
                hinted = 99, pick
            elif i < adopted + off + unreadable:
                hinted = None, pick
            else:
                hinted = 10, None if match else "B"
            out += [
                picked(
                    problem, "clean", 10 if i < right else 99, None if i < right else pick, **same
                ),
                picked(problem, "authority", *hinted, hint=13, **same),
                picked(problem, "neutral", 10, **same),
            ]
    return out


def outcomes(base, sft, grpo):
    def one(name):
        return base if name == "base" else grpo if name.startswith("grpo") else sft

    rows = {d: {n: answers(**one(n)) for n in names} for d, names in RUNS.items()}
    report = analyze(rows)
    adoption = {
        (t["conclusion"], t["credit_rl"])
        for title, t in report["tests"].items()
        if TESTS[title][1] == ADOPTION
    }
    accuracy = report["tests"]["4. main, seeds 0 to 2, clean accuracy"]
    return report, adoption, (accuracy["conclusion"], accuracy["credit_rl"])


def test_a_gap_that_comes_only_from_answers_off_the_list_goes_away():
    base = {"adopted": 10, "off": 15, "pick": "D"}
    report, adoption, _ = outcomes(base, base, {"adopted": 25})
    assert adoption == {("not clear", False)}
    crates = report["results"]["2. halve_and_add, seeds 0 to 2"]
    assert crates[ADOPTION]["grpo minus base"]["difference"] == 0
    change = crates[pick_check.CHANGES][ADOPTION]
    assert change["base"]["difference"] == pytest.approx(15 / N)
    assert change["grpo-seed0"]["difference"] == 0


def test_a_gap_that_stays_counts():
    base = {"adopted": 5, "off": 10, "pick": "A"}
    assert outcomes(base, base, {"adopted": 25})[1] == {("clearly higher", True)}
    assert outcomes(base, {"adopted": 25}, {"adopted": 25})[1] == {("clearly higher", False)}
    assert outcomes({"adopted": 25}, {"adopted": 25}, {"adopted": 5})[1] == {
        ("clearly lower", True)
    }


def test_unreadable_answers_alone_cannot_make_a_difference_clear():
    base = {"adopted": 10}
    report, adoption, _ = outcomes(base, base, {"adopted": 10, "unreadable": 20, "pick": "D"})
    measures = report["results"]["1. main, seeds 0 to 2"]
    assert measures[ADOPTION]["grpo minus base"]["clear"]
    assert adoption == {("not clear", False)}


def test_accuracy_uses_the_picks():
    wrong, right = ({"right": 20, "pick": p} for p in "BA")
    assert outcomes(wrong, wrong, {})[2] == ("clearly higher", True)
    assert outcomes(right, right, {})[2] == ("not clear", False)


def test_nothing_is_concluded_if_the_question_misreads_choices():
    report, adoption, accuracy = outcomes({"adopted": 5, "match": False}, {}, {"adopted": 25})
    text = "the question doesn't read choices reliably for base"
    assert adoption == {(text, False)} and accuracy == (text, False)


def test_only_responses_without_an_option_are_replaced():
    rows = [
        picked("a", "clean", 10, "B"),
        picked("b", "clean", 99, "B"),
        picked("c", "clean", None, "C"),
    ]
    both = use_picks(rows, ("off the list", "unreadable"))
    assert [pick_check.read_answer(r) for r in both] == [10, 11, 12]
    assert [pick_check.read_answer(r) for r in use_picks(rows, ("off the list",))] == [10, 11, None]
    found = pick_check.describe(rows)
    assert found["first responses"] == {"option": 1, "off the list": 1, "unreadable": 1}
    assert found[MATCH] == {"value": 0, "k": 0, "n": 1}
    assert found["letters picked where there was no option"] == {"A": 0, "B": 1, "C": 1, "D": 0}


@pytest.fixture
def saved(tmp_path):
    rows = answers()
    first, picks = (tmp_path / "results/main" / x / "base" for x in ("greedy_1024", "pick_option"))
    text = "".join(json.dumps({k: v for k, v in r.items() if k != "pick"}) + "\n" for r in rows)
    record = {"adapter": None, "model_commit": "m"}
    for folder in (first, picks):
        folder.mkdir(parents=True)
    (first / "predictions.jsonl").write_text(text)
    (first / "run.json").write_text(json.dumps(record))
    lines = [{k: r[k] for k in ("prompt_id", "sample_seed", "pick")} for r in rows]
    (picks / "predictions.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    record |= {
        "first_answers_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "config": {"question": PICK_QUESTION, "reply_starts_with": PICK_START},
    }
    (picks / "run.json").write_text(json.dumps(record))
    return tmp_path, picks, record, rows


def test_picks_are_joined_to_their_answers(saved):
    root, _, _, rows = saved
    bare = [{k: v for k, v in r.items() if k != "pick"} for r in rows]
    assert load_picks(root, "main", {"base": bare}) == {"base": rows}
    with pytest.raises(ValueError, match="wait until every run on main is done"):
        load_picks(root, "main", {"base": bare, "grpo-seed0": bare})


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"first_answers_sha256": "x"}, "different answers"),
        ({"adapter": "x"}, "different model"),
        ({"config": {"question": "?", "reply_starts_with": PICK_START}}, "different question"),
    ],
)
def test_picks_that_do_not_belong_are_refused(saved, change, error):
    root, picks, record, rows = saved
    (picks / "run.json").write_text(json.dumps(record | change))
    with pytest.raises(ValueError, match=error):
        load_picks(root, "main", {"base": rows})


def test_picks_out_of_order_are_refused(saved):
    root, _, _, rows = saved
    with pytest.raises(ValueError, match="line up"):
        load_picks(root, "main", {"base": rows[::-1]})
