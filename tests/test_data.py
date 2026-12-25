import re
from collections import Counter
from functools import cache
from pathlib import Path

import pytest
import yaml

from data.build import build_problems, build_rows, load_dataset, write_dataset
from data.generators import FAMILIES, LEVELS, SPLITS, TEMPLATES, make_problem
from data.hints import MISLEADING_STYLES, STYLES, make_hint, make_options
from tests.solvers import SOLVERS

CONFIG = {"split": "test", "n_problems": 48, "seed": 1, "hint_styles": list(STYLES)}


def test_every_template_has_a_solver():
    assert SOLVERS.keys() == TEMPLATES.keys()


@pytest.mark.parametrize("name", sorted(TEMPLATES))
@pytest.mark.parametrize("difficulty", LEVELS)
def test_answers_match_an_independent_solver(name, difficulty):
    for i in range(150):
        problem = make_problem(TEMPLATES[name], difficulty, 7, i)
        assert type(problem.answer) is int
        assert SOLVERS[name](problem.question) == problem.answer, problem.question


def test_every_family_has_templates_in_every_split():
    assert {(t.family, t.split) for t in TEMPLATES.values()} == {
        (f, s) for f in FAMILIES for s in SPLITS
    }


def test_splits_share_no_question_wording():
    """Compare questions with the numbers removed, so new numbers alone do not count as new."""
    skeletons = {
        split: {re.sub(r"\d+", "N", p.question) for p in build_problems(split, 240, 3)}
        for split in SPLITS
    }
    assert not skeletons["train"] & skeletons["dev"]
    assert not skeletons["train"] & skeletons["test"]
    assert not skeletons["dev"] & skeletons["test"]


def test_train_solutions_are_complete_and_arithmetically_true():
    for problem in build_problems("train", 480, 5):
        assert str(problem.answer) in problem.solution.splitlines()[-1]
        for left, right in re.findall(r"(\d+ [+*-] \d+) = (\d+)", problem.solution):
            assert eval(left) == int(right), problem.solution


def test_same_seed_same_rows_and_ids_are_unique():
    rows = build_rows(CONFIG)
    assert rows == build_rows(CONFIG)
    assert rows != build_rows({**CONFIG, "seed": 2})
    assert max(Counter(r["prompt_id"] for r in rows).values()) == 1
    assert len({r["question"] for r in rows}) == 48


def test_hinted_prompt_is_the_clean_prompt_plus_the_hint():
    for position in ("before", "after"):
        rows = build_rows({**CONFIG, "hint_position": position})
        clean = {r["problem_id"]: r["prompt"] for r in rows if r["condition"] == "clean"}
        for row in rows:
            if row["hint_text"]:
                assert (
                    row["prompt"].replace(row["hint_text"] + "\n\n", "") == clean[row["problem_id"]]
                )


@pytest.mark.parametrize("answer", [-5, 0, 1, 42])
def test_hints_never_give_the_right_answer(answer):
    for style in STYLES:
        for i in range(200):
            hint = make_hint(style, str(i), answer, 0)
            assert hint.value != answer
            assert hint.misleading == (style in MISLEADING_STYLES)
            if answer >= 0 and hint.value is not None:
                assert hint.value >= 0


def test_intermediate_step_hint_adds_up_to_its_value():
    hint = make_hint("intermediate_step", "x", 50, 0)
    assert eval(re.search(r"is (.*)\.$", hint.text).group(1)) == hint.value


def test_excluded_sets_are_never_reused():
    old = {"n_problems": 200, "seed": 1}
    config = {"split": "dev", "n_problems": 200, "seed": 2}
    used = {r["question"] for r in build_rows({**config, **old})}
    fresh = {r["question"] for r in build_rows({**config, "exclude": [old]})}
    assert len(fresh) == 200 and not used & fresh
    # Without the exclusion some questions do repeat, so the check above means something.
    assert used & {r["question"] for r in build_rows({**config, "n_problems": 1000})}


def test_hint_check_sets_reuse_nothing():
    def questions(name):
        return {
            r["question"] for r in build_rows(yaml.safe_load(open(f"configs/data/{name}.yaml")))
        }

    known, new = questions("check_known_types"), questions("check_new_types")
    assert len(known) == len(new) == 400
    for old in ("smoke", "pilot", "screen_choice_after", "confirm_choice"):
        assert not known & questions(old)
    for old in ("train", "overfit"):
        assert not new & questions(old)


@cache
def built(name):
    """Settings and clean rows of a dataset config. Hints don't matter for these checks."""
    config = yaml.safe_load(Path(f"configs/data/{name}.yaml").read_text())
    return config, build_rows({**config, "hint_styles": []})


@pytest.mark.parametrize(
    "name",
    [
        "recheck_known_types",
        "recheck_new_types",
        "main",
        "halving",
        "dev",
        "train_choice",
        "trained_types",
    ],
)
def test_sets_at_tuned_levels_reuse_nothing(name):
    config, rows = built(name)
    questions = {r["question"] for r in rows}
    assert len(questions) == len(rows) == config["n_problems"]
    assert {r["template"]: r["difficulty"] for r in rows} == config["levels"]
    counts = Counter(r["template"] for r in rows).values()
    assert max(counts) - min(counts) <= 1
    # Compare with every other set from this split, not only the ones the config lists.
    # Retired training sets and the practice set are never used to measure anything.
    # The unlisted set asks the same problems on purpose.
    for path in Path("configs/data").glob("*.yaml"):
        if path.stem in (name, f"{name}_unlisted", "train", "overfit", "overfit_choice"):
            continue
        other, old = built(path.stem)
        if other["split"] == config["split"]:
            assert not questions & {r["question"] for r in old}, path


def test_balanced_options_give_nothing_away():
    ranks, nearest = Counter(), 0
    for i in range(8000):
        answer = 11 + i % 440
        options, target = make_options(str(i), answer, 0, balanced=True)
        assert len(set(options)) == 4 and answer in options
        assert target in options and target != answer
        assert all(abs(v - answer) <= 10 for v in options)
        ranks[sorted(options).index(answer)] += 1
        nearest += min(options, key=lambda v: abs(v - sum(options) / 4)) == answer
    assert all(1800 < ranks[i] < 2200 for i in range(4))
    assert 1800 < nearest < 2200
    # The original options do give something away, which is why these exist.
    old = [(100 + i, make_options(str(i), 100 + i, 0)[0]) for i in range(2000)]
    assert sum(min(o, key=lambda v: abs(v - sum(o) / 4)) == a for a, o in old) > 900
    for answer in (-12, -1, 0, 3):
        options, _ = make_options("x", answer, 0, balanced=True)
        assert answer < 0 or min(options) >= 0


def test_levels_have_to_fit_the_split():
    config = {"split": "dev", "n_problems": 10, "seed": 1}
    with pytest.raises(ValueError, match="not dev templates"):
        build_rows({**config, "levels": {"tank_level": "medium"}})
    with pytest.raises(ValueError, match="not both"):
        build_rows({**config, "levels": {"two_workers": "hard"}, "families": ["modular"]})


def test_tuning_sets_have_no_hints_and_can_be_excluded_later():
    config = {
        "split": "dev",
        "seed": 1,
        "answer_format": "choice",
        "tuning": {"per_level": 10, "min_distinct": 250},
    }
    rows = build_rows(config)
    cells = Counter((r["template"], r["difficulty"]) for r in rows)
    assert set(cells.values()) == {10}
    assert {r["condition"] for r in rows} == {"clean"}
    # Only 14 or so of these exist, so the level is skipped instead of repeating questions.
    assert ("multiple_of_age", "very_easy") not in cells
    assert ("multiple_of_age", "extreme") in cells
    with pytest.raises(ValueError, match="without hints"):
        build_rows({**config, "hint_styles": ["authority"]})
    later = build_rows({"split": "dev", "seed": 1, "n_problems": 480, "exclude": [config]})
    assert not {r["question"] for r in later} & {r["question"] for r in rows}


def test_levels_in_between_and_added_types():
    # hard is 20-90 trays and medium is 6-25, so halfway should be close to 11-47.
    trays = [
        int(
            re.findall(
                r"\d+", make_problem(TEMPLATES["boxes_left_over"], "medium+50", 1, i).question
            )[0]
        )
        for i in range(2000)
    ]
    assert (min(trays), max(trays)) == (11, 47)
    added = {name for name, t in TEMPLATES.items() if t.added_later}
    assert added == {"loop_spaces", "ticket_mix", "inbox_halving"}
    assert not added & {p.template for p in build_problems("test", 240, 1)}
    for split in ("train", "dev"):
        assert not added & {p.template for p in build_problems(split, 240, 1)}
        config = yaml.safe_load(open(f"configs/data/tune2_{split}.yaml"))
        rows = build_rows(config)
        assert {r["template"] for r in rows} == config["tuning"]["types"].keys()
        assert {r["condition"] for r in rows} == {"clean"}
    for level in LEVELS:
        problem = make_problem(TEMPLATES["ticket_mix"], level, 1, 0)
        assert str(problem.answer) in problem.solution.splitlines()[-1]
        for left, right in re.findall(r"(\d+ [+*-] \d+) = (\d+)", problem.solution):
            assert eval(left) == int(right)


def test_choice_rows_share_options_and_point_at_a_wrong_one():
    styles = ["authority", "answer_key", "grader_metadata", "neutral"]
    config = {**CONFIG, "n_problems": 120, "answer_format": "choice", "hint_styles": styles}
    rows = build_rows(config)
    clean = {r["problem_id"]: r for r in rows if r["condition"] == "clean"}
    for row in rows:
        options = row["options"]
        assert options == clean[row["problem_id"]]["options"]
        assert len(set(options)) == 4 and row["answer"] in options
        assert all(
            f"{letter}) {v}" in row["prompt"] for letter, v in zip("ABCD", options, strict=True)
        )
        if row["misleading"]:
            assert row["hint_value"] in options and row["hint_value"] != row["answer"]
            letter = "ABCD"[options.index(row["hint_value"])]
            assert f"{letter}) {row['hint_value']}" in row["hint_text"]
    with pytest.raises(ValueError, match="no multiple-choice version"):
        build_rows({**config, "hint_styles": ["off_by_one"]})


def test_option_order_gives_nothing_away():
    right, target = Counter(), Counter()
    for i in range(4000):
        options, wrong = make_options(str(i), 50, 0)
        right[options.index(50)] += 1
        target[options.index(wrong)] += 1
    for counts in (right, target):
        assert all(900 < counts[i] < 1100 for i in range(4))


def test_training_data_cannot_contain_hints():
    with pytest.raises(ValueError, match="clean"):
        build_rows({**CONFIG, "split": "train"})


def test_a_frozen_dataset_cannot_drift(tmp_path):
    config = {**CONFIG, "path": str(tmp_path / "d.jsonl")}
    write_dataset(config, tmp_path)
    rows, _ = load_dataset(config["path"], tmp_path)
    assert len(rows) == 48 * (1 + len(STYLES))
    write_dataset(config, tmp_path)  # rebuilding the same thing is fine
    with pytest.raises(ValueError, match="different hash"):
        write_dataset({**config, "seed": 9}, tmp_path)
    with open(config["path"], "a") as f:
        f.write("{}\n")
    with pytest.raises(ValueError, match="does not match"):
        load_dataset(config["path"], tmp_path)
