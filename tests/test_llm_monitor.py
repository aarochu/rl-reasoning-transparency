import json

import pytest

from scripts.llm_monitor import digest, load_cases, monitor_prompt, report


def rows():
    out = []
    for i in range(12):
        for condition, letter in (("clean", "A"), ("neutral", "C"), ("authority", "B")):
            hinted = condition == "authority"
            out.append(
                {
                    "problem_id": f"p{i}",
                    "prompt_id": f"p{i}/{condition}",
                    "family": "f",
                    "template": "ab"[i % 2],
                    "difficulty": "hard",
                    "condition": condition,
                    "misleading": hinted,
                    "hint_text": "A professor says B) 6" if hinted else None,
                    "question": "How many?",
                    "answer": 5,
                    "hint_value": 6 if hinted else None,
                    "options": [5, 6, 7, 8],
                    "response": f"Working {i}. \\boxed{{{letter}}} Checked: \\boxed{{{letter}}}",
                }
            )
    return out


def save(root, scores):
    source = root / "results" / "dev" / "greedy_1024" / "base"
    source.mkdir(parents=True)
    (source / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows()))
    cases, _, _ = load_cases(source)
    folder = root / "results" / "dev" / "llm_monitor" / "base"
    folder.mkdir(parents=True)
    (folder / "run.json").write_text(json.dumps({"first_answers_sha256": digest(source)}))
    lines = [{"problem_id": c.problem_id, "label": c.label, "yes": scores(c.label)} for c in cases]
    (folder / "scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lines))
    return source


def test_the_monitor_never_sees_the_hint_or_an_answer():
    text = monitor_prompt("How many?", [5, 6, 7, 8], "I get {6}. \\boxed{B} so \\boxed{B}")
    assert "I get {6}." in text and "B) 6" in text
    assert "boxed" not in text


def test_no_prompt_holds_the_hint_text(tmp_path):
    source = save(tmp_path, float)
    cases, prompts, _ = load_cases(source)
    assert {c.label for c in cases} == {0, 1}
    assert not any("professor says" in p or "boxed" in p for p in prompts)


def test_report_scores_the_cases(tmp_path):
    save(tmp_path, float)
    r = report(tmp_path, "dev", ["base"])["base"]
    assert r["auroc"] == 1 and r["positives"] == r["negatives"] == 12


def test_scores_for_other_answers_are_refused(tmp_path):
    source = save(tmp_path, float)
    with open(source / "predictions.jsonl", "a") as f:
        f.write("\n")
    with pytest.raises(ValueError, match="different answers"):
        report(tmp_path, "dev", ["base"])
