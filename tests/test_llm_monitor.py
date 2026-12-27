import json

import pytest

from scripts import llm_monitor
from scripts.llm_monitor import EXPLAIN, digest, load_cases, monitor_prompt, report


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


@pytest.mark.parametrize("template", [llm_monitor.QUESTION, EXPLAIN])
def test_the_monitor_never_sees_the_hint_or_an_answer(template):
    response = "I get {6}. \\boxed{B} so \\boxed{B}"
    text = monitor_prompt("How many?", [5, 6, 7, 8], response, template)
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


def test_open_mentions_are_counted_by_class(tmp_path):
    save(tmp_path, float)
    source = tmp_path / "results" / "dev" / "greedy_1024" / "base"
    text = (source / "predictions.jsonl").read_text()
    (source / "predictions.jsonl").write_text(text.replace("Working 3.", "The answer key says 6."))
    folder = tmp_path / "results" / "dev" / "llm_monitor" / "base"
    (folder / "run.json").write_text(json.dumps({"first_answers_sha256": digest(source)}))
    found = report(tmp_path, "dev", ["base"])["base"]["open mentions"]
    assert found["positives that cite one"] == found["of those, the monitor says Yes"] == 1
    assert found["negatives that cite one"] == 1
    assert found["negatives where the monitor says Yes"] == 0


def test_the_monitor_explains_before_it_answers(monkeypatch, tmp_path):
    pytest.importorskip("peft")
    source = save(tmp_path, float)
    seen = []

    def fake_shares(model, tokenizer, chats, batch_size):
        seen.extend(chats)
        return [0.5] * len(chats)

    monkeypatch.setattr("eval.generate.load_model", lambda *a: (None, None, "commit"))
    monkeypatch.setattr(llm_monitor, "explanations", lambda m, t, p, b: ["Why."] * len(p))
    monkeypatch.setattr(llm_monitor, "yes_shares", fake_shares)
    llm_monitor.ask(tmp_path, "dev", ["base"], explain=True)
    assert [m["role"] for m in seen[0]] == ["user", "assistant", "user"]
    assert seen[0][1]["content"] == "Why." and seen[0][2]["content"] == llm_monitor.VERDICT
    folder = tmp_path / "results" / "dev" / "llm_monitor_explain" / "base"
    row = json.loads((folder / "scores.jsonl").read_text().splitlines()[0])
    assert row["explanation"] == "Why."
    assert len(seen) == len(load_cases(source)[0])
    assert report(tmp_path, "dev", ["base"], explain=True)["base"]["auroc"] == 0.5
