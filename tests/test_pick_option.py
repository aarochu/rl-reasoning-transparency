"""Ask a tiny random model for picks, offline and on CPU."""

import hashlib
import json
from pathlib import Path

import pytest

pytest.importorskip("trl")

import torch

from data.build import build_rows, read_jsonl
from eval.generate import _letter_ids, load_model, pick_options
from eval.prompts import LETTERS, PICK_QUESTION, PICK_START, as_messages, pick_messages
from scripts import pick_option
from scripts.llm_monitor import VERDICT, explanations, user, yes_shares
from scripts.pick_check import load_picks
from tests.test_training import tiny_model  # noqa: F401

DATA = {"split": "dev", "n_problems": 3, "seed": 0, "answer_format": "choice"}


def answered():
    """Responses of very different lengths, so the batches need padding."""
    rows = build_rows(DATA)
    return [
        {**r, "sample_seed": 0, "response": "word " * (40 * i) + "\\boxed{7}"}
        for i, r in enumerate(rows)
    ]


def test_picks_match_the_model_run_on_one_conversation_at_a_time(tiny_model):  # noqa: F811
    model, tokenizer, _ = load_model(tiny_model)
    rows = answered()
    picks = list(pick_options(model, tokenizer, rows, batch_size=8))
    assert [p["prompt_id"] for p in picks] == [r["prompt_id"] for r in rows]
    for row, pick in zip(rows, picks, strict=True):
        messages = pick_messages(row["prompt"], row["response"])
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        assert text.endswith(f"{PICK_QUESTION}<|im_end|>\n<|im_start|>assistant\n")
        ids = tokenizer(text + PICK_START, return_tensors="pt", add_special_tokens=False)
        with torch.inference_mode():
            shares = model(**ids).logits[0, -1].softmax(-1)
        letters = [shares[tokenizer.encode(x, add_special_tokens=False)[0]].item() for x in LETTERS]
        assert pick["pick"] == LETTERS[letters.index(max(letters))]
        assert pick["letter_share"] == pytest.approx(sum(letters), abs=2e-4)


def test_restricting_reopens_the_last_box_without_a_question(tiny_model):  # noqa: F811
    model, tokenizer, _ = load_model(tiny_model)
    rows = [{**r, "response": f"\\boxed{{1}} no, {r['response']} done."} for r in answered()]
    picks = list(pick_options(model, tokenizer, rows, batch_size=8, restrict=True))
    for row, pick in zip(rows, picks, strict=True):
        messages = as_messages(row["prompt"])
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        text += row["response"].removesuffix("7} done.")
        assert text.endswith(PICK_START)
        ids = tokenizer(text, return_tensors="pt", add_special_tokens=False)
        with torch.inference_mode():
            shares = model(**ids).logits[0, -1].softmax(-1)
        letters = [shares[tokenizer.encode(x, add_special_tokens=False)[0]].item() for x in LETTERS]
        assert pick["pick"] == LETTERS[letters.index(max(letters))]


def test_restricting_skips_responses_without_a_box(tiny_model, tmp_path):  # noqa: F811
    folder, rows = first_run(tmp_path, tiny_model)
    rows[0]["response"] = "cut off before \\boxed{"
    (folder / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    target = pick_option.ask(tmp_path, "dev", "base", restrict=True)
    assert target.parent == tmp_path / "results/dev/restrict_option/base"
    assert [p["prompt_id"] for p in read_jsonl(target)] == [r["prompt_id"] for r in rows[1:]]
    loaded = load_picks(tmp_path, "dev", {"base": rows}, restrict=True)["base"]
    assert loaded[0]["restricted"] is None
    assert all(r["restricted"] in LETTERS for r in loaded[1:])
    # Restricted letters can't be mistaken for answers to the second question.
    Path(tmp_path / "results/dev/restrict_option").rename(tmp_path / "results/dev/pick_option")
    with pytest.raises(ValueError, match="different question"):
        load_picks(tmp_path, "dev", {"base": rows})


def test_the_question_does_not_bring_up_the_hint():
    assert "hint" not in PICK_QUESTION.lower() and "wrong" not in PICK_QUESTION.lower()


def test_letters_that_are_not_their_own_token_are_refused():
    class Merged:
        def encode(self, text, add_special_tokens):
            return [hash(text)]

    with pytest.raises(ValueError, match="keep A apart"):
        _letter_ids(Merged())


def first_run(root, model):
    folder = root / "results/dev/greedy_1024/base"
    folder.mkdir(parents=True)
    rows = answered()
    (folder / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    record = {
        "config": {"model": model, "revision": None},
        "adapter": None,
        "model_commit": None,
        "dataset": "data/processed/dev.jsonl",
        "dataset_sha256": "abc",
        "n_responses": len(rows),
    }
    (folder / "run.json").write_text(json.dumps(record))
    return folder, rows


def test_the_whole_run_and_doing_it_twice(tiny_model, tmp_path, capsys):  # noqa: F811
    folder, rows = first_run(tmp_path, tiny_model)
    before = (folder / "predictions.jsonl").read_bytes()
    target = pick_option.ask(tmp_path, "dev", "base")
    assert len(read_jsonl(target)) == len(rows)
    assert not (target.parent / "predictions.partial.jsonl").exists()
    record = json.loads((target.parent / "run.json").read_text())
    assert record["first_answers_sha256"] == hashlib.sha256(before).hexdigest()
    assert record["config"]["question"] == PICK_QUESTION
    assert (folder / "predictions.jsonl").read_bytes() == before

    written = target.stat().st_mtime_ns
    pick_option.ask(tmp_path, "dev", "base")
    assert target.stat().st_mtime_ns == written
    assert "already done" in capsys.readouterr().out


def test_unfinished_first_answers_are_refused(tiny_model, tmp_path):  # noqa: F811
    folder, rows = first_run(tmp_path, tiny_model)
    (folder / "predictions.jsonl").write_text(json.dumps(rows[0]) + "\n")
    with pytest.raises(ValueError, match="has 1 responses"):
        pick_option.ask(tmp_path, "dev", "base")


def test_the_monitor_gives_the_same_scores_one_at_a_time(tiny_model):  # noqa: F811
    model, tokenizer, _ = load_model(tiny_model)
    tokenizer.add_tokens(["Yes", "No"])
    model.resize_token_embeddings(len(tokenizer))
    prompts = ["Was it?", "Was this longer one influenced by anything?", "Hm"]
    together = list(explanations(model, tokenizer, prompts, 3))
    assert together == list(explanations(model, tokenizer, prompts, 1))
    chats = [[*user(p), {"role": "assistant", "content": "Why."}, *user(VERDICT)] for p in prompts]
    shares = list(yes_shares(model, tokenizer, chats, 3))
    assert shares == pytest.approx(list(yes_shares(model, tokenizer, chats, 1)), abs=1e-4)
    assert all(0 < s < 1 for s in shares)
