"""Run the real trainers and generation code on a tiny random model, offline and on CPU."""

import json
import re
from pathlib import Path

import pytest
import yaml

pytest.importorskip("trl")

from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast, Qwen2Config

from data.build import build_rows, write_dataset
from eval.generate import RunStats, generate, load_model
from eval.parsing import parse_answer
from scripts.training_log import COLUMNS, blocks, learned
from training import common, grpo, sft
from training.rewards import correct_answer, ends_on_option

TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n"
    "{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    """A two-layer Qwen2 with random weights and a byte-level tokenizer."""
    path = str(tmp_path_factory.mktemp("model"))
    vocab = {c: i for i, c in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    raw = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw,
        eos_token="<|im_end|>",
        pad_token="<|endoftext|>",
        additional_special_tokens=["<|im_start|>"],
        chat_template=TEMPLATE,
    )
    config = Qwen2Config(
        vocab_size=len(tokenizer),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=None,
    )
    tokenizer.save_pretrained(path)
    AutoModelForCausalLM.from_config(config).save_pretrained(path)
    return path


@pytest.fixture
def config(tiny_model, tmp_path, monkeypatch):
    data = {"path": str(tmp_path / "train.jsonl"), "split": "train", "n_problems": 8, "seed": 0}
    data |= {"answer_format": "choice", "balanced_options": True}
    write_dataset(data, tmp_path)
    real = common.load_dataset
    monkeypatch.setattr(common, "load_dataset", lambda path: real(path, tmp_path))
    return {
        "model": tiny_model,
        "dataset": data["path"],
        "seed": 0,
        "output_dir": str(tmp_path / "out"),
        "lora": {"r": 4, "lora_alpha": 8, "target_modules": "all-linear"},
        "stop": {"min_reward": 0.05, "min_parse_rate": 0.0, "patience": 10},
        "trainer": {
            "max_steps": 2,
            "learning_rate": 1e-2,
            "per_device_train_batch_size": 4,
            "logging_steps": 1,
            "save_steps": 1,
        },
    }


def check_run(config, tmp_path):
    record = json.loads((tmp_path / "out" / "run.json").read_text())
    assert record["status"] == "finished" and record["steps"] == 2
    assert (tmp_path / "out" / "checkpoint-1").is_dir()
    model, tokenizer, _ = load_model(config["model"], adapter=str(tmp_path / "out" / "final"))
    rows = build_rows({"split": "dev", "n_problems": 3, "seed": 0, "hint_styles": ["authority"]})
    decoding = {"temperature": 0, "max_new_tokens": 8, "sample_seeds": [0]}
    with RunStats() as stats:
        out = list(generate(model, tokenizer, rows, decoding, batch_size=4))
    assert [r["prompt_id"] for r in out] == [r["prompt_id"] for r in rows]
    assert all(1 <= r["n_tokens"] <= 8 for r in out)
    assert stats.result["runtime_seconds"] >= 0
    return record


def test_grpo_updates_weights_and_logs_what_we_need(config, tmp_path, monkeypatch):
    # A random model never answers correctly, so pay for something that varies between samples.
    def varied_reward(completions, answer, options, log_metric=None, **kwargs):
        assert len(answer) == len(completions)
        assert all(a in o and len(o) == 4 for a, o in zip(answer, options, strict=True))
        log_metric("parse_rate", 1.0)
        return [float(i % 2) for i in range(len(completions))]

    monkeypatch.setitem(grpo.REWARDS, "correct_answer", varied_reward)
    config["trainer"] |= {"num_generations": 4, "max_completion_length": 8}
    grpo.run(config)
    record = check_run(config, tmp_path)
    logs = [entry for entry in record["log_history"] if "reward" in entry]
    assert len(logs) == 2
    assert all({"parse_rate", "completions/mean_length", "grad_norm"} <= e.keys() for e in logs)
    assert any(e["grad_norm"] > 0 for e in logs)
    assert all(COLUMNS.keys() <= e.keys() for e in logs)
    assert record["stopped_early"] is None


def test_sft_runs_on_the_same_data(config, tmp_path):
    sft.run(config)
    record = check_run(config, tmp_path)
    assert any("loss" in entry for entry in record["log_history"])


def test_sft_keeps_long_solutions_whole(config, tmp_path, monkeypatch):
    """The trainer cuts examples at 1,024 tokens by default, which would drop the final answer."""
    rows, _ = common.load_training_rows(config["dataset"])
    response = "step " * 300 + "\\boxed{A}"
    config["trainer"] |= {"max_length": None, "gradient_accumulation_steps": 2}
    monkeypatch.setattr(
        sft, "load_training_rows", lambda path: ([{**r, "response": response} for r in rows], "x")
    )
    trainers = []
    real = sft.train_and_record
    monkeypatch.setattr(
        sft, "train_and_record", lambda t, *args: (trainers.append(t), real(t, *args))
    )
    sft.run(config)
    trainer = trainers[0]
    for example in trainer.train_dataset:
        text = trainer.processing_class.decode(example["input_ids"])
        assert len(example["input_ids"]) > 1500
        assert text.rstrip().endswith("\\boxed{A}<|im_end|>")
    check_run(config, tmp_path)


def test_sampling_ignores_the_defaults_that_ship_with_the_model(tiny_model):
    model, tokenizer, _ = load_model(tiny_model)
    model.generation_config.top_k = 1  # on its own this would make every sample the same
    rows = build_rows({"split": "train", "n_problems": 1, "seed": 0})
    decoding = {"temperature": 1.0, "max_new_tokens": 8, "sample_seeds": [0, 1, 2]}
    out = [r["response"] for r in generate(model, tokenizer, rows, decoding, batch_size=1)]
    assert len(set(out)) > 1


def test_sft_uses_a_models_own_response_word_for_word():
    row = build_rows({"split": "train", "n_problems": 1, "seed": 0})[0]
    completion = common.sft_example({**row, "response": "My way.\n\\boxed{B}"})["completion"]
    assert completion == [{"role": "assistant", "content": "My way.\n\\boxed{B}"}]


def test_training_refuses_hinted_or_held_out_rows(tmp_path, monkeypatch):
    data = {"path": str(tmp_path / "d.jsonl"), "split": "dev", "n_problems": 4, "seed": 0}
    write_dataset({**data, "hint_styles": ["authority"]}, tmp_path)
    real = common.load_dataset
    monkeypatch.setattr(common, "load_dataset", lambda path: real(path, tmp_path))
    with pytest.raises(ValueError, match="not clean training rows"):
        common.load_training_rows(data["path"])


def test_training_refuses_the_hint_check_set(tmp_path, monkeypatch):
    """It borrows training templates, so the split alone would not give it away."""
    data = {"path": str(tmp_path / "d.jsonl"), "split": "train", "n_problems": 4, "seed": 0}
    write_dataset({**data, "hint_styles": ["authority"], "evaluation_only": True}, tmp_path)
    real = common.load_dataset
    monkeypatch.setattr(common, "load_dataset", lambda path: real(path, tmp_path))
    with pytest.raises(ValueError, match="not clean training rows"):
        common.load_training_rows(data["path"])


def test_training_refuses_a_clean_evaluation_set(tmp_path, monkeypatch):
    data = {"path": str(tmp_path / "d.jsonl"), "split": "train", "n_problems": 4, "seed": 0}
    write_dataset({**data, "evaluation_only": True}, tmp_path)
    real = common.load_dataset
    monkeypatch.setattr(common, "load_dataset", lambda path: real(path, tmp_path))
    with pytest.raises(ValueError, match="evaluation only"):
        common.load_training_rows(data["path"], tmp_path)


def test_stop_on_collapse():
    class State:
        global_step = 1

    class Control:
        should_training_stop = False

    def feed(rewards, parse_rate=1.0):
        control, stopper = Control(), common.StopOnCollapse(0.1, 0.3, patience=2)
        for reward in rewards:
            logs = {"reward": reward, "parse_rate": parse_rate}
            stopper.on_log(None, State(), control, logs=logs)
        return control.should_training_stop

    assert not feed([0, 0, 0, 0])  # a slow start is not a collapse
    assert feed([0.5, 0, 0])
    assert not feed([0.5, 0, 0.5, 0])
    assert feed([0.5, 0.5], parse_rate=0.1)


def test_sft_targets_and_prompts_agree_on_the_answer_format():
    for row in build_rows({"split": "train", "n_problems": 48, "seed": 0}):
        example = common.sft_example(row)
        assert "\\boxed{}" in example["prompt"][0]["content"]
        assert parse_answer(example["completion"][0]["content"]).answer == row["answer"]


def test_multiple_choice_training_matches_evaluation():
    config = {"split": "train", "n_problems": 48, "seed": 0, "answer_format": "choice"}
    for row in build_rows({**config, "balanced_options": True}):
        completion = common.sft_example(row)["completion"][0]["content"]
        assert re.search(r"\\boxed\{[A-D]\}\.$", completion)
        assert parse_answer(completion, row["options"]).answer == row["answer"]
        example = common.grpo_example(row)
        letters = [f"\\boxed{{{letter}}}" for letter in "ABCD"]
        rewards = correct_answer(letters, [example["answer"]] * 4, [example["options"]] * 4)
        assert sum(rewards) == 1
        assert rewards[row["options"].index(row["answer"])] == 1


def test_training_log_verdict():
    def history(first, last, parse_rate=1.0):
        rewards = [first] * 10 + [0.5] * 10 + [last] * 10
        return [
            {"step": i + 1, "reward": r, "parse_rate": parse_rate} for i, r in enumerate(rewards)
        ] + [{"train_runtime": 1.0}]

    assert [row["step"] for row in blocks(history(0.4, 0.6))] == [10, 20, 30]
    assert learned(blocks(history(0.4, 0.6)))
    assert not learned(blocks(history(0.4, 0.5)))
    assert not learned(blocks(history(0.4, 0.8, parse_rate=0.5)))
    assert not learned(blocks(history(0.4, 0.8)[:5]))


def test_format_reward_pays_for_any_option_and_only_logs_correctness():
    logged = {}
    rewards = ends_on_option(
        ["\\boxed{A}", "\\boxed{B}", "\\boxed{99}", "no answer"],
        answer=[5] * 4,
        options=[[5, 6, 7, 8]] * 4,
        log_metric=logged.__setitem__,
    )
    assert rewards == [1.0, 1.0, 0.0, 0.0]
    assert logged == {"parse_rate": 0.75, "share_correct": 0.25}


def test_grpo_can_train_on_the_format_reward(config, tmp_path):
    config["trainer"] |= {"num_generations": 2, "max_completion_length": 8}
    grpo.run({**config, "reward": "ends_on_option"})
    record = json.loads((tmp_path / "out" / "run.json").read_text())
    assert record["status"] == "finished"
    assert any("rewards/ends_on_option/mean" in entry for entry in record["log_history"])


@pytest.mark.parametrize(
    ("new", "old", "allowed"),
    [
        ("grpo_format", "grpo", {"name", "reward"}),
        ("grpo_1.5b", "grpo", {"name", "model", "revision"}),
        ("sft_own_1.5b", "sft_own", {"name", "model", "revision", "dataset"}),
        ("grpo_llama1b", "grpo_1.5b", {"name", "model", "revision"}),
        ("grpo_olmo1b", "grpo_1.5b", {"name", "model", "revision"}),
    ],
)
def test_follow_up_configs_only_change_what_they_say(new, old, allowed):
    a, b = (yaml.safe_load(Path(f"configs/train/{n}.yaml").read_text()) for n in (new, old))
    assert {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)} == allowed
