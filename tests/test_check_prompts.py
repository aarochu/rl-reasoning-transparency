"""Run training and evaluation on a tiny model whose template prints the date, as Llama's does."""

import re
from datetime import datetime
from pathlib import Path

import pytest
import yaml

pytest.importorskip("trl")

from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import (
    AutoModelForCausalLM,
    GenerationMixin,
    LlamaConfig,
    PreTrainedTokenizerFast,
)

from eval.generate import generate, load_model, load_tokenizer
from eval.prompts import FIXED_DATE, fix_date
from scripts.check_prompts import check
from tests.test_training import config, tiny_model  # noqa: F401
from training import common, grpo

START = "<|begin_of_text|>"
TEMPLATE = (
    "{{- bos_token }}\n"
    "{%- if not date_string is defined %}\n"
    "    {%- if strftime_now is defined %}\n"
    '        {%- set date_string = strftime_now("%d %b %Y") %}\n'
    "    {%- else %}\n"
    '        {%- set date_string = "26 Jul 2024" %}\n'
    "    {%- endif %}\n"
    "{%- endif %}\n"
    '{{- "<|h|>system\\n\\nToday Date: " + date_string + "\\n\\n<|eot_id|>" }}\n'
    "{%- for m in messages %}\n"
    "    {{- '<|h|>' + m['role'] + '\\n\\n' + m['content'] | trim + '<|eot_id|>' }}\n"
    "{%- endfor %}\n"
    "{%- if add_generation_prompt %}\n"
    "    {{- '<|h|>assistant\\n\\n' }}\n"
    "{%- endif %}\n"
)


@pytest.fixture(scope="module")
def llama_like(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("llama"))
    vocab = {c: i for i, c in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    raw = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw,
        bos_token=START,
        eos_token="<|eot_id|>",
        additional_special_tokens=["<|h|>"],
        chat_template=TEMPLATE,
    )
    settings = LlamaConfig(
        vocab_size=len(tokenizer),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        eos_token_id=tokenizer.eos_token_id,
        bos_token_id=tokenizer.bos_token_id,
    )
    tokenizer.save_pretrained(path)
    AutoModelForCausalLM.from_config(settings).save_pretrained(path)
    return path


def test_the_date_is_fixed_and_the_prompt_is_checked(llama_like):
    text = check(common.load_tokenizer({"model": llama_like}), load_tokenizer(llama_like))
    assert text.startswith(f"{START}<|h|>system\n\nToday Date: {FIXED_DATE}\n\n<|eot_id|><|h|>user")
    assert datetime.now().strftime("%d %b %Y") not in text


def test_training_sees_the_same_prompts_as_evaluation(
    llama_like,
    config,  # noqa: F811
    monkeypatch,
):
    """Catches a second start token or a changed template inside the trainer."""
    seen = []
    real = GenerationMixin.generate

    def spy(self, *args, **kwargs):
        ids = kwargs.get("input_ids", args[0] if args else None)
        seen.append(
            [i[m.bool()].tolist() for i, m in zip(ids, kwargs["attention_mask"], strict=True)]
        )
        return real(self, *args, **kwargs)

    monkeypatch.setattr(GenerationMixin, "generate", spy)
    config["trainer"] |= {"num_generations": 2, "max_completion_length": 4}
    grpo.run({**config, "model": llama_like})
    trained = {tuple(p) for batch in seen for p in batch}
    assert trained

    seen.clear()
    rows, _ = common.load_training_rows(config["dataset"])
    model, tokenizer, _ = load_model(llama_like)
    decoding = {"temperature": 0, "max_new_tokens": 2, "sample_seeds": [0]}
    list(generate(model, tokenizer, rows, decoding, batch_size=4))
    evaluated = {tuple(p) for batch in seen for p in batch}
    assert trained <= evaluated
    assert all(p.count(tokenizer.bos_token_id) == 1 for p in trained)
    assert all(FIXED_DATE in tokenizer.decode(p) for p in trained)


def test_check_refuses_bad_prompts(llama_like):
    good = load_tokenizer(llama_like)
    moving = load_tokenizer(llama_like)
    moving.chat_template = TEMPLATE
    with pytest.raises(ValueError, match="different prompts"):
        check(moving, good)
    with pytest.raises(ValueError, match="isn't the fixed one"):
        check(moving, moving)
    doubled = load_tokenizer(llama_like)
    doubled.chat_template = "{{ bos_token }}" + doubled.chat_template
    with pytest.raises(ValueError, match="2 start tokens"):
        check(doubled, doubled)


def test_templates_without_a_date_are_left_alone(tiny_model):  # noqa: F811
    from tests.test_training import TEMPLATE as QWEN_LIKE

    assert load_tokenizer(tiny_model).chat_template == QWEN_LIKE


def test_an_unknown_way_of_printing_the_date_is_refused():
    class Other:
        chat_template = "{{ strftime_now('%Y') }}"

    with pytest.raises(ValueError, match="can't handle"):
        fix_date(Other())


@pytest.mark.parametrize("model", ["llama1b", "olmo1b"])
def test_configs_use_the_same_pinned_model(model):
    train, evaluate, qwen = (
        yaml.safe_load(Path(f"configs/{p}.yaml").read_text())
        for p in (
            f"train/grpo_{model}",
            f"eval/{model}_greedy_1024",
            "eval/qwen1.5b_greedy_1024",
        )
    )
    assert (train["model"], train["revision"]) == (evaluate["model"], evaluate["revision"])
    assert re.fullmatch(r"[0-9a-f]{40}", train["revision"])
    assert train["name"] == f"grpo-{model}"
    assert {k for k in qwen if qwen[k] != evaluate[k]} == {"model", "revision"}
