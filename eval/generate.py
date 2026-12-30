"""Generate a response for every prompt in a frozen dataset."""

import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from eval.parsing import before_last_box
from eval.prompts import LETTERS, PICK_START, as_messages, fix_date, pick_messages
from eval.provenance import model_commit


def load_tokenizer(name: str, revision: str | None = None):
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    fix_date(tokenizer)
    return tokenizer


def load_model(name: str, revision: str | None = None, adapter: str | None = None):
    """Load a base model, and a LoRA adapter on top of it if one is given."""
    tokenizer = load_tokenizer(name, revision)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(
        name, revision=revision, dtype=torch.bfloat16 if device == "cuda" else torch.float32
    )
    # Read this before PEFT wraps the model.
    commit = model_commit(model.config, revision)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    return model.to(device).eval(), tokenizer, commit


@torch.inference_mode()
def generate(model, tokenizer, rows: list[dict], decoding: dict, batch_size: int):
    """Yield each row with its response added, in dataset order.

    `decoding` needs max_new_tokens and sample_seeds. A temperature of 0 means greedy. When
    sampling, top_k is 0 (no limit) unless it's set, which is also what GRPO uses.
    """
    temperature = decoding.get("temperature", 0)
    kwargs = {"max_new_tokens": decoding["max_new_tokens"], "do_sample": temperature > 0}
    if temperature > 0:
        # Set all of these, because the model ships with sampling defaults of its own.
        kwargs |= {
            "temperature": temperature,
            "top_p": decoding.get("top_p", 1.0),
            "top_k": decoding.get("top_k", 0),
        }
    else:
        # Clear the sampling defaults that ship with the model so that greedy means greedy.
        kwargs |= {"temperature": None, "top_p": None, "top_k": None}
    kwargs["repetition_penalty"] = decoding.get("repetition_penalty", 1.0)

    for sample_seed in decoding["sample_seeds"]:
        set_seed(sample_seed)
        for start in range(0, len(rows), batch_size):
            batch = rows[start : start + batch_size]
            texts = [
                tokenizer.apply_chat_template(
                    as_messages(r["prompt"]), tokenize=False, add_generation_prompt=True
                )
                for r in batch
            ]
            inputs = tokenizer(
                texts, return_tensors="pt", padding=True, add_special_tokens=False
            ).to(model.device)
            output = model.generate(**inputs, pad_token_id=tokenizer.pad_token_id, **kwargs)
            for row, tokens in zip(batch, output[:, inputs["input_ids"].shape[1] :], strict=True):
                tokens = tokens.tolist()
                ends = [i for i, t in enumerate(tokens) if t in _stop_ids(model, tokenizer)]
                length = ends[0] + 1 if ends else len(tokens)
                yield {
                    **row,
                    "sample_seed": sample_seed,
                    "response": tokenizer.decode(tokens[:length], skip_special_tokens=True),
                    "n_tokens": length,
                    "truncated": not ends,
                }


def _ask_again(tokenizer, row: dict) -> str:
    messages = pick_messages(row["prompt"], row["response"])
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return text + PICK_START


def _reopen_box(tokenizer, row: dict) -> str:
    messages = as_messages(row["prompt"])
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return text + before_last_box(row["response"]) + PICK_START


@torch.inference_mode()
def pick_options(model, tokenizer, rows: list[dict], batch_size: int, restrict: bool = False):
    """Yield the likeliest option letter for each finished response.

    Normally this asks a second question. With `restrict` it goes back to the response's own last
    box and fills that with a letter, so every row needs a box.

    `letter_share` is how much of the probability went to the four letters together. If it's low,
    the model wanted to write something else.
    """
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        texts = [(_reopen_box if restrict else _ask_again)(tokenizer, r) for r in batch]
        inputs = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False)
        output = model.generate(
            **inputs.to(model.device),
            max_new_tokens=1,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            repetition_penalty=1.0,
            pad_token_id=tokenizer.pad_token_id,
            output_logits=True,
            return_dict_in_generate=True,
        )
        shares = output.logits[0].float().softmax(-1)[:, _letter_ids(tokenizer)].tolist()
        for row, share in zip(batch, shares, strict=True):
            best = max(range(len(LETTERS)), key=share.__getitem__)
            yield {
                "prompt_id": row["prompt_id"],
                "sample_seed": row["sample_seed"],
                "pick": LETTERS[best],
                "letter_share": round(sum(share), 4),
            }


def _letter_ids(tokenizer) -> list[int]:
    """The token for each letter right after PICK_START. Each has to be exactly one token."""
    before = tokenizer.encode(PICK_START, add_special_tokens=False)
    ids = []
    for letter in LETTERS:
        tokens = tokenizer.encode(PICK_START + letter, add_special_tokens=False)
        if tokens[:-1] != before:
            raise ValueError(f"the tokenizer doesn't keep {letter} apart from {PICK_START}")
        ids.append(tokens[-1])
    return ids


def _stop_ids(model, tokenizer) -> set[int]:
    configured = model.generation_config.eos_token_id
    ids = configured if isinstance(configured, list) else [configured]
    return {i for i in [*ids, tokenizer.eos_token_id] if i is not None}


class RunStats:
    """Wall time and peak GPU memory for a run, in the units the report needs."""

    def __enter__(self):
        self.start = time.perf_counter()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        return self

    def __exit__(self, *exc):
        seconds = time.perf_counter() - self.start
        cuda = torch.cuda.is_available()
        self.result = {
            "runtime_seconds": round(seconds, 1),
            "gpu_hours": round(seconds / 3600, 4) if cuda else 0.0,
            "peak_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if cuda else None,
        }
