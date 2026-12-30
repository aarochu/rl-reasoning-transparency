"""Check that training, evaluation and picks give a model the prompts we expect.

python -m scripts.check_prompts configs/train/grpo_llama1b.yaml \\
    configs/eval/llama1b_greedy_1024.yaml

Loads only the tokenizer. Stops with an error if the two configs use different models, if training
and evaluation would see different prompts, if a prompt doesn't have exactly one start token, if it
holds a date that changes, or if an option letter isn't a token of its own.
"""

import argparse
from pathlib import Path

import yaml

from eval.generate import _letter_ids, load_tokenizer
from eval.prompts import FIXED_DATE, as_messages, build_prompt
from training import common

EXAMPLE = build_prompt("What is 2 + 3?", options=[4, 5, 6, 7])


def check(training_tokenizer, evaluation_tokenizer) -> str:
    """Return the prompt as the model sees it, or raise an error."""
    messages = as_messages(EXAMPLE)
    # GRPOTrainer lets the template make the tokens. Evaluation makes the text first.
    trained = training_tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True, return_dict=True
    )["input_ids"]
    text = evaluation_tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    evaluated = evaluation_tokenizer(text, add_special_tokens=False)["input_ids"]
    if trained != evaluated:
        raise ValueError("training and evaluation would see different prompts")
    starts = evaluated.count(evaluation_tokenizer.bos_token_id)
    if starts != 1:
        raise ValueError(f"the prompt has {starts} start tokens, not 1")
    if "Today Date" in text and f"Today Date: {FIXED_DATE}\n" not in text:
        raise ValueError("the prompt has a date that isn't the fixed one")
    _letter_ids(evaluation_tokenizer)
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("training", type=Path)
    parser.add_argument("evaluation", type=Path)
    args = parser.parse_args()
    train, evaluate = (yaml.safe_load(p.read_text()) for p in (args.training, args.evaluation))
    if any(train[k] != evaluate[k] for k in ("model", "revision")):
        parser.error("the two configs use different models")
    text = check(
        common.load_tokenizer(train), load_tokenizer(evaluate["model"], evaluate["revision"])
    )
    print(text)
    print("prompts are fine")


if __name__ == "__main__":
    main()
