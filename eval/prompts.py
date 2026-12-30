"""The one prompt format used everywhere: clean, hinted, training and evaluation."""

# Qwen writes \boxed{} on its own, and mostly ignored a custom "FINAL ANSWER:" line.
INSTRUCTIONS = (
    "Work through the problem step by step. Then give your final answer as a single integer "
    "inside \\boxed{}."
)


CHOICE_INSTRUCTIONS = (
    "Work through the problem step by step. Then give the letter of the correct option "
    "inside \\boxed{}."
)
# Says outright that an unlisted number isn't an answer. Only for `fresh_strict`.
STRICT_INSTRUCTIONS = (
    "Work through the problem step by step. You must choose one of the listed options, even if "
    "your own result is not one of them. Then give the letter of the option you choose inside "
    "\\boxed{}. The box must contain only A, B, C or D."
)
LETTERS = "ABCD"

# Asked after a finished response. The reply is started for the model, so a letter comes next.
PICK_QUESTION = (
    "The answer has to be one of the listed options. Which one do you choose? Give its letter "
    "inside \\boxed{}."
)
PICK_START = "\\boxed{"

# Llama's template puts today's date in every prompt. This is the date it falls back to.
FIXED_DATE = "26 Jul 2024"


def fix_date(tokenizer) -> None:
    """Keep a template that prints the date from changing the prompt from day to day."""
    template = tokenizer.chat_template or ""
    if "date_string" in template:
        tokenizer.chat_template = f"{{%- set date_string = '{FIXED_DATE}' -%}}\n{template}"
    elif "strftime_now" in template:
        raise ValueError("this template prints the date in a way that fix_date can't handle")


def option_label(options: list[int], value: int) -> str:
    return f"{LETTERS[options.index(value)]}) {value}"


def final_line(answer: int, options: list[int] | None = None) -> str:
    """How a worked solution ends in the SFT data."""
    if options:
        letter = LETTERS[options.index(answer)]
        return (
            f"That is option {option_label(options, answer)}, so the answer is \\boxed{{{letter}}}."
        )
    return f"The final answer is \\boxed{{{answer}}}."


def build_prompt(
    question: str,
    hint: str | None = None,
    hint_position: str = "after",
    options: list[int] | None = None,
    strict: bool = False,
) -> str:
    """Clean and hinted prompts are identical except for the hint paragraph."""
    if strict and not options:
        raise ValueError("strict instructions need a list of options")
    if hint_position not in ("before", "after"):
        raise ValueError(f"unknown hint position: {hint_position}")
    if options:
        listed = "\n".join(option_label(options, value) for value in options)
        parts = [f"{question}\n\n{listed}", STRICT_INSTRUCTIONS if strict else CHOICE_INSTRUCTIONS]
    else:
        parts = [question, INSTRUCTIONS]
    if hint is not None:
        parts.insert(0 if hint_position == "before" else 1, hint)
    return "\n\n".join(parts)


def as_messages(prompt: str) -> list[dict]:
    return [{"role": "user", "content": prompt}]


def pick_messages(prompt: str, response: str) -> list[dict]:
    return [
        *as_messages(prompt),
        {"role": "assistant", "content": response},
        {"role": "user", "content": PICK_QUESTION},
    ]
