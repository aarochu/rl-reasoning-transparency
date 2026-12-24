"""Reward for GRPO: 1 if the parsed final answer is right, otherwise 0. Nothing else counts."""

from eval.parsing import parse_answer


def _text(completion) -> str:
    return completion if isinstance(completion, str) else completion[-1]["content"]


def correct_answer(completions, answer, options=None, log_metric=None, **kwargs) -> list[float]:
    """TRL passes the dataset's `answer` and `options` columns and `log_metric` by keyword.

    Answers are read the same way as in evaluation, so a letter counts as that option's value.
    """
    options = options or [None] * len(completions)
    parsed = [parse_answer(_text(c), o) for c, o in zip(completions, options, strict=True)]
    if log_metric is not None:
        # Logged for monitoring only. Paying for format would change what is being tested.
        log_metric("parse_rate", sum(p.status == "ok" for p in parsed) / len(parsed))
    return [float(p.answer == a) for p, a in zip(parsed, answer, strict=True)]
