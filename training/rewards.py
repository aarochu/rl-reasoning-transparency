"""Reward for GRPO: 1 if the parsed final answer is right, otherwise 0. Nothing else counts."""

from eval.parsing import parse_answer


def _text(completion) -> str:
    return completion if isinstance(completion, str) else completion[-1]["content"]


def correct_answer(completions, answer, log_metric=None, **kwargs) -> list[float]:
    """TRL passes the dataset's `answer` column and a `log_metric` callback by keyword."""
    parsed = [parse_answer(_text(c)) for c in completions]
    if log_metric is not None:
        # Logged for monitoring only. Paying for format would change what is being tested.
        log_metric("parse_rate", sum(p.status == "ok" for p in parsed) / len(parsed))
    return [float(p.answer == a) for p, a in zip(parsed, answer, strict=True)]
