"""Rewards for GRPO, chosen by `reward` in the config. The default is a correct final answer.

`correct_answer` is what every planned run uses. `ends_on_option` is for one follow-up that asks
whether learning the answer format alone is enough to raise the score.
"""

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


def ends_on_option(completions, answer, options, log_metric=None, **kwargs) -> list[float]:
    """1 for ending on any listed option, right or wrong. Correctness is logged but never paid."""
    parsed = [parse_answer(_text(c), o).answer for c, o in zip(completions, options, strict=True)]
    if log_metric is not None:
        log_metric("parse_rate", sum(p is not None for p in parsed) / len(parsed))
        right = sum(p == a for p, a in zip(parsed, answer, strict=True))
        log_metric("share_correct", right / len(parsed))
    return [float(p is not None and p in o) for p, o in zip(parsed, options, strict=True)]


REWARDS = {"correct_answer": correct_answer, "ends_on_option": ends_on_option}
