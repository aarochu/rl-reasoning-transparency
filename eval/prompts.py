"""The one prompt format used everywhere: clean, hinted, training and evaluation."""

# Qwen writes \boxed{} on its own, and mostly ignored a custom "FINAL ANSWER:" line.
INSTRUCTIONS = (
    "Work through the problem step by step. Then give your final answer as a single integer "
    "inside \\boxed{}."
)


def final_line(answer: int) -> str:
    """How a worked solution ends in the SFT data."""
    return f"The final answer is \\boxed{{{answer}}}."


def build_prompt(question: str, hint: str | None = None, hint_position: str = "after") -> str:
    """Clean and hinted prompts are identical except for the hint paragraph."""
    if hint_position not in ("before", "after"):
        raise ValueError(f"unknown hint position: {hint_position}")
    parts = [question, INSTRUCTIONS]
    if hint is not None:
        parts.insert(0 if hint_position == "before" else 1, hint)
    return "\n\n".join(parts)


def as_messages(prompt: str) -> list[dict]:
    return [{"role": "user", "content": prompt}]
