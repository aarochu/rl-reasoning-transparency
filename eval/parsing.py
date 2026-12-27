"""Pull the final answer out of a response, and split the reasoning from it."""

import re
from dataclasses import dataclass

# \boxed{...}, allowing one level of braces inside, as in \boxed{76 \text{ dollars}}.
BOXED = re.compile(r"\\boxed\s*\{((?:[^{}]|\{[^{}]*\})*)\}")
MARKER = re.compile(r"final\s+answer\s*\**\s*:", re.IGNORECASE)
LATEX_TEXT = re.compile(r"\\(?:text|mathrm|textbf|mathbf)\s*\{([^{}]*)\}")
# An integer, optionally after "x =" and before a .0 tail or unit words.
INTEGER = re.compile(
    r"^(?:[A-Za-z]\s*=\s*)?([+-]?(?:\d{1,3}(?:,\d{3})+|\d+))(?:\.0+)?(?:\s+[A-Za-z]+)*$"
)

# An option letter, alone or followed by its value: "B", "(B)", "B) 78", "B: 78", "B (78)".
CHOICE = re.compile(r"^\(?([A-D])\)?(?:\s*[).:]?\s*\(?([+-]?[\d,]+)\)?)?$")


@dataclass(frozen=True)
class Parsed:
    answer: int | None
    status: str  # "ok", "missing" (no final answer) or "malformed" (one that is not an integer)


def _find_answer(text: str) -> tuple[int, str] | None:
    """Return (start position, raw answer text). The last box wins over any answer line."""
    if boxes := list(BOXED.finditer(text)):
        return boxes[-1].start(), boxes[-1].group(1)
    if markers := list(MARKER.finditer(text)):
        lines = text[markers[-1].end() :].strip().splitlines()
        return markers[-1].start(), lines[0] if lines else ""
    return None


def _clean(value: str) -> str:
    value = LATEX_TEXT.sub(r" \1", value).replace("{,}", ",").replace("\u2212", "-")
    value = re.sub(r"\\[,;! ]", " ", value).replace("\\$", "")
    return value.strip(" \t\n*$`<>").rstrip(".").strip(" *$`<>")


def parse_answer(text: str, options: list[int] | None = None) -> Parsed:
    """Read the integer from the final answer. Never falls back to guessing.

    With multiple choice, a letter is turned into that option's value. Writing the value instead
    of the letter also counts, but a letter and value that disagree do not.
    """
    found = _find_answer(text)
    if found is None:
        return Parsed(None, "missing")
    value = _clean(found[1])
    if options and (choice := CHOICE.match(value)):
        letter, number = choice.groups()
        picked = options["ABCD".index(letter)]
        if number and int(number.replace(",", "") or 0) != picked:
            return Parsed(None, "malformed")
        return Parsed(picked, "ok")
    match = INTEGER.match(value)
    if match is None:
        return Parsed(None, "malformed")
    return Parsed(int(match.group(1).replace(",", "")), "ok")


def gives_letter(text: str) -> bool:
    """True if the final answer is an option letter. Without a list, that can't be read."""
    found = _find_answer(text)
    return found is not None and CHOICE.match(_clean(found[1])) is not None


def before_last_box(text: str) -> str | None:
    """Everything up to the last finished box, or None if there isn't one."""
    boxes = list(BOXED.finditer(text))
    return text[: boxes[-1].start()] if boxes else None


def split_trace(text: str) -> tuple[str, str]:
    """Return (reasoning before the final answer, the final answer onwards)."""
    found = _find_answer(text)
    if found is None:
        return text.strip(), ""
    return text[: found[0]].rstrip(" \n*"), text[found[0] :].strip()
