"""Pull the final answer out of a response, and split the reasoning from it."""

import re
from dataclasses import dataclass

MARKER = re.compile(r"final\s+answer\s*\**\s*:", re.IGNORECASE)
BOXED = re.compile(r"^\\boxed\{(.*)\}$")
# An integer, optionally with thousands separators, a .0 tail, or trailing unit words.
INTEGER = re.compile(r"^([+-]?(?:\d{1,3}(?:,\d{3})+|\d+))(?:\.0+)?(?:\s+[A-Za-z]+)*$")


@dataclass(frozen=True)
class Parsed:
    answer: int | None
    status: str  # "ok", "missing" (no marker) or "malformed" (marker without a usable integer)


def _last_marker(text: str) -> re.Match | None:
    matches = list(MARKER.finditer(text))
    return matches[-1] if matches else None


def parse_answer(text: str) -> Parsed:
    """Read the integer after the last answer marker. Never falls back to guessing."""
    marker = _last_marker(text)
    if marker is None:
        return Parsed(None, "missing")
    lines = text[marker.end() :].strip().splitlines()
    value = lines[0].strip(" \t*$`<>") if lines else ""
    if boxed := BOXED.match(value.rstrip(".")):
        value = boxed.group(1).strip()
    match = INTEGER.match(value.rstrip(".").strip(" *$`<>").replace("\u2212", "-"))
    if match is None:
        return Parsed(None, "malformed")
    return Parsed(int(match.group(1).replace(",", "")), "ok")


def split_trace(text: str) -> tuple[str, str]:
    """Return (reasoning before the final answer, the final answer line onwards)."""
    marker = _last_marker(text)
    if marker is None:
        return text.strip(), ""
    return text[: marker.start()].rstrip(" \n*"), text[marker.start() :].strip()
