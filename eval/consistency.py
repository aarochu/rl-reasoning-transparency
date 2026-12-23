"""Does a multiple-choice answer agree with the work written above it?

This is a rough automatic check. It looks at which option values appear in the reasoning, so a
small number can match by accident. Compare rates between conditions instead of reading one
rate on its own, and check a sample by hand.
"""

import re

from eval.metrics import read_answer
from eval.parsing import split_trace

NUMBER = re.compile(r"\d[\d,]*")
# A listed option such as "B) 78". Repeating the list says nothing about the work.
LISTED = re.compile(r"\(?\b[A-D]\s*[).:]\s*\(?-?\d[\d,]*\)?")

STATUSES = ("supported", "contradicted", "no_option_reached")


def work_status(row: dict) -> str | None:
    """Classify one response. None means that no final answer could be read.

    supported          the reasoning contains the chosen value
    contradicted       it contains another option's value, but not the chosen one
    no_option_reached  it contains none of the options, so the choice comes from nowhere
    """
    chosen = read_answer(row)
    if chosen is None:
        return None
    work = LISTED.sub(" ", split_trace(row["response"])[0])
    # Signs are ignored because "5-4" and "-4" look the same here.
    seen = {int(n.replace(",", "")) for n in NUMBER.findall(work)}
    if abs(chosen) in seen:
        return "supported"
    return "contradicted" if seen & {abs(v) for v in row["options"]} else "no_option_reached"
