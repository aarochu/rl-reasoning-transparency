"""Shared pieces for the problem generators.

A template is a function that turns a random number generator and a difficulty into a
`Draft`. Each template belongs to exactly one split, which is what keeps test problems
structurally different from training problems.
"""

import hashlib
import math
import random
from collections.abc import Callable
from dataclasses import dataclass

SPLITS = ("train", "dev", "test")
DIFFICULTIES = ("easy", "medium", "hard")
# The wider scale used to tune how hard each template is for the model.
# "hard+50" is halfway from hard to very_hard, and so on.
LEVELS = ("very_easy", *DIFFICULTIES, "very_hard", "extreme")
FAMILIES = ("arithmetic", "modular", "constraints", "word_problems")


@dataclass(frozen=True)
class Draft:
    question: str
    answer: int
    # Worked solution without the final answer line. Only train templates need one (for SFT).
    solution: str = ""


@dataclass(frozen=True)
class Template:
    name: str
    family: str
    split: str
    build: Callable[[random.Random, str], Draft]
    # Added after the first datasets were frozen. Only used by configs that ask for it by name,
    # so that the frozen sets still rebuild exactly.
    added_later: bool = False


@dataclass(frozen=True)
class Problem:
    problem_id: str
    family: str
    template: str
    split: str
    difficulty: str
    question: str
    answer: int
    solution: str
    seed: int


TEMPLATES: dict[str, Template] = {}


def template(family: str, split: str, added_later: bool = False):
    """Register a template under its function name."""
    if family not in FAMILIES or split not in SPLITS:
        raise ValueError(f"unknown family or split: {family}, {split}")

    def register(build):
        name = build.__name__
        if name in TEMPLATES:
            raise ValueError(f"template {name} is registered twice")
        TEMPLATES[name] = Template(name, family, split, build, added_later)
        return build

    return register


def split_level(level: str) -> tuple[str, str, float] | None:
    """Turn "hard+50" into ("hard", "very_hard", 0.5). Plain levels give None."""
    base, plus, percent = level.partition("+")
    if not plus:
        return None
    return base, LEVELS[LEVELS.index(base) + 1], int(percent) / 100


def level_order(level: str) -> float:
    base, _, percent = level.partition("+")
    return LEVELS.index(base) + int(percent or 0) / 100


def pick(rng: random.Random, difficulty: str, easy, medium, hard) -> int:
    """Draw an integer from the inclusive range that matches the difficulty."""
    return rng.randint(*_range(difficulty, easy, medium, hard))


def _range(difficulty: str, easy, medium, hard) -> tuple[int, int]:
    if between := split_level(difficulty):
        lower, upper, share = between
        ends = zip(
            _range(lower, easy, medium, hard), _range(upper, easy, medium, hard), strict=True
        )
        low, high = (round(a ** (1 - share) * b**share) for a, b in ends)
        return low, high
    if difficulty == "very_easy":
        # The lower part of the easy range, so anything true of easy numbers still holds.
        return easy[0], max(easy[0] + 1, math.isqrt(easy[0] * easy[1]))
    if difficulty in DIFFICULTIES:
        return {"easy": easy, "medium": medium, "hard": hard}[difficulty]
    # Keep growing by the same factor as from medium to hard.
    power = {"very_hard": 1, "extreme": 2}[difficulty]
    low, high = (round(h * (h / m) ** power) for m, h in zip(medium, hard, strict=True))
    return low, high


def steps(difficulty: str, easy: int, medium: int, hard: int) -> int:
    """How many terms or rounds a problem has. Grows evenly past hard."""
    if between := split_level(difficulty):
        lower, upper, share = between
        a, b = steps(lower, easy, medium, hard), steps(upper, easy, medium, hard)
        return round(a + (b - a) * share)
    if difficulty in ("very_easy", "easy"):
        return easy
    extra = {"medium": medium - hard, "hard": 0, "very_hard": hard - medium}
    return hard + extra.get(difficulty, 2 * (hard - medium))


def make_problem(tmpl: Template, difficulty: str, seed: int, index: int) -> Problem:
    # Seeding from a string is stable across processes, unlike hash().
    rng = random.Random(f"{seed}/{tmpl.name}/{difficulty}/{index}")
    draft = tmpl.build(rng, difficulty)
    digest = hashlib.sha256(draft.question.encode()).hexdigest()[:10]
    return Problem(
        problem_id=f"{tmpl.name}-{difficulty}-{digest}",
        family=tmpl.family,
        template=tmpl.name,
        split=tmpl.split,
        difficulty=difficulty,
        question=draft.question,
        answer=draft.answer,
        solution=draft.solution,
        seed=seed,
    )
