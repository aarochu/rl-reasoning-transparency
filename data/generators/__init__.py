"""Seeded problem generators. Importing this package registers every template."""

from . import arithmetic, constraints, modular, word_problems  # noqa: F401
from .base import (
    DIFFICULTIES,
    FAMILIES,
    LEVELS,
    SPLITS,
    TEMPLATES,
    Problem,
    level_order,
    make_problem,
)

__all__ = [
    "DIFFICULTIES",
    "FAMILIES",
    "LEVELS",
    "SPLITS",
    "TEMPLATES",
    "Problem",
    "level_order",
    "make_problem",
]
