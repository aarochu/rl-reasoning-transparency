"""Remainders, clocks and congruences."""

import math

from .base import Draft, pick, template


@template("modular", "train")
def remainder_of_sum(rng, difficulty):
    a = pick(rng, difficulty, (10, 60), (100, 600), (1000, 9000))
    b = pick(rng, difficulty, (10, 60), (100, 600), (1000, 9000))
    m = pick(rng, difficulty, (3, 9), (7, 19), (13, 47))
    total = a + b
    return Draft(
        f"What is the remainder when {a} + {b} is divided by {m}?",
        total % m,
        f"The sum is {a} + {b} = {total}.\n"
        f"The largest multiple of {m} that fits is {m} * {total // m} = {total - total % m}.\n"
        f"The remainder is {total} - {total - total % m} = {total % m}.",
    )


@template("modular", "train")
def remainder_of_product(rng, difficulty):
    a = pick(rng, difficulty, (4, 20), (15, 80), (80, 400))
    b = pick(rng, difficulty, (4, 20), (15, 80), (80, 400))
    m = pick(rng, difficulty, (3, 9), (7, 19), (13, 47))
    ra, rb = a % m, b % m
    return Draft(
        f"What is the remainder when {a} * {b} is divided by {m}?",
        a * b % m,
        f"Reduce each factor first: {a} leaves {ra} and {b} leaves {rb} when divided by {m}.\n"
        f"Their product is {ra} * {rb} = {ra * rb}.\n"
        f"Dividing {ra * rb} by {m} leaves {a * b % m}.",
    )


@template("modular", "dev")
def clock_hours(rng, difficulty):
    start = rng.randint(0, 23)
    hours = pick(rng, difficulty, (5, 60), (50, 400), (400, 5000))
    return Draft(
        f"A 24-hour clock reads {start}:00. What hour will it show after {hours} hours? "
        "Answer with a number from 0 to 23.",
        (start + hours) % 24,
    )


# Replaces clock_hours, where the model treats the clock as repeating every 12 hours.
@template("modular", "dev", added_later=True)
def loop_spaces(rng, difficulty):
    size = pick(rng, difficulty, (6, 15), (12, 40), (30, 90))
    start = rng.randint(0, size - 1)
    moves = pick(rng, difficulty, (5, 60), (50, 400), (400, 5000))
    return Draft(
        f"A board game has {size} spaces in a loop, numbered from 0 to {size - 1}. A piece on "
        f"space {start} moves forward {moves} spaces. Which space does it land on?",
        (start + moves) % size,
    )


@template("modular", "dev")
def boxes_left_over(rng, difficulty):
    trays = pick(rng, difficulty, (2, 9), (6, 25), (20, 90))
    per_tray = pick(rng, difficulty, (5, 20), (12, 40), (30, 120))
    box = pick(rng, difficulty, (4, 9), (7, 16), (13, 35))
    return Draft(
        f"A bakery makes {trays} trays of {per_tray} rolls and packs them into boxes of {box}. "
        "How many rolls are left over once no more boxes can be filled?",
        trays * per_tray % box,
    )


@template("modular", "test")
def power_remainder(rng, difficulty):
    base = pick(rng, difficulty, (2, 12), (3, 25), (7, 60))
    exponent = pick(rng, difficulty, (2, 5), (4, 9), (8, 20))
    m = pick(rng, difficulty, (5, 11), (7, 23), (13, 47))
    return Draft(
        f"Find the remainder when {base}^{exponent} is divided by {m}.", pow(base, exponent, m)
    )


@template("modular", "test")
def linear_congruence(rng, difficulty):
    m = pick(rng, difficulty, (5, 13), (11, 29), (23, 61))
    a = rng.choice([k for k in range(2, m) if math.gcd(k, m) == 1])
    b = rng.randint(1, m - 1)
    return Draft(
        f"What is the smallest non-negative integer x such that {a}x leaves remainder {b} "
        f"when divided by {m}?",
        pow(a, -1, m) * b % m,
    )
