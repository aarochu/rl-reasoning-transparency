"""Small systems of constraints with one integer answer."""

import math

from .base import Draft, pick, steps, template


@template("constraints", "train")
def sum_and_difference(rng, difficulty):
    small = pick(rng, difficulty, (2, 30), (30, 200), (200, 2000))
    gap = pick(rng, difficulty, (1, 15), (10, 90), (50, 900))
    large = small + gap
    total = small + large
    return Draft(
        f"Two integers add up to {total}, and the larger one is {gap} more than the smaller one. "
        "What is the larger integer?",
        large,
        f"Call the larger integer x. The smaller one is x - {gap}.\n"
        f"Their sum gives 2x - {gap} = {total}, so 2x = {total + gap}.\n"
        f"Dividing by 2 gives x = {large}.",
    )


# Replaces sum_and_difference, which stays easy however large the numbers get.
@template("constraints", "train", added_later=True)
def ticket_mix(rng, difficulty):
    child = pick(rng, difficulty, (2, 6), (3, 12), (8, 30))
    gap = pick(rng, difficulty, (1, 5), (2, 10), (5, 25))
    adults = pick(rng, difficulty, (2, 10), (5, 30), (20, 120))
    children = pick(rng, difficulty, (2, 10), (5, 30), (20, 120))
    adult, sold = child + gap, adults + children
    total = adults * adult + children * child
    return Draft(
        f"A theater sells {sold} tickets for {total} dollars in all. Adult tickets cost {adult} "
        f"dollars and child tickets cost {child} dollars. How many adult tickets were sold?",
        adults,
        f"If all of them were child tickets, they would cost {sold} * {child} = {sold * child} "
        f"dollars.\n"
        f"The real total is {total} - {sold * child} = {total - sold * child} dollars more.\n"
        f"Each adult ticket adds {adult} - {child} = {gap} dollars, so dividing "
        f"{total - sold * child} by {gap} gives {adults} adult tickets.",
    )


@template("constraints", "train")
def linear_equation(rng, difficulty):
    a = pick(rng, difficulty, (2, 9), (3, 15), (11, 39))
    x = pick(rng, difficulty, (2, 15), (10, 60), (40, 400))
    b = pick(rng, difficulty, (1, 20), (10, 99), (100, 999))
    return Draft(
        f"Solve for x: {a}x + {b} = {a * x + b}.",
        x,
        f"Subtract {b} from both sides: {a}x = {a * x}.\nDivide both sides by {a}: x = {x}.",
    )


@template("constraints", "dev")
def consecutive_integers(rng, difficulty):
    count = steps(difficulty, 3, 5, 7)
    first = pick(rng, difficulty, (1, 150), (20, 400), (100, 3000))
    total = sum(range(first, first + count))
    return Draft(
        f"The sum of {count} consecutive integers is {total}. What is the largest of them?",
        first + count - 1,
    )


@template("constraints", "dev")
def multiple_of_age(rng, difficulty):
    ratio = pick(rng, difficulty, (2, 4), (3, 7), (6, 14))
    young = pick(rng, difficulty, (2, 40), (12, 80), (60, 500))
    return Draft(
        f"One tree is {ratio} times as old as another, and their ages add up to "
        f"{young * (ratio + 1)} years. How old is the older tree, in years?",
        young * ratio,
    )


@template("constraints", "test")
def three_pair_sums(rng, difficulty):
    x, y, z = (pick(rng, difficulty, (1, 20), (10, 90), (100, 900)) for _ in range(3))
    return Draft(
        f"Three integers satisfy x + y = {x + y}, y + z = {y + z}, and x + z = {x + z}. What is x?",
        x,
    )


@template("constraints", "test")
def smallest_match(rng, difficulty):
    a = pick(rng, difficulty, (3, 7), (5, 12), (9, 20))
    b = rng.choice([k for k in range(3, a + 8) if math.gcd(k, a) == 1])
    r = rng.randint(1, b - 1)
    floor = pick(rng, difficulty, (5, 40), (40, 200), (200, 900))
    answer = next(n for n in range(floor + 1, floor + 1 + a * b) if n % a == 0 and n % b == r)
    return Draft(
        f"What is the smallest integer greater than {floor} that is divisible by {a} and leaves "
        f"remainder {r} when divided by {b}?",
        answer,
    )
