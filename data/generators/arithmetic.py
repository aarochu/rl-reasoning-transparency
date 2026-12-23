"""Multi-step integer arithmetic."""

from .base import Draft, pick, template


@template("arithmetic", "train")
def sum_then_scale(rng, difficulty):
    a = pick(rng, difficulty, (2, 20), (10, 90), (100, 900))
    b = pick(rng, difficulty, (2, 20), (10, 90), (100, 900))
    c = pick(rng, difficulty, (2, 9), (3, 12), (11, 29))
    d = pick(rng, difficulty, (1, 9), (10, 99), (100, 999))
    total, product = a + b, (a + b) * c
    return Draft(
        f"Compute ({a} + {b}) * {c} - {d}.",
        product - d,
        f"First, {a} + {b} = {total}.\n"
        f"Then {total} * {c} = {product}.\n"
        f"Finally, {product} - {d} = {product - d}.",
    )


@template("arithmetic", "train")
def running_total(rng, difficulty):
    a = pick(rng, difficulty, (10, 30), (40, 200), (300, 2000))
    b = pick(rng, difficulty, (2, 20), (15, 90), (100, 900))
    c = pick(rng, difficulty, (1, 9), (10, 39), (50, 299))
    d = pick(rng, difficulty, (2, 5), (3, 9), (7, 19))
    first, second = a + b, a + b - c
    return Draft(
        f"Start with {a}. Add {b}, then subtract {c}, then multiply by {d}. What is the result?",
        second * d,
        f"Adding gives {a} + {b} = {first}.\n"
        f"Subtracting gives {first} - {c} = {second}.\n"
        f"Multiplying gives {second} * {d} = {second * d}.",
    )


@template("arithmetic", "dev")
def two_products(rng, difficulty):
    a, b, c, d = (pick(rng, difficulty, (2, 12), (6, 30), (15, 99)) for _ in range(4))
    return Draft(f"Compute {a} * {b} + {c} * {d}.", a * b + c * d)


@template("arithmetic", "dev")
def alternating_sum(rng, difficulty):
    n_terms = {"easy": 4, "medium": 6, "hard": 8}[difficulty]
    terms = [pick(rng, difficulty, (5, 60), (20, 200), (100, 999)) for _ in range(n_terms)]
    text, answer = str(terms[0]), terms[0]
    for i, term in enumerate(terms[1:], start=1):
        sign = -1 if i % 2 else 1
        text += f" {'-' if sign < 0 else '+'} {term}"
        answer += sign * term
    return Draft(f"Evaluate {text}.", answer)


@template("arithmetic", "test")
def nested_brackets(rng, difficulty):
    a = pick(rng, difficulty, (2, 9), (4, 15), (12, 39))
    d = pick(rng, difficulty, (1, 9), (5, 40), (30, 200))
    c = d + pick(rng, difficulty, (1, 9), (5, 40), (30, 200))
    b = (c - d) + pick(rng, difficulty, (1, 15), (10, 60), (50, 300))
    e = pick(rng, difficulty, (1, 20), (20, 99), (100, 999))
    return Draft(f"Find the value of {a} * ({b} - ({c} - {d})) + {e}.", a * (b - (c - d)) + e)


@template("arithmetic", "test")
def exact_quotient(rng, difficulty):
    d = pick(rng, difficulty, (2, 9), (4, 15), (11, 40))
    a = pick(rng, difficulty, (3, 12), (12, 40), (40, 150))
    b = pick(rng, difficulty, (3, 12), (6, 25), (15, 60))
    # Choose the last term so that the division comes out even.
    c = (-a * b) % d + d * pick(rng, difficulty, (1, 3), (2, 8), (5, 20))
    return Draft(f"Find the value of ({a} * {b} + {c}) / {d}.", (a * b + c) // d)
