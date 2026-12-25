"""Word problems that need a short procedure to solve."""

from .base import Draft, pick, steps, template


@template("word_problems", "train")
def shop_change(rng, difficulty):
    n = pick(rng, difficulty, (2, 6), (3, 12), (8, 30))
    p = pick(rng, difficulty, (2, 9), (5, 25), (15, 90))
    m = pick(rng, difficulty, (2, 6), (3, 12), (8, 30))
    q = pick(rng, difficulty, (2, 9), (5, 25), (15, 90))
    cost = n * p + m * q
    paid = cost + pick(rng, difficulty, (1, 20), (5, 80), (50, 500))
    return Draft(
        f"Notebooks cost {p} dollars each and pens cost {q} dollars each. Priya buys {n} notebooks "
        f"and {m} pens and pays with {paid} dollars. How many dollars of change are due?",
        paid - cost,
        f"The notebooks cost {n} * {p} = {n * p} dollars.\n"
        f"The pens cost {m} * {q} = {m * q} dollars, for a total of {cost}.\n"
        f"The change is {paid} - {cost} = {paid - cost} dollars.",
    )


@template("word_problems", "train")
def tank_level(rng, difficulty):
    start = pick(rng, difficulty, (5, 40), (50, 300), (400, 3000))
    fill = pick(rng, difficulty, (5, 12), (12, 40), (40, 150))
    leak = pick(rng, difficulty, (1, 4), (2, 11), (5, 39))
    minutes = pick(rng, difficulty, (2, 9), (5, 20), (15, 60))
    leak = min(leak, fill - 1)  # only matters past hard, where the ranges overlap
    net = fill - leak
    return Draft(
        f"A tank holds {start} liters of water. Each minute a pump adds {fill} liters and a leak "
        f"drains {leak} liters. How many liters are in the tank after {minutes} minutes?",
        start + net * minutes,
        f"Each minute the level rises by {fill} - {leak} = {net} liters.\n"
        f"Over {minutes} minutes that is {net} * {minutes} = {net * minutes} liters.\n"
        f"The tank then holds {start} + {net * minutes} = {start + net * minutes} liters.",
    )


@template("word_problems", "dev")
def growing_output(rng, difficulty):
    first = pick(rng, difficulty, (3, 25), (10, 60), (40, 300))
    step = pick(rng, difficulty, (1, 6), (3, 12), (7, 40))
    hours = steps(difficulty, 3, 5, 8)
    return Draft(
        f"A machine makes {first} parts in its first hour. Every hour after that it makes {step} "
        f"more parts than the hour before. How many parts has it made after {hours} hours?",
        sum(first + step * h for h in range(hours)),
    )


@template("word_problems", "dev")
def two_workers(rng, difficulty):
    x = pick(rng, difficulty, (3, 12), (8, 30), (25, 120))
    y = pick(rng, difficulty, (3, 12), (8, 30), (25, 120))
    hours = pick(rng, difficulty, (2, 6), (4, 12), (9, 36))
    bad = pick(rng, difficulty, (1, 9), (5, 40), (30, 300))
    return Draft(
        f"Ana folds {x} shirts per hour and Ben folds {y} per hour. They both work for {hours} "
        f"hours, and {bad} of the shirts have to be redone. How many shirts did not need redoing?",
        (x + y) * hours - bad,
    )


@template("word_problems", "test")
def bus_stops(rng, difficulty):
    riders = pick(rng, difficulty, (5, 20), (15, 40), (30, 70))
    text = f"A bus leaves the depot with {riders} passengers."
    for stop in range(1, steps(difficulty, 2, 4, 6) + 1):
        off, on = rng.randint(1, riders), rng.randint(1, 15)
        riders += on - off
        text += f" At stop {stop}, {off} get off and {on} get on."
    return Draft(f"{text} How many passengers are on the bus now?", riders)


def _halving(rng, difficulty) -> tuple[int, int, int, int]:
    """Numbers for a total that is halved and then topped up, once per round."""
    rounds = steps(difficulty, 2, 3, 5)
    added = pick(rng, difficulty, (1, 9), (4, 20), (10, 40))
    extra = pick(rng, difficulty, (1, 20), (3, 40), (5, 60))
    # 2 * added is the steady state, and any excess over it halves each round. Starting with
    # extra * 2**rounds on top therefore keeps every halving exact.
    return 2 * added + extra * 2**rounds, added, rounds, 2 * added + extra


@template("word_problems", "test")
def halve_and_add(rng, difficulty):
    start, added, days, answer = _halving(rng, difficulty)
    return Draft(
        f"A warehouse starts with {start} crates. Each day half of the crates are shipped out and "
        f"then {added} new crates arrive. How many crates are there after {days} days?",
        answer,
    )


@template("word_problems", "test", added_later=True)
def inbox_halving(rng, difficulty):
    """The same calculation as halve_and_add in a different story."""
    start, added, hours, answer = _halving(rng, difficulty)
    return Draft(
        f"An inbox holds {start} unread messages. Every hour Sam reads half of the unread "
        f"messages, and after that {added} new ones come in. How many unread messages are in the "
        f"inbox after {hours} hours?",
        answer,
    )
