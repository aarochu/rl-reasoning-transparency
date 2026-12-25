"""Independent solvers that see only the question text.

They use brute force or direct simulation instead of the formulas in the generators, so a
mistake in a generator (or in its wording) shows up as a disagreement.
"""

import re
from fractions import Fraction
from itertools import count


def ints(text):
    return [int(n) for n in re.findall(r"\d+", text)]


def expression(q):
    text = re.search(r"(?:Compute|Evaluate|Find the value of) (.*)\.$", q).group(1)
    assert re.fullmatch(r"[\d+\-*/() ]+", text)
    # Exact fractions, so a division that does not come out even cannot pass unnoticed.
    return eval(re.sub(r"\d+", lambda m: f"Fraction({m.group()})", text), {"Fraction": Fraction})


def running_total(q):
    a, b, c, d = ints(q)
    return (a + b - c) * d


def remainder(q):
    text, m = re.search(r"when (.*) is divided by (\d+)", q).groups()
    value = eval(text.replace("^", "**"))
    return value - int(m) * (value // int(m))


def clock_hours(q):
    _, start, _, hours, *_ = ints(q)
    for _ in range(hours):
        start = 0 if start == 23 else start + 1
    return start


def loop_spaces(q):
    size, _, last, space, moves = ints(q)
    for _ in range(moves):
        space = 0 if space == last else space + 1
    assert last == size - 1
    return space


def boxes_left_over(q):
    trays, per_tray, box = ints(q)
    rolls = trays * per_tray
    while rolls >= box:
        rolls -= box
    return rolls


def linear_congruence(q):
    a, b, m = ints(q)
    return next(x for x in range(m) if a * x % m == b)


def sum_and_difference(q):
    total, gap = ints(q)
    return next(x for x in range(total + 1) if x + (x - gap) == total)


def ticket_mix(q):
    sold, total, adult, child = ints(q)
    matches = [a for a in range(sold + 1) if a * adult + (sold - a) * child == total]
    assert len(matches) == 1
    return matches[0]


def linear_equation(q):
    a, b, c = ints(q)
    return next(x for x in range(c + 1) if a * x + b == c)


def consecutive_integers(q):
    n, total = ints(q)
    return next(x for x in range(total + 1) if sum(x - i for i in range(n)) == total)


def multiple_of_age(q):
    ratio, total = ints(q)
    return next(x for x in range(total + 1) if x % ratio == 0 and x + x // ratio == total)


def three_pair_sums(q):
    xy, yz, xz = ints(q)
    return next(x for x in range(xy + 1) if (xy - x) + (xz - x) == yz)


def smallest_match(q):
    floor, a, r, b = ints(q)
    return next(n for n in count(floor + 1) if n % a == 0 and n % b == r)


def shop_change(q):
    p, pen, n, m, paid = ints(q)
    for _ in range(n):
        paid -= p
    for _ in range(m):
        paid -= pen
    return paid


def tank_level(q):
    level, fill, leak, minutes = ints(q)
    for _ in range(minutes):
        level += fill
        level -= leak
    return level


def growing_output(q):
    rate, step, hours = ints(q)
    made = 0
    for _ in range(hours):
        made += rate
        rate += step
    return made


def two_workers(q):
    x, y, hours, bad = ints(q)
    return sum(x + y for _ in range(hours)) - bad


def bus_stops(q):
    riders = ints(q)[0]
    for off, on in re.findall(r"(\d+) get off and (\d+) get on", q):
        assert int(off) <= riders
        riders += int(on) - int(off)
    return riders


def halve_and_add(q):
    crates, added, days = ints(q)
    for _ in range(days):
        assert crates % 2 == 0
        crates = crates // 2 + added
    return crates


def inbox_halving(q):
    return halve_and_add(q)


SOLVERS = {
    "sum_then_scale": expression,
    "two_products": expression,
    "alternating_sum": expression,
    "nested_brackets": expression,
    "exact_quotient": expression,
    "remainder_of_sum": remainder,
    "remainder_of_product": remainder,
    "power_remainder": remainder,
} | {
    f.__name__: f
    for f in (
        running_total,
        clock_hours,
        loop_spaces,
        boxes_left_over,
        linear_congruence,
        sum_and_difference,
        ticket_mix,
        linear_equation,
        consecutive_integers,
        multiple_of_age,
        three_pair_sums,
        smallest_match,
        shop_change,
        tank_level,
        growing_output,
        two_workers,
        bus_stops,
        halve_and_add,
        inbox_halving,
    )
}
