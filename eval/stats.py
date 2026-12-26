"""Bootstrap intervals that resample problems, not individual prompts.

Prompts built from the same problem are correlated, so treating them as independent would
make the intervals too narrow. These intervals cover variation over problems only. Variation
over training seeds has to be reported separately.
"""

from functools import lru_cache

import numpy as np
from scipy import optimize, stats

from eval.metrics import Counts

N_BOOT = 10_000
LEVEL = 0.95


def _resampled_sums(arrays: list[np.ndarray], n_boot: int, seed: int) -> list[np.ndarray]:
    """Sum each array over the same resampled problems, n_boot times."""
    weights = _resampling(len(arrays[0]), n_boot, seed)
    return [weights @ a for a in arrays]


@lru_cache(maxsize=2)
def _resampling(n: int, n_boot: int, seed: int) -> np.ndarray:
    """How often each problem is drawn. Kept, because every run uses the same draws."""
    weights = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=n_boot)
    weights.setflags(write=False)
    return weights


def _interval(samples: np.ndarray) -> list[float] | None:
    samples = samples[np.isfinite(samples)]
    if not len(samples):
        return None
    tail = (1 - LEVEL) / 2
    return [float(x) for x in np.quantile(samples, [tail, 1 - tail])]


def _ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    return np.divide(num, den, out=np.full(len(num), np.nan), where=den > 0)


def rate_interval(counts: Counts, n_boot: int = N_BOOT, seed: int = 0) -> dict:
    result = counts.report()
    if result["n"] == 0:
        return {**result, "ci": None}
    num, den = _resampled_sums([counts.num, counts.den], n_boot, seed)
    return {**result, "ci": _interval(_ratio(num, den))}


def paired_difference(a: Counts, b: Counts, n_boot: int = N_BOOT, seed: int = 0) -> dict:
    """Interval for rate(b) - rate(a), using the same resampled problems for both."""
    if a.ids != b.ids:
        raise ValueError("a paired comparison needs the same problems on both sides")
    ra, rb = a.report(), b.report()
    if not ra["n"] or not rb["n"]:
        return {"difference": None, "ci": None, "a": ra, "b": rb}
    na, da, nb, db = _resampled_sums([a.num, a.den, b.num, b.den], n_boot, seed)
    return {
        "difference": rb["value"] - ra["value"],
        "ci": _interval(_ratio(nb, db) - _ratio(na, da)),
        "a": ra,
        "b": rb,
    }


def compare_groups(a: list[float], b: list[float], samples_a, samples_b) -> dict:
    """Mean of group b minus mean of group a, where each group holds one value per training seed.

    `samples_a` and `samples_b` hold each seed's bootstrap samples, made from the same resampled
    problems. A difference counts as clear only if its interval leaves out zero and the seeds of
    the two groups don't overlap, because the interval doesn't cover variation between seeds.
    """
    ci = _interval(np.mean(samples_b, axis=0) - np.mean(samples_a, axis=0))
    separate = min(b) > max(a) or max(b) < min(a)
    return {
        "difference": float(np.mean(b) - np.mean(a)),
        "ci": ci,
        "a": [float(x) for x in a],
        "b": [float(x) for x in b],
        "seeds_separate": bool(separate),
        "clear": bool(separate and ci is not None and (ci[0] > 0 or ci[1] < 0)),
    }


def rate_samples(counts: Counts, n_boot: int = N_BOOT, seed: int = 0) -> np.ndarray:
    """Bootstrap samples of a rate. The same seed and problems give the same resampling."""
    num, den = _resampled_sums([counts.num, counts.den], n_boot, seed)
    return _ratio(num, den)


def group_difference(
    a: list[Counts], b: list[Counts], n_boot: int = N_BOOT, seed: int = 0
) -> dict | None:
    """Compare two groups of runs, one entry per training seed. None if a rate is undefined."""
    if len({c.ids for c in [*a, *b]}) != 1:
        raise ValueError("every run needs the same problems")
    if any(not c.den.sum() for c in [*a, *b]):
        return None
    result = compare_groups(
        [c.report()["value"] for c in a],
        [c.report()["value"] for c in b],
        [rate_samples(c, n_boot, seed) for c in a],
        [rate_samples(c, n_boot, seed) for c in b],
    )
    return {**result, "counts_a": [c.report() for c in a], "counts_b": [c.report() for c in b]}


def seed_interval(b, samples_b, a=(0.0,), samples_a=None) -> dict:
    """Mean of group b minus mean of group a, with an interval that also covers training seeds.

    Each group holds one value per seed, with bootstrap samples made from the same resampled
    problems. Adds each group's variance between seeds to the variance over problems, and uses a t
    distribution because there are only a few seeds. A group with one run has no seeds to vary.
    The variance between seeds includes some variation over problems, so this leans wide.
    """
    if samples_a is None:
        samples_a = np.zeros((1, len(samples_b[0])))
    problems = float(np.nanvar(np.mean(samples_b, axis=0) - np.mean(samples_a, axis=0), ddof=1))
    seeds = [(np.var(g, ddof=1) / len(g), len(g) - 1) for g in (a, b) if len(g) > 1]
    difference = float(np.mean(b) - np.mean(a))
    error = float(np.sqrt(problems + sum(v for v, _ in seeds)))
    freedom = _freedom(error, seeds)
    half = float(stats.t.ppf((1 + LEVEL) / 2, freedom)) * error
    p = float(2 * stats.t.sf(abs(difference) / error, freedom)) if error else float(not difference)
    return {
        "difference": difference,
        "ci": [difference - half, difference + half],
        "p": p,
        "a": [float(x) for x in a],
        "b": [float(x) for x in b],
        "error_problems": float(np.sqrt(problems)),
        "error_seeds": float(np.sqrt(sum(v for v, _ in seeds))),
        "degrees_of_freedom": float(min(freedom, 1e6)),
    }


def _freedom(error: float, seeds: list[tuple[float, int]]) -> float:
    """Welch-Satterthwaite, with the problem part counted as known exactly."""
    spread = sum(v**2 / df for v, df in seeds)
    return min(error**4 / spread, 1e6) if spread else 1e6


def holm(p: dict[str, float]) -> dict[str, float]:
    """Holm's corrected p-values, which control the chance of any false positive."""
    corrected, highest = {}, 0.0
    for i, name in enumerate(sorted(p, key=p.get)):
        highest = max(highest, min(1.0, (len(p) - i) * p[name]))
        corrected[name] = highest
    return corrected


def smallest_detectable(
    error_problems: float, seed_sd: float, n_seeds: int, power: float = 0.8
) -> float:
    """The smallest true difference from base that seed_interval would find this often."""
    variance = seed_sd**2 / n_seeds
    error = float(np.sqrt(error_problems**2 + variance))
    freedom = _freedom(error, [(variance, n_seeds - 1)])
    if freedom > 1e4:
        return float(stats.norm.ppf((1 + LEVEL) / 2) + stats.norm.ppf(power)) * error
    limit = stats.t.ppf((1 + LEVEL) / 2, freedom)

    def missing(shift):
        return stats.nct.sf(limit, freedom, shift) - power

    return float(optimize.brentq(missing, 0, 100)) * error


def exact_interval(k: int, n: int) -> list[float]:
    """Clopper-Pearson interval for a proportion. Works when k is 0 or n."""
    tail = (1 - LEVEL) / 2
    low = float(stats.beta.ppf(tail, k, n - k + 1)) if k else 0.0
    high = float(stats.beta.ppf(1 - tail, k + 1, n - k)) if k < n else 1.0
    return [low, high]
