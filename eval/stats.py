"""Bootstrap intervals that resample problems, not individual prompts.

Prompts built from the same problem are correlated, so treating them as independent would
make the intervals too narrow. These intervals cover variation over problems only. Variation
over training seeds has to be reported separately.
"""

import numpy as np

from eval.metrics import Counts

N_BOOT = 10_000
LEVEL = 0.95


def _resampled_sums(arrays: list[np.ndarray], n_boot: int, seed: int) -> list[np.ndarray]:
    """Sum each array over the same resampled problems, n_boot times."""
    n = len(arrays[0])
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=n_boot)
    return [weights @ a for a in arrays]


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
