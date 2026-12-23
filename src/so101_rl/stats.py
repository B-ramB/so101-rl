"""Statistics for evaluating policies: the success-rate interval, summaries of per-episode values, and comparisons
over a few seeds.

    wilson_interval(92, 100)                  # (0.850, 0.959): the 95 % interval of a 92 % success rate
    describe([0.01, 0.02, None], ("mean", "p90"))   # {"mean": 0.015, "p90": 0.019, "n": 2}
    iqm([0.94, 0.90, 0.97, 0.41])             # 0.92: the mean of the middle half, robust to one bad seed
    bootstrap_ci([0.94, 0.90, 0.97])          # (0.90, 0.97): a 95 % interval of the IQM over the seeds
    probability_of_improvement(x, y)          # P(a run of X scores higher than a run of Y)

Over seeds, `so101-rl-report` follows the recommendations for few runs of Agarwal et al., "Deep Reinforcement
Learning at the Edge of the Statistical Precipice" (NeurIPS 2021, the rliable library): the interquartile mean
instead of the mean, percentile bootstrap intervals, and the probability of improvement instead of a p-value.

Pure numpy, so the benchmark (`so101_rl.evaluate`) and the reports (`so101_rl.report`) share one definition.
"""

import math
from collections.abc import Callable, Iterable, Sequence

import numpy as np

Z_95 = 1.959963984540054  # the two-sided 95 % quantile of the standard normal
STATS = ("mean", "median", "p90", "max", "min")
MIN_SEEDS = 3  # fewer runs per group: no interval, "not conclusive"
BOOTSTRAP_SAMPLES = 10_000
BOOTSTRAP_SEED = 0


def wilson_interval(successes: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """The Wilson score interval of a success rate: `successes` out of `n`, 95 % by default.

    Unlike the textbook p ± z·sqrt(p(1-p)/n), it stays inside [0, 1] and is not zero-width at 0 % or 100 %: 10/10 gives
    (0.722, 1.0), 0/10 gives (0.0, 0.278).
    """
    if n < 1:
        raise ValueError(f"n must be at least 1, got {n}")
    if not 0 <= successes <= n:
        raise ValueError(f"successes must be in [0, {n}], got {successes}")
    p = successes / n
    z2 = z * z
    denominator = 1.0 + z2 / n
    center = (p + z2 / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / denominator
    # At 0 and n the exact bound is 0 or 1; rounding would leave it a hair off.
    lower = 0.0 if successes == 0 else max(0.0, center - half)
    upper = 1.0 if successes == n else min(1.0, center + half)
    return lower, upper


def describe(values: Iterable[float | None], stats: Sequence[str] = ("mean",)) -> dict[str, float | int | None]:
    """The `stats` of `values`, skipping None (e.g. steps to success of an episode that never succeeded).

    stats: any of "mean", "median", "p90" (the 90th percentile), "max", "min". The result also has "n", the number
    of values that were not None; every stat is None when there are none.
    """
    unknown = sorted(set(stats) - set(STATS))
    if unknown:
        raise ValueError(f"unknown stats {unknown}; choose from {list(STATS)}")
    present = np.array([float(v) for v in values if v is not None], dtype=np.float64)
    result: dict[str, float | int | None] = {}
    for stat in stats:
        if present.size == 0:
            result[stat] = None
        elif stat == "mean":
            result[stat] = float(present.mean())
        elif stat == "median":
            result[stat] = float(np.median(present))
        elif stat == "p90":
            result[stat] = float(np.percentile(present, 90))
        elif stat == "max":
            result[stat] = float(present.max())
        else:
            result[stat] = float(present.min())
    result["n"] = int(present.size)
    return result


def iqm(values: Iterable[float]) -> float:
    """The interquartile mean: the mean after cutting int(n / 4) values from each end (scipy's `trim_mean(x, 0.25)`,
    as rliable). With 3 values nothing is cut and it is the mean; with 4-7 the lowest and highest go."""
    data = np.sort(np.asarray(list(values), dtype=np.float64))
    if data.size == 0:
        raise ValueError("iqm of no values")
    cut = data.size // 4
    return float(data[cut : data.size - cut].mean())


def bootstrap_ci(
    values: Sequence[float],
    statistic: Callable[[np.ndarray], float] = iqm,
    confidence: float = 0.95,
    samples: int = BOOTSTRAP_SAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float, float]:
    """A percentile bootstrap interval of `statistic` over `values` (one per run): resample the runs with replacement
    `samples` times. Seeded, so the same values give the same interval."""
    data = np.asarray(values, dtype=np.float64)
    if data.size == 0:
        raise ValueError("bootstrap_ci of no values")
    rng = np.random.default_rng(seed)
    draws = data[rng.integers(0, data.size, size=(samples, data.size))]
    estimates = np.array([statistic(row) for row in draws])
    tail = (1.0 - confidence) / 2 * 100
    lower, upper = np.percentile(estimates, [tail, 100 - tail])
    return float(lower), float(upper)


def _improvement(x: np.ndarray, y: np.ndarray) -> float:
    greater = (x[:, None] > y[None, :]).mean()
    ties = (x[:, None] == y[None, :]).mean()
    return float(greater + 0.5 * ties)


def probability_of_improvement(
    x: Sequence[float], y: Sequence[float], samples: int = BOOTSTRAP_SAMPLES, seed: int = BOOTSTRAP_SEED
) -> dict[str, float | list[float]]:
    """P(X > Y): how likely a run of X scores higher than a run of Y, over every pair of runs (a tie counts half), with a
    95 % bootstrap interval (both groups resampled). 0.5 means no difference; the interval excluding 0.5 means one
    is better. Returns {"p": ..., "ci95": [lower, upper]}."""
    a, b = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if a.size == 0 or b.size == 0:
        raise ValueError("probability_of_improvement needs values in both groups")
    rng = np.random.default_rng(seed)
    estimates = np.array(
        [_improvement(a[rng.integers(0, a.size, a.size)], b[rng.integers(0, b.size, b.size)]) for _ in range(samples)]
    )
    lower, upper = np.percentile(estimates, [2.5, 97.5])
    return {"p": _improvement(a, b), "ci95": [float(lower), float(upper)]}
