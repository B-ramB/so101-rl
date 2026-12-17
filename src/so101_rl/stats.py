"""Statistics for evaluating policies: the success-rate interval and summaries of per-episode values.

    wilson_interval(92, 100)                  # (0.850, 0.959): the 95 % interval of a 92 % success rate
    describe([0.01, 0.02, None], ("mean", "p90"))   # {"mean": 0.015, "p90": 0.019, "n": 2}

Pure numpy, so the benchmark (`so101_rl.evaluate`) and later the reports (#20) share one definition.
"""

import math
from collections.abc import Iterable, Sequence

import numpy as np

Z_95 = 1.959963984540054  # the two-sided 95 % quantile of the standard normal
STATS = ("mean", "median", "p90", "max", "min")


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
