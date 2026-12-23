"""What a benchmark measures for a task: success, metrics, safety counts and when a policy counts as validated.

Each task defines an `EvalSpec` next to its env and registers it in `so101_rl.envs.EVAL_SPECS`, so the benchmark
(`so101_rl.evaluate`) is configured per task instead of hard-coding reach:

    EVAL_SPEC = EvalSpec(
        name="reach",
        success="is_success",                                   # info key of the last step
        safety=("held", "joint_limit", "contact"),              # boolean info keys, counted per episode
        metrics={"final_distance": Metric(lambda ep: ep.last("distance"), "m", ("mean", "median", "p90"))},
        validated=Thresholds(min_success=0.90, min_lower=0.85),
    )

Metrics are functions of an `Episode`: everything one episode produced (observations, actions, rewards, the info of
the reset and of every step). The env reports the raw values through `info`; the spec turns them into numbers. Every
spec also gets the generic metrics: success, episode reward, length, smoothness and a step count per safety key.

A spec may also have a `GoalGrid`: a regular grid of goals for the goal map (`so101-rl-eval --grid`), which shows
*where* a policy fails, and a `grid_filter` that says which grid goals are fair to test.

This module only needs numpy, so an env module can define its spec without importing Stable-Baselines3 or torch.
"""

import dataclasses
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from so101_rl.stats import STATS

DEFAULT_EPISODES = 100
DEFAULT_SEED0 = 20_000  # training: the seed; EvalCallback: seed + 10 000; rollouts: 1000-1002; goal map: 20 000
# Spec fields `--spec-kwargs` may set: plain JSON values. `name`, `version`, `metrics` and `grid_filter` belong to the
# task's code.
OVERRIDABLE = ("episodes", "seed0", "success", "env_kwargs", "safety", "validated", "grid")
GRID_AXES = ("radius", "height", "angle")


@dataclasses.dataclass(frozen=True)
class Episode:
    """One episode as `so101_rl.evaluate.run_episodes` records it.

    observations: (T + 1, ...) from the reset, then after every step. actions: (T, ...) what the policy chose, as
    passed to `env.step`. rewards: (T,). infos: T + 1 dicts, the reset's info first.
    """

    seed: int | None
    options: Mapping[str, Any] | None
    observations: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    infos: Sequence[Mapping[str, Any]]

    @property
    def length(self) -> int:
        """Steps taken."""
        return len(self.rewards)

    def last(self, key: str, default: Any = None) -> Any:
        """`key` in the last info (after the last step, or the reset's for an episode of no steps)."""
        return self.infos[-1].get(key, default)

    def flags(self, key: str) -> np.ndarray:
        """`key` as booleans over the steps (the reset's info left out); False where an info does not have it."""
        return np.array([bool(info.get(key, False)) for info in self.infos[1:]], dtype=bool)

    def values(self, key: str) -> np.ndarray:
        """`key` as floats over the steps (the reset's info left out); NaN where an info does not have it."""
        return np.array([float(info.get(key, np.nan)) for info in self.infos[1:]], dtype=np.float64)


@dataclasses.dataclass(frozen=True)
class Metric:
    """A per-episode number, and what the benchmark summary reports of it.

    fn: Episode -> value, or None when it does not apply (e.g. steps to success when it never succeeded).
    unit: for the docs and the summary, e.g. "m", "rad/s", "steps".
    stats: summary statistics over the episodes (`so101_rl.stats.describe`); () for a per-episode value only, such as
        the goal's position.
    """

    fn: Callable[[Episode], float | int | None]
    unit: str = ""
    stats: tuple[str, ...] = ("mean",)

    def __post_init__(self):
        unknown = sorted(set(self.stats) - set(STATS))
        if unknown:
            raise ValueError(f"unknown stats {unknown}; choose from {list(STATS)}")


@dataclasses.dataclass(frozen=True)
class Thresholds:
    """A policy is validated when its success rate is at least `min_success` and the lower bound of the 95 % Wilson
    interval at least `min_lower`."""

    min_success: float
    min_lower: float

    def __post_init__(self):
        for name in ("min_success", "min_lower"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {value}")

    def check(self, rate: float, lower: float) -> bool:
        return rate >= self.min_success and lower >= self.min_lower


@dataclasses.dataclass(frozen=True)
class GoalGrid:
    """A regular grid of goals around the base's z axis, for the goal map (`so101-rl-eval --grid`).

    radius, height: (lo, hi, n) in m: n values from lo to hi, both included. radius is the horizontal distance from
        the base's z axis, height the goal's z (the table is z = 0).
    angle: (lo, hi, n) in rad, around the z axis from x (forward) towards y: atan2(y, x).
    start_seed: the seed of every cell's reset. The env draws the start pose from the seed before it takes the goal,
        so every cell starts from the same pose and only the goal differs.

        grid = GoalGrid(radius=(0.14, 0.44, 5), height=(0.06, 0.48, 4), angle=(-1.1, 1.1, 5))
        grid.cells()    # (100, 3): radius, height, angle of every cell; the angle changes fastest
        grid.points()   # (100, 3): the goals as x, y, z in the base frame
    """

    radius: tuple[float, float, int]
    height: tuple[float, float, int]
    angle: tuple[float, float, int]
    start_seed: int = DEFAULT_SEED0

    def __post_init__(self):
        for name in GRID_AXES:
            object.__setattr__(self, name, _axis(name, getattr(self, name)))
        if self.radius[0] < 0:
            raise ValueError(f"radius must be 0 or more, got {list(self.radius)}")
        if isinstance(self.start_seed, bool) or not isinstance(self.start_seed, int) or self.start_seed < 0:
            raise ValueError(f"start_seed must be an integer, 0 or more, got {self.start_seed!r}")

    @property
    def shape(self) -> tuple[int, int, int]:
        """Values per axis: (radius, height, angle)."""
        return self.radius[2], self.height[2], self.angle[2]

    def axis(self, name: str) -> np.ndarray:
        """The values of one axis ("radius", "height" or "angle"), rounded to 1e-10 so 0.2 is not 0.19999999999999998."""
        lo, hi, n = getattr(self, name)
        return np.round(np.linspace(lo, hi, n), 10)

    def cells(self) -> np.ndarray:
        """(N, 3): radius, height and angle of every cell, radius slowest and angle fastest."""
        mesh = np.meshgrid(*(self.axis(name) for name in GRID_AXES), indexing="ij")
        return np.stack([m.reshape(-1) for m in mesh], axis=1)

    def points(self) -> np.ndarray:
        """(N, 3): the goal of every cell as x, y, z in m in the base frame, in the order of `cells`."""
        radius, height, angle = self.cells().T
        return np.stack([radius * np.cos(angle), radius * np.sin(angle), height], axis=1)

    def to_dict(self) -> dict[str, Any]:
        return {name: list(getattr(self, name)) for name in GRID_AXES} | {"start_seed": self.start_seed}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "GoalGrid":
        """From JSON: {"radius": [lo, hi, n], "height": [...], "angle": [...], "start_seed": 20000}."""
        if not isinstance(data, Mapping):
            raise TypeError(f"a grid must be a JSON object, got {data!r}")
        unknown = sorted(set(data) - {*GRID_AXES, "start_seed"})
        missing = [name for name in GRID_AXES if name not in data]
        if unknown or missing:
            raise ValueError(
                f"a grid has radius, height, angle ([lo, hi, n] each) and start_seed; {unknown or missing}"
            )
        return cls(**dict(data))


def _axis(name: str, value: Any) -> tuple[float, float, int]:
    """(lo, hi, n) checked: finite lo <= hi, an integer n >= 1, and lo == hi when n is 1."""
    try:
        lo, hi, n = value
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be [lo, hi, n], got {value!r}") from None
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError(f"{name}: n must be an integer, 1 or more, got {n!r}")
    try:
        lo, hi = float(lo), float(hi)
    except (TypeError, ValueError):
        raise ValueError(f"{name}: lo and hi must be numbers, got {value!r}") from None
    if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
        raise ValueError(f"{name}: expected finite lo <= hi, got {lo}, {hi}")
    if n == 1 and lo != hi:
        raise ValueError(f"{name}: one value (n = 1) needs lo == hi, got {lo}, {hi}")
    return lo, hi, int(n)


GridFilter = Callable[[Any, np.ndarray], np.ndarray]


def _smoothness(episode: Episode) -> float | None:
    """Mean ‖a_t - a_(t-1)‖ over the episode: 0 for a constant action. None with fewer than 2 steps."""
    if episode.length < 2:
        return None
    actions = np.asarray(episode.actions, dtype=np.float64).reshape(episode.length, -1)
    return float(np.linalg.norm(np.diff(actions, axis=0), axis=1).mean())


# Every spec reports these, before the task's own metrics. Success is computed from `EvalSpec.success`.
GENERIC_METRICS: dict[str, Metric] = {
    "reward": Metric(lambda ep: float(np.sum(ep.rewards)), "", ("mean", "median")),
    "length": Metric(lambda ep: ep.length, "steps", ("mean",)),
    "smoothness": Metric(_smoothness, "", ("mean", "max")),
}
SAFETY_SUFFIX = "_steps"


@dataclasses.dataclass(frozen=True)
class EvalSpec:
    """How to benchmark one task. See the module docstring.

    name, version: identify the spec in every result; bump `version` when a change alters the numbers.
    episodes, seed0: defaults for the number of episodes and the first seed (seeds seed0 ... seed0 + episodes - 1).
    success: the info key of the last step that decides success; an episode whose last info lacks it has success None.
    env_kwargs: eval-only env kwargs over the run's own, e.g. {"success_m": 0.01} for a stricter reach.
    metrics: the task's metrics, by name; they must not reuse a generic name.
    safety: boolean info keys; each becomes a metric `<key>_steps`, the steps with the key set.
    validated: the thresholds for "validated"; None for a task without them.
    grid: the goal map's grid (`GoalGrid`); None for a task without a map.
    grid_filter: (env, goals (N, 3)) -> (N,) bool: which grid goals are fair to test, e.g. only goals like the ones it
        trained on. The env is the eval env. None tests every goal.
    overrides: what `with_overrides` changed, for the record.
    """

    name: str
    version: int = 1
    episodes: int = DEFAULT_EPISODES
    seed0: int = DEFAULT_SEED0
    success: str = "is_success"
    env_kwargs: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    metrics: Mapping[str, Metric] = dataclasses.field(default_factory=dict)
    safety: tuple[str, ...] = ()
    validated: Thresholds | None = None
    grid: GoalGrid | None = None
    grid_filter: GridFilter | None = None
    overrides: Mapping[str, Any] = dataclasses.field(default_factory=dict)

    def __post_init__(self):
        if self.episodes < 1:
            raise ValueError(f"episodes must be at least 1, got {self.episodes}")
        if self.seed0 < 0:
            raise ValueError(f"seed0 must be 0 or more, got {self.seed0}")
        taken = {"success", *GENERIC_METRICS, *(f"{key}{SAFETY_SUFFIX}" for key in self.safety)}
        clash = sorted(taken & set(self.metrics))
        if clash:
            raise ValueError(f"metrics {clash} clash with the generic metrics or safety counts")

    def with_overrides(self, overrides: Mapping[str, Any]) -> "EvalSpec":
        """A copy with `overrides` (JSON values, e.g. from `--spec-kwargs`) applied to the fields in `OVERRIDABLE`.

        `env_kwargs` is merged into the spec's own; `validated` takes {"min_success": .., "min_lower": ..} (merged into
        the current thresholds) or None; `grid` takes `GoalGrid` fields (merged into the current grid) or None. An
        unknown field raises a ValueError.
        """
        unknown = sorted(set(overrides) - set(OVERRIDABLE))
        if unknown:
            raise ValueError(f"--spec-kwargs cannot set {unknown}; it can set {list(OVERRIDABLE)}")
        changes: dict[str, Any] = {}
        for key, value in overrides.items():
            if key == "env_kwargs":
                if not isinstance(value, Mapping):
                    raise ValueError(f"env_kwargs must be a JSON object, got {value!r}")
                changes[key] = {**self.env_kwargs, **value}
            elif key == "validated":
                if value is None:
                    changes[key] = None
                elif isinstance(value, Mapping):
                    current = dataclasses.asdict(self.validated) if self.validated is not None else {}
                    try:
                        changes[key] = Thresholds(**(current | dict(value)))
                    except TypeError as e:
                        raise ValueError(f"validated takes min_success and min_lower: {e}") from e
                else:
                    raise ValueError(f"validated must be a JSON object or null, got {value!r}")
            elif key == "grid":
                if value is None:
                    changes[key] = None
                elif isinstance(value, Mapping):
                    current = self.grid.to_dict() if self.grid is not None else {}
                    changes[key] = GoalGrid.from_dict(current | dict(value))
                else:
                    raise ValueError(f"grid must be a JSON object or null, got {value!r}")
            elif key == "safety":
                if isinstance(value, str) or not isinstance(value, Sequence):
                    raise ValueError(f"safety must be a list of info keys, got {value!r}")
                changes[key] = tuple(str(v) for v in value)
            elif key in ("episodes", "seed0"):
                if isinstance(value, bool) or not isinstance(value, int):
                    raise ValueError(f"{key} must be an integer, got {value!r}")
                changes[key] = value
            else:  # success
                if not isinstance(value, str):
                    raise ValueError(f"{key} must be a string, got {value!r}")
                changes[key] = value
        return dataclasses.replace(self, **changes, overrides={**self.overrides, **overrides})

    def describe(self) -> dict[str, Any]:
        """The spec as JSON, for the benchmark summary: everything that decides the numbers, plus the overrides."""
        return {
            "name": self.name,
            "version": self.version,
            "success": self.success,
            "env_kwargs": dict(self.env_kwargs),
            "metrics": list(self.metric_names()),
            "safety": list(self.safety),
            "validated": dataclasses.asdict(self.validated) if self.validated is not None else None,
            "overrides": dict(self.overrides),
        }

    def metric_names(self) -> list[str]:
        """Every per-episode value in the order of a benchmark row: success, generic, safety, the task's own."""
        return ["success", *GENERIC_METRICS, *(f"{key}{SAFETY_SUFFIX}" for key in self.safety), *self.metrics]

    def all_metrics(self) -> dict[str, Metric]:
        """The generic metrics, the safety counts and the task's metrics, as `Metric`s (success excluded)."""
        safety = {
            f"{key}{SAFETY_SUFFIX}": Metric(lambda ep, key=key: int(ep.flags(key).sum()), "steps", ("mean", "max"))
            for key in self.safety
        }
        return {**GENERIC_METRICS, **safety, **self.metrics}

    def is_success(self, episode: Episode) -> bool | None:
        """`success` in the last info; None when the env does not report it."""
        value = episode.last(self.success)
        return None if value is None else bool(value)

    def evaluate(self, episode: Episode) -> dict[str, Any]:
        """Every per-episode value of `episode`, by name (see `metric_names`)."""
        row: dict[str, Any] = {"success": self.is_success(episode)}
        for name, metric in self.all_metrics().items():
            value = metric.fn(episode)
            row[name] = _plain(value)
        return row


def _plain(value: Any) -> Any:
    """numpy scalars as Python numbers, so rows go to JSON and CSV as they are."""
    if isinstance(value, np.generic):
        return value.item()
    return value


def generic_spec(name: str = "generic") -> EvalSpec:
    """The spec of an env that has none: the generic metrics and `is_success` if the env reports it; never validated."""
    return EvalSpec(name=name, version=1)
