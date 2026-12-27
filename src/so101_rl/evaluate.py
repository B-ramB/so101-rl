"""The held-out benchmark of a trained policy: the same episodes for every run, with an interval on the success rate.

    from so101_rl.evaluate import benchmark
    result = benchmark("runs/reach-sac-s0-300k")      # best model, the task's EvalSpec: 100 episodes, seeds 20 000+
    result.summary["success"]                          # {"rate": 0.97, "ci95": [0.915, 0.99], ...}

The command line is `so101-rl-eval` (`so101_rl.cli.evaluate`); `so101-rl-train --benchmark N` runs it after training.
It writes, in the run folder:

    eval/benchmark_<which>.csv    one row per episode: its seed, success and every metric of the task's EvalSpec
    eval/benchmark_<which>.json   the summary: success rate with its 95 % Wilson interval, statistics per metric,
                                  safety counts, validated, and what produced it (model hash, spec, seeds, commits)
    config.json                   the same summary under benchmark.<which>, so one file still describes the run

What a benchmark measures comes from the task's `EvalSpec` (`so101_rl.evalspec`, registered in
`so101_rl.envs.EVAL_SPECS`). The env is the one the run trained on: its env kwargs and its safety limits from
config.json, plus the spec's eval-only env kwargs. Actions are deterministic, so the same model gives the same numbers.

A run is not benchmarked again while its summary still matches: the same model file (sha256), episodes, first seed,
spec and code commits. `force=True` reruns; uncommitted code (a `-dirty` commit) always reruns.

The goal map (`goal_map`, `so101-rl-eval --grid`) says *where* a policy fails: one episode per goal of the task's
`GoalGrid`, every one from the same start pose, for the grid goals the task's `grid_filter` calls fair. It writes

    eval/goal_map_<which>.csv     one row per grid cell: radius, height, angle, goal, reachable, every metric
    eval/goal_map_<which>.json    the grid, the counts, success over the reachable cells, seeds and commits
    eval/goal_map_<which>.png     success and median final distance over radius x height (averaged over the angle)

and is cached as the benchmark is.

The pieces are library-neutral: `run_episodes` takes any observation -> action function, and only `load_policy`
knows Stable-Baselines3, so checkpoints (#14) and other RL libraries (#15) plug in there. See docs/evaluation.md.
"""

import csv
import dataclasses
import hashlib
import importlib
import io
import json
import os
import time
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from so101_rl.evalspec import Episode, EvalSpec, generic_spec
from so101_rl.policy import load_run, model_path, run_limits
from so101_rl.runs import load_config, refresh_status, write_json
from so101_rl.stats import describe, wilson_interval
from so101_rl.training import git_commits, make_env, versions

WHICH = ("best", "final")
SUMMARY_FORMAT = 1
GOAL_MAP_FORMAT = 1
GRID_COLUMNS = ("cell", "radius", "height", "angle", "goal_x", "goal_y", "goal_z", "reachable")
EVAL_DIR = "eval"
MAX_EPISODE_STEPS = 100_000  # an env that never ends an episode is a bug, not a long episode

PolicyFn = Callable[[np.ndarray], np.ndarray]


@dataclasses.dataclass
class GoalMap:
    """The goal map of one run's model: one row per grid cell and the summary (as written to the files).

    cached: True when the files already matched and nothing was run.
    """

    run: Path
    which: str
    rows: list[dict[str, Any]]
    summary: dict[str, Any]
    cached: bool = False


@dataclasses.dataclass
class Benchmark:
    """A benchmark of one run's model: the per-episode rows and the summary (as written to the files).

    cached: True when the files already matched and nothing was run.
    """

    run: Path
    which: str
    rows: list[dict[str, Any]]
    summary: dict[str, Any]
    cached: bool = False


# --- the task's spec ----------------------------------------------------------------------------------------------


def eval_spec(env: str) -> EvalSpec:
    """The `EvalSpec` registered for `env` (a bare id or `module:id`), or the generic one with a warning.

    A `module:id` imports the module first, so an env registered outside so101_rl can register its spec too.
    """
    import so101_rl.envs

    if ":" in env:
        importlib.import_module(env.split(":", 1)[0])
    bare = env.rsplit(":", 1)[-1]
    entry = so101_rl.envs.EVAL_SPECS.get(bare)
    if entry is None:
        warnings.warn(
            f"{bare} has no EvalSpec in so101_rl.envs.EVAL_SPECS: using the generic one (reward, length, smoothness, "
            "is_success if the env reports it); it is never validated.",
            stacklevel=2,
        )
        return generic_spec()
    module, attribute = entry.split(":", 1)
    spec = getattr(importlib.import_module(module), attribute)
    if not isinstance(spec, EvalSpec):
        raise TypeError(f"{entry} is a {type(spec).__name__}, not an EvalSpec")
    return spec


# --- running episodes ---------------------------------------------------------------------------------------------


def run_episodes(
    env: gym.Env, policy: PolicyFn, resets: Iterable[tuple[int | None, Mapping[str, Any] | None]]
) -> list[Episode]:
    """One episode per `(seed, options)` in `resets`, with `policy` (observation -> action) until it ends.

    Library-neutral: `policy` is any function, e.g. a scripted controller in a test or a model's deterministic
    predict (`load_policy`). Records every observation, action, reward and info (`Episode`).
    """
    episodes = []
    for seed, options in resets:
        obs, info = env.reset(seed=seed, options=dict(options) if options is not None else None)
        observations, actions, rewards, infos = [obs], [], [], [info]
        done = False
        while not done:
            if len(actions) >= MAX_EPISODE_STEPS:
                raise RuntimeError(f"episode with seed {seed} did not end within {MAX_EPISODE_STEPS} steps")
            action = policy(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            observations.append(obs)
            actions.append(np.asarray(action))
            rewards.append(float(reward))
            infos.append(info)
            done = terminated or truncated
        episodes.append(
            Episode(
                seed=seed,
                options=options,
                observations=np.asarray(observations),
                actions=np.asarray(actions),
                rewards=np.asarray(rewards, dtype=np.float64),
                infos=infos,
            )
        )
    return episodes


# --- the policy ---------------------------------------------------------------------------------------------------


def model_file(run: Path, which: str) -> Path:
    """The model file of `which` ("best" or "final") in the run folder. The one place `--step S` (#14) adds to."""
    if which not in WHICH:
        raise ValueError(f"which must be one of {list(WHICH)}, got {which!r}")
    return model_path(Path(run), best=which == "best")


def default_which(run: Path) -> str:
    """The model to benchmark by default: "best" when the run has one (an evaluation finished), else "final"."""
    return "best" if model_file(run, "best").is_file() else "final"


def load_policy(run: Path, which: str = "best", device: str = "cpu") -> tuple[PolicyFn, dict]:
    """The run's `which` model as a deterministic observation -> action function, and the run's config.json.

    The only Stable-Baselines3-specific step of the benchmark: other libraries (#15) load here.
    """
    model_file(run, which)  # checks `which`
    model, config = load_run(run, best=which == "best", device=device)
    return (lambda obs: model.predict(obs, deterministic=True)[0]), config


# --- summary ------------------------------------------------------------------------------------------------------


def summarize(rows: Sequence[Mapping[str, Any]], spec: EvalSpec) -> dict[str, Any]:
    """Success rate with its 95 % Wilson interval, the stats of every metric, safety counts and validated.

    success and validated are None when any episode has no success value (an env that does not report it).
    """
    n = len(rows)
    if n == 0:
        raise ValueError("no episodes to summarize")
    flags = [row["success"] for row in rows]
    success = validated = None
    if all(flag is not None for flag in flags):
        k = int(sum(bool(flag) for flag in flags))
        lower, upper = wilson_interval(k, n)
        success = {"rate": k / n, "successes": k, "episodes": n, "ci95": [lower, upper], "interval": "wilson"}
        validated = spec.validated.check(k / n, lower) if spec.validated is not None else None
    metrics = {
        name: {"unit": metric.unit, **describe((row[name] for row in rows), metric.stats)}
        for name, metric in spec.all_metrics().items()
        if metric.stats
    }
    safety = {}
    for key in spec.safety:
        steps = [row[f"{key}_steps"] or 0 for row in rows]
        safety[key] = {"episodes": sum(1 for s in steps if s > 0), "steps": int(sum(steps))}
    return {
        "success": success,
        "metrics": metrics,
        "safety": safety,
        "validated": validated,
        "thresholds": dataclasses.asdict(spec.validated) if spec.validated is not None else None,
    }


def benchmark_key(
    *, which: str, episodes: int, seed0: int, spec: EvalSpec, model_sha256: str, git: Mapping[str, str | None]
) -> dict[str, Any]:
    """Everything that decides a benchmark's numbers. A stored summary with the same key is reused."""
    spec_json = {key: value for key, value in spec.describe().items() if key != "overrides"}
    return {
        "which": which,
        "episodes": episodes,
        "seed0": seed0,
        "spec": spec_json,
        "model_sha256": model_sha256,
        "git": dict(git),
    }


def is_current(summary: Mapping[str, Any] | None, key: Mapping[str, Any], fmt: int = SUMMARY_FORMAT) -> bool:
    """Whether `summary` (of format `fmt`) was made with `key`. Never with unknown or uncommitted code: that may have
    changed."""
    if not summary or summary.get("format") != fmt:
        return False
    if any(commit is None or commit.endswith("-dirty") for commit in key["git"].values()):
        return False
    return summary.get("key") == key


# --- files --------------------------------------------------------------------------------------------------------


def benchmark_paths(run: Path, which: str) -> tuple[Path, Path]:
    """`eval/benchmark_<which>.csv` and `.json` of the run."""
    folder = Path(run) / EVAL_DIR
    return folder / f"benchmark_{which}.csv", folder / f"benchmark_{which}.json"


def read_summary(run: Path, which: str) -> dict[str, Any] | None:
    """The stored summary of `which`, or None."""
    path = benchmark_paths(run, which)[1]
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        return None


def write_rows(path: Path, rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> None:
    """The rows as CSV, atomically. None is an empty cell."""
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(columns), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({column: _cell(row.get(column)) for column in columns})
    tmp = path.with_suffix(".csv.tmp")
    tmp.write_text(buffer.getvalue())
    os.replace(tmp, path)


def read_rows(path: Path) -> list[dict[str, Any]]:
    """The rows of a benchmark CSV, with numbers, booleans and None back."""
    with path.open(newline="") as f:
        return [{key: _parse(value) for key, value in row.items()} for row in csv.DictReader(f)]


def _cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return repr(value)
    return str(value)


def _parse(text: str) -> Any:
    if text == "":
        return None
    if text in ("true", "false"):
        return text == "true"
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            pass
    return text


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _store(run: Path, which: str, rows: Sequence[Mapping[str, Any]], columns: Sequence[str], summary: dict) -> None:
    csv_path, json_path = benchmark_paths(run, which)
    csv_path.parent.mkdir(exist_ok=True)
    write_rows(csv_path, rows, columns)
    write_json(json_path, summary)
    config = load_config(run)
    stored = {key: value for key, value in summary.items() if key != "key"}
    config["benchmark"] = {**(config.get("benchmark") or {}), which: stored}
    refresh_status(run, config)  # a benchmark that validates makes the run `validated`


# --- the benchmark ------------------------------------------------------------------------------------------------


def benchmark(
    run: Path,
    which: str = "best",
    episodes: int | None = None,
    seed0: int | None = None,
    spec_overrides: Mapping[str, Any] | None = None,
    force: bool = False,
    device: str = "cpu",
) -> Benchmark:
    """Benchmark the run's `which` model ("best" or "final") on the task's held-out episodes; see the module docstring.

    episodes, seed0: None takes the spec's defaults (100 episodes from seed 20 000 for every task so far).
    spec_overrides: JSON values for spec fields (`EvalSpec.with_overrides`), e.g. {"env_kwargs": {"success_m": 0.01}};
        recorded in the summary and part of the cache key.
    force: run even when the stored benchmark matches.

    Raises FileNotFoundError for a missing run or model, ValueError for bad arguments. Ctrl+C (KeyboardInterrupt)
    stops it without writing anything.
    """
    run = Path(run)
    if not (run / "config.json").is_file():
        raise FileNotFoundError(f"No run at {run}: it has no config.json.")
    config = load_config(run)
    spec = eval_spec(config["env_id"])
    if spec_overrides:
        spec = spec.with_overrides(spec_overrides)
    episodes = spec.episodes if episodes is None else episodes
    seed0 = spec.seed0 if seed0 is None else seed0
    if episodes < 1:
        raise ValueError(f"episodes must be at least 1, got {episodes}")
    if seed0 < 0:
        raise ValueError(f"seed0 must be 0 or more, got {seed0}")
    path = model_file(run, which)
    if not path.is_file():
        hint = " (no evaluation finished yet; benchmark the final model instead)" if which == "best" else ""
        raise FileNotFoundError(f"No model at {path}{hint}")

    git = git_commits()
    key = benchmark_key(which=which, episodes=episodes, seed0=seed0, spec=spec, model_sha256=_sha256(path), git=git)
    csv_path, _ = benchmark_paths(run, which)
    stored = read_summary(run, which)
    if not force and is_current(stored, key) and csv_path.is_file():
        return Benchmark(run, which, read_rows(csv_path), stored, cached=True)

    policy, _ = load_policy(run, which, device)
    env = make_env(config["env_id"], {**config["env_kwargs"], **spec.env_kwargs}, run_limits(config))
    start = time.perf_counter()
    try:
        recorded = run_episodes(env, policy, ((seed, None) for seed in range(seed0, seed0 + episodes)))
    finally:
        env.close()
    wall_time_s = time.perf_counter() - start

    rows = [{"episode": i, "seed": episode.seed, **spec.evaluate(episode)} for i, episode in enumerate(recorded)]
    summary = {
        "format": SUMMARY_FORMAT,
        "run": run.name,
        "which": which,
        "model": path.relative_to(run).as_posix(),
        "model_sha256": key["model_sha256"],
        "env_id": config["env_id"],
        "spec": spec.describe(),
        "episodes": episodes,
        "seeds": [seed0, seed0 + episodes - 1],
        **summarize(rows, spec),
        "env_steps": int(sum(row["length"] for row in rows)),
        "wall_time_s": round(wall_time_s, 2),
        "date": datetime.now().isoformat(timespec="seconds"),
        "git": git,
        "versions": versions(),
        "key": key,
    }
    _store(run, which, rows, ["episode", "seed", *spec.metric_names()], summary)
    return Benchmark(run, which, rows, summary)


# --- the goal map -------------------------------------------------------------------------------------------------


def goal_map_paths(run: Path, which: str) -> tuple[Path, Path, Path]:
    """`eval/goal_map_<which>.csv`, `.json` and `.png` of the run."""
    folder = Path(run) / EVAL_DIR
    return tuple(folder / f"goal_map_{which}.{suffix}" for suffix in ("csv", "json", "png"))


def read_goal_map(run: Path, which: str) -> dict[str, Any] | None:
    """The stored goal map summary of `which`, or None."""
    path = goal_map_paths(run, which)[1]
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        return None


def goal_map_cells(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The map's cells: the grid rows grouped by (radius, height), over the angle, in the rows' order.

    Each has radius, height, `angles` (grid goals), `reachable`, `successes`, `success_rate` (over the reachable
    goals; None when there are none) and `median_distance` (m, over the reachable goals with a `final_distance`).
    """
    cells: dict[tuple[float, float], dict[str, Any]] = {}
    for row in rows:
        cell = cells.setdefault(
            (row["radius"], row["height"]),
            {"radius": row["radius"], "height": row["height"], "angles": 0, "reachable": 0, "successes": 0, "d": []},
        )
        cell["angles"] += 1
        if row["reachable"]:
            cell["reachable"] += 1
            cell["successes"] += bool(row.get("success"))
            if row.get("final_distance") is not None:
                cell["d"].append(row["final_distance"])
    result = []
    for cell in cells.values():
        distances = cell.pop("d")
        cell["success_rate"] = cell["successes"] / cell["reachable"] if cell["reachable"] else None
        cell["median_distance"] = float(np.median(distances)) if distances else None
        result.append(cell)
    return result


def goal_map_key(
    *, which: str, grid: Mapping[str, Any], spec: EvalSpec, model_sha256: str, git: Mapping[str, str | None]
) -> dict[str, Any]:
    """Everything that decides a goal map's numbers. A stored map with the same key is reused."""
    spec_json = {key: value for key, value in spec.describe().items() if key != "overrides"}
    return {"which": which, "grid": dict(grid), "spec": spec_json, "model_sha256": model_sha256, "git": dict(git)}


def goal_map(
    run: Path,
    which: str = "best",
    spec_overrides: Mapping[str, Any] | None = None,
    force: bool = False,
    device: str = "cpu",
    png: bool = True,
) -> GoalMap:
    """The goal map of the run's `which` model on the task's `GoalGrid`; see the module docstring.

    One deterministic episode per grid goal that the spec's `grid_filter` calls fair (`reachable`); the others get a row
    without results. Every episode resets with the grid's `start_seed` and `options={"goal": goal}`.
    spec_overrides: as for `benchmark`; `{"grid": {...}}` sets or changes the grid.
    png: also draw eval/goal_map_<which>.png (matplotlib).

    Raises FileNotFoundError for a missing run or model, ValueError for a task without a grid.
    """
    run = Path(run)
    if not (run / "config.json").is_file():
        raise FileNotFoundError(f"No run at {run}: it has no config.json.")
    config = load_config(run)
    spec = eval_spec(config["env_id"])
    if spec_overrides:
        spec = spec.with_overrides(spec_overrides)
    if spec.grid is None:
        raise ValueError(
            f"{config['env_id']} has no goal grid (EvalSpec.grid): set one with "
            '--spec-kwargs \'{"grid": {"radius": [lo, hi, n], "height": [lo, hi, n], "angle": [lo, hi, n]}}\''
        )
    path = model_file(run, which)
    if not path.is_file():
        hint = " (no evaluation finished yet; map the final model instead)" if which == "best" else ""
        raise FileNotFoundError(f"No model at {path}{hint}")

    grid = spec.grid
    git = git_commits()
    key = goal_map_key(which=which, grid=grid.to_dict(), spec=spec, model_sha256=_sha256(path), git=git)
    csv_path, json_path, png_path = goal_map_paths(run, which)
    stored = read_goal_map(run, which)
    if (
        not force
        and is_current(stored, key, GOAL_MAP_FORMAT)
        and csv_path.is_file()
        and (png_path.is_file() or not png)
    ):
        return GoalMap(run, which, read_rows(csv_path), stored, cached=True)

    policy, _ = load_policy(run, which, device)
    env = make_env(config["env_id"], {**config["env_kwargs"], **spec.env_kwargs}, run_limits(config))
    start = time.perf_counter()
    try:
        cells, points = grid.cells(), grid.points()
        reachable = (
            np.ones(len(points), dtype=bool)
            if spec.grid_filter is None
            else np.asarray(spec.grid_filter(env, points), dtype=bool)
        )
        resets = ((grid.start_seed, {"goal": point.tolist()}) for point in points[reachable])
        recorded = iter(run_episodes(env, policy, resets))
        success_m = getattr(env.unwrapped, "success_m", None)
    finally:
        env.close()
    wall_time_s = time.perf_counter() - start

    rows = []
    for i, ((radius, height, angle), point, fair) in enumerate(zip(cells, points, reachable, strict=True)):
        row = {
            "cell": i,
            "radius": float(radius),
            "height": float(height),
            "angle": float(angle),
            "goal_x": float(point[0]),
            "goal_y": float(point[1]),
            "goal_z": float(point[2]),
            "reachable": bool(fair),
        }
        values = spec.evaluate(next(recorded)) if fair else dict.fromkeys(spec.metric_names())
        rows.append(row | {name: value for name, value in values.items() if name not in GRID_COLUMNS})

    n = int(reachable.sum())
    k = sum(bool(row["success"]) for row in rows if row["reachable"])
    success = None
    if n and all(row["success"] is not None for row in rows if row["reachable"]):
        lower, upper = wilson_interval(k, n)
        success = {"rate": k / n, "successes": k, "episodes": n, "ci95": [lower, upper], "interval": "wilson"}
    distances = [row.get("final_distance") for row in rows if row["reachable"]]
    summary = {
        "format": GOAL_MAP_FORMAT,
        "run": run.name,
        "which": which,
        "model": path.relative_to(run).as_posix(),
        "model_sha256": key["model_sha256"],
        "env_id": config["env_id"],
        "spec": spec.describe(),
        "grid": grid.to_dict(),
        "shape": list(grid.shape),
        "cells": len(rows),
        "reachable": n,
        "success": success,
        "final_distance": describe(distances, ("mean", "median", "p90", "max")),
        "success_m": success_m,
        "seeds": [grid.start_seed],
        "env_steps": int(sum(row["length"] or 0 for row in rows)),
        "wall_time_s": round(wall_time_s, 2),
        "date": datetime.now().isoformat(timespec="seconds"),
        "git": git,
        "versions": versions(),
        "key": key,
    }
    csv_path.parent.mkdir(exist_ok=True)
    metrics = [name for name in spec.metric_names() if name not in GRID_COLUMNS]  # reach's goal_x... are the grid's
    write_rows(csv_path, rows, [*GRID_COLUMNS, *metrics])
    write_json(json_path, summary)
    if png:
        from so101_rl.plots import goal_map_figure

        goal_map_figure(rows, summary, png_path)
    return GoalMap(run, which, rows, summary)
