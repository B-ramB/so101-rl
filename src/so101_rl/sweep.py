"""Sweeps: a base run config plus a grid, expanded into named runs that `so101-rl-sweep` trains and benchmarks.

    # sweep.yaml
    name: action-cost
    base:                         # RunConfig fields (so101_rl.training): what every run shares
      steps: 60000
    grid:                         # every combination; dotted keys reach into env_kwargs / algo_kwargs
      algo: [sac, td3]
      env_kwargs.action_cost: [0, 0.05]
      seed: [0, 1, 2]
    benchmark: 100                # held-out benchmark episodes per run (so101-rl-eval); 0 = none

    sweep = load_sweep("sweep.yaml")
    runs = expand(sweep)          # 12 PlannedRuns: action-cost-sac-action_cost0-s0, ...

Run names are `<sweep>-<setting>-s<seed>`: the setting names every grid value except the seed, string values as they
are (`sac`), others after their key (`action_cost0.05`). Every run is tagged `sweep:<name>`.

`plan` decides per run what to do, so a stopped sweep resumes: a finished run is skipped (or only benchmarked, when
its benchmark is missing), a run of this sweep that was interrupted is deleted and trained again, and a folder that
is not this sweep's is never touched.
"""

import copy
import dataclasses
import itertools
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from so101_rl.runs import INCOMPLETE, INTERRUPTED, RUNNING, read_run

NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
KWARGS_FIELDS = ("env_kwargs", "algo_kwargs")
SEED = "seed"
DEFAULT_BENCHMARK = 100
SWEEP_KEYS = ("name", "base", "grid", "benchmark", "notes")

# What `plan` does with a run
TRAIN = "train"  # no folder yet
RETRAIN = "retrain"  # this sweep's run, interrupted: delete the folder, train again
BENCHMARK = "benchmark"  # trained, the benchmark is missing
SKIP = "skip"  # done
BLOCKED = "blocked"  # a folder this sweep may not touch: not its own, unreadable, or still running


class SweepError(ValueError):
    """A sweep file that would not make valid runs."""


@dataclasses.dataclass(frozen=True)
class Sweep:
    name: str
    base: Mapping[str, Any]
    grid: Mapping[str, Sequence[Any]]
    benchmark: int = DEFAULT_BENCHMARK
    notes: str = ""
    source: Path | None = None

    @property
    def tag(self) -> str:
        return f"sweep:{self.name}"


@dataclasses.dataclass(frozen=True)
class PlannedRun:
    name: str
    setting: Mapping[str, Any]  # grid key -> value, the seed included
    fields: Mapping[str, Any]  # RunConfig fields

    @property
    def seed(self) -> int:
        return self.fields.get(SEED, 0)


def _run_config_fields() -> set[str]:
    from so101_rl.training import RunConfig

    return {f.name for f in dataclasses.fields(RunConfig)}


def parse_sweep(data: Any, source: Path | None = None) -> Sweep:
    """A `Sweep` from the YAML's data. Raises ValueError for anything that would not make valid runs."""
    if not isinstance(data, Mapping):
        raise SweepError("a sweep file must be a mapping with name, base and grid")
    unknown = sorted(set(data) - set(SWEEP_KEYS))
    if unknown:
        raise SweepError(f"unknown sweep keys {unknown}; expected some of {list(SWEEP_KEYS)}")
    name = data.get("name")
    if not isinstance(name, str) or not NAME_PATTERN.match(name):
        raise SweepError(f"name must be letters, digits, '.', '_' or '-', got {name!r}")
    base = data.get("base") or {}
    grid = data.get("grid") or {}
    if not isinstance(base, Mapping) or not isinstance(grid, Mapping):
        raise SweepError("base and grid must be mappings")
    allowed = _run_config_fields() - {"name"}
    bad = sorted(set(base) - allowed)
    if bad:
        raise SweepError(f"base: {bad} are not RunConfig fields; use some of {sorted(allowed)}")
    if "tags" in grid or "notes" in grid:
        raise SweepError("grid cannot vary tags or notes")
    for key, values in grid.items():
        top = key.split(".", 1)[0]
        if top not in allowed or ("." in key and top not in KWARGS_FIELDS) or (top in KWARGS_FIELDS and "." not in key):
            raise SweepError(
                f"grid key {key!r}: use a RunConfig field (algo, steps, seed, ...) or env_kwargs.<name> / "
                "algo_kwargs.<name>"
            )
        if not isinstance(values, list) or not values:
            raise SweepError(f"grid {key!r}: expected a non-empty list of values, got {values!r}")
        if len({json.dumps(v, sort_keys=True) for v in values}) != len(values):
            raise SweepError(f"grid {key!r}: a value is listed twice")
    benchmark = data.get("benchmark", DEFAULT_BENCHMARK)
    if not isinstance(benchmark, int) or isinstance(benchmark, bool) or benchmark < 0:
        raise SweepError(f"benchmark must be 0 (off) or a number of episodes, got {benchmark!r}")
    notes = data.get("notes") or ""
    if not isinstance(notes, str):
        raise SweepError("notes must be text")
    return Sweep(name, dict(base), {k: list(v) for k, v in grid.items()}, benchmark, notes, source)


def load_sweep(path: Path) -> Sweep:
    """Read and check a sweep file."""
    path = Path(path)
    try:
        data = yaml.safe_load(path.read_text())
    except yaml.YAMLError as e:
        raise SweepError(f"{path} is not valid YAML: {e}") from e
    return parse_sweep(data, path)


def _value_text(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "none"
    if isinstance(value, (int, float, str)):
        return str(value)
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_") or "_"


def setting_name(setting: Mapping[str, Any]) -> str:
    """The part of a run name for a grid point (the seed left out): `sac-action_cost0.05`; "" without other keys."""
    parts = []
    for key, value in setting.items():
        if key == SEED:
            continue
        leaf = key.rsplit(".", 1)[-1]
        parts.append(_slug(value) if isinstance(value, str) else _slug(f"{leaf}{_value_text(value)}"))
    return "-".join(parts)


def _set(fields: dict[str, Any], key: str, value: Any) -> None:
    """Set `key` (`algo`, `env_kwargs.action_cost`, `env_kwargs.workspace.z_min`) in the fields."""
    *path, leaf = key.split(".")
    target = fields
    for part in path:
        target = target.setdefault(part, {})
        if not isinstance(target, dict):
            raise SweepError(f"grid {key!r}: {part} is not a mapping in base")
    target[leaf] = copy.deepcopy(value)


def expand(sweep: Sweep) -> list[PlannedRun]:
    """Every combination of the grid over the base, in the grid's order (the last key changes fastest).

    Each becomes a valid `RunConfig` (checked here) with the sweep's tag. Raises ValueError for a bad combination or
    two runs with the same name.
    """
    from so101_rl.training import RunConfig

    keys = list(sweep.grid)
    if SEED not in keys:
        keys.append(SEED)
    values = [sweep.grid.get(key, [sweep.base.get(SEED, 0)]) for key in keys]
    runs, names = [], set()
    for combination in itertools.product(*values):
        setting = dict(zip(keys, combination, strict=True))
        fields = copy.deepcopy(dict(sweep.base))
        for key, value in setting.items():
            _set(fields, key, value)
        seed = fields.get(SEED, 0)
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise SweepError(f"seed must be an integer, got {seed!r}")
        middle = setting_name(setting)
        name = f"{sweep.name}-{middle}-s{seed}" if middle else f"{sweep.name}-s{seed}"
        if name in names:
            raise SweepError(f"two runs would be named {name}; make the grid values distinct")
        names.add(name)
        fields["name"] = name
        fields["tags"] = list(dict.fromkeys([*(fields.get("tags") or []), sweep.tag]))
        if sweep.notes and not fields.get("notes"):
            fields["notes"] = sweep.notes
        try:
            RunConfig(**fields)
        except (TypeError, ValueError) as e:
            raise SweepError(f"{name}: {e}") from e
        runs.append(PlannedRun(name, setting, fields))
    return runs


def plan(sweep: Sweep, runs: Sequence[PlannedRun], runs_dir: Path) -> list[tuple[PlannedRun, str, str]]:
    """(run, action, why) for every run: what `so101-rl-sweep` will do with it now (see the module docstring)."""
    decisions = []
    for run in runs:
        folder = Path(runs_dir) / run.name
        if not folder.exists():
            decisions.append((run, TRAIN, ""))
            continue
        row = read_run(folder)
        if row["status"] == INCOMPLETE:
            decisions.append((run, BLOCKED, f"{folder} exists without a readable config.json; delete it to rerun"))
        elif sweep.tag not in row["tags"]:
            decisions.append((run, BLOCKED, f"{folder} exists and is not part of sweep {sweep.name}"))
        elif row["status"] == RUNNING:
            decisions.append((run, BLOCKED, "still training (another so101-rl-sweep?)"))
        elif row["status"] == INTERRUPTED:
            decisions.append((run, RETRAIN, "interrupted: its folder is deleted and it trains again"))
        elif sweep.benchmark and row["benchmark_success"] is None and row["benchmark_which"] is None:
            decisions.append((run, BENCHMARK, "trained, not benchmarked yet"))
        else:
            decisions.append((run, SKIP, row["status"]))
    return decisions


def train_args(run: PlannedRun, runs_dir: Path, benchmark: int, rerun: bool = False) -> list[str]:
    """`so101-rl-train` arguments for the run."""
    fields = run.fields
    flags = {
        "env": "--env",
        "algo": "--algo",
        "steps": "--steps",
        "n_envs": "--n-envs",
        "seed": "--seed",
        "device": "--device",
        "eval_every": "--eval-every",
        "eval_episodes": "--eval-episodes",
        "name": "--name",
        "notes": "--notes",
    }
    args = []
    for field, flag in flags.items():
        if fields.get(field) is not None and fields.get(field) != "":
            args += [flag, str(fields[field])]
    for field in KWARGS_FIELDS:
        if fields.get(field):
            args += [f"--{field.replace('_', '-')}", json.dumps(fields[field], sort_keys=True)]
    for tag in fields.get("tags") or []:
        args += ["--tag", tag]
    args += ["--runs-dir", str(runs_dir), "--benchmark", str(benchmark)]
    if not rerun:
        args.append("--no-rerun")
    return args
