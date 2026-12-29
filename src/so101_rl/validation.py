"""Validation records: what a policy did at chosen goals, in the sim or on the real arm, kept in its run folder.

`so101-rl-play --real --goal ...` writes `validation/real_<date>.json`, and `--sim` with the same `--goal` flags
writes `validation/sim_<date>.json`, so sim and real can be compared goal by goal. A real record makes the run
`real-tested` (so101_rl.runs), and `so101-rl-runs` shows the latest one's success and error. The Rerun recording of the
same steps is next to it, under the same name (`.rrd`).

    recorder = ValidationRecorder(robot, success_m=0.02)
    run_policy(robot, model, io, goals, hz, seconds, on_step=recorder.step, on_result=recorder.result_of(io))
    path = recorder.write(run, "real", model_file=..., limits=limits, settings=..., hardware=hardware_files())

A record has, per goal: the goal, the tip from FK of the measured joints, the distance, whether it was reached, the
ruler measurement if one was entered, and how often SafeFollower changed the policy's command (clamped or held). Then
what it ran with: the model's sha256, the safety.json used (its hash and limits), and on the real arm the hashes of
the follower's calibration file and of visualization.json (the joint mapping), plus the code commits.
"""

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from so101_rl.runs import VALIDATION_DIR, refresh_status, write_json

RECORD_FORMAT = 1
KINDS = ("real", "sim")
CHANGED_TOLERANCE = 1e-9  # rad: SafeFollower changed a command by more than this


def sha256(path: Path) -> str | None:
    """The file's sha256, or None when it does not exist."""
    path = Path(path)
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _in_run(path: Path, run: Path) -> str:
    """`path` relative to the run folder when it is inside it."""
    path = Path(path)
    return path.relative_to(run).as_posix() if path.is_relative_to(run) else str(path)


def _file(path: Path) -> dict[str, str | None]:
    from so101.utils.paths import pretty

    return {"path": str(pretty(path)), "sha256": sha256(path)}


def hardware_files() -> dict[str, Any]:
    """The real arm's configuration files as hashes: the follower's calibration (named in arm_config.json) and
    visualization.json (the joint mapping between the arm's degrees and model radians). None for a missing file."""
    from so101.utils.paths import CALIBRATION_DIR, CONFIG_PATH, VIS_CONFIG_PATH

    calibration = None
    try:
        follower_id = json.loads(CONFIG_PATH.read_text())["follower"]["id"]
        calibration = _file(CALIBRATION_DIR / f"{follower_id}.json") | {"follower_id": follower_id}
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return {"arm_config": _file(CONFIG_PATH), "calibration": calibration, "joint_mapping": _file(VIS_CONFIG_PATH)}


def ask_ruler_cm(goal_text: str) -> float | None:
    """Ask for the ruler's tip-to-goal distance in cm; Enter skips."""
    while True:
        answer = input(f"  ruler, tip to goal [{goal_text}] in cm (Enter to skip): ").strip().replace(",", ".")
        if not answer:
            return None
        try:
            value = float(answer)
        except ValueError:
            print("  a number in cm, e.g. 1.5")
            continue
        if value >= 0 and np.isfinite(value):
            return value
        print("  a distance of 0 cm or more")


class ValidationRecorder:
    """Collects what `run_policy` did at each goal, for a validation record.

    robot: the follower `run_policy` drives; a `SafeFollower`'s `last_held` counts held steps.
    success_m: the run's success radius. ask_ruler: called after each goal with its text; returns cm or None.
    """

    def __init__(self, robot: Any, success_m: float, ask_ruler: Callable[[str], float | None] | None = None):
        self.robot = robot
        self.success_m = float(success_m)
        self.ask_ruler = ask_ruler
        self.goals: list[dict[str, Any]] = []
        self._changed = self._held = self._steps = 0
        self.started = datetime.now()

    def step(self, step) -> None:
        """`run_policy`'s on_step: count the steps where SafeFollower changed the command."""
        self._steps += 1
        if any(
            key in step.sent and abs(float(step.sent[key]) - float(value)) > CHANGED_TOLERANCE
            for key, value in step.requested.items()
        ):
            self._changed += 1
        if getattr(self.robot, "last_held", False):
            self._held += 1

    def result(self, i: int, goal: Sequence[float], distance: float, tip: Sequence[float]) -> None:
        """After goal i: its goal, tip, distance, the ruler (when asked) and the interventions since the last goal."""
        goal = [float(v) for v in goal]
        ruler = self.ask_ruler(", ".join(f"{v:.3f}" for v in goal)) if self.ask_ruler is not None else None
        self.goals.append(
            {
                "goal": goal,
                "tip": [float(v) for v in tip],
                "distance_m": float(distance),
                "reached": bool(distance < self.success_m),
                "ruler_cm": ruler,
                "steps": self._steps,
                "safety": {"changed_steps": self._changed, "held_steps": self._held},
            }
        )
        self._changed = self._held = self._steps = 0

    def result_of(self, io) -> Callable[[int, np.ndarray, float], None]:
        """An on_result for `run_policy` that reads the tip from `io` (`ReachIO.ee`, FK of the measured joints)."""
        return lambda i, goal, distance: self.result(i, goal, distance, io.ee)

    def path(self, run: Path, kind: str, suffix: str = ".json") -> Path:
        """`<run>/validation/<kind>_<date><suffix>`: the record, or with ".rrd" the Rerun recording that goes with it."""
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {list(KINDS)}, got {kind!r}")
        return Path(run) / VALIDATION_DIR / f"{kind}_{self.started:%Y%m%d-%H%M%S}{suffix}"

    def summary(self) -> dict[str, Any]:
        n = len(self.goals)
        distances = [g["distance_m"] for g in self.goals]
        rulers = [g["ruler_cm"] for g in self.goals if g["ruler_cm"] is not None]
        reached = sum(g["reached"] for g in self.goals)
        return {
            "goals": n,
            "reached": reached,
            "success": reached / n if n else None,
            "mean_distance_m": float(np.mean(distances)) if n else None,
            "max_distance_m": float(np.max(distances)) if n else None,
            "measured": len(rulers),
            "mean_ruler_cm": float(np.mean(rulers)) if rulers else None,
            "changed_steps": sum(g["safety"]["changed_steps"] for g in self.goals),
            "held_steps": sum(g["safety"]["held_steps"] for g in self.goals),
        }

    def write(
        self,
        run: Path,
        kind: str,
        *,
        model_file: Path,
        planned: int,
        safety: Mapping[str, Any],
        settings: Mapping[str, Any],
        hardware: Mapping[str, Any] | None = None,
        recording: Path | None = None,
    ) -> Path | None:
        """Write `validation/<kind>_<date>.json` and refresh the run's status; None when no goal finished.

        planned: the goals asked for (fewer finished means it was stopped). safety: `{"path", "sha256", "limits"}` of
        the safety.json used. settings: the run's control_hz, seconds per goal, success_m, task workspace.
        recording: the Rerun recording (.rrd) of these goals, if there is one.
        """
        path = self.path(run, kind)
        if not self.goals:
            return None
        from so101_rl.training import git_commits, versions

        run = Path(run)
        record = {
            "format": RECORD_FORMAT,
            "kind": kind,
            "run": run.name,
            "date": self.started.isoformat(timespec="seconds"),
            "model": _in_run(model_file, run),
            "model_sha256": sha256(model_file),
            "planned_goals": planned,
            "interrupted": len(self.goals) < planned,
            "summary": self.summary(),
            "goals": self.goals,
            "settings": dict(settings),
            "safety": dict(safety),
            "hardware": dict(hardware) if hardware is not None else None,
            "rerun": _in_run(recording, run) if recording is not None else None,
            "git": git_commits(),
            "versions": versions(),
        }
        path.parent.mkdir(exist_ok=True)
        write_json(path, record)
        refresh_status(run)
        return path
