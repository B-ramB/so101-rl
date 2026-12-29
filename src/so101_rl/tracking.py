"""How well the arm follows its commands: a recorded run against the sim given the same commands.

`so101-rl-play --goal` records every step (validation/<kind>_<date>.rrd): what was sent to the arm and what it
measured. `replay` sends the same commands to `MujocoFollower`, from the same start pose. The policy plays no part in
that, so any difference between the recording and the replay comes from the arm itself: servo stiffness, friction, delay.

    record, path = find_record(Path("runs/<name>"))
    result = compare(read_motion(path), record["goals"], record["settings"]["control_hz"])
    print(format_comparison(result, record["kind"]))

Everything here is computed from the measured joint angles, so an error in the calibration or the joint offsets does not
show. Only a ruler shows that (docs/real-arm.md).
"""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import rerun as rr
from so101.conventions import JOINTS
from so101.sim.follower import MujocoFollower

from so101_rl.envs.reach import SCENE
from so101_rl.runs import VALIDATION_DIR
from so101_rl.sim import ARM_JOINTS, SUFFIX, Kinematics, install_scene

HOLD_S = 0.5  # the end of each goal, where the arm should stand still
STILL = 0.02  # rad: a joint target that moved more than this during HOLD_S was not holding
MAX_WAIT_S = 5.0  # a longer pause between two steps (the ruler question) is replayed as this long: the arm has settled
MIN_TRAVEL = 0.1  # rad: the lag of a joint whose command moved less than this is not measurable
MAX_LAG_S = 0.5
LAG_STEP_S = 0.005

_ARM = [JOINTS.index(joint) for joint in ARM_JOINTS]


@dataclass(frozen=True)
class Motion:
    """What the arm was sent and what it measured, per control step: `time` (n, s), the rest (n, 6), rad, as JOINTS."""

    time: np.ndarray
    sent: np.ndarray
    measured: np.ndarray


@dataclass(frozen=True)
class Hold:
    """The last HOLD_S of one goal, averaged. `*_error`: measured - sent per arm joint (5, rad). `*_tip`: m, from FK."""

    goal: tuple[float, float, float]
    still: bool  # the command stood still; otherwise the errors also contain lag
    recorded_error: np.ndarray
    replay_error: np.ndarray
    sent_tip: np.ndarray
    recorded_tip: np.ndarray
    replay_tip: np.ndarray


@dataclass(frozen=True)
class Comparison:
    holds: list[Hold]
    recorded_lag: dict[str, float | None]  # per arm joint, s; None when it hardly moved
    replay_lag: dict[str, float | None]


# --- reading ------------------------------------------------------------------------------------------------------


def find_record(path: Path) -> tuple[dict[str, Any], Path]:
    """A validation record and its Rerun recording, from the record (.json) or a run folder (its newest `--real` record
    that has a recording)."""
    path = Path(path)
    if path.is_dir():
        for candidate in sorted((path / VALIDATION_DIR).glob("real_*.json"), reverse=True):
            record = json.loads(candidate.read_text())
            recording = _recording(record, candidate)
            if recording is not None:
                return record, recording
        raise FileNotFoundError(
            f"No recorded real run in {path / VALIDATION_DIR}. Make one with: "
            f"uv run so101-rl-play {path} --real --goal X Y Z ... (or give a sim_<date>.json)"
        )
    record = json.loads(path.read_text())
    recording = _recording(record, path)
    if recording is None:
        raise FileNotFoundError(f"{path} has no Rerun recording: played with --no-save, or before recordings existed.")
    return record, recording


def _recording(record: Mapping[str, Any], path: Path) -> Path | None:
    """The record's .rrd: relative to the run folder, or where --save put it. None when there is none."""
    name = record.get("rerun")
    if not name:
        return None
    return next((p for p in (path.parent.parent / name, Path(name)) if p.is_file()), None)


def read_motion(path: Path) -> Motion:
    """The commands and measurements in a recording of so101-core's `Visualizer`."""
    wanted = {f"/joints/{joint}/position/{name}": (name, joint) for name in ("sent", "measured") for joint in JOINTS}
    found: dict[tuple[str, str], list[tuple[int, float]]] = {key: [] for key in wanted.values()}
    for chunk in rr.chunk.RrdReader(path).stream().to_chunks():
        if chunk.entity_path not in wanted:
            continue
        batch = chunk.to_record_batch()
        if "Scalars:scalars" not in batch.schema.names or "time" not in batch.schema.names:
            continue  # the static line styles
        nanoseconds = batch.column("time").cast("int64").to_pylist()
        values = [value[0] for value in batch.column("Scalars:scalars").to_pylist()]
        found[wanted[chunk.entity_path]] += zip(nanoseconds, values, strict=True)

    lengths = {len(points) for points in found.values()}
    if len(lengths) != 1 or lengths == {0}:
        raise ValueError(f"{path} does not have a sent and a measured position for every joint at every step.")
    series = {key: np.array(sorted(points)) for key, points in found.items()}
    return Motion(
        time=series["sent", JOINTS[0]][:, 0] / 1e9,
        sent=np.column_stack([series["sent", joint][:, 1] for joint in JOINTS]),
        measured=np.column_stack([series["measured", joint][:, 1] for joint in JOINTS]),
    )


# --- comparing ----------------------------------------------------------------------------------------------------


def replay(motion: Motion, control_hz: int, robot: MujocoFollower | None = None) -> np.ndarray:
    """The joint positions (n, 6) the sim measures when it gets the commands of `motion`, starting at its first pose.

    When the recording paused between two steps (the ruler question), the sim holds the last command that long too.
    The pose before the first command is not recorded, so the replay starts from the first measurement. While the arm
    moves, the sim's stiff servos ripple by about 0.3 degrees and the replay may do so in another phase; once the
    command stands still, both settle in the same pose.
    robot: the simulated arm, not connected yet; default the one the reach policies trained on.
    """
    robot = robot if robot is not None else MujocoFollower(control_hz=control_hz, scene=install_scene(SCENE))
    keys = [f"{joint}{SUFFIX}" for joint in JOINTS]
    commands = [dict(zip(keys, map(float, row), strict=True)) for row in motion.sent]
    pauses = np.rint(np.minimum(np.diff(motion.time, prepend=motion.time[0]), MAX_WAIT_S) * control_hz).astype(int) - 1
    measured = np.empty_like(motion.measured)
    with robot:
        for joint, position in zip(JOINTS, motion.measured[0], strict=True):
            robot.data.qpos[robot.model.joint(joint).qposadr[0]] = position
        mujoco.mj_forward(robot.model, robot.data)
        for i, command in enumerate(commands):
            for _ in range(pauses[i]):
                robot.send_action(commands[i - 1])
            robot.send_action(command)
            observation = robot.get_observation()
            measured[i] = [observation[key] for key in keys]
    return measured


def lag(time: np.ndarray, sent: np.ndarray, measured: np.ndarray) -> float | None:
    """How far one joint runs behind its command (s): the shift of the command that fits the measurements best, apart
    from a constant offset. None when the command moved less than MIN_TRAVEL."""
    late = time >= time[0] + MAX_LAG_S  # the steps that have a command for every shift
    if np.ptp(sent) < MIN_TRAVEL or late.sum() < 2:
        return None
    shifts = np.arange(0.0, MAX_LAG_S + LAG_STEP_S / 2, LAG_STEP_S)
    spread = [np.var(measured[late] - np.interp(time[late] - shift, time, sent)) for shift in shifts]
    return float(shifts[int(np.argmin(spread))])


def compare(
    motion: Motion, goals: Sequence[Mapping[str, Any]], control_hz: int, robot: MujocoFollower | None = None
) -> Comparison:
    """`motion` against its `replay`. goals: a validation record's goals (`goal`, and the `steps` it took)."""
    if sum(goal["steps"] for goal in goals) > len(motion.time):
        raise ValueError(f"The recording has only {len(motion.time)} steps, fewer than its record's goals took.")
    replayed = replay(motion, control_hz, robot)
    kinematics = Kinematics()

    def tip(pose: np.ndarray) -> np.ndarray:
        return kinematics.ee_position(dict(zip(JOINTS, pose, strict=True)))

    holds, end = [], 0
    for goal in goals:
        start, end = end, end + goal["steps"]
        window = slice(max(start, end - round(HOLD_S * control_hz)), end)
        sent, recorded, simulated = (values[window].mean(axis=0) for values in (motion.sent, motion.measured, replayed))
        holds.append(
            Hold(
                goal=tuple(goal["goal"]),
                still=bool(np.ptp(motion.sent[window][:, _ARM], axis=0).max() <= STILL),
                recorded_error=(recorded - sent)[_ARM],
                replay_error=(simulated - sent)[_ARM],
                sent_tip=tip(sent),
                recorded_tip=tip(recorded),
                replay_tip=tip(simulated),
            )
        )

    def lags(measured: np.ndarray) -> dict[str, float | None]:
        return {j: lag(motion.time, motion.sent[:, i], measured[:, i]) for j, i in zip(ARM_JOINTS, _ARM, strict=True)}

    return Comparison(holds, lags(motion.measured), lags(replayed))


# --- printing -----------------------------------------------------------------------------------------------------


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    """A markdown table with aligned columns, so it also reads in a terminal."""
    cells = [list(header), *map(list, rows)]
    widths = [max(3, *(len(line[i]) for line in cells)) for i in range(len(header))]
    lines = ["| " + " | ".join(c.ljust(w) for c, w in zip(line, widths, strict=True)) + " |" for line in cells]
    return "\n".join([lines[0], "|" + "|".join("-" * (w + 2) for w in widths) + "|", *lines[1:]])


def format_comparison(result: Comparison, kind: str) -> str:
    """The comparison as markdown. kind: what was recorded, "real" or "sim" (the record's `kind`)."""
    still = [hold for hold in result.holds if hold.still]

    def name(i: int, hold: Hold) -> str:
        return f"{i} ({', '.join(f'{v:.2f}' for v in hold.goal)})" + ("" if hold.still else " *")

    def degrees(error: np.ndarray) -> list[str]:
        return [f"{v:+.2f}" for v in np.degrees(error)]

    def millimetres(hold: Hold) -> list[float]:
        above_command = [(tip - hold.sent_tip)[2] * 1000 for tip in (hold.recorded_tip, hold.replay_tip)]
        return [(hold.sent_tip[2] - hold.goal[2]) * 1000, *above_command]

    def milliseconds(lags: Mapping[str, float | None]) -> list[str]:
        return ["-" if value is None else f"{value * 1000:.0f}" for value in lags.values()]

    joints, heights = [], []
    for i, hold in enumerate(result.holds, start=1):
        joints.append([name(i, hold), kind, *degrees(hold.recorded_error)])
        joints.append(["", "replay", *degrees(hold.replay_error)])
        heights.append([name(i, hold), *(f"{v:+.1f}" for v in millimetres(hold))])
    if still:
        joints.append(["mean", kind, *degrees(np.mean([hold.recorded_error for hold in still], axis=0))])
        joints.append(["", "replay", *degrees(np.mean([hold.replay_error for hold in still], axis=0))])
        heights.append(["mean", *(f"{v:+.1f}" for v in np.mean([millimetres(hold) for hold in still], axis=0))])

    parts = [
        f"Joint error at the end of each goal: measured - sent, degrees (mean of the last {HOLD_S:g} s)",
        _table(["Goal", "Arm", *ARM_JOINTS], joints),
        f"Tip height at the end of each goal, mm. `sent` is where the commands put the tip; {kind} - sent is the arm's sag",
        _table(["Goal", "sent - goal", f"{kind} - sent", "replay - sent"], heights),
        "Lag of the measured joints behind the command, ms",
        _table(
            ["Arm", *ARM_JOINTS],
            [[kind, *milliseconds(result.recorded_lag)], ["replay", *milliseconds(result.replay_lag)]],
        ),
    ]
    if len(still) < len(result.holds):
        parts.append("* the command was still moving, so its errors also contain lag; not in the mean")
    return "\n\n".join(parts)
