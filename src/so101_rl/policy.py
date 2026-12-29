"""A trained run: its policy and config, and the loop that runs a reach policy on any follower, sim or real.

    model, config = load_run("runs/reach-sac-s0", best=True)
    env = make_run_env(config, render_mode="human")            # a Gymnasium env as the run trained on

`run_policy` drives any `so101.robot.Follower` through `ReachIO`, without a Gymnasium env: the loop `so101-rl-play`
runs in the sim, and the one the real arm will run (#6).

    limits = SafetyLimits.load()                               # the current so101_config/safety.json
    limit_differences(run_limits(config), limits)              # [] when the run trained with the same limits
    settings = reach_settings(config)                          # the run's env kwargs over ReachEnv's defaults
    io = make_reach_io(settings, limits)
    robot = SafeFollower(MujocoFollower(scene=install_scene(SCENE)), limits, workspace=settings["workspace"])
    distances = run_policy(robot, model, io, random_goals(io, settings["goal_region"], n=10), 30, 4.0)

Goals you choose yourself (`so101-rl-play --goal`) are checked first: `goal_problems` lists the ones outside the region
the run trained on or outside the workspace.
"""

import contextlib
import inspect
import itertools
import math
import signal
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Protocol

import gymnasium as gym
import numpy as np
from so101.conventions import JOINTS
from so101.robot import Follower
from so101.safety import SafeFollower, SafetyLimits, Workspace
from stable_baselines3.common.base_class import BaseAlgorithm

from so101_rl.envs.reach import REACH_GOAL_REGION, ReachEnv, ReachIO, sample_goal
from so101_rl.sim import SUFFIX, Kinematics
from so101_rl.training import ALGOS, load_config, make_env, make_env_kwargs

REACH_ENV = "So101Reach-v0"
RETURN_STEP = 0.03  # rad per command for the slow move to the rest pose at the end (`run_policy(return_step=...)`)
RETURN_TOLERANCE = 0.05  # rad: every joint this close to the pose counts as there (as SafeFollower.rest)
RETURN_SETTLE_S = 1.0  # after the ramp, wait at most this long for the arm to get there
# s: a SIGINT this soon after the last one is the same Ctrl+C. `uv run` forwards the terminal's SIGINT to the command,
# which already got it from the terminal, so one Ctrl+C arrives twice (uv 0.13), a few ms apart.
SAME_CTRL_C_S = 0.5


class Policy(Protocol):
    """What `run_policy` needs of a model: SB3's `predict`."""

    def predict(self, observation: np.ndarray, deterministic: bool = False) -> tuple[np.ndarray, Any]: ...


@dataclass(frozen=True)
class PolicyStep:
    """One step of `run_policy`, as `on_step` gets it: what the policy chose, sent, and got back."""

    step: int  # counted from 0 over all goals
    goal_index: int
    goal: np.ndarray  # m, base frame
    action: np.ndarray  # the policy's output, in [-1, 1] per arm joint
    requested: dict[str, float]  # what was sent to the follower (`io.act(action)`), rad, gripper included
    sent: dict[str, float]  # what the follower passed on: `send_action`'s return (SafeFollower's, after its checks)
    measured: dict[str, Any]  # the follower's observation after the step
    obs: np.ndarray  # what the policy sees of it (`io.observe`): 19 values
    distance: float  # tip to goal after the step, m


def model_path(run: Path, best: bool = False) -> Path:
    """`runs/<name>/best/best_model.zip` (best) or `runs/<name>/model.zip`."""
    run = Path(run)
    return run / "best" / "best_model.zip" if best else run / "model.zip"


def load_run(run: Path, best: bool = False, device: str = "cpu") -> tuple[BaseAlgorithm, dict]:
    """The SB3 model of a run folder and its config.json. `best` loads the best model by eval reward."""
    run = Path(run)
    config = load_config(run)
    path = model_path(run, best)
    if not path.is_file():
        hint = " (no evaluation finished yet; load the final model instead)" if best else ""
        raise FileNotFoundError(f"No model at {path}{hint}")
    return ALGOS[config["algo"]].load(path, device=device), config


def run_limits(config: dict) -> SafetyLimits:
    """The safety limits the run was trained with (config.json), not the current safety.json."""
    return SafetyLimits.from_dict(config["safety_limits"])


def make_run_env(config: dict, limits: SafetyLimits | None = None, **overrides) -> gym.Env:
    """An env as the run trained on: its env id and env kwargs, with `limits` (default: the run's own)."""
    return make_env(
        config["env_id"], config["env_kwargs"], limits if limits is not None else run_limits(config), **overrides
    )


def limit_differences(trained: SafetyLimits, current: SafetyLimits) -> list[str]:
    """What differs between the limits a run trained with and `current`, as `"<key>: <trained> -> <current>"` lines.

    Only the limits the policy's commands depend on: joint limits, max step and workspace. The rest pose is left out:
    it only matters when disconnecting, and recording one on the real arm should not set every run apart.
    """
    lines = []
    for field in ("joint_limits", "max_step"):
        before, after = getattr(trained, field), getattr(current, field)
        lines += [f"{field}.{j}: {_value(before[j])} -> {_value(after[j])}" for j in JOINTS if before[j] != after[j]]
    for bound in fields(Workspace):
        before, after = getattr(trained.workspace, bound.name), getattr(current.workspace, bound.name)
        if before != after:
            lines.append(f"workspace.{bound.name}: {_value(before)} -> {_value(after)}")
    return lines


def _value(value: Any) -> str:
    if value is None:
        return "none"
    return str(list(value)) if isinstance(value, tuple) else str(value)


def reach_settings(config: dict) -> dict[str, Any]:
    """The `ReachEnv` parameters a run trained with: its env kwargs over the env's defaults.

    `workspace` and `goal_region` are `Workspace`s (or None). Raises a ValueError for a run of another env.
    """
    if config["env_id"].rsplit(":", 1)[-1] != REACH_ENV:
        raise ValueError(f"{config.get('name', 'This run')} trained on {config['env_id']}; only {REACH_ENV} runs play.")
    settings = {name: parameter.default for name, parameter in inspect.signature(ReachEnv).parameters.items()}
    kwargs = make_env_kwargs(config["env_kwargs"])
    unknown = sorted(set(kwargs) - set(settings))
    if unknown:
        raise ValueError(f"env_kwargs {unknown} are not parameters of ReachEnv")
    return settings | kwargs


def make_reach_io(settings: dict[str, Any], limits: SafetyLimits, kinematics: Kinematics | None = None) -> ReachIO:
    """`ReachIO` as the run used it (`action_scale`, task `workspace` from `settings`), on `limits`.

    Pass the current safety.json (`SafetyLimits.load()`): that is what `SafeFollower` enforces. A ValueError means
    the run's `action_scale` does not fit those limits.
    """
    return ReachIO(limits, settings["action_scale"], settings["workspace"], kinematics)


def random_goals(
    io: ReachIO, goal_region: Workspace = REACH_GOAL_REGION, seed: int | None = None, n: int | None = None
) -> Iterator[np.ndarray]:
    """`n` random goals (None: without end), sampled as the env samples them: reachable, the tip inside `goal_region`
    and the whole arm inside `io.limits.workspace`. The same seed gives the same goals."""
    rng = np.random.default_rng(seed)
    for _ in range(n) if n is not None else itertools.count():
        yield sample_goal(rng, io.kinematics, io.limits, goal_region, io.arm)


def goal_problems(
    goals: Iterable[Sequence[float]], goal_region: Workspace, workspace: Workspace, min_height: float | None = None
) -> list[str]:
    """What is wrong with goals chosen by hand, one line per problem; [] when every goal may be used.

    A goal must be three finite numbers (m, base frame), inside `goal_region` (where the run's goals came from in
    training, `reach_settings(config)["goal_region"]`) and inside `workspace` (the one SafeFollower enforces).
    min_height: the lowest goal z (m); it can only raise the region's `z_min`, never lower it.
    """
    region = goal_region.tightened(Workspace(z_min=min_height)) if min_height is not None else goal_region
    problems = []
    for i, goal in enumerate(goals, start=1):
        try:
            point = np.asarray(goal, dtype=np.float64)
        except (TypeError, ValueError):
            point = None
        if point is None or point.shape != (3,) or not np.all(np.isfinite(point)):
            problems.append(f"goal {i}: expected three finite numbers x y z in metres, got {goal!r}")
            continue
        where = ", ".join(f"{v:.3f}" for v in point)
        for name, bounds in (("the goal region the run trained on", region), ("the workspace", workspace)):
            reasons = _outside(point, bounds)
            if reasons:
                problems.append(f"goal {i} [{where}] m is outside {name}: {', '.join(reasons)}")
    return problems


def _outside(point: np.ndarray, workspace: Workspace) -> list[str]:
    """The bounds of `workspace` that `point` breaks, e.g. `["z 0.020 < 0.05"]`."""
    x, y, z = (float(v) for v in point)
    reasons = []
    for axis, value in (("x", x), ("y", y), ("z", z), ("r", math.hypot(x, y))):
        lower, upper = getattr(workspace, f"{axis}_min"), getattr(workspace, f"{axis}_max")
        if lower is not None and value < lower:
            reasons.append(f"{axis} {value:.3f} < {lower:g}")
        if upper is not None and value > upper:
            reasons.append(f"{axis} {value:.3f} > {upper:g}")
    return reasons


def run_policy(
    follower: Follower,
    model: Policy,
    io: ReachIO,
    goals: Iterable[Sequence[float]],
    control_hz: int,
    seconds_per_goal: float,
    realtime: bool = True,
    *,
    on_goal: Callable[[int, np.ndarray], None] | None = None,
    on_result: Callable[[int, np.ndarray, float], None] | None = None,
    on_step: Callable[[PolicyStep], None] | None = None,
    return_step: float | None = None,
) -> list[float]:
    """Connect `follower`, move the gripper tip to each goal in turn with `model`, then disconnect it.

    Returns the final tip-to-goal distance (m) for each goal finished.

    follower: any `so101.robot.Follower`; the real arm through `SafeFollower`. After connecting, `io` (`ReachIO`) is
        reset to the first observation, so the first step starts where the arm is.
    goals: tip positions (m, base frame), e.g. `random_goals(io)`. Each gets `seconds_per_goal`. Nothing is reset
        between goals: the arm moves on from where it is, as the real arm does.
    Per step: `model.predict(obs, deterministic=True)` -> `follower.send_action(io.act(action))` -> wait -> observe.
    realtime: pace the loop at `control_hz`. The wait comes before the observation, so the arm has moved on the command
        for a control step when the policy sees it, as in training: `MujocoFollower` moves inside `send_action`. (An
        arm read right after sending has not moved yet: the policy would act one step late.) False doesn't wait: as
        fast as the follower allows, for the sim without a viewer.
    on_goal(i, goal): called before goal i, e.g. to move the sim's goal marker. on_result(i, goal, distance): after it.
    on_step(PolicyStep): after every step, e.g. to plot what the policy asked for against what the arm did.
    return_step: at the end, first move the arm slowly to its rest pose (`limits.rest_pose` of a `SafeFollower`; the
        pose it started in when there is none): every joint target changes by at most `return_step` rad per command,
        at `control_hz` (`move_slowly`). None leaves the end to `SafeFollower.disconnect`, which moves at `max_step`.

    Ctrl+C ends the loop as running out of goals does: the arm still moves to its rest pose before disconnecting.
    Ctrl+C again skips that move, and the torque goes off where the arm is. Errors are raised after disconnecting.
    """
    with one_interrupt_per_ctrl_c():
        hooks = (on_goal, on_result, on_step)
        return _run_policy(follower, model, io, goals, control_hz, seconds_per_goal, realtime, *hooks, return_step)


def _run_policy(
    follower, model, io, goals, control_hz, seconds_per_goal, realtime, on_goal, on_result, on_step, return_step
) -> list[float]:
    steps = max(1, round(seconds_per_goal * control_hz))
    period = 1.0 / control_hz
    distances: list[float] = []
    count = 0  # steps over all goals
    start_pose: dict[str, float] | None = None
    try:
        follower.connect()
        first = follower.get_observation()
        start_pose = {joint: float(first[f"{joint}{SUFFIX}"]) for joint in JOINTS}
        io.reset(first)
        for i, goal in enumerate(goals):
            goal = np.asarray(goal, dtype=np.float64)
            if on_goal is not None:
                on_goal(i, goal)
            read_at = time.perf_counter()
            obs = io.observe(follower.get_observation(), goal)
            for _ in range(steps):
                action, _ = model.predict(obs, deterministic=True)
                requested = io.act(action)
                sent = follower.send_action(requested)
                if realtime:  # the arm moves on the command first, then it is read: what the policy trained with
                    time.sleep(max(read_at + period - time.perf_counter(), 0.0))
                    read_at = time.perf_counter()
                measured = follower.get_observation()
                obs = io.observe(measured, goal)
                if on_step is not None:
                    distance = float(np.linalg.norm(goal - io.ee))
                    on_step(PolicyStep(count, i, goal, np.asarray(action), requested, sent, measured, obs, distance))
                count += 1
            distance = float(np.linalg.norm(goal - io.ee))
            distances.append(distance)
            if on_result is not None:
                on_result(i, goal, distance)
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        returned = None
        if return_step is not None and start_pose is not None and follower.is_connected:
            returned = _return_slowly(follower, io, start_pose, return_step, control_hz, realtime)
        # "there": SafeFollower's own rest move finds the arm at its rest pose and ends at once, so it goes unannounced.
        _disconnect(follower, rest=returned != "skipped", announce=returned != "there")
    return distances


def move_slowly(
    follower: Follower,
    start: Mapping[str, float],
    pose: Mapping[str, float],
    control_hz: float,
    step: float = RETURN_STEP,
    realtime: bool = True,
) -> bool:
    """Move every joint in `pose` ({joint: rad}) from `start` (the last targets sent) to `pose` in a straight line in
    joint space, all joints arriving together, each target changing by at most `step` rad per command. Then wait up to
    `RETURN_SETTLE_S` for the measured joints to be within `RETURN_TOLERANCE`. Returns True when the arm got there.

    Through a `SafeFollower` every command still gets its clamp, step limit and workspace hold: a held move does not
    get there, and returns False. `realtime` paces the commands at `control_hz`.
    """
    if step <= 0:
        raise ValueError(f"step must be above 0, got {step}")
    joints = list(pose)
    begin = np.array([float(start[joint]) for joint in joints])
    end = np.array([float(pose[joint]) for joint in joints])
    ramp = max(1, math.ceil(float(np.max(np.abs(end - begin))) / step))
    period = 1.0 / control_hz
    for i in range(1, ramp + max(1, round(RETURN_SETTLE_S * control_hz)) + 1):
        started = time.perf_counter()
        targets = begin + (end - begin) * min(i, ramp) / ramp
        follower.send_action({f"{joint}{SUFFIX}": float(value) for joint, value in zip(joints, targets, strict=True)})
        if i >= ramp:
            measured = follower.get_observation()
            if all(abs(float(measured[f"{joint}{SUFFIX}"]) - pose[joint]) <= RETURN_TOLERANCE for joint in joints):
                return True
        if realtime:
            time.sleep(max(period - (time.perf_counter() - started), 0.0))
    return False


def _return_slowly(follower, io, start_pose, step, control_hz, realtime) -> str:
    """`move_slowly` to the rest pose (or `start_pose`) at the end of `run_policy`: "there", "failed", or "skipped"
    (Ctrl+C, which skips every further move)."""
    rest_pose = follower.limits.rest_pose if isinstance(follower, SafeFollower) else None
    pose = rest_pose if rest_pose is not None else start_pose
    print(
        f"Moving the arm slowly to its {'rest' if rest_pose is not None else 'start'} pose (Ctrl+C to skip)...",
        flush=True,
    )
    start = io.pose() if io.targets is not None else start_pose  # the last targets sent
    try:
        if move_slowly(follower, start, pose, control_hz, step, realtime):
            return "there"
        print("The arm did not quite get there.", flush=True)
    except KeyboardInterrupt:
        print("Skipped the move; turning the torque off where the arm is.")
        return "skipped"
    except Exception as e:  # noqa: BLE001 - disconnecting matters more than the reason
        print(f"Could not move the arm slowly ({type(e).__name__}: {e}).", flush=True)
    return "failed"


@contextlib.contextmanager
def one_interrupt_per_ctrl_c() -> Iterator[None]:
    """Raise KeyboardInterrupt once per Ctrl+C: ignore a SIGINT within `SAME_CTRL_C_S` of the last one.

    Under `uv run` one Ctrl+C arrives twice. Without this, the second one would skip the rest pose the first one
    started, and the real arm would lose torque wherever it stopped. Only in the main thread, where signals go.
    """
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    last = -math.inf

    def on_sigint(signum, frame) -> None:
        nonlocal last
        now = time.monotonic()
        if now - last < SAME_CTRL_C_S:
            return
        last = now
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGINT, on_sigint)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)


def _disconnect(follower: Follower, rest: bool = True, announce: bool = True) -> None:
    """Disconnect; a `SafeFollower` moves to its rest pose first (unless `rest` is False), which Ctrl+C skips."""
    if not follower.is_connected:
        return
    if isinstance(follower, SafeFollower):
        if not rest:
            follower.disconnect(rest=False)
            return
        if announce and follower.limits.rest_pose is not None:
            print("Moving the arm to its rest pose (Ctrl+C to skip)...", flush=True)
    try:
        follower.disconnect()
    except KeyboardInterrupt:  # SafeFollower.disconnect still disconnects the robot when its rest move is cut short
        print("Skipped the rest pose.")
