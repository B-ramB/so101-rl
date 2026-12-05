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
"""

import contextlib
import inspect
import itertools
import math
import signal
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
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
from so101_rl.sim import Kinematics
from so101_rl.training import ALGOS, load_config, make_env, make_env_kwargs

REACH_ENV = "So101Reach-v0"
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
) -> list[float]:
    """Connect `follower`, move the gripper tip to each goal in turn with `model`, then disconnect it.

    Returns the final tip-to-goal distance (m) for each goal finished.

    follower: any `so101.robot.Follower`; the real arm through `SafeFollower`. After connecting, `io` (`ReachIO`) is
        reset to the first observation, so the first step starts where the arm is.
    goals: tip positions (m, base frame), e.g. `random_goals(io)`. Each gets `seconds_per_goal`. Nothing is reset
        between goals: the arm moves on from where it is, as the real arm does.
    Per step: `model.predict(obs, deterministic=True)` -> `follower.send_action(io.act(action))` -> observe.
    realtime: pace the loop at `control_hz`, as so101-core's `run_teleop_loop` does. False runs as fast as the
        follower allows (the sim without a viewer).
    on_goal(i, goal): called before goal i, e.g. to move the sim's goal marker. on_result(i, goal, distance): after it.
    on_step(PolicyStep): after every step, e.g. to plot what the policy asked for against what the arm did.

    Ctrl+C ends the loop as running out of goals does: a `SafeFollower` moves to its rest pose before disconnecting
    (Ctrl+C again skips that). Errors are raised after disconnecting.
    """
    with _one_interrupt_per_ctrl_c():
        hooks = (on_goal, on_result, on_step)
        return _run_policy(follower, model, io, goals, control_hz, seconds_per_goal, realtime, *hooks)


def _run_policy(
    follower, model, io, goals, control_hz, seconds_per_goal, realtime, on_goal, on_result, on_step
) -> list[float]:
    steps = max(1, round(seconds_per_goal * control_hz))
    period = 1.0 / control_hz
    distances: list[float] = []
    count = 0  # steps over all goals
    try:
        follower.connect()
        io.reset(follower.get_observation())
        for i, goal in enumerate(goals):
            goal = np.asarray(goal, dtype=np.float64)
            if on_goal is not None:
                on_goal(i, goal)
            obs = io.observe(follower.get_observation(), goal)
            for _ in range(steps):
                start = time.perf_counter()
                action, _ = model.predict(obs, deterministic=True)
                requested = io.act(action)
                sent = follower.send_action(requested)
                measured = follower.get_observation()
                obs = io.observe(measured, goal)
                if on_step is not None:
                    distance = float(np.linalg.norm(goal - io.ee))
                    on_step(PolicyStep(count, i, goal, np.asarray(action), requested, sent, measured, obs, distance))
                count += 1
                if realtime:
                    time.sleep(max(period - (time.perf_counter() - start), 0.0))
            distance = float(np.linalg.norm(goal - io.ee))
            distances.append(distance)
            if on_result is not None:
                on_result(i, goal, distance)
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        _disconnect(follower)
    return distances


@contextlib.contextmanager
def _one_interrupt_per_ctrl_c() -> Iterator[None]:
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


def _disconnect(follower: Follower) -> None:
    """Disconnect; a `SafeFollower` moves to its rest pose first, which Ctrl+C skips."""
    if not follower.is_connected:
        return
    if isinstance(follower, SafeFollower) and follower.limits.rest_pose is not None:
        print("Moving the arm to its rest pose (Ctrl+C to skip)...", flush=True)
    try:
        follower.disconnect()
    except KeyboardInterrupt:  # SafeFollower.disconnect still disconnects the robot when its rest move is cut short
        print("Skipped the rest pose.")
