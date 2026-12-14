"""so101_rl.policy and so101-rl-play: ReachIO from a run, the policy loop on any follower, the command.

Sim tests need the URDFs (skipped otherwise). conftest.py points SO101_HOME at a temp dir, so safety.json there holds
the package defaults. `test_a_trained_policy_reaches_its_goals` plays a finished run from this repo's runs/ (git-ignored,
so skipped without one, e.g. in CI).
"""

import collections
import json
import os
import signal
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import rerun as rr
from so101.conventions import JOINTS
from so101.safety import SafeFollower, SafetyLimits, Workspace
from so101.sim.follower import MujocoFollower
from so101.utils.paths import FOLLOWER_URDF
from stable_baselines3 import SAC

from so101_rl import policy
from so101_rl.cli import play as cli
from so101_rl.envs.reach import EE, REACH_GOAL_REGION, SCENE, ReachEnv
from so101_rl.policy import (
    PolicyStep,
    limit_differences,
    load_run,
    make_reach_io,
    random_goals,
    reach_settings,
    run_policy,
)
from so101_rl.sim import ARM_JOINTS, install_scene
from so101_rl.training import env_id, limits_to_dict

RUNS = Path(__file__).resolve().parents[1] / "runs"
REACH_CONFIG = {"name": "reach", "env_id": env_id("So101Reach-v0"), "env_kwargs": {}}


@pytest.fixture(scope="module")
def urdf():
    if not FOLLOWER_URDF.exists():
        pytest.skip(f"no URDF at {FOLLOWER_URDF}; run `uv run so101-fetch-urdfs`")
    return FOLLOWER_URDF


@pytest.fixture
def limits():
    """safety.json without a rest pose: disconnecting does not spend seconds of real time moving to it."""
    return replace(SafetyLimits.load(), rest_pose=None)


class RandomPolicy:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.calls = 0

    def predict(self, observation, deterministic=False):
        self.calls += 1
        return self.rng.uniform(-1, 1, len(ARM_JOINTS)).astype(np.float32), None


class StrictFollower(SafeFollower):
    """Fails as soon as SafeFollower changes a command (the contract: ReachIO's commands never need it)."""

    def send_action(self, action):
        sent = super().send_action(action)
        assert self.last_clipped == {}, self.last_clipped
        assert not self.last_held
        self.checked = getattr(self, "checked", 0) + 1
        return sent


def reach_robot(limits, cls=SafeFollower):
    return cls(MujocoFollower(scene=install_scene(SCENE)), limits)


def untrained_run(folder: Path, trained_limits: SafetyLimits) -> Path:
    """A run folder with an untrained SAC model.zip (no best model) trained, it says, with `trained_limits`."""
    folder.mkdir()
    env = ReachEnv()
    try:
        SAC("MlpPolicy", env, buffer_size=1_000, device="cpu").save(folder / "model.zip")
    finally:
        env.close()
    config = REACH_CONFIG | {"name": folder.name, "algo": "sac", "safety_limits": limits_to_dict(trained_limits)}
    (folder / "config.json").write_text(json.dumps(config))
    return folder


def scalars(path) -> dict[str, list[tuple[float, float]]]:
    """{entity: [(time in s, value), ...]} of the scalar series in an .rrd file, in time order."""
    found = collections.defaultdict(list)
    for chunk in rr.chunk.RrdReader(path).stream().to_chunks():
        batch = chunk.to_record_batch()
        if "Scalars:scalars" in batch.schema.names and "time" in batch.schema.names:
            nanoseconds = batch.column("time").cast("int64").to_pylist()
            values = [v[0] for v in batch.column("Scalars:scalars").to_pylist()]
            found[chunk.entity_path] += [(ns / 1e9, v) for ns, v in zip(nanoseconds, values, strict=True)]
    return {entity: sorted(points) for entity, points in found.items()}


def finished_reach_run() -> Path | None:
    """The newest run in runs/ that finished training on So101Reach-v0 with at least 90 % eval success (#4)."""
    finished = []
    for path in RUNS.glob("*/config.json"):
        config = json.loads(path.read_text())
        result = config.get("result") or {}
        if (
            config.get("env_id") == env_id("So101Reach-v0")
            and result.get("interrupted") is False
            and (result.get("best_success_rate") or 0.0) >= 0.9
            and (path.parent / "best" / "best_model.zip").is_file()
        ):
            finished.append((result.get("finished", ""), path.parent))
    return max(finished)[1] if finished else None


# --- pure logic ---------------------------------------------------------------------------------------------------


def test_limit_differences_name_what_the_policy_depends_on():
    trained = SafetyLimits.defaults()
    assert limit_differences(trained, trained) == []

    current = replace(
        trained,
        workspace=replace(trained.workspace, z_min=0.05),
        max_step=trained.max_step | {"elbow_flex": 0.1},
        joint_limits=trained.joint_limits | {"shoulder_pan": (-1.0, 1.0)},
    )
    assert limit_differences(trained, current) == [
        "joint_limits.shoulder_pan: [-1.82, 1.82] -> [-1.0, 1.0]",
        "max_step.elbow_flex: 0.17 -> 0.1",
        "workspace.z_min: 0.01 -> 0.05",
    ]


def test_limit_differences_ignore_the_rest_pose():
    trained = SafetyLimits.defaults()
    assert limit_differences(trained, replace(trained, rest_pose=None)) == []


def test_reach_settings_are_the_run_kwargs_over_the_env_defaults():
    config = REACH_CONFIG | {"env_kwargs": {"action_cost": 0.05, "episode_s": 2.0, "workspace": {"z_min": 0.05}}}
    settings = reach_settings(config)
    assert settings["action_cost"] == 0.05 and settings["episode_s"] == 2.0
    assert settings["workspace"] == Workspace(z_min=0.05)
    assert settings["control_hz"] == 30 and settings["action_scale"] == 0.05  # ReachEnv's defaults
    assert settings["goal_region"] == REACH_GOAL_REGION


@pytest.mark.parametrize(
    ("config", "match"),
    [
        (REACH_CONFIG | {"env_id": "so101_rl.envs:So101Push-v0"}, "only So101Reach-v0"),
        (REACH_CONFIG | {"env_kwargs": {"no_such_parameter": 1}}, "no_such_parameter"),
    ],
)
def test_reach_settings_reject(config, match):
    with pytest.raises(ValueError, match=match):
        reach_settings(config)


@pytest.mark.parametrize(("args", "match"), [(["--episodes", "-1"], "--episodes"), (["--seconds", "0"], "--seconds")])
def test_cli_rejects_bad_numbers(args, match):
    with pytest.raises(SystemExit, match=match):
        cli.main(["runs/x", "--no-viewer", *args])


def test_cli_reports_a_missing_run(tmp_path):
    with pytest.raises(SystemExit, match="No run at"):
        cli.main([str(tmp_path / "nothing"), "--no-viewer"])


def test_cli_restarts_under_mjpython_on_macos_for_the_viewer(tmp_path, monkeypatch):
    (tmp_path / "mjpython").touch()
    calls = []

    def execv(path, args):
        calls.append((path, args))
        raise SystemExit(0)  # execv never returns

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(sys, "executable", str(tmp_path / "python"))
    monkeypatch.delenv(cli.MJPYTHON_ENV, raising=False)
    monkeypatch.setattr(cli.os, "execv", execv)
    with pytest.raises(SystemExit):
        cli.main(["runs/x", "-n", "3"])
    [(path, args)] = calls
    assert path == tmp_path / "mjpython"
    assert args == [str(tmp_path / "mjpython"), "-m", "so101_rl.cli.play", "runs/x", "-n", "3"]


def test_cli_without_mjpython_suggests_no_viewer(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(sys, "executable", str(tmp_path / "python"))
    monkeypatch.delenv(cli.MJPYTHON_ENV, raising=False)
    with pytest.raises(SystemExit, match="--no-viewer"):
        cli.main(["runs/x"])


@pytest.mark.parametrize(("platform", "env"), [("darwin", {cli.MJPYTHON_ENV: "x"}), ("linux", {})])
def test_cli_does_not_restart_under_mjpython_when_not_needed(monkeypatch, platform, env):
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.delenv(cli.MJPYTHON_ENV, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(cli.os, "execv", lambda *a: pytest.fail("restarted"))
    cli.restart_under_mjpython(["runs/x"])


# --- sim ----------------------------------------------------------------------------------------------------------


@pytest.mark.sim
def test_safefollower_never_clips_a_random_policy(urdf, limits):
    """#3's contract through `run_policy`: SafeFollower passes every ReachIO command unchanged."""
    robot = reach_robot(limits, StrictFollower)
    io = make_reach_io(reach_settings(REACH_CONFIG), limits)
    policy = RandomPolicy()
    distances = run_policy(robot, policy, io, random_goals(io, seed=0, n=4), 30, 2.0, realtime=False)
    assert len(distances) == 4
    assert robot.checked == policy.calls == 4 * 60
    assert not robot.is_connected


@pytest.mark.sim
def test_on_step_sees_every_step(urdf, limits):
    """What the policy chose, what it sent to SafeFollower, what SafeFollower sent on, and what the arm measured."""
    robot = reach_robot(limits)
    io = make_reach_io(reach_settings(REACH_CONFIG), limits)
    steps: list[PolicyStep] = []
    run_policy(robot, RandomPolicy(), io, random_goals(io, seed=0, n=2), 30, 0.5, False, on_step=steps.append)

    assert [s.step for s in steps] == list(range(30))  # 2 goals x 15 steps, counted over both
    assert [s.goal_index for s in steps] == [0] * 15 + [1] * 15
    for s in steps:
        assert s.action.shape == (len(ARM_JOINTS),) and np.all(np.abs(s.action) <= 1)
        assert s.requested.keys() == {f"{joint}.pos" for joint in JOINTS}  # ReachIO commands every joint
        assert s.sent == pytest.approx(s.requested)  # SafeFollower had nothing to change
        assert s.distance == pytest.approx(np.linalg.norm(s.goal - s.obs[EE]), abs=1e-6)
        np.testing.assert_allclose(s.obs[:5], [s.measured[f"{joint}.pos"] for joint in ARM_JOINTS], atol=1e-6)


@pytest.mark.sim
def test_goals_change_without_a_reset(urdf, limits):
    robot = reach_robot(limits)
    io = make_reach_io(reach_settings(REACH_CONFIG), limits)
    goals = list(random_goals(io, seed=1, n=3))
    started, ended = {}, {}

    def on_goal(i, goal):
        started[i] = robot.get_observation()

    def on_result(i, goal, distance):
        ended[i] = robot.get_observation()
        assert distance == pytest.approx(np.linalg.norm(goal - io.kinematics.ee_position(ended[i])))

    distances = run_policy(robot, RandomPolicy(), io, goals, 30, 0.5, False, on_goal=on_goal, on_result=on_result)
    assert len(distances) == 3
    assert started[1] == ended[0] and started[2] == ended[1]  # the next goal starts where the last one ended
    assert started[0] != ended[0]  # the arm did move


@pytest.mark.sim
def test_ctrl_c_stops_after_the_finished_goals_and_disconnects(urdf, limits):
    class Interrupt(RandomPolicy):
        def predict(self, observation, deterministic=False):
            if self.calls == 20:  # in the second goal
                raise KeyboardInterrupt
            return super().predict(observation, deterministic)

    robot = reach_robot(limits)
    io = make_reach_io(reach_settings(REACH_CONFIG), limits)
    distances = run_policy(robot, Interrupt(), io, random_goals(io, seed=0, n=3), 30, 0.5, realtime=False)
    assert len(distances) == 1
    assert not robot.is_connected


class CtrlCPolicy(RandomPolicy):
    """Ctrl+C (a real SIGINT to this process) on the 10th step."""

    def predict(self, observation, deterministic=False):
        if self.calls == 10:
            os.kill(os.getpid(), signal.SIGINT)
        return super().predict(observation, deterministic)


class CtrlCAtRest(SafeFollower):
    """Another SIGINT when the rest move starts, `delay` s after the first; records whether the rest pose was reached."""

    delay = 0.0
    rested = None

    def rest(self, *args, **kwargs):
        time.sleep(self.delay)
        os.kill(os.getpid(), signal.SIGINT)
        self.rested = super().rest(*args, **kwargs)
        return self.rested


@pytest.mark.sim
@pytest.mark.parametrize(("delay", "rested"), [(0.0, True), (policy.SAME_CTRL_C_S + 0.1, None)])
def test_one_ctrl_c_delivered_twice_still_rests(urdf, monkeypatch, delay, rested):
    """`uv run` forwards the terminal's SIGINT to the command, which already got it: one Ctrl+C arrives twice, ms
    apart. The second must not skip the rest pose (on the real arm: torque off wherever it stopped). A Ctrl+C later on
    still skips it."""
    monkeypatch.setattr("so101.safety.REST_HZ", 1000.0)  # the sim needs no real time to get there
    limits = SafetyLimits.load()
    assert limits.rest_pose is not None
    robot = CtrlCAtRest(MujocoFollower(scene=install_scene(SCENE)), limits)
    robot.delay = delay
    io = make_reach_io(reach_settings(REACH_CONFIG), limits)
    distances = run_policy(robot, CtrlCPolicy(), io, random_goals(io, seed=0, n=3), 30, 1.0, realtime=False)
    assert distances == []
    assert robot.rested is rested  # None: the rest move was cut short
    assert not robot.is_connected
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler  # restored


@pytest.mark.sim
def test_errors_are_raised_after_disconnecting(urdf, limits):
    class Broken:
        def predict(self, observation, deterministic=False):
            raise RuntimeError("broken policy")

    robot = reach_robot(limits)
    io = make_reach_io(reach_settings(REACH_CONFIG), limits)
    with pytest.raises(RuntimeError, match="broken policy"):
        run_policy(robot, Broken(), io, random_goals(io, n=1), 30, 0.5)
    assert not robot.is_connected


@pytest.mark.sim
def test_realtime_paces_the_loop(urdf, limits):
    robot = reach_robot(limits)
    io = make_reach_io(reach_settings(REACH_CONFIG), limits)
    start = time.perf_counter()
    run_policy(robot, RandomPolicy(), io, random_goals(io, seed=0, n=1), 30, 0.3, realtime=True)
    assert time.perf_counter() - start >= 0.3


@pytest.mark.sim
def test_a_trained_policy_reaches_its_goals(urdf, limits):
    """#5's target: with a model trained by so101-rl-train (#4), the mean final distance is below 2 cm.

    The goals follow each other without a reset, so each starts from where the last one ended, not from near home
    as in training. SafeFollower must not have to change a command either.
    """
    run = finished_reach_run()
    if run is None:
        pytest.skip(f"no finished So101Reach-v0 run with >= 90 % eval success in {RUNS}; train one with so101-rl-train")
    model, config = load_run(run, best=True)
    settings = reach_settings(config)
    io = make_reach_io(settings, limits)
    robot = reach_robot(limits, StrictFollower)
    goals = random_goals(io, settings["goal_region"], seed=0, n=10)
    distances = run_policy(robot, model, io, goals, settings["control_hz"], settings["episode_s"], realtime=False)
    assert len(distances) == 10
    assert np.mean(distances) < 0.02, f"{run.name}: final distances (cm) {np.round(np.array(distances) * 100, 1)}"


@pytest.mark.sim
def test_cli_plays_a_run_without_the_viewer(urdf, tmp_path, monkeypatch, capsys):
    """An untrained model, in a run folder without a best model: the command falls back to model.zip."""
    run = untrained_run(tmp_path / "untrained", SafetyLimits.load())
    monkeypatch.setattr("so101.safety.REST_HZ", 1000.0)  # the rest move at the end, in the sim: no need to wait

    cli.main([str(run), "--no-viewer", "-n", "2", "--seconds", "0.5", "--seed", "0"])
    out = capsys.readouterr().out
    assert "no best model yet, playing the final one" in out
    assert "goal 1/2 [" in out and "goal 2/2 [" in out
    assert "2 goals:" in out


@pytest.mark.sim
def test_cli_saves_the_rerun_recording(urdf, tmp_path, monkeypatch, capsys):
    """so101-core's Visualizer has the joint plots (policy command, sent, measured, velocities, sim velocity and
    effort); so101-rl adds only the policy's actions and the task."""
    run = untrained_run(tmp_path / "untrained", SafetyLimits.load())
    rrd = tmp_path / "play.rrd"
    monkeypatch.setattr("so101.safety.REST_HZ", 1000.0)

    cli.main([str(run), "--no-viewer", "-n", "2", "--seconds", "0.5", "--seed", "0", "--save", str(rrd)])
    assert f"Open it with: uv run rerun {rrd}" in capsys.readouterr().out

    data = scalars(rrd)
    steps = 2 * 15
    for joint in ARM_JOINTS:
        for series in ("position/command", "position/sent", "position/measured", "effort/reported"):
            assert len(data[f"/joints/{joint}/{series}"]) == steps, (joint, series)
        for series in ("velocity/command", "velocity/sent", "velocity/measured"):
            assert len(data[f"/joints/{joint}/{series}"]) == steps - 1, (joint, series)  # differences
        assert len(data[f"/policy/action/{joint}"]) == steps
    assert len(data["/task/distance"]) == steps
    times = [t for t, _ in data["/task/distance"]]
    assert times == sorted(times) and times[-1] == pytest.approx(steps * 0.034)  # 17 physics steps of 2 ms each

    logged = {chunk.entity_path for chunk in rr.chunk.RrdReader(rrd).stream().to_chunks()}
    assert {"/task/goal", "/task/tip", "/task/trail", "/task/log"} <= logged
    assert "/follower/joint_transforms/shoulder_pan" in logged  # the arm, drawn by the core Visualizer


@pytest.mark.sim
def test_rerun_velocities_of_a_steady_pan(urdf, tmp_path, monkeypatch):
    """A policy that only pans: the target ramps 0.05 rad per step, and a step is 17 physics steps of 2 ms on the sim's
    clock (not 1/30 s), so the commanded velocity is 0.05 / 0.034 rad/s. Once the arm follows the ramp, the measured
    velocity (finite difference, the average over a step) matches it. The sim's reported velocity is the speed at the
    end of each step, when the servo has nearly reached that step's target and slows down: steady, but lower. A jumpy
    policy makes the stiff servo overshoot within a step, and then the two even point opposite ways: the plots show
    that."""

    class Pan:
        def predict(self, observation, deterministic=False):
            return np.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32), None

    run = untrained_run(tmp_path / "pan", SafetyLimits.load())
    monkeypatch.setattr(
        "so101_rl.policy.load_run", lambda path, best=False: (Pan(), json.loads((run / "config.json").read_text()))
    )
    monkeypatch.setattr("so101.safety.REST_HZ", 1000.0)
    rrd = tmp_path / "pan.rrd"
    cli.main([str(run), "--no-viewer", "-n", "1", "--seconds", "1.0", "--seed", "0", "--save", str(rrd)])

    data = scalars(rrd)
    ramp = 0.05 / 0.034
    commanded = [v for _, v in data["/joints/shoulder_pan/velocity/command"]]
    assert commanded == pytest.approx([ramp] * 29)
    assert [v for _, v in data["/joints/shoulder_pan/velocity/sent"]] == pytest.approx(commanded)  # nothing cut
    steady = slice(-10, None)
    measured = np.array([v for _, v in data["/joints/shoulder_pan/velocity/measured"]][steady])
    reported = np.array([v for _, v in data["/joints/shoulder_pan/velocity/reported"]][steady])
    assert measured == pytest.approx(ramp, abs=0.05)
    assert np.ptp(reported) < 0.01 and 0.5 * ramp < reported.mean() < ramp
    assert [v for _, v in data["/policy/action/shoulder_pan"]] == pytest.approx([1.0] * 30)


@pytest.mark.sim
def test_cli_warns_when_safety_json_differs_from_the_run(urdf, tmp_path, monkeypatch, capsys):
    trained = SafetyLimits.load()
    run = untrained_run(tmp_path / "other-limits", replace(trained, workspace=replace(trained.workspace, z_min=0.02)))
    monkeypatch.setattr("so101.safety.REST_HZ", 1000.0)

    cli.main([str(run), "--final", "--no-viewer", "-n", "1", "--seconds", "0.1"])
    err = capsys.readouterr().err
    assert "has other limits than other-limits trained with" in err
    assert "workspace.z_min: 0.02 -> 0.01" in err
