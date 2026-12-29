"""so101_rl.policy and so101-rl-play: ReachIO from a run, the policy loop on any follower, the command, and its
--real path with a MujocoFollower in place of the real one (#6).

Sim tests need the URDFs (skipped otherwise). conftest.py points SO101_HOME at a temp dir, so safety.json there holds
the package defaults. `test_a_trained_policy_reaches_its_goals` plays a finished run from this repo's runs/ (git-ignored,
so skipped without one, e.g. in CI).
"""

import collections
import itertools
import json
import os
import signal
import sys
import time
from dataclasses import replace

import mujoco
import numpy as np
import pytest
import rerun as rr
from helpers import REACH_CONFIG, RUNS, finished_reach_run, untrained_run
from so101.conventions import JOINTS
from so101.safety import SafeFollower, SafetyLimits, Workspace
from so101.sim.follower import MujocoFollower
from so101.utils.paths import FOLLOWER_URDF

from so101_rl import policy
from so101_rl.cli import play as cli
from so101_rl.envs.reach import EE, REACH_GOAL_REGION, SCENE
from so101_rl.policy import (
    RETURN_STEP,
    PolicyStep,
    goal_problems,
    limit_differences,
    load_run,
    make_reach_io,
    move_slowly,
    random_goals,
    reach_settings,
    run_policy,
)
from so101_rl.sim import ARM_JOINTS, install_scene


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


GOOD_GOAL = [0.25, 0.0, 0.15]


def test_goal_problems_accept_goals_inside_the_region_and_the_workspace():
    assert goal_problems([GOOD_GOAL, [0.12, 0.1, 0.05]], REACH_GOAL_REGION, Workspace(z_min=0.01), 0.05) == []


@pytest.mark.parametrize(
    ("goal", "match"),
    [
        ([0.02, 0.2, 0.15], "x 0.020 < 0.05"),  # behind the region's front
        ([0.25, 0.0, 0.04], "z 0.040 < 0.05"),  # below --min-height
        ([0.08, 0.05, 0.2], "r 0.094 < 0.12"),  # at the base column
        ([0.4, 0.25, 0.1], "r 0.472 > 0.45"),  # out of reach
        ([0.25, 0.0, float("nan")], "three finite numbers"),
        ([0.25, 0.0], "three finite numbers"),
    ],
)
def test_goal_problems_reject_unsafe_goals(goal, match):
    [problem] = goal_problems([GOOD_GOAL, goal], REACH_GOAL_REGION, Workspace(), 0.05)
    assert problem.startswith("goal 2") and match in problem


def test_goal_problems_check_the_workspace_and_min_height():
    workspace = Workspace(y_max=0.1)
    [problem] = goal_problems([[0.25, 0.15, 0.15]], REACH_GOAL_REGION, workspace)
    assert "outside the workspace: y 0.150 > 0.1" in problem
    [problem] = goal_problems([[0.25, 0.0, 0.08]], REACH_GOAL_REGION, Workspace(), min_height=0.1)
    assert "outside the goal region the run trained on: z 0.080 < 0.1" in problem
    # --min-height cannot lower the region the run trained on
    assert goal_problems([[0.25, 0.0, 0.04]], REACH_GOAL_REGION, Workspace(), min_height=0.0) != []


@pytest.mark.parametrize(
    ("args", "match"),
    [
        (["--real"], "--real needs the goals"),
        (["--real", "--goal", "0.25", "0", "0.15", "--no-viewer"], "--no-viewer is for the sim"),
    ],
)
def test_cli_rejects_bad_real_arguments(args, match):
    with pytest.raises(SystemExit, match=match):
        cli.main(["runs/x", *args])


def test_cli_sim_and_real_exclude_each_other(capsys):
    with pytest.raises(SystemExit):
        cli.main(["runs/x", "--sim", "--real", "--goal", "0.25", "0", "0.15"])
    assert "not allowed with argument" in capsys.readouterr().err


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


class FakeClock:
    """Stands in for the `time` module in so101_rl.policy: sleeping moves the clock on at once."""

    def __init__(self):
        self.now = 0.0

    def perf_counter(self) -> float:
        return self.now

    monotonic = perf_counter

    def sleep(self, seconds: float) -> None:
        self.now += seconds


class ClockFollower(MujocoFollower):
    """Moves with the clock, as the real arm does. `MujocoFollower` moves inside `send_action`: it only waits here."""

    def __init__(self, clock: FakeClock, **kwargs):
        super().__init__(scene=install_scene(SCENE), **kwargs)
        self.clock = clock
        self.moved_until = 0.0

    def _move(self) -> None:
        steps = round((self.clock.now - self.moved_until) / self.model.opt.timestep)
        if steps > 0:
            mujoco.mj_step(self.model, self.data, nstep=steps)
            self.moved_until = self.clock.now

    def send_action(self, action):
        self._move()
        for key, value in action.items():
            self.data.ctrl[self.model.actuator(key.removesuffix(".pos")).id] = value
        return dict(action)

    def get_observation(self):
        self._move()
        return super().get_observation()


@pytest.mark.sim
def test_the_real_arm_is_read_after_it_moved_as_in_the_sim(urdf, limits, monkeypatch):
    """An arm that moves with the clock gives the policy the observations it gets in the sim, and in training: one
    control step after each command, not right after it (#29)."""

    def play(robot, realtime: bool) -> list[PolicyStep]:
        io = make_reach_io(reach_settings(REACH_CONFIG), limits)
        steps: list[PolicyStep] = []
        # 50 Hz: a period of exactly 10 physics steps. Two goals: also across the change of goal.
        goals = random_goals(io, seed=0, n=2)
        run_policy(SafeFollower(robot, limits), RandomPolicy(), io, goals, 50, 0.5, realtime, on_step=steps.append)
        return steps

    in_sim = play(MujocoFollower(control_hz=50, scene=install_scene(SCENE)), realtime=False)
    clock = FakeClock()
    monkeypatch.setattr(policy, "time", clock)
    on_clock = play(ClockFollower(clock, control_hz=50), realtime=True)
    assert clock.now == pytest.approx(1.0)  # 2 goals x 0.5 s
    np.testing.assert_allclose([s.obs for s in on_clock], [s.obs for s in in_sim], atol=1e-6)


@pytest.mark.sim
def test_a_slow_step_does_not_slow_the_loop_down(urdf, limits, monkeypatch):
    """Reading the arm, the policy and the recording take part of the period; they are not added to it."""
    clock = FakeClock()
    monkeypatch.setattr(policy, "time", clock)
    io = make_reach_io(reach_settings(REACH_CONFIG), limits)
    times = []

    def record(step):
        times.append(clock.now)
        clock.now += 0.008

    robot = SafeFollower(ClockFollower(clock, control_hz=50), limits)
    run_policy(robot, RandomPolicy(), io, random_goals(io, seed=0, n=1), 50, 0.5, True, on_step=record)
    np.testing.assert_allclose(np.diff(times), 0.02)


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


# --- the slow move at the end, and --real (#6) ----------------------------------------------------------------------


class Recording(MujocoFollower):
    """A MujocoFollower that keeps every action sent and the joints it had when it was disconnected."""

    def __init__(self, **kwargs):
        super().__init__(scene=install_scene(SCENE), **kwargs)
        self.sent: list[dict[str, float]] = []
        self.final: dict[str, float] | None = None

    def send_action(self, action):
        sent = super().send_action(action)
        self.sent.append(dict(sent))
        return sent

    def disconnect(self):
        self.final = {joint: float(self.get_observation()[f"{joint}.pos"]) for joint in JOINTS}
        super().disconnect()


def max_change(sent: list[dict[str, float]]) -> float:
    """The largest change of any joint target between two commands."""
    return max(abs(after[k] - before[k]) for before, after in itertools.pairwise(sent) for k in after if k in before)


@pytest.mark.sim
def test_move_slowly_ramps_every_joint_together_and_gets_there(urdf):
    robot = Recording()
    robot.connect()
    try:
        obs = robot.get_observation()
        start = {joint: float(obs[f"{joint}.pos"]) for joint in JOINTS}
        pose = start | {"shoulder_pan": start["shoulder_pan"] + 0.6, "elbow_flex": start["elbow_flex"] - 0.3}
        assert move_slowly(robot, start, pose, 30, step=0.03, realtime=False)
    finally:
        robot.disconnect()
    ramp = robot.sent[:20]  # 0.6 rad in steps of 0.03
    assert ramp[-1]["shoulder_pan.pos"] == pytest.approx(pose["shoulder_pan"])
    assert ramp[-1]["elbow_flex.pos"] == pytest.approx(pose["elbow_flex"])  # arrives together with the pan
    assert ramp[9]["elbow_flex.pos"] == pytest.approx(start["elbow_flex"] - 0.15)
    assert max_change([{f"{j}.pos": v for j, v in start.items()}, *robot.sent]) <= 0.03 + 1e-9
    assert all(abs(robot.final[j] - pose[j]) <= 0.05 for j in JOINTS)


@pytest.mark.sim
def test_move_slowly_returns_false_when_held(urdf, limits):
    """Through SafeFollower a move out of the workspace is held: it never gets there."""
    robot = SafeFollower(Recording(), replace(limits, workspace=Workspace(z_min=0.01)))
    robot.connect()
    try:
        obs = robot.get_observation()
        start = {joint: float(obs[f"{joint}.pos"]) for joint in JOINTS}
        into_the_table = start | {"shoulder_lift": 1.5, "elbow_flex": -1.0}
        assert not move_slowly(robot, start, into_the_table, 30, realtime=False)
    finally:
        robot.disconnect(rest=False)


@pytest.mark.sim
def test_run_policy_returns_slowly_to_the_rest_pose(urdf, capsys):
    limits = SafetyLimits.load()
    assert limits.rest_pose is not None
    sim = Recording()
    robot = SafeFollower(sim, limits)
    io = make_reach_io(reach_settings(REACH_CONFIG), limits)
    run_policy(robot, RandomPolicy(), io, random_goals(io, seed=0, n=1), 30, 0.5, False, return_step=RETURN_STEP)
    assert not robot.is_connected
    assert all(abs(sim.final[j] - limits.rest_pose[j]) <= 0.05 for j in JOINTS)
    after_policy = sim.sent[15 - 1 :]  # from the policy's last command on: the slow move
    assert max_change(after_policy) <= RETURN_STEP + 1e-9
    out = capsys.readouterr().out
    assert "Moving the arm slowly to its rest pose" in out
    assert "Moving the arm to its rest pose" not in out  # SafeFollower's own rest move had nothing left to do


@pytest.mark.sim
def test_run_policy_returns_to_the_start_pose_without_a_rest_pose(urdf, limits, capsys):
    sim = Recording()
    robot = SafeFollower(sim, limits)
    io = make_reach_io(reach_settings(REACH_CONFIG), limits)
    run_policy(robot, RandomPolicy(), io, random_goals(io, seed=0, n=1), 30, 0.5, False, return_step=RETURN_STEP)
    start = sim.sent[0]  # SafeFollower starts from the measured joints, and the first step moves at most 0.05 rad
    assert all(abs(sim.final[j] - start[f"{j}.pos"]) <= 0.1 for j in JOINTS)
    assert "Moving the arm slowly to its start pose" in capsys.readouterr().out


@pytest.mark.sim
def test_ctrl_c_during_the_slow_move_turns_the_torque_off_where_the_arm_is(urdf, monkeypatch, capsys):
    """A Ctrl+C during the slow move skips it, and SafeFollower's own rest move too."""
    monkeypatch.setattr(policy, "move_slowly", lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt))
    rested = []

    class NoRest(SafeFollower):
        def rest(self, *args, **kwargs):
            rested.append(True)
            return super().rest(*args, **kwargs)

    robot = NoRest(Recording(), SafetyLimits.load())
    io = make_reach_io(reach_settings(REACH_CONFIG), robot.limits)
    run_policy(robot, RandomPolicy(), io, random_goals(io, seed=0, n=1), 30, 0.2, False, return_step=RETURN_STEP)
    assert not robot.is_connected
    assert rested == []
    assert "Skipped the move; turning the torque off" in capsys.readouterr().out


REAL_GOALS = [[0.25, 0.0, 0.15], [0.2, 0.1, 0.12], [0.22, -0.1, 0.2]]


def goal_args(goals=REAL_GOALS) -> list[str]:
    return [arg for goal in goals for arg in ("--goal", *map(str, goal))]


@pytest.mark.sim
def test_cli_real_runs_end_to_end_on_a_stand_in_follower(urdf, tmp_path, monkeypatch, capsys):
    """--real with a MujocoFollower in place of RealFollower: the goals, the question, the run, the slow return."""
    run = untrained_run(tmp_path / "untrained", SafetyLimits.load())
    sims = []

    def stand_in():
        sims.append(Recording())
        return sims[-1]

    questions = []
    monkeypatch.setattr(cli, "real_follower", stand_in)
    monkeypatch.setattr("builtins.input", lambda question: questions.append(question) or "y")
    monkeypatch.setattr(policy.time, "sleep", lambda s: None)  # the real arm runs in real time; this stand-in needn't

    distances = cli.main([str(run), "--real", "--seconds", "0.3", *goal_args()])
    out = capsys.readouterr().out
    assert "will move the REAL follower to 3 goal(s)" in out
    assert "1. [0.250, 0.000, 0.150]" in out and "safety.json" in out
    assert questions == ["Move the real arm? [y/N] "]
    assert "on the real arm" in out
    for i, goal in enumerate(REAL_GOALS, start=1):
        assert f"goal {i}/3 [{', '.join(f'{v:.3f}' for v in goal)}] m: tip [" in out
    assert "Moving the arm slowly to its rest pose" in out
    assert "3 goals:" in out
    [sim] = sims
    rest = SafetyLimits.load().rest_pose
    assert all(abs(sim.final[j] - rest[j]) <= 0.05 for j in JOINTS)
    assert distances is None  # main returns nothing; play returns the distances


@pytest.mark.sim
def test_cli_real_moves_nothing_unless_confirmed(urdf, tmp_path, monkeypatch, capsys):
    run = untrained_run(tmp_path / "untrained", SafetyLimits.load())
    monkeypatch.setattr(cli, "real_follower", lambda: pytest.fail("connected to the arm"))
    monkeypatch.setattr("builtins.input", lambda question: "")  # Enter: the default is no
    with pytest.raises(SystemExit, match="Nothing moved"):
        cli.main([str(run), "--real", *goal_args()])


@pytest.mark.sim
def test_cli_real_checks_the_goals_before_asking(urdf, tmp_path, monkeypatch):
    run = untrained_run(tmp_path / "untrained", SafetyLimits.load())
    monkeypatch.setattr(cli, "real_follower", lambda: pytest.fail("connected to the arm"))
    monkeypatch.setattr("builtins.input", lambda question: pytest.fail("asked"))
    with pytest.raises(SystemExit, match=r"Not moving(.|\n)*goal 2 \[0.250, 0.000, 0.020\] m(.|\n)*z 0.020 < 0.05"):
        cli.main([str(run), "--real", *goal_args([[0.25, 0.0, 0.15], [0.25, 0.0, 0.02]])])


@pytest.mark.sim
def test_cli_sim_plays_the_same_goals(urdf, tmp_path, monkeypatch, capsys):
    run = untrained_run(tmp_path / "untrained", SafetyLimits.load())
    monkeypatch.setattr(cli, "real_follower", lambda: pytest.fail("connected to the arm"))
    cli.main([str(run), "--sim", "--no-viewer", "--seconds", "0.3", "-n", "7", *goal_args()])
    out = capsys.readouterr().out
    assert "3 goals, 0.3 s each, without a viewer" in out  # --goal replaces -n
    assert "goal 3/3 [0.220, -0.100, 0.200] m: tip [" in out


# --- validation records (#19) -------------------------------------------------------------------------------------


def test_recorder_counts_what_safefollower_changed():
    from so101_rl.validation import ValidationRecorder

    class Robot:
        last_held = False

    robot = Robot()
    recorder = ValidationRecorder(robot, success_m=0.02)

    def step(requested, sent, held=False):
        robot.last_held = held
        recorder.step(PolicyStep(0, 0, np.zeros(3), np.zeros(5), requested, sent, {}, np.zeros(19), 0.0))

    step({"a.pos": 0.1}, {"a.pos": 0.1})
    step({"a.pos": 0.2}, {"a.pos": 0.17})  # clamped
    step({"a.pos": 0.3}, {"a.pos": 0.17}, held=True)
    recorder.result(0, [0.25, 0.0, 0.15], 0.015, [0.24, 0.0, 0.15])
    step({"a.pos": 0.1}, {"a.pos": 0.1})
    recorder.result(1, [0.2, 0.1, 0.12], 0.03, [0.2, 0.1, 0.15])
    first, second = recorder.goals
    assert first["safety"] == {"changed_steps": 2, "held_steps": 1} and first["steps"] == 3
    assert second["safety"] == {"changed_steps": 0, "held_steps": 0} and second["steps"] == 1
    assert (first["reached"], second["reached"]) == (True, False)
    summary = recorder.summary()
    assert summary["goals"] == 2 and summary["reached"] == 1 and summary["success"] == 0.5
    assert summary["mean_distance_m"] == pytest.approx(0.0225) and summary["mean_ruler_cm"] is None


def test_recorder_writes_nothing_without_a_finished_goal(tmp_path):
    from so101_rl.validation import ValidationRecorder

    assert (
        ValidationRecorder(None, 0.02).write(
            tmp_path, "sim", model_file=tmp_path / "model.zip", planned=3, safety={}, settings={}
        )
        is None
    )
    assert not (tmp_path / "validation").exists()


def test_cli_measure_is_for_the_real_arm():
    with pytest.raises(SystemExit, match="--measure is for the real arm"):
        cli.main(["runs/x", "--goal", "0.25", "0", "0.15", "--measure"])


def answers(*replies):
    """An input() that gives these replies in turn and records the questions."""
    replies = list(replies)
    asked = []

    def ask(question):
        asked.append(question)
        return replies.pop(0)

    ask.asked = asked
    return ask


@pytest.mark.sim
def test_cli_real_writes_a_validation_record(urdf, tmp_path, monkeypatch, capsys):
    """The record of a --real run (a MujocoFollower standing in), with ruler measurements; the run is real-tested."""
    from so101_rl.runs import read_run

    run = untrained_run(tmp_path / "untrained", SafetyLimits.load())
    monkeypatch.setattr(cli, "real_follower", lambda: Recording())
    ask = answers("y", "1.5", "", "abc", "2,5")  # confirm; goal 1: 1.5 cm; goal 2: skipped; goal 3: retried, 2.5
    monkeypatch.setattr("builtins.input", ask)
    monkeypatch.setattr(policy.time, "sleep", lambda s: None)

    cli.main([str(run), "--real", "--measure", "--seconds", "0.3", *goal_args()])
    out = capsys.readouterr().out
    assert len(ask.asked) == 5 and "ruler, tip to goal [0.250, 0.000, 0.150] in cm" in ask.asked[1]
    [path] = (run / "validation").glob("real_*.json")
    assert "Recorded " in out and path.name in out
    record = json.loads(path.read_text())
    assert record["kind"] == "real" and record["run"] == "untrained" and record["model"] == "model.zip"
    assert len(record["model_sha256"]) == 64
    assert record["planned_goals"] == 3 and record["interrupted"] is False
    assert [g["goal"] for g in record["goals"]] == REAL_GOALS
    assert [g["ruler_cm"] for g in record["goals"]] == [1.5, None, 2.5]
    for goal in record["goals"]:
        assert len(goal["tip"]) == 3 and goal["distance_m"] == pytest.approx(
            np.linalg.norm(np.subtract(goal["goal"], goal["tip"])), abs=1e-9
        )
        assert goal["steps"] == 9 and set(goal["safety"]) == {"changed_steps", "held_steps"}
    summary = record["summary"]
    assert summary["goals"] == 3 and summary["measured"] == 2 and summary["mean_ruler_cm"] == 2.0
    assert record["settings"] == {"control_hz": 30, "seconds_per_goal": 0.3, "success_m": 0.02}
    assert record["safety"]["path"].endswith("safety.json") and len(record["safety"]["sha256"]) == 64
    assert record["safety"]["limits"]["workspace"]["z_min"] == 0.01
    # conftest's SO101_HOME has no arm_config.json: the calibration is unknown, not an error
    assert record["hardware"]["calibration"] is None and record["hardware"]["joint_mapping"]["path"]
    # the Rerun recording of the same steps, without --rerun or --save
    rrd = path.with_suffix(".rrd")
    assert record["rerun"] == f"validation/{rrd.name}" and f"uv run rerun {rrd}" in out
    data = scalars(rrd)
    assert len(data["/task/distance"]) == 3 * 9 and len(data["/joints/elbow_flex/position/measured"]) == 3 * 9
    assert set(record["git"]) == {"so101-rl", "so101-core"}

    row = read_run(run)
    assert row["status"] == "real-tested"
    assert row["real"]["goals"] == 3 and row["real"]["mean_ruler_cm"] == 2.0
    assert json.loads((run / "config.json").read_text())["status"] == "real-tested"


@pytest.mark.sim
def test_cli_sim_goals_write_a_sim_record(urdf, tmp_path, monkeypatch, capsys):
    from so101_rl.runs import read_run

    run = untrained_run(tmp_path / "untrained", SafetyLimits.load())
    cli.main([str(run), "--sim", "--no-viewer", "--seconds", "0.3", *goal_args()])
    [path] = (run / "validation").glob("sim_*.json")
    record = json.loads(path.read_text())
    assert record["kind"] == "sim" and record["hardware"] is None
    assert [g["goal"] for g in record["goals"]] == REAL_GOALS  # the same goals as the real run, for a paired comparison
    assert read_run(run)["status"] != "real-tested" and read_run(run)["real"] is None

    cli.main([str(run), "--no-viewer", "--seconds", "0.3", "--no-record", *goal_args()])
    cli.main([str(run), "--no-viewer", "--seconds", "0.3", "-n", "1"])  # random goals: no record
    assert len(list((run / "validation").glob("*.json"))) == 1
    assert [p.name for p in (run / "validation").glob("*.rrd")] == [path.with_suffix(".rrd").name]


@pytest.mark.sim
def test_cli_save_moves_the_recording_of_a_record(urdf, tmp_path):
    run = untrained_run(tmp_path / "untrained", SafetyLimits.load())
    rrd = tmp_path / "elsewhere.rrd"
    cli.main([str(run), "--no-viewer", "--seconds", "0.3", "--save", str(rrd), *goal_args()])
    [path] = (run / "validation").iterdir()  # only the record
    assert json.loads(path.read_text())["rerun"] == str(rrd) and rrd.is_file()


@pytest.mark.sim
def test_cli_no_save_keeps_only_the_record(urdf, tmp_path, capsys):
    run = untrained_run(tmp_path / "untrained", SafetyLimits.load())
    cli.main([str(run), "--no-viewer", "--seconds", "0.3", "--no-save", *goal_args()])
    [path] = (run / "validation").iterdir()
    record = json.loads(path.read_text())
    assert path.suffix == ".json" and record["rerun"] is None and record["summary"]["goals"] == 3
    assert "Open it with" not in capsys.readouterr().out


def test_cli_save_and_no_save_exclude_each_other(capsys):
    with pytest.raises(SystemExit):
        cli.main(["runs/x", "--save", "a.rrd", "--no-save"])
    assert "not allowed with argument" in capsys.readouterr().err


@pytest.mark.sim
def test_cli_leaves_no_empty_recording_when_the_arm_does_not_connect(urdf, tmp_path, monkeypatch):
    class Unplugged(Recording):
        def connect(self):
            raise ConnectionError("no arm")

    run = untrained_run(tmp_path / "untrained", SafetyLimits.load())
    monkeypatch.setattr(cli, "real_follower", Unplugged)
    monkeypatch.setattr("builtins.input", answers("y"))
    with pytest.raises(ConnectionError, match="no arm"):
        cli.main([str(run), "--real", *goal_args()])
    assert list((run / "validation").iterdir()) == []
