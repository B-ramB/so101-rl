"""so101_rl.tracking and so101-rl-tracking: a recording against the sim given the same commands.

The arm in the recordings is a `MujocoFollower`, so the answer is known: replaying the sim's own run must give the same
joints, and an arm with softer servos must show up as sagging and lagging. Sim tests need the URDFs (skipped otherwise).
"""

import json
import re

import numpy as np
import pytest
import rerun as rr
from helpers import untrained_run
from so101.conventions import JOINTS
from so101.safety import SafetyLimits
from so101.sim.follower import MujocoFollower
from so101.utils.paths import FOLLOWER_URDF

from so101_rl.cli import play
from so101_rl.cli import tracking as cli
from so101_rl.envs.reach import SCENE
from so101_rl.sim import ARM_JOINTS, SUFFIX, install_scene
from so101_rl.tracking import MAX_WAIT_S, Motion, compare, find_record, format_comparison, lag, read_motion, replay

HZ = 30
HOLD_POSE = [0.0, 0.3, 0.3, 0.3, 0.0, 0.0]  # stretched forward: the shoulder and the elbow carry the arm


@pytest.fixture(scope="module")
def urdf():
    if not FOLLOWER_URDF.exists():
        pytest.skip(f"no URDF at {FOLLOWER_URDF}; run `uv run so101-fetch-urdfs`")
    return FOLLOWER_URDF


class SoftFollower(MujocoFollower):
    """An arm with much weaker position control than the sim's: it sags and lags, as real servos may."""

    def connect(self):
        super().connect()
        self.model.actuator_gainprm[:, 0] = 20.0
        self.model.actuator_biasprm[:, 1] = -20.0


def ramp_and_hold(steps=90, ramp=30) -> np.ndarray:
    """Commands (steps, 6) from home to HOLD_POSE in `ramp` steps, then standing still."""
    return np.minimum(np.arange(1, steps + 1) / ramp, 1.0)[:, None] * np.array(HOLD_POSE)


def record_motion(cls, commands: np.ndarray, pause: tuple[int, float] | None = None) -> Motion:
    """`commands` sent to an arm of class `cls`. pause: (step, s) the loop waited before that step."""
    time, measured, now = [], [], 0.0
    with cls(control_hz=HZ, scene=install_scene(SCENE)) as robot:
        for i, row in enumerate(commands):
            if pause is not None and i == pause[0]:
                for _ in range(round(pause[1] * HZ)):
                    robot.send_action({})  # keeps the last targets
                now += pause[1]
            robot.send_action({f"{joint}{SUFFIX}": float(v) for joint, v in zip(JOINTS, row, strict=True)})
            obs = robot.get_observation()
            time.append(now)
            measured.append([obs[f"{joint}{SUFFIX}"] for joint in JOINTS])
            now += 1 / HZ
    return Motion(np.array(time), commands, np.array(measured))


def goals(*steps: int) -> list[dict]:
    return [{"goal": [0.25, 0.0, 0.15], "steps": n} for n in steps]


# --- pure logic ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("delay", [0.0, 0.05, 0.12])
def test_lag_finds_the_delay_and_ignores_an_offset(delay):
    time = np.arange(120) / HZ
    assert lag(time, np.sin(3 * time), np.sin(3 * (time - delay)) - 0.02) == pytest.approx(delay, abs=0.006)


def test_lag_needs_a_command_that_moves():
    time = np.arange(120) / HZ
    assert lag(time, np.full(120, 0.5), np.full(120, 0.45)) is None
    assert lag(time[:10], time[:10], time[:10]) is None  # shorter than the largest lag


def write_record(run, name, rerun) -> None:
    (run / "validation").mkdir(parents=True, exist_ok=True)
    (run / "validation" / f"{name}.json").write_text(json.dumps({"date": name, "rerun": rerun}))


def test_find_record_takes_the_newest_real_run_with_a_recording(tmp_path):
    for name in ("real_1", "real_2", "sim_4"):
        write_record(tmp_path, name, f"validation/{name}.rrd")
        (tmp_path / "validation" / f"{name}.rrd").touch()
    write_record(tmp_path, "real_3", None)  # from before recordings
    record, recording = find_record(tmp_path)
    assert record["date"] == "real_2" and recording == tmp_path / "validation" / "real_2.rrd"
    assert find_record(tmp_path / "validation" / "sim_4.json")[0]["date"] == "sim_4"  # only when asked for


def test_find_record_follows_a_recording_saved_elsewhere(tmp_path):
    elsewhere = tmp_path / "elsewhere.rrd"
    elsewhere.touch()
    write_record(tmp_path / "run", "real_1", str(elsewhere))
    assert find_record(tmp_path / "run")[1] == elsewhere


def test_cli_explains_a_missing_recording(tmp_path):
    write_record(tmp_path, "real_1", None)
    with pytest.raises(SystemExit, match="No recorded real run .* --real --goal"):
        cli.main([str(tmp_path)])
    with pytest.raises(SystemExit, match="has no Rerun recording"):
        cli.main([str(tmp_path / "validation" / "real_1.json")])


# --- in the sim ---------------------------------------------------------------------------------------------------


@pytest.mark.sim
def test_replaying_the_sim_gives_the_sim(urdf):
    motion = record_motion(MujocoFollower, ramp_and_hold())
    difference = np.abs(replay(motion, HZ) - motion.measured)
    assert difference[:30].max() < 0.01  # moving: the stiff servos ripple, not always in the same phase
    assert difference[40:].max() < 1e-4  # holding, where compare() looks


@pytest.mark.sim
def test_replay_holds_as_long_as_the_recording_paused(urdf, monkeypatch):
    """A pause mid-ramp, as the ruler question makes: a soft arm catches up in it, and so must its replay."""
    commands = ramp_and_hold()
    paused = record_motion(SoftFollower, commands, pause=(15, 1.0))
    assert np.abs(paused.measured - record_motion(SoftFollower, commands).measured).max() > 0.01  # it matters
    robot = SoftFollower(control_hz=HZ, scene=install_scene(SCENE))
    np.testing.assert_allclose(replay(paused, HZ, robot)[15:], paused.measured[15:], atol=5e-3)

    sent = []
    monkeypatch.setattr(MujocoFollower, "send_action", lambda self, action: sent.append(action) or action)
    long = Motion(np.array([0.0, 600.0]), commands[:2], commands[:2])
    replay(long, HZ)
    assert len(sent) == round(MAX_WAIT_S * HZ) + 1  # not ten minutes of physics


@pytest.mark.sim
def test_a_soft_arm_sags_and_lags_behind_its_replay(urdf):
    result = compare(record_motion(SoftFollower, ramp_and_hold()), goals(90), HZ)
    [hold] = result.holds
    lift = ARM_JOINTS.index("shoulder_lift")
    assert hold.still
    assert abs(hold.recorded_error[lift]) > np.radians(0.5) and abs(hold.replay_error[lift]) < np.radians(0.1)
    assert hold.recorded_tip[2] < hold.sent_tip[2] - 0.005  # the tip hangs below where the commands put it
    assert hold.replay_tip[2] == pytest.approx(hold.sent_tip[2], abs=0.001)
    assert result.recorded_lag["shoulder_lift"] > result.replay_lag["shoulder_lift"] + 0.05
    assert result.recorded_lag["shoulder_pan"] is None  # it did not move

    text = format_comparison(result, "real")
    assert "| real - sent |" in text and "*" not in text
    assert re.search(r"\| mean +\| real +\|", text)


@pytest.mark.sim
def test_goals_that_did_not_hold_are_marked_and_left_out_of_the_mean(urdf):
    motion = record_motion(MujocoFollower, ramp_and_hold())
    result = compare(motion, goals(25, 65), HZ)  # goal 1 ends in the middle of the ramp
    assert [hold.still for hold in result.holds] == [False, True]
    text = format_comparison(result, "sim")
    assert "| 1 (0.25, 0.00, 0.15) * |" in text and "* the command was still moving" in text
    assert "| mean " in text and "| mean " not in format_comparison(compare(motion, goals(25), HZ), "sim")
    with pytest.raises(ValueError, match="only 90 steps"):
        compare(motion, goals(91), HZ)


@pytest.mark.sim
def test_cli_compares_a_real_run(urdf, tmp_path, monkeypatch, capsys):
    """From so101-rl-play --real (a soft MujocoFollower standing in) to the tables."""
    run = untrained_run(tmp_path / "untrained", SafetyLimits.load())
    monkeypatch.setattr(play, "real_follower", lambda: SoftFollower(scene=install_scene(SCENE)))
    monkeypatch.setattr("builtins.input", lambda question: "y")
    play.main([str(run), "--real", "--seconds", "0.5", "--goal", "0.25", "0", "0.15", "--goal", "0.2", "0.1", "0.12"])
    capsys.readouterr()

    [recording] = (run / "validation").glob("real_*.rrd")
    motion = read_motion(recording)
    assert motion.sent.shape == motion.measured.shape == (30, 6) and np.all(np.diff(motion.time) > 0)
    files = sorted(run.rglob("*"))
    cli.main([str(run)])
    out = capsys.readouterr().out
    assert "2 goals, 30 steps at 30 Hz" in out and "| 2 (0.20, 0.10, 0.12)" in out and "| real " in out
    assert sorted(run.rglob("*")) == files  # it writes nothing


def test_read_motion_rejects_another_recording(tmp_path):
    path = tmp_path / "other.rrd"
    rec = rr.RecordingStream("other")
    rec.set_sinks(rr.FileSink(str(path)))
    rec.set_time("time", duration=0.0)
    rec.log("joints/shoulder_pan/position/sent", rr.Scalars(0.1))
    rec.flush()
    rec.disconnect()
    with pytest.raises(ValueError, match="does not have a sent and a measured position"):
        read_motion(path)
