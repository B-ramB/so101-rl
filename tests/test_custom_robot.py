"""With a robot of your own in use (`so101-urdf import` / `use`), Rerun draws that robot: the one the sim simulates."""

import pytest
import so101.viz.rerun_arm
from helpers import untrained_run
from so101.safety import SafetyLimits
from so101.urdf import import_robot, use_robot
from so101.utils.paths import DESCRIPTION_CONFIG_PATH, FOLLOWER_URDF, ROBOTS_DIR

import so101_rl.viz.rollout
from so101_rl.cli import play as cli
from so101_rl.viz.recording import close, new_recording
from so101_rl.viz.rollout import RolloutRecorder

pytestmark = pytest.mark.sim


@pytest.fixture
def custom_urdf():
    """The stock URDF imported as the robot "custom" and in use; the stock description is back afterwards."""
    if not FOLLOWER_URDF.exists():
        pytest.skip(f"no URDF at {FOLLOWER_URDF}; run `uv run so101-fetch-urdfs`")
    import_robot(FOLLOWER_URDF, "custom", force=True)
    try:
        yield use_robot("custom").follower_urdf
    finally:
        DESCRIPTION_CONFIG_PATH.unlink(missing_ok=True)


@pytest.fixture
def drawn(monkeypatch):
    """The URDFs drawn in Rerun, through the core Visualizer and through so101_rl's rollouts."""
    paths = []

    class Recorded(so101.viz.rerun_arm.ArmModel):
        def __init__(self, name, urdf_path, *args, **kwargs):
            paths.append(urdf_path)
            super().__init__(name, urdf_path, *args, **kwargs)

    monkeypatch.setattr(so101.viz.rerun_arm, "ArmModel", Recorded)
    monkeypatch.setattr(so101_rl.viz.rollout, "ArmModel", Recorded)
    return paths


def test_rollouts_draw_the_robot_in_use(custom_urdf, drawn):
    rec = new_recording("custom")
    try:
        RolloutRecorder(rec)
    finally:
        close(rec)
    assert custom_urdf.is_relative_to(ROBOTS_DIR)
    assert drawn == [custom_urdf]


def test_play_draws_the_robot_in_use(custom_urdf, drawn, tmp_path, monkeypatch):
    monkeypatch.setattr("so101.safety.REST_HZ", 1000.0)  # the rest move at the end, in the sim: no need to wait
    run = untrained_run(tmp_path / "untrained", SafetyLimits.load())
    cli.main([str(run), "--no-viewer", "-n", "1", "--seconds", "0.1", "--save", str(tmp_path / "play.rrd")])
    assert drawn == [custom_urdf]
