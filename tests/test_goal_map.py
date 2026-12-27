"""The goal map (#21): `GoalGrid`, reach's grid and reachability filter, `goal_map` and `so101-rl-eval --grid`.

Pure tests check the grid's points, its overrides and the per-cell summary. Sim tests (URDFs needed) check the filter
on goals known to be inside and outside the training goals, and run the command on an untrained run with a 2 x 2 x 2
grid: the three files, the cache, the same numbers twice, and the Rerun file.
"""

import collections
import dataclasses
import json
import math

import numpy as np
import pytest
import rerun as rr
from helpers import untrained_run
from so101.safety import SafetyLimits
from so101.utils.paths import FOLLOWER_URDF

from so101_rl import evaluate
from so101_rl.cli import evaluate as cli
from so101_rl.envs import reach
from so101_rl.envs.reach import EVAL_SPEC, REACH_GOAL_REGION, REACH_GRID, ReachEnv, reachable_goal_filter
from so101_rl.evalspec import GoalGrid
from so101_rl.evaluate import benchmark_key, goal_map, goal_map_cells, goal_map_paths, read_rows

CLEAN_GIT = {"so101-rl": "a" * 40, "so101-core": "b" * 40}
SMALL_GRID = {"radius": [0.2, 0.3, 2], "height": [0.15, 0.3, 2], "angle": [-0.4, 0.4, 2]}


@pytest.fixture(scope="module")
def urdf():
    if not FOLLOWER_URDF.exists():
        pytest.skip(f"no URDF at {FOLLOWER_URDF}; run `uv run so101-fetch-urdfs`")
    return FOLLOWER_URDF


@pytest.fixture
def clean_git(monkeypatch):
    """The map sees committed code, so a stored result can be reused."""
    monkeypatch.setattr(evaluate, "git_commits", lambda: dict(CLEAN_GIT))


@pytest.fixture
def few_samples(monkeypatch):
    """The reachability filter on 3000 training goals instead of 50 000: enough for the test grid, much faster."""
    monkeypatch.setattr(reach, "REACHABLE_SAMPLES", 3000)


# --- GoalGrid -----------------------------------------------------------------------------------------------------


def test_grid_points_lie_on_the_grid():
    grid = GoalGrid(radius=(0.1, 0.3, 3), height=(0.05, 0.25, 2), angle=(-0.5, 0.5, 3), start_seed=7)
    cells, points = grid.cells(), grid.points()
    assert grid.shape == (3, 2, 3)
    assert cells.shape == points.shape == (18, 3)
    radius, height, angle = cells.T
    np.testing.assert_allclose(np.hypot(points[:, 0], points[:, 1]), radius)
    np.testing.assert_allclose(points[:, 2], height)
    np.testing.assert_allclose(np.arctan2(points[:, 1], points[:, 0]), angle)
    assert sorted(set(np.round(radius, 9))) == pytest.approx([0.1, 0.2, 0.3])
    assert sorted(set(np.round(height, 9))) == pytest.approx([0.05, 0.25])
    assert sorted(set(np.round(angle, 9))) == pytest.approx([-0.5, 0.0, 0.5])
    # radius slowest, angle fastest; every (radius, height, angle) once
    np.testing.assert_allclose(cells[:3], [[0.1, 0.05, -0.5], [0.1, 0.05, 0.0], [0.1, 0.05, 0.5]])
    assert len({tuple(cell) for cell in np.round(cells, 9)}) == 18
    assert GoalGrid.from_dict(grid.to_dict()) == grid


def test_one_value_per_axis():
    grid = GoalGrid(radius=(0.25, 0.25, 1), height=(0.1, 0.1, 1), angle=(0.0, 0.0, 1))
    np.testing.assert_allclose(grid.points(), [[0.25, 0.0, 0.1]])


@pytest.mark.parametrize(
    ("data", "match"),
    [
        ({"radius": [0.3, 0.2, 2]}, "lo <= hi"),
        ({"radius": [0.2, 0.3, 0]}, "n must be"),
        ({"radius": [0.2, 0.3, 2.5]}, "n must be"),
        ({"radius": [0.2, 0.3, 1]}, "lo == hi"),
        ({"radius": [0.2, 0.3]}, r"\[lo, hi, n\]"),
        ({"radius": [-0.1, 0.3, 2]}, "radius must be 0 or more"),
        ({"height": [0.1, float("nan"), 2]}, "finite"),
        ({"start_seed": -1}, "start_seed"),
        ({"spacing": 0.1}, "a grid has"),
    ],
)
def test_grid_rejects(data, match):
    with pytest.raises(ValueError, match=match):
        GoalGrid.from_dict(REACH_GRID.to_dict() | data)


def test_spec_kwargs_set_and_merge_the_grid():
    spec = EVAL_SPEC.with_overrides({"grid": {"radius": [0.2, 0.3, 2]}})
    assert spec.grid.radius == (0.2, 0.3, 2) and spec.grid.angle == REACH_GRID.angle
    assert spec.overrides == {"grid": {"radius": [0.2, 0.3, 2]}}
    assert EVAL_SPEC.with_overrides({"grid": None}).grid is None
    with pytest.raises(ValueError, match="grid must be"):
        EVAL_SPEC.with_overrides({"grid": [1, 2, 3]})
    # the grid is not part of what decides a benchmark: its stored results stay valid
    key = {"which": "best", "episodes": 100, "seed0": 20_000, "model_sha256": "x", "git": CLEAN_GIT}
    assert benchmark_key(spec=spec, **key) == benchmark_key(spec=EVAL_SPEC, **key)


def test_reach_grid_is_inside_the_goal_region():
    assert REACH_GRID.shape == (5, 4, 5)
    assert all(REACH_GOAL_REGION.contains(point) for point in REACH_GRID.points())
    assert EVAL_SPEC.grid is REACH_GRID and EVAL_SPEC.grid_filter is reachable_goal_filter
    assert math.degrees(REACH_GRID.angle[1]) == pytest.approx(64)


def test_cells_summarize_over_the_angle():
    def row(radius, height, reachable, success=None, distance=None):
        return {
            "radius": radius,
            "height": height,
            "reachable": reachable,
            "success": success,
            "final_distance": distance,
        }

    rows = [
        row(0.2, 0.1, True, True, 0.01),
        row(0.2, 0.1, True, False, 0.05),
        row(0.2, 0.1, True, True, 0.015),
        row(0.2, 0.1, False),
        row(0.3, 0.1, False),
        row(0.3, 0.1, False),
    ]
    first, second = goal_map_cells(rows)
    assert first == {
        "radius": 0.2,
        "height": 0.1,
        "angles": 4,
        "reachable": 3,
        "successes": 2,
        "success_rate": pytest.approx(2 / 3),
        "median_distance": 0.015,
    }
    assert second["reachable"] == 0 and second["success_rate"] is None and second["median_distance"] is None


def test_cli_rejects_flags_that_do_not_fit(tmp_path, capsys):
    with pytest.raises(SystemExit, match="add --grid"):
        cli.main([str(tmp_path), "--view"])
    with pytest.raises(SystemExit, match="not --episodes"):
        cli.main([str(tmp_path), "--grid", "--episodes", "5"])


def test_a_task_without_a_grid_gets_a_clear_error(tmp_path, capsys):
    run = tmp_path / "run"
    run.mkdir()
    (run / "config.json").write_text(json.dumps({"name": "run", "env_id": "so101_rl.envs:So101Reach-v0"}))
    with pytest.raises(SystemExit) as stop:
        cli.main([str(run), "--final", "--grid", "--spec-kwargs", '{"grid": null}'])
    assert stop.value.code == 1
    assert "has no goal grid" in capsys.readouterr().err


# --- sim ----------------------------------------------------------------------------------------------------------


@pytest.mark.sim
def test_the_filter_keeps_goals_like_the_training_goals(urdf):
    goals = [
        (0.30, 0.0, 0.28),  # the middle of the training goals
        (0.15, 0.0, 0.45),  # close and high: many training goals there
        (0.44, 0.0, 0.48),  # far and high: out of reach, 11 cm from any training goal
        (0.25, 0.0, 0.02),  # below the goal region (z_min 0.05)
        (0.0, 0.30, 0.20),  # beside the base: outside the goal region (x_min 0.05)
    ]
    env = ReachEnv()
    try:
        mask = reachable_goal_filter(env, np.array(goals), samples=5000)
    finally:
        env.close()
    assert mask.tolist() == [True, True, False, False, False]


def read_rrd(path) -> dict[str, int]:
    """{entity path: points logged} of the goal map's .rrd file."""
    points: collections.Counter = collections.Counter()
    for chunk in rr.chunk.RrdReader(path).stream().to_chunks():
        if chunk.entity_path.startswith("/map_0/goals/"):
            for column in chunk.to_record_batch().schema.names:
                if column.endswith("Points3D:positions"):
                    batch = chunk.to_record_batch().column(column)
                    points[chunk.entity_path] += sum(len(cell) for cell in batch.to_pylist() if cell is not None)
    return dict(points)


@pytest.mark.sim
def test_cli_writes_the_map_and_repeats_it_exactly(urdf, tmp_path, capsys, clean_git, few_samples):
    run = untrained_run(tmp_path / "untrained", SafetyLimits.load())
    rrd = tmp_path / "map.rrd"
    args = [str(run), "--grid", "--spec-kwargs", json.dumps({"grid": SMALL_GRID}), "--save", str(rrd)]
    cli.main(args)
    out = capsys.readouterr().out
    assert "no best model yet, mapping the final one" in out
    [row] = [line for line in out.splitlines() if line.startswith("untrained ")]
    assert row.split()[:3] == ["untrained", "final", "8"] and "(cached)" not in row

    csv_path, json_path, png_path = goal_map_paths(run, "final")
    rows = read_rows(csv_path)
    summary = json.loads(json_path.read_text())
    assert png_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(rows) == summary["cells"] == 8
    assert summary["grid"] == SMALL_GRID | {"start_seed": 20_000} and summary["git"] == CLEAN_GIT
    tested = [r for r in rows if r["reachable"]]
    assert summary["reachable"] == len(tested) > 0
    assert all(r["length"] == 120 and r["final_distance"] is not None for r in tested)
    assert all(r["success"] is None and r["final_distance"] is None for r in rows if not r["reachable"])
    assert {(r["radius"], r["height"]) for r in rows} == {(0.2, 0.15), (0.2, 0.3), (0.3, 0.15), (0.3, 0.3)}
    for r in rows:  # the goal is the grid's, also for an untested cell (reach's goal_x metric must not replace it)
        assert math.hypot(r["goal_x"], r["goal_y"]) == pytest.approx(r["radius"]) and r["goal_z"] == r["height"]

    # the Rerun file: every grid goal once, tested ones by class, the others as not reachable
    points = read_rrd(rrd)
    assert sum(points.values()) == 8
    assert points.get("/map_0/goals/unreachable", 0) == 8 - len(tested)

    cli.main(args[:-2])
    assert "(cached)" in capsys.readouterr().out
    again = goal_map(run, "final", spec_overrides={"grid": SMALL_GRID}, force=True)
    assert not again.cached and again.rows == rows  # the same numbers when it runs again


@pytest.mark.sim
def test_without_the_filter_every_goal_is_tested(urdf, tmp_path, clean_git, monkeypatch):
    run = untrained_run(tmp_path / "untrained", SafetyLimits.load())
    monkeypatch.setattr(evaluate, "eval_spec", lambda env: dataclasses.replace(EVAL_SPEC, grid_filter=None))
    result = goal_map(run, "final", spec_overrides={"grid": SMALL_GRID}, png=False)
    assert result.summary["reachable"] == 8 and all(row["reachable"] for row in result.rows)
    assert not goal_map_paths(run, "final")[2].exists()
