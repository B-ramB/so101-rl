"""so101_rl.evaluate, evalspec, stats and so101-rl-eval: the held-out benchmark of a trained policy (#18).

Pure tests check the interval, the metrics on hand-built episodes, spec overrides, the registry and the cache key. Sim
tests (URDFs needed, skipped otherwise) run scripted policies through the real env: one that never moves and one that
cheats with the arm's kinematics. `slow` tests train a little, or benchmark a finished run from this repo's runs/.
The git commits are faked as clean where caching is tested: during development the checkout is dirty, which always
reruns.
"""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from helpers import InterruptAt, finished_reach_run, untrained_run
from so101.safety import SafetyLimits
from so101.utils.paths import FOLLOWER_URDF

from so101_rl import evaluate
from so101_rl.cli import evaluate as cli
from so101_rl.cli import train as train_cli
from so101_rl.envs.reach import EE, EVAL_SPEC, GOAL, OBS_SIZE, TARGET, ReachEnv
from so101_rl.evalspec import Episode, EvalSpec, Metric, Thresholds, generic_spec
from so101_rl.evaluate import (
    benchmark,
    benchmark_key,
    eval_spec,
    is_current,
    read_rows,
    run_episodes,
    summarize,
    write_rows,
)
from so101_rl.sim import ARM_JOINTS
from so101_rl.stats import describe, wilson_interval

CLEAN_GIT = {"so101-rl": "a" * 40, "so101-core": "b" * 40}


@pytest.fixture(scope="module")
def urdf():
    if not FOLLOWER_URDF.exists():
        pytest.skip(f"no URDF at {FOLLOWER_URDF}; run `uv run so101-fetch-urdfs`")
    return FOLLOWER_URDF


@pytest.fixture
def clean_git(monkeypatch):
    """The benchmark sees committed code, so a stored result can be reused."""
    monkeypatch.setattr(evaluate, "git_commits", lambda: dict(CLEAN_GIT))


def reach_episode(distances, actions=None, goal=(0.25, 0.0, 0.15), success_m=0.02, **flags) -> Episode:
    """A reach episode from the distance after the reset and after each step. `flags`: info key -> per-step values."""
    steps = len(distances) - 1
    infos = []
    for t, distance in enumerate(distances):
        info = {"distance": distance, "is_success": distance < success_m}
        info |= {key: (values[t - 1] if t else type(values[0])(0)) for key, values in flags.items()}
        infos.append(info)
    observations = np.zeros((steps + 1, OBS_SIZE), dtype=np.float32)
    observations[:, GOAL] = goal
    actions = np.zeros((steps, len(ARM_JOINTS))) if actions is None else np.asarray(actions, dtype=np.float64)
    return Episode(0, None, observations, actions, -np.asarray(distances[1:], dtype=np.float64), infos)


# --- stats --------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("k", "n", "lower", "upper"),
    [
        (90, 100, 0.826, 0.945),  # 90 % is not validated at N = 100: the lower bound is below 85 %
        (92, 100, 0.850, 0.959),
        (94, 100, 0.875, 0.972),
        (10, 10, 0.722, 1.0),  # what one EvalCallback evaluation at 100 % says
        (0, 10, 0.0, 0.278),
        (1, 1, 0.207, 1.0),
        (0, 1, 0.0, 0.793),
    ],
)
def test_wilson_interval(k, n, lower, upper):
    assert wilson_interval(k, n) == pytest.approx((lower, upper), abs=1e-3)


def test_wilson_interval_is_exact_at_the_edges():
    assert wilson_interval(0, 100)[0] == 0.0
    assert wilson_interval(100, 100)[1] == 1.0


@pytest.mark.parametrize(("k", "n"), [(0, 0), (-1, 10), (11, 10)])
def test_wilson_interval_rejects(k, n):
    with pytest.raises(ValueError):
        wilson_interval(k, n)


def test_describe_skips_none():
    assert describe([1.0, None, 3.0, 2.0], ("mean", "median", "max", "min")) == {
        "mean": 2.0,
        "median": 2.0,
        "max": 3.0,
        "min": 1.0,
        "n": 3,
    }
    assert describe(range(1, 11), ("p90",))["p90"] == pytest.approx(9.1)
    assert describe([None, None], ("mean",)) == {"mean": None, "n": 0}
    with pytest.raises(ValueError, match="unknown stats"):
        describe([1.0], ("average",))


@pytest.mark.parametrize(("k", "validated"), [(92, True), (91, False), (100, True)])
def test_validated_needs_the_lower_bound_at_n_100(k, validated):
    rows = [{"success": i < k, **{name: 0 for name in EVAL_SPEC.metric_names()[1:]}} for i in range(100)]
    summary = summarize(rows, EVAL_SPEC)
    assert summary["success"]["successes"] == k
    assert summary["validated"] is validated
    assert summary["thresholds"] == {"min_success": 0.9, "min_lower": 0.85}


# --- metrics on hand-built episodes -------------------------------------------------------------------------------


def test_reach_metrics():
    # distances after the reset and 5 steps: within 2 cm from step 2, out again at step 4, in at the end
    episode = reach_episode(
        [0.10, 0.05, 0.015, 0.01, 0.03, 0.012],
        actions=[[0, 0, 0, 0, 0], [1, 0, 0, 0, 0], [1, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]],
        held=[False, True, True, False, False],
        contact=[False, False, False, False, True],
        joint_limit=[False, False, False, False, False],
        joint_speed=[0.5, 1.2, 0.8, 0.1, 0.0],
    )
    row = EVAL_SPEC.evaluate(episode)
    assert row["success"] is True
    assert row["length"] == 5
    assert row["reward"] == pytest.approx(-(0.05 + 0.015 + 0.01 + 0.03 + 0.012))
    assert row["final_distance"] == 0.012
    assert row["steps_to_success"] == 2
    assert row["time_in_zone"] == pytest.approx(3 / 5)
    assert row["max_joint_speed"] == 1.2
    assert row["smoothness"] == pytest.approx((1 + 0 + 1 + 0) / 4)
    assert (row["held_steps"], row["joint_limit_steps"], row["contact_steps"]) == (2, 0, 1)
    assert (row["goal_x"], row["goal_y"], row["goal_z"]) == pytest.approx((0.25, 0.0, 0.15))
    assert list(row) == EVAL_SPEC.metric_names()


def test_reach_metrics_of_an_episode_that_never_succeeds():
    row = EVAL_SPEC.evaluate(reach_episode([0.10, 0.09, 0.08]))
    assert row["success"] is False
    assert row["steps_to_success"] is None
    assert row["time_in_zone"] == 0.0
    assert row["max_joint_speed"] is None  # the env did not report joint_speed


def test_smoothness_needs_two_steps():
    assert generic_spec().evaluate(reach_episode([0.1, 0.05]))["smoothness"] is None


def test_generic_spec_without_is_success():
    episode = reach_episode([0.1, 0.05, 0.04])
    episode.infos[-1].pop("is_success")
    rows = [generic_spec().evaluate(episode)]
    assert rows[0]["success"] is None
    summary = summarize(rows, generic_spec())
    assert summary["success"] is None and summary["validated"] is None


# --- the spec -----------------------------------------------------------------------------------------------------


def test_spec_overrides_merge_and_are_recorded():
    spec = EVAL_SPEC.with_overrides({"env_kwargs": {"success_m": 0.01}, "validated": {"min_lower": 0.9}})
    assert spec.env_kwargs == {"success_m": 0.01}
    assert spec.validated == Thresholds(min_success=0.9, min_lower=0.9)
    assert spec.describe()["overrides"] == {"env_kwargs": {"success_m": 0.01}, "validated": {"min_lower": 0.9}}
    assert spec.metrics is EVAL_SPEC.metrics
    assert EVAL_SPEC.env_kwargs == {}  # the registered spec is unchanged
    assert EVAL_SPEC.with_overrides({"validated": None}).validated is None
    assert EVAL_SPEC.with_overrides({"safety": ["held"]}).safety == ("held",)


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"name": "x"}, "cannot set"),
        ({"metrics": {}}, "cannot set"),
        ({"episodes": "100"}, "integer"),
        ({"episodes": 0}, "at least 1"),
        ({"env_kwargs": [1]}, "JSON object"),
        ({"validated": {"min_success": 2.0}}, r"\[0, 1\]"),
        ({"validated": {"max": 1}}, "min_success and min_lower"),
        ({"safety": "held"}, "list"),
    ],
)
def test_spec_overrides_reject(overrides, match):
    with pytest.raises(ValueError, match=match):
        EVAL_SPEC.with_overrides(overrides)


def test_task_metrics_cannot_reuse_generic_names():
    with pytest.raises(ValueError, match="clash"):
        EvalSpec(name="x", metrics={"reward": Metric(lambda ep: 0.0)})
    with pytest.raises(ValueError, match="clash"):
        EvalSpec(name="x", safety=("held",), metrics={"held_steps": Metric(lambda ep: 0.0)})


def test_the_registry_resolves_the_reach_spec():
    assert eval_spec("So101Reach-v0") is EVAL_SPEC
    assert eval_spec("so101_rl.envs:So101Reach-v0") is EVAL_SPEC


def test_an_env_without_a_spec_gets_the_generic_one_with_a_warning():
    with pytest.warns(UserWarning, match="no EvalSpec"):
        spec = eval_spec("CartPole-v1")
    assert spec.name == "generic" and spec.validated is None


# --- cache and files ----------------------------------------------------------------------------------------------


def test_is_current_only_for_the_same_key_and_committed_code():
    key = benchmark_key(which="best", episodes=100, seed0=20_000, spec=EVAL_SPEC, model_sha256="f" * 64, git=CLEAN_GIT)
    stored = json.loads(json.dumps({"format": evaluate.SUMMARY_FORMAT, "key": key}))  # as read back from the file
    assert is_current(stored, key)
    assert not is_current(None, key)
    assert not is_current(stored | {"format": 0}, key)
    stricter = EVAL_SPEC.with_overrides({"env_kwargs": {"success_m": 0.01}})
    other_spec = benchmark_key(which="best", episodes=100, seed0=20_000, spec=stricter, model_sha256="f" * 64, git=CLEAN_GIT)
    for changed in (
        {"episodes": 50},
        {"seed0": 0},
        {"which": "final"},
        {"model_sha256": "0" * 64},
        {"spec": other_spec["spec"]},
    ):
        assert not is_current(stored, key | changed), changed
    dirty = key | {"git": CLEAN_GIT | {"so101-rl": "a" * 40 + "-dirty"}}
    assert not is_current({"format": evaluate.SUMMARY_FORMAT, "key": dirty}, dirty)
    unknown = key | {"git": CLEAN_GIT | {"so101-core": None}}
    assert not is_current({"format": evaluate.SUMMARY_FORMAT, "key": unknown}, unknown)


def test_rows_round_trip_through_csv(tmp_path):
    rows = [{"episode": 0, "seed": 20_000, "success": True, "steps": None, "distance": 0.0123456789012345}]
    write_rows(tmp_path / "rows.csv", rows, list(rows[0]))
    assert read_rows(tmp_path / "rows.csv") == rows


# --- sim: scripted policies ---------------------------------------------------------------------------------------


class IKPolicy:
    """Cheats: knows the arm's kinematics. A damped least-squares step from the current targets toward the goal."""

    def __init__(self, env: ReachEnv, damping: float = 0.01, eps: float = 1e-4):
        self.kinematics = env.io.kinematics
        self.scale = env.io.action_scale
        self.damping = damping
        self.eps = eps

    def tip(self, targets: np.ndarray) -> np.ndarray:
        return self.kinematics.ee_position(dict(zip(ARM_JOINTS, targets, strict=True)))

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        targets = obs[TARGET].astype(np.float64)
        tip = self.tip(targets)
        nudges = self.eps * np.eye(len(ARM_JOINTS))
        jacobian = np.column_stack([(self.tip(targets + nudge) - tip) / self.eps for nudge in nudges])
        error = obs[GOAL].astype(np.float64) - tip
        step = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + self.damping**2 * np.eye(3), error)
        return np.clip(step / self.scale, -1.0, 1.0)


def seeds(n, seed0=0):
    return [(seed, None) for seed in range(seed0, seed0 + n)]


@pytest.mark.sim
def test_a_policy_that_never_moves(urdf):
    env = ReachEnv()
    try:
        episodes = run_episodes(env, lambda obs: np.zeros(len(ARM_JOINTS)), seeds(5))
    finally:
        env.close()
    rows = [EVAL_SPEC.evaluate(episode) for episode in episodes]
    for episode, row in zip(episodes, rows, strict=True):
        assert row["success"] is False and row["steps_to_success"] is None
        assert row["length"] == 120
        start = float(np.linalg.norm(episode.observations[0][GOAL] - episode.observations[0][EE]))
        assert row["final_distance"] == pytest.approx(start, abs=1e-3)  # it holds its start pose
        assert row["smoothness"] == 0.0
        assert row["held_steps"] == row["joint_limit_steps"] == row["contact_steps"] == 0
    summary = summarize(rows, EVAL_SPEC)
    assert summary["success"]["rate"] == 0.0 and summary["validated"] is False


@pytest.mark.sim
def test_a_policy_that_cheats_reaches_its_goals_and_repeats_exactly(urdf):
    env = ReachEnv()
    try:
        policy = IKPolicy(env)
        first = [EVAL_SPEC.evaluate(e) for e in run_episodes(env, policy, seeds(20, 20_000))]
        again = [EVAL_SPEC.evaluate(e) for e in run_episodes(env, policy, seeds(20, 20_000))]
    finally:
        env.close()
    assert first == again
    summary = summarize(first, EVAL_SPEC)
    assert summary["success"]["rate"] >= 0.9, [round(row["final_distance"] * 100, 1) for row in first]
    assert summary["metrics"]["final_distance"]["median"] < 0.005


# --- sim: the benchmark and the command ---------------------------------------------------------------------------


@pytest.mark.sim
def test_benchmark_writes_files_and_reuses_them(urdf, tmp_path, clean_git):
    run = untrained_run(tmp_path / "untrained", SafetyLimits.load())
    result = benchmark(run, "final", episodes=3)
    assert not result.cached and len(result.rows) == 3
    assert [row["seed"] for row in result.rows] == [20_000, 20_001, 20_002]
    csv_path, json_path = evaluate.benchmark_paths(run, "final")
    assert read_rows(csv_path) == result.rows
    summary = json.loads(json_path.read_text())
    assert summary["seeds"] == [20_000, 20_002] and summary["episodes"] == 3
    assert summary["spec"]["name"] == "reach" and summary["git"] == CLEAN_GIT
    assert summary["env_steps"] == 360
    config = json.loads((run / "config.json").read_text())
    assert config["benchmark"]["final"]["success"] == summary["success"]
    assert "key" not in config["benchmark"]["final"] and config["name"] == "untrained"  # the rest is kept
    # the status is stored with it: an untrained policy does not validate, and the run has no result (never trained)
    assert config["status"] == ("validated" if summary["validated"] else "interrupted")

    assert benchmark(run, "final", episodes=3).cached
    assert not benchmark(run, "final", episodes=3, force=True).cached
    assert not benchmark(run, "final", episodes=4).cached
    with pytest.raises(FileNotFoundError, match="no evaluation finished"):
        benchmark(run, "best")


@pytest.mark.sim
def test_spec_kwargs_change_the_env_and_the_key(urdf, tmp_path, clean_git):
    run = untrained_run(tmp_path / "untrained", SafetyLimits.load())
    loose = benchmark(run, "final", episodes=2, spec_overrides={"env_kwargs": {"success_m": 1.0}})
    assert loose.summary["success"]["rate"] == 1.0  # every tip is within a metre of its goal
    assert loose.summary["spec"]["overrides"] == {"env_kwargs": {"success_m": 1.0}}
    strict = benchmark(run, "final", episodes=2)
    assert not strict.cached and strict.summary["success"]["rate"] == 0.0


@pytest.mark.sim
def test_cli_benchmarks_runs(urdf, tmp_path, capsys, clean_git):
    run = untrained_run(tmp_path / "untrained", SafetyLimits.load())
    cli.main([str(run), "--episodes", "2"])
    out = capsys.readouterr().out
    assert "no best model yet, benchmarking the final one" in out
    [header, row] = [line for line in out.splitlines() if line.startswith(("run ", "untrained "))]
    assert header.split()[:3] == ["run", "model", "N"]
    assert row.split()[:3] == ["untrained", "final", "2"]
    assert "(cached)" not in row

    cli.main([str(run), "--episodes", "2", "--json"])
    [summary] = json.loads(capsys.readouterr().out)
    assert summary["episodes"] == 2 and summary["which"] == "final"

    cli.main([str(run), "--final", "--episodes", "2"])
    assert "(cached)" in capsys.readouterr().out
    cli.main([str(run), "--final", "--episodes", "2", "--force"])
    assert "(cached)" not in capsys.readouterr().out


def test_cli_reports_bad_runs_and_numbers(tmp_path, capsys):
    with pytest.raises(SystemExit) as stop:
        cli.main([str(tmp_path / "nothing")])
    assert stop.value.code == 1
    assert "No run at" in capsys.readouterr().err
    with pytest.raises(SystemExit, match="--episodes"):
        cli.main([str(tmp_path), "--episodes", "0"])
    with pytest.raises(SystemExit):
        cli.main([str(tmp_path), "--best", "--final"])


def test_train_cli_rejects_a_negative_benchmark():
    with pytest.raises(SystemExit, match="--benchmark"):
        train_cli.main(["--benchmark", "-1"])


# --- slow ---------------------------------------------------------------------------------------------------------


def train_args(tmp_path, name, *extra):
    return [
        "--steps", "2000", "--eval-every", "500", "--name", name, "--runs-dir", str(tmp_path), "--no-rerun",
        "--algo-kwargs", '{"learning_starts": 200}', *extra,
    ]  # fmt: skip


@pytest.mark.slow
@pytest.mark.sim
def test_train_benchmarks_the_best_model_at_the_end(urdf, tmp_path, capsys):
    train_cli.main(train_args(tmp_path, "bench", "--benchmark", "5"))
    run = tmp_path / "bench"
    for name in ("benchmark_best.csv", "benchmark_best.json"):
        assert (run / "eval" / name).is_file(), name
    assert len(read_rows(run / "eval" / "benchmark_best.csv")) == 5
    assert json.loads((run / "config.json").read_text())["benchmark"]["best"]["episodes"] == 5
    assert "Benchmarking the best model on 5 held-out episodes" in capsys.readouterr().out


@pytest.mark.slow
@pytest.mark.sim
def test_train_benchmarks_after_ctrl_c(urdf, tmp_path, monkeypatch):
    original = train_cli.train
    monkeypatch.setattr(
        train_cli, "train", lambda *args, **kwargs: original(*args, **kwargs, callbacks=[InterruptAt(1_200)])
    )
    train_cli.main(train_args(tmp_path, "stopped", "--benchmark", "3"))
    run = tmp_path / "stopped"
    assert json.loads((run / "config.json").read_text())["result"]["interrupted"]
    assert (run / "eval" / "benchmark_best.json").is_file()  # an evaluation finished before the stop
    assert len(read_rows(run / "eval" / "benchmark_best.csv")) == 3


@pytest.mark.slow
@pytest.mark.sim
def test_a_finished_run_is_benchmarked_as_trained(urdf, tmp_path):
    """#18's target: the benchmark of a run that reached >= 90 % eval success contains 90 % in its interval, and two
    runs give the same numbers. On a copy, so this repo's runs/ is not written to."""
    found = finished_reach_run()
    if found is None:
        pytest.skip("no finished So101Reach-v0 run with >= 90 % eval success in runs/; train one with so101-rl-train")
    run = Path(shutil.copytree(found, tmp_path / found.name, ignore=shutil.ignore_patterns("rerun.rrd", "tb")))
    first = benchmark(run)
    again = benchmark(run, force=True)
    _, upper = first.summary["success"]["ci95"]
    assert upper >= 0.9, first.summary["success"]  # consistent with the >= 90 % it reached in training
    assert again.rows == first.rows
    assert first.summary["wall_time_s"] < 30
