"""so101_rl.sweep and so101-rl-sweep: the sweep file, grid expansion and names, resume decisions, the train command.

The `slow` test runs a real 2-run sweep of tiny trainings, stops nothing, and resumes it (CI skips it).
"""

import json
import signal
import subprocess
import sys
import time

import pytest
from helpers import fake_run
from so101.utils.paths import FOLLOWER_URDF
from test_runs import benchmark, make_run

from so101_rl.cli import sweep as cli
from so101_rl.cli.train import build_parser as train_parser
from so101_rl.runs import list_runs, load_config
from so101_rl.sweep import (
    BENCHMARK,
    BLOCKED,
    RETRAIN,
    SKIP,
    TRAIN,
    expand,
    load_sweep,
    parse_sweep,
    plan,
    setting_name,
    train_args,
)

SWEEP = {
    "name": "action-cost",
    "base": {"steps": 60000, "env_kwargs": {"success_m": 0.02}},
    "grid": {"algo": ["sac", "td3"], "env_kwargs.action_cost": [0, 0.05], "seed": [0, 1, 2]},
}


def test_a_2x2x3_grid_gives_12_named_tagged_runs():
    runs = expand(parse_sweep(SWEEP))
    assert len(runs) == 12
    assert [run.name for run in runs[:4]] == [
        "action-cost-sac-action_cost0-s0",
        "action-cost-sac-action_cost0-s1",
        "action-cost-sac-action_cost0-s2",
        "action-cost-sac-action_cost0.05-s0",
    ]
    assert runs[-1].name == "action-cost-td3-action_cost0.05-s2"
    last = runs[-1].fields
    assert last["algo"] == "td3" and last["seed"] == 2 and last["steps"] == 60000
    assert last["env_kwargs"] == {"success_m": 0.02, "action_cost": 0.05}  # merged into the base's env_kwargs
    assert last["tags"] == ["sweep:action-cost"]
    assert runs[0].fields["env_kwargs"] == {"success_m": 0.02, "action_cost": 0}  # the base is not shared


def test_without_a_seed_in_the_grid_the_base_seed_is_used():
    runs = expand(parse_sweep({"name": "one", "base": {"seed": 4, "tags": ["x"]}, "notes": "why", "grid": {}}))
    [run] = runs
    assert run.name == "one-s4" and run.seed == 4
    assert run.fields["tags"] == ["x", "sweep:one"] and run.fields["notes"] == "why"


@pytest.mark.parametrize(
    ("setting", "name"),
    [
        ({"algo": "ppo", "seed": 1}, "ppo"),
        ({"algo_kwargs.learning_rate": 0.001}, "learning_rate0.001"),
        ({"env_kwargs.workspace": {"z_min": 0.05}}, "workspace_z_min_0.05"),
        ({"n_envs": 4, "env_kwargs.terminate": True}, "n_envs4-terminatetrue"),
        ({"seed": 3}, ""),
    ],
)
def test_setting_names(setting, name):
    assert setting_name(setting) == name


@pytest.mark.parametrize(
    ("data", "match"),
    [
        ([1], "mapping"),
        ({"name": "a b", "grid": {}}, "name must be"),
        ({"name": "s", "base": {"nope": 1}}, "not RunConfig fields"),
        ({"name": "s", "base": {"name": "x"}}, "not RunConfig fields"),
        ({"name": "s", "grid": {"learning_rate": [1]}}, "grid key 'learning_rate'"),
        ({"name": "s", "grid": {"env_kwargs": [{}]}}, "grid key 'env_kwargs'"),
        ({"name": "s", "grid": {"seed": []}}, "non-empty list"),
        ({"name": "s", "grid": {"seed": [0, 0]}}, "listed twice"),
        ({"name": "s", "grid": {"tags": [["a"]]}}, "cannot vary tags"),
        ({"name": "s", "benchmark": -1}, "benchmark"),
        ({"name": "s", "extra": 1}, "unknown sweep keys"),
    ],
)
def test_bad_sweep_files(data, match):
    with pytest.raises(ValueError, match=match):
        parse_sweep(data)


@pytest.mark.parametrize(
    ("grid", "match"),
    [
        ({"algo": ["sac", "dqn"]}, "action-cost-dqn-s0: algo must be one of"),
        ({"steps": [0]}, "steps must be at least 1"),
        ({"seed": ["x"]}, "seed must be an integer"),
        ({"env_kwargs.a": ["x y", "x_y"]}, "two runs would be named action-cost-x_y-s0"),
    ],
)
def test_bad_combinations(grid, match):
    with pytest.raises(ValueError, match=match):
        expand(parse_sweep({"name": "action-cost", "grid": grid}))


def test_load_sweep_reads_yaml(tmp_path):
    path = tmp_path / "sweep.yaml"
    path.write_text("name: s\nbase: {steps: 1000}\ngrid:\n  algo: [sac, td3]\n")
    sweep = load_sweep(path)
    assert sweep.source == path and [run.name for run in expand(sweep)] == ["s-sac-s0", "s-td3-s0"]
    path.write_text("name: [unclosed\n")
    with pytest.raises(ValueError, match="not valid YAML"):
        load_sweep(path)


def test_train_args_rebuild_the_run_config(tmp_path):
    from so101_rl.training import RunConfig

    sweep = parse_sweep(SWEEP | {"base": SWEEP["base"] | {"notes": "why", "eval_episodes": 5}})
    run = expand(sweep)[-1]
    args = train_parser().parse_args(train_args(run, tmp_path, benchmark=7))
    cfg = RunConfig(
        env=args.env,
        algo=args.algo,
        steps=args.steps,
        n_envs=args.n_envs,
        seed=args.seed,
        env_kwargs=args.env_kwargs,
        algo_kwargs=args.algo_kwargs,
        device=args.device,
        eval_every=args.eval_every,
        eval_episodes=args.eval_episodes,
        name=args.name,
        tags=args.tags,
        notes=args.notes,
    )
    assert cfg == RunConfig(**run.fields)
    assert (args.runs_dir, args.benchmark, args.no_rerun) == (tmp_path, 7, True)
    assert train_parser().parse_args(train_args(run, tmp_path, 7, rerun=True)).no_rerun is False


# --- resume -------------------------------------------------------------------------------------------------------


def test_plan_resumes_without_redoing_finished_runs(tmp_path):
    sweep = parse_sweep({"name": "s", "grid": {"seed": [0, 1, 2, 3, 4, 5, 6]}})
    runs = expand(sweep)
    tag = ["sweep:s"]
    make_run(tmp_path, "s-s1", tags=tag, benchmark=benchmark(0.9, False))  # done
    make_run(tmp_path, "s-s2", tags=tag, result={"interrupted": True})  # stopped by Ctrl+C
    make_run(tmp_path, "s-s3", tags=tag)  # trained, benchmark skipped
    make_run(tmp_path, "s-s4", tags=["sweep:other"])  # not this sweep's
    (tmp_path / "s-s5").mkdir()  # no config.json
    make_run(tmp_path, "s-s6", tags=tag, result=None, process={"pid": 1, "host": "another-machine"})  # running
    decisions = {run.name: (action, why) for run, action, why in plan(sweep, runs, tmp_path)}
    assert {name: action for name, (action, _) in decisions.items()} == {
        "s-s0": TRAIN,
        "s-s1": SKIP,
        "s-s2": RETRAIN,
        "s-s3": BENCHMARK,
        "s-s4": BLOCKED,
        "s-s5": BLOCKED,
        "s-s6": BLOCKED,
    }
    assert "not part of sweep s" in decisions["s-s4"][1]
    no_benchmark = parse_sweep({"name": "s", "grid": {"seed": [3]}, "benchmark": 0})
    assert plan(no_benchmark, expand(no_benchmark), tmp_path)[0][1] == SKIP


def test_dry_run_lists_and_starts_nothing(tmp_path, capsys, monkeypatch):
    path = tmp_path / "sweep.yaml"
    path.write_text(json.dumps(SWEEP))  # JSON is YAML too
    monkeypatch.setattr(cli.subprocess, "Popen", lambda *a, **k: pytest.fail("started a run"))
    cli.main([str(path), "--dry-run", "--runs-dir", str(tmp_path / "runs")])
    out = capsys.readouterr().out
    assert "Sweep action-cost: 12 runs" in out
    assert "action-cost-td3-action_cost0.05-s2  train" in out
    assert "Dry run: nothing started." in out
    assert not (tmp_path / "runs").exists()


def test_cli_rejects_a_bad_sweep(tmp_path):
    path = tmp_path / "sweep.yaml"
    path.write_text("name: s\ngrid: {algo: [dqn]}\n")
    with pytest.raises(SystemExit, match="algo must be one of"):
        cli.main([str(path), "--dry-run"])
    with pytest.raises(SystemExit, match="--jobs"):
        cli.main([str(path), "--jobs", "0"])


def test_ctrl_c_stops_the_running_jobs(tmp_path, capsys):
    """After Ctrl+C every job gets SIGINT, and is terminated when it does not exit."""
    stubborn = "import signal, time; signal.signal(signal.SIGINT, signal.SIG_IGN); time.sleep(60)"
    jobs = []
    for i, code in enumerate(["import time; time.sleep(60)", stubborn]):
        job = cli.Job(
            i + 1, f"job{i}", "train", tmp_path / f"job{i}", [sys.executable, "-c", code], tmp_path / f"{i}.log"
        )
        cli.start(job, 2)
        jobs.append(job)
    time.sleep(0.5)  # let the interpreters start
    start = time.monotonic()
    old = cli.STOP_TIMEOUT_S
    cli.STOP_TIMEOUT_S = 1.0
    try:
        cli.stop(jobs, 2, None)
    finally:
        cli.STOP_TIMEOUT_S = old
    assert time.monotonic() - start < 10
    assert jobs[0].returncode != 0 and jobs[1].returncode == -signal.SIGTERM
    assert "Stopping 2 run(s)" in capsys.readouterr().out


# --- a real sweep -------------------------------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.sim
def test_a_sweep_trains_benchmarks_and_resumes(tmp_path, capsys):
    if not FOLLOWER_URDF.exists():
        pytest.skip(f"no URDF at {FOLLOWER_URDF}")
    path = tmp_path / "sweep.yaml"
    path.write_text(
        "name: tiny\n"
        "base: {steps: 300, eval_every: 150, eval_episodes: 1, device: cpu, algo_kwargs: {learning_starts: 100}}\n"
        "grid:\n  algo: [sac, td3]\n  seed: [0]\n"
        "benchmark: 2\n"
    )
    runs_dir = tmp_path / "runs"
    cli.main([str(path), "--jobs", "2", "--runs-dir", str(runs_dir)])
    out = capsys.readouterr().out
    assert "List them again with: uv run so101-rl-runs --tag sweep:tiny" in out
    rows = {row["name"]: row for row in list_runs(runs_dir)}
    assert sorted(rows) == ["tiny-sac-s0", "tiny-td3-s0"]
    for name, row in rows.items():
        assert row["status"] in ("trained", "validated") and row["tags"] == ["sweep:tiny"]
        assert row["benchmark_episodes"] == 2
        assert (runs_dir / name / "sweep.yaml").read_text() == path.read_text()
        assert "Benchmarking" in (runs_dir / name / "train.log").read_text()

    # Ctrl+C left one run interrupted: resuming trains only that one again
    config = load_config(runs_dir / "tiny-td3-s0")
    config["result"]["interrupted"] = True
    config.pop("benchmark")
    (runs_dir / "tiny-td3-s0" / "config.json").write_text(json.dumps(config))
    sac_model = (runs_dir / "tiny-sac-s0" / "model.zip").stat().st_mtime_ns
    cli.main([str(path), "--runs-dir", str(runs_dir)])
    out = capsys.readouterr().out
    assert "tiny-sac-s0  skip" in out and "tiny-td3-s0  retrain" in out
    assert "[1/1] training tiny-td3-s0" in out
    assert (runs_dir / "tiny-sac-s0" / "model.zip").stat().st_mtime_ns == sac_model
    assert load_config(runs_dir / "tiny-td3-s0")["result"]["interrupted"] is False

    cli.main([str(path), "--runs-dir", str(runs_dir)])
    assert "Nothing to do: every run is done." in capsys.readouterr().out


def test_report_after_a_finished_sweep(tmp_path, capsys):
    path = tmp_path / "sweep.yaml"
    path.write_text("name: done\nbase: {steps: 30000}\ngrid:\n  seed: [0, 1, 2]\n")
    runs_dir = tmp_path / "runs"
    for seed in range(3):
        fake_run(runs_dir, f"done-s{seed}", seed=seed, tags=("sweep:done",))
    cli.main([str(path), "--runs-dir", str(runs_dir), "--report"])
    out = capsys.readouterr().out
    assert "Nothing to do: every run is done." in out
    report = tmp_path / "reports" / "sweep-done" / "report.md"
    assert "(3 runs, 1 seed groups)" in out and report.is_file()
    assert "# Sweep done" in report.read_text()


def test_subprocess_import_is_cheap():
    """so101-rl-sweep --dry-run imports training (for RunConfig) only when expanding; the CLI module itself is light."""
    code = "import sys, so101_rl.cli.sweep; sys.exit('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0
