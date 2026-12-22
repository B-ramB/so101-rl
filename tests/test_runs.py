"""so101_rl.runs and so101-rl-runs: status, rows, filters, sorting, CSV and markdown, metadata edits, on a fake runs/.

No training here: the run folders hold only a config.json (and validation records), written as so101-rl-train,
so101-rl-eval and so101-rl-play write them.
"""

import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from so101_rl import runs as reg
from so101_rl.cli import runs as cli
from so101_rl.training import RunConfig

DEAD_PID = 2**22 + 12345  # above Linux's default pid_max: no such process


def benchmark(rate: float, validated: bool, which: str = "best") -> dict:
    return {
        which: {
            "which": which,
            "success": {"rate": rate, "episodes": 100, "ci95": [rate - 0.05, min(rate + 0.03, 1.0)]},
            "validated": validated,
        }
    }


def make_run(runs_dir: Path, name: str, **fields) -> Path:
    """A run folder with a config.json as so101-rl-train writes it, finished, overridden by `fields`."""
    run = runs_dir / name
    run.mkdir(parents=True)
    config = {
        "format": 1,
        "name": name,
        "env_id": "so101_rl.envs:So101Reach-v0",
        "env_kwargs": {},
        "algo": "sac",
        "seed": 0,
        "steps": 60_000,
        "started": "2026-12-01T10:00:00",
        "git": {"so101-rl": "3cae0947" + "0" * 32, "so101-core": "8055d0e" + "1" * 33 + "-dirty"},
        "tags": [],
        "notes": "",
        "status": "trained",
        "process": {"pid": DEAD_PID, "host": "elsewhere"},
        "result": {
            "steps_done": 60_000,
            "interrupted": False,
            "wall_time_s": 600.0,
            "best_success_rate": 0.6,
        },
    } | fields
    (run / "config.json").write_text(json.dumps(config))
    return run


def real_record(run: Path, date: str, reached: int, goals: int, mean_m: float, ruler: float | None = None) -> None:
    folder = run / "validation"
    folder.mkdir(exist_ok=True)
    summary = {"goals": goals, "reached": reached, "success": reached / goals, "mean_distance_m": mean_m}
    summary["mean_ruler_cm"] = ruler
    (folder / f"real_{date}.json").write_text(json.dumps({"date": date, "summary": summary}))


@pytest.fixture
def runs_dir(tmp_path):
    """Six runs and an incomplete folder."""
    d = tmp_path / "runs"
    make_run(d, "a-sac-s0", tags=["baseline"], benchmark=benchmark(0.94, True), started="2026-12-03T09:00:00")
    make_run(d, "b-td3-s1", algo="td3", seed=1, benchmark=benchmark(0.80, False), started="2026-12-02T09:00:00")
    make_run(d, "c-ppo-s0", algo="ppo", result={"steps_done": 20_000, "interrupted": True}, status="interrupted")
    make_run(d, "d-old", started="2026-11-20T09:00:00")  # config.json from before #19: no status, tags, notes
    old = json.loads((d / "d-old" / "config.json").read_text())
    for key in ("status", "tags", "notes", "process"):
        old.pop(key)
    (d / "d-old" / "config.json").write_text(json.dumps(old))
    real = make_run(d, "e-real", tags=["baseline", "candidate"], benchmark=benchmark(0.97, True))
    real_record(real, "20261210-100000", 2, 3, 0.025)
    real_record(real, "20261211-100000", 3, 3, 0.012, ruler=1.4)
    make_run(d, "f-gone", discarded=True, status="discarded", benchmark=benchmark(0.99, True))
    (d / "g-empty").mkdir()
    (d / ".sweeps").mkdir()  # hidden: not a run
    return d


def rows_by_name(runs_dir) -> dict[str, dict]:
    return {row["name"]: row for row in reg.list_runs(runs_dir)}


# --- status -------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("config", "validations", "status"),
    [
        ({"result": {"interrupted": False}}, [], "trained"),
        ({"result": {"interrupted": True}}, [], "interrupted"),
        ({"result": None}, [], "interrupted"),  # an old run that never finished: no process recorded
        ({"result": None, "process": {"pid": os.getpid(), "host": reg.socket.gethostname()}}, [], "running"),
        ({"result": None, "process": {"pid": DEAD_PID, "host": reg.socket.gethostname()}}, [], "interrupted"),
        ({"result": None, "process": {"pid": 1, "host": "another-machine"}}, [], "running"),
        ({"result": {}, "benchmark": benchmark(0.95, True)}, [], "validated"),
        ({"result": {}, "benchmark": benchmark(0.85, False)}, [], "trained"),
        ({"result": {}, "benchmark": benchmark(0.95, True)}, ["sim_1.json"], "validated"),
        ({"result": {}}, ["sim_1.json", "real_2.json"], "real-tested"),
        ({"result": {}, "discarded": True}, ["real_2.json"], "discarded"),
    ],
)
def test_derive_status(config, validations, status):
    assert reg.derive_status(config, validations) == status


def test_rows_of_every_folder(runs_dir):
    rows = rows_by_name(runs_dir)
    assert sorted(rows) == ["a-sac-s0", "b-td3-s1", "c-ppo-s0", "d-old", "e-real", "f-gone", "g-empty"]
    assert {name: row["status"] for name, row in rows.items()} == {
        "a-sac-s0": "validated",
        "b-td3-s1": "trained",
        "c-ppo-s0": "interrupted",
        "d-old": "trained",
        "e-real": "real-tested",
        "f-gone": "discarded",
        "g-empty": "incomplete",
    }
    a = rows["a-sac-s0"]
    assert (a["env"], a["algo"], a["seed"], a["steps_done"], a["wall_time_s"]) == ("reach", "sac", 0, 60_000, 600.0)
    assert a["benchmark_success"] == 0.94 and a["benchmark_ci95"] == pytest.approx([0.89, 0.97])
    assert rows["d-old"]["tags"] == [] and rows["d-old"]["notes"] == ""
    real = rows["e-real"]["real"]
    assert real["file"] == "real_20261211-100000.json" and (real["reached"], real["goals"]) == (3, 3)
    assert rows["g-empty"]["problem"] == "no config.json"


@pytest.mark.parametrize("content", ["{not json", "[1, 2]"])
def test_unreadable_config_is_incomplete(tmp_path, content):
    (tmp_path / "bad").mkdir()
    (tmp_path / "bad" / "config.json").write_text(content)
    row = reg.read_run(tmp_path / "bad")
    assert row["status"] == "incomplete" and row["problem"]


def test_a_missing_runs_dir_is_empty(tmp_path):
    assert reg.list_runs(tmp_path / "none") == []


# --- filters and sorting ------------------------------------------------------------------------------------------


def names(rows):
    return [row["name"] for row in rows]


def test_filters(runs_dir):
    rows = reg.list_runs(runs_dir)
    assert "f-gone" not in names(reg.filter_runs(rows))
    assert "f-gone" in names(reg.filter_runs(rows, include_discarded=True))
    assert names(reg.filter_runs(rows, status="discarded")) == ["f-gone"]
    assert names(reg.filter_runs(rows, algo="td3")) == ["b-td3-s1"]
    assert names(reg.filter_runs(rows, tags=["baseline"])) == ["a-sac-s0", "e-real"]
    assert names(reg.filter_runs(rows, tags=["baseline", "candidate"])) == ["e-real"]
    assert len(reg.filter_runs(rows, env="reach")) == 5  # every readable, not discarded run
    assert len(reg.filter_runs(rows, env="So101Reach-v0")) == 5
    assert reg.filter_runs(rows, env="lift") == []


def test_sorting(runs_dir):
    rows = reg.filter_runs(reg.list_runs(runs_dir), include_discarded=True)
    assert names(reg.sort_runs(rows, "success")) == [
        "f-gone",
        "e-real",
        "a-sac-s0",
        "b-td3-s1",
        "c-ppo-s0",  # no benchmark: last, by name
        "d-old",
        "g-empty",
    ]
    assert names(reg.sort_runs(rows, "date"))[:3] == ["a-sac-s0", "b-td3-s1", "c-ppo-s0"]
    assert names(reg.sort_runs(rows, "date"))[-1] == "g-empty"
    assert names(reg.sort_runs(rows, "steps"))[-2:] == ["c-ppo-s0", "g-empty"]
    with pytest.raises(ValueError, match="sort"):
        reg.sort_runs(rows, "name")


# --- the command --------------------------------------------------------------------------------------------------


def test_cli_table(runs_dir, capsys):
    cli.main(["--runs-dir", str(runs_dir)])
    out = capsys.readouterr().out
    lines = out.splitlines()
    assert lines[0].split()[:3] == ["run", "date", "env"]
    assert lines[1].startswith("a-sac-s0")  # newest first
    assert "94 % [89, 97]" in out and "validated" in out
    assert "3/3 1.4 cm" in out  # the latest real record, its ruler error
    assert "3cae094/8055d0e*" in out  # commits; * = uncommitted changes
    assert "g-empty" in out and "incomplete" in out
    assert "f-gone" not in out
    assert "6 of 7 runs; 1 discarded hidden (--all)." in out


def test_cli_filters_sort_and_limit(runs_dir, capsys):
    cli.main(["--runs-dir", str(runs_dir), "--tag", "baseline", "--sort", "success", "--limit", "1"])
    out = capsys.readouterr().out
    assert "e-real" in out and "a-sac-s0" not in out
    assert "1 of 7 runs" in out


def test_cli_markdown(runs_dir, capsys):
    cli.main(["--runs-dir", str(runs_dir), "--status", "validated", "--markdown"])
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines[0].startswith("| run | date | env |")
    assert lines[1].startswith("| --- |")
    assert len(lines) == 3 and lines[2].startswith("| a-sac-s0 |")


def test_cli_csv(runs_dir, tmp_path, capsys):
    path = tmp_path / "runs.csv"
    cli.main(["--runs-dir", str(runs_dir), "--all", "--csv", str(path)])
    assert "Wrote 7 runs" in capsys.readouterr().out
    with path.open() as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == list(reg.CSV_COLUMNS)
        rows = {row["name"]: row for row in reader}
    assert rows["a-sac-s0"]["benchmark_success"] == "0.94"
    assert rows["a-sac-s0"]["benchmark_ci95_low"] == str(0.94 - 0.05)
    assert rows["e-real"]["tags"] == "baseline;candidate"
    assert rows["e-real"]["real_reached"] == "3" and rows["e-real"]["real_mean_ruler_cm"] == "1.4"
    assert rows["e-real"]["git_so101_core"].endswith("-dirty")
    assert rows["g-empty"]["status"] == "incomplete" and rows["g-empty"]["problem"] == "no config.json"
    assert rows["c-ppo-s0"]["benchmark_success"] == ""


def test_cli_without_runs(tmp_path, capsys):
    cli.main(["--runs-dir", str(tmp_path)])
    assert "No runs in" in capsys.readouterr().out


# --- metadata edits -----------------------------------------------------------------------------------------------


def config_of(run: Path) -> dict:
    return json.loads((run / "config.json").read_text())


def test_cli_edits_metadata(runs_dir, capsys):
    run = runs_dir / "b-td3-s1"
    cli.main(["tag", str(run), "baseline", "td3", "baseline"])
    assert config_of(run)["tags"] == ["baseline", "td3"]
    cli.main(["untag", str(run), "td3"])
    assert config_of(run)["tags"] == ["baseline"]
    cli.main(["note", str(run), "jerky near the base"])
    assert config_of(run)["notes"] == "jerky near the base"
    cli.main(["discard", str(run)])
    assert config_of(run)["status"] == "discarded" and config_of(run)["discarded"] is True
    cli.main(["discard", "--undo", str(run)])
    assert config_of(run)["status"] == "trained" and "discarded" not in config_of(run)
    assert "b-td3-s1: trained" in capsys.readouterr().out
    assert sorted(p.name for p in run.iterdir()) == ["config.json"]  # written atomically: no temp file left


def test_old_config_gets_its_status_on_the_first_edit(runs_dir):
    run = runs_dir / "d-old"
    reg.edit_metadata(run, add_tags=["old"])
    config = config_of(run)
    assert config["status"] == "trained" and config["tags"] == ["old"]
    assert config["result"]["steps_done"] == 60_000  # everything else kept


@pytest.mark.parametrize(
    ("args", "match"),
    [
        (["untag", "b-td3-s1", "nope"], "has no tag 'nope'"),
        (["tag", "b-td3-s1", "a,b"], "comma"),
        (["tag", "b-td3-s1", " "], "non-empty"),
        (["note", "g-empty", "x"], "no config.json"),
    ],
)
def test_cli_rejects_bad_edits(runs_dir, args, match):
    args = [args[0], str(runs_dir / args[1]), *args[2:]]
    with pytest.raises(SystemExit, match=match):
        cli.main(args)


def test_run_config_checks_tags():
    assert RunConfig(tags=[" a ", "b", "a"], notes="why").tags == ["a", "b"]
    with pytest.raises(ValueError, match="comma"):
        RunConfig(tags=["a,b"])


def test_train_cli_passes_tags_and_notes(monkeypatch, tmp_path):
    from so101_rl.cli import train as train_cli

    seen = {}

    def fake_train(cfg, runs_dir, **kwargs):
        seen["cfg"] = cfg
        raise ValueError("stop here")

    monkeypatch.setattr(train_cli, "train", fake_train)
    args = ["--tag", "x", "--tag", "sweep:s", "--notes", "why", "--eval-episodes", "3", "--no-rerun"]
    with pytest.raises(SystemExit, match="stop here"):
        train_cli.main([*args, "--runs-dir", str(tmp_path)])
    cfg = seen["cfg"]
    assert (cfg.tags, cfg.notes, cfg.eval_episodes) == (["x", "sweep:s"], "why", 3)


# --- speed --------------------------------------------------------------------------------------------------------


def test_lists_100_runs_in_under_a_second(tmp_path):
    for i in range(100):
        run = make_run(tmp_path, f"run-{i:03d}", benchmark=benchmark(0.9, True), tags=["t"])
        if i % 10 == 0:
            real_record(run, "20261211-100000", 3, 3, 0.01)
    start = time.perf_counter()
    rows = reg.list_runs(tmp_path)
    table = reg.format_table(reg.sort_runs(reg.filter_runs(rows, tags=["t"]), "success"))
    assert time.perf_counter() - start < 1.0
    assert len(rows) == 100 and table.count("\n") == 100


def test_the_command_does_not_import_torch():
    """So it starts fast: the registry only reads JSON."""
    code = "import sys, so101_rl.cli.runs; sys.exit('torch' in sys.modules or 'stable_baselines3' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0
