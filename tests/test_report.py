"""so101-rl-report (#20): statistics over seeds, seed groups, the report's tables and files, keeping a report in the
docs, and the nightly regression check.

All fast: the run folders are written by hand (config.json with a benchmark summary, progress.csv, the benchmark CSV),
so nothing trains, and the plots are drawn headless (Agg).
"""

import json

import numpy as np
import pytest
from helpers import fake_run

from so101_rl.cli import report as cli
from so101_rl.report import (
    NOT_CONCLUSIVE,
    build_report,
    check_baseline,
    group_runs,
    group_table,
    keep_report,
    load_run_data,
    make_baseline,
    write_report,
)
from so101_rl.runs import list_runs
from so101_rl.stats import bootstrap_ci, iqm, probability_of_improvement

PNG = b"\x89PNG\r\n\x1a\n"


# --- stats ---------------------------------------------------------------------------------------------------------


def test_iqm_cuts_a_quarter_from_each_end():
    assert iqm([0.2, 0.5, 0.8]) == pytest.approx(0.5)  # 3 values: nothing cut, the mean
    assert iqm([0.94, 0.90, 0.97, 0.41]) == pytest.approx(0.92)  # 4: the lowest and highest go
    assert iqm([1, 2, 3, 4, 5, 6, 7, 100]) == pytest.approx(4.5)  # 8: two from each end
    with pytest.raises(ValueError):
        iqm([])


def test_bootstrap_is_seeded_and_brackets_the_estimate():
    values = [0.21, 0.14, 0.26, 0.30, 0.18]
    first, again = bootstrap_ci(values), bootstrap_ci(values)
    assert first == again  # the same numbers give the same interval
    assert first[0] <= iqm(values) <= first[1]
    assert min(values) <= first[0] and first[1] <= max(values)
    assert bootstrap_ci([0.5, 0.5, 0.5]) == (0.5, 0.5)


def test_probability_of_improvement():
    clear = probability_of_improvement([0.9, 0.92, 0.95], [0.2, 0.3, 0.25])
    assert clear["p"] == 1.0 and clear["ci95"] == [1.0, 1.0]
    same = probability_of_improvement([0.3, 0.3], [0.3, 0.3])
    assert same["p"] == 0.5  # ties count half
    mixed = probability_of_improvement([0.3, 0.2, 0.5], [0.25, 0.35, 0.4])
    assert mixed["p"] == pytest.approx(4 / 9)
    assert mixed["ci95"][0] < 0.5 < mixed["ci95"][1]


# --- groups and tables ---------------------------------------------------------------------------------------------


def test_runs_that_differ_only_in_seed_form_a_group(tmp_path):
    paths = [fake_run(tmp_path, f"sac-s{s}", seed=s) for s in range(3)]
    paths += [fake_run(tmp_path, f"td3-s{s}", algo="td3", seed=s) for s in range(2)]
    paths.append(fake_run(tmp_path, "sac-cost", seed=0, env_kwargs={"action_cost": 0.05}))
    runs = [load_run_data(p) for p in paths]
    groups = group_runs(runs)
    assert {name: [run.name for run in members] for name, members in groups.items()} == {
        "algo=sac, env_kwargs.action_cost=null": ["sac-s0", "sac-s1", "sac-s2"],
        "algo=td3, env_kwargs.action_cost=null": ["td3-s0", "td3-s1"],
        "algo=sac, env_kwargs.action_cost=0.05": ["sac-cost"],
    }
    one = group_runs([load_run_data(p) for p in paths[:3]])
    assert list(one) == ["all"]


def test_group_table_needs_three_seeds(tmp_path):
    paths = [fake_run(tmp_path, f"sac-s{s}", seed=s, success=v) for s, v in enumerate((0.9, 0.95, 0.97))]
    paths += [fake_run(tmp_path, f"td3-s{s}", algo="td3", seed=s, success=v) for s, v in enumerate((0.4, 0.5))]
    report = build_report(paths, "test")
    sac, td3 = report.stats["algo=sac"], report.stats["algo=td3"]
    assert sac["conclusive"] and not td3["conclusive"]
    assert sac["success"]["iqm"] == pytest.approx(np.mean([0.9, 0.95, 0.97]))
    assert sac["success"]["ci95"] == list(bootstrap_ci([0.9, 0.95, 0.97]))
    assert td3["success"]["ci95"] is None
    table = group_table(report)
    assert f"{NOT_CONCLUSIVE} (2 seeds)" in table
    assert "94 % [90, 97]" in table
    assert report.pairs == []  # only conclusive groups are compared


def test_steps_to_target(tmp_path):
    reached = [fake_run(tmp_path, f"a-s{s}", seed=s, curve=(0.2, 0.9, 1.0)) for s in range(3)]
    report = build_report(reached, "t")
    assert [run.steps_to_target for run in report.runs] == [20_000] * 3
    assert report.stats["all"]["steps_to_target"]["iqm"] == 20_000
    slow = fake_run(tmp_path, "a-s3", seed=3, curve=(0.2, 0.5, 0.8))
    report = build_report([*reached, slow], "t")
    assert report.runs[-1].steps_to_target is None
    assert report.stats["all"]["steps_to_target"]["iqm"] is None  # not every seed got there: no IQM
    assert "3 of 4 seeds reached it" in group_table(report)


def test_groups_are_compared(tmp_path):
    good = [fake_run(tmp_path, f"sac-s{s}", seed=s, success=v) for s, v in enumerate((0.9, 0.92, 0.95))]
    bad = [fake_run(tmp_path, f"td3-s{s}", algo="td3", seed=s, success=v) for s, v in enumerate((0.2, 0.3, 0.25))]
    [pair] = build_report(good + bad, "t").pairs
    assert pair["x"] == "algo=sac" and pair["p"] == 1.0 and pair["verdict"] == "algo=sac is better"


def test_discarded_runs_are_left_out(tmp_path):
    paths = [fake_run(tmp_path, f"r-s{s}", seed=s) for s in range(2)]
    config = json.loads((paths[1] / "config.json").read_text())
    (paths[1] / "config.json").write_text(json.dumps(config | {"discarded": True}))
    assert [run.name for run in build_report(paths, "t").runs] == ["r-s0"]
    assert len(build_report(paths, "t", include_discarded=True).runs) == 2


# --- files ---------------------------------------------------------------------------------------------------------


def test_report_files(tmp_path):
    runs_dir = tmp_path / "runs"
    paths = [fake_run(runs_dir, f"sac-s{s}", seed=s, success=0.2 + s / 10) for s in range(3)]
    paths += [fake_run(runs_dir, f"td3-s{s}", algo="td3", seed=s, success=0.1) for s in range(3)]
    (paths[0] / "eval" / "goal_map_best.png").write_bytes(PNG + b"map")
    report = build_report(paths, "SAC vs TD3")
    out = write_report(report, tmp_path / "out").parent
    for name in ("eval_success.png", "success_vs_time.png", "final_distance.png"):
        assert (out / name).read_bytes()[:8] == PNG
    assert (out / "goal_maps" / "sac-s0.png").read_bytes() == PNG + b"map"
    text = (out / "report.md").read_text()
    for part in (
        "# SAC vs TD3",
        "- `algo`: sac, td3",
        "![Eval success vs env steps](eval_success.png)",
        "## Conclusion",
    ):
        assert part in text
    assert "![Goal map of sac-s0](goal_maps/sac-s0.png)" in text
    assert "`eval.seed`" not in text  # it follows the seed
    data = json.loads((out / "report.json").read_text())
    # the group numbers match the registry (#19)
    registry = {row["name"]: row["benchmark_success"] for row in list_runs(runs_dir)}
    for group in data["groups"].values():
        assert group["success"]["values"] == [registry[name] for name in group["runs"]]


def test_keep_copies_the_report_and_fills_the_doc_blocks(tmp_path):
    paths = [fake_run(tmp_path / "runs", f"sac-s{s}", seed=s) for s in range(3)]
    out = tmp_path / "reports" / "probe"
    write_report(build_report(paths, "Probe"), out)
    docs = tmp_path / "docs"
    docs.mkdir()
    marker = "<!-- so101-rl-report:probe -->\nold text\n<!-- /so101-rl-report:probe -->"
    (docs / "training.md").write_text(f"# Training\n\n## Results\n\n{marker}\n\nHand-written notes stay.\n")
    (docs / "other.md").write_text("no block\n")
    kept, changed = keep_report(out, docs)
    assert kept == docs / "results" / "probe" and (kept / "report.md").is_file()
    assert changed == [docs / "training.md"]
    text = (docs / "training.md").read_text()
    assert "old text" not in text and "Hand-written notes stay." in text
    assert "](results/probe/report.md)" in text and "| `all` | 0, 1, 2 |" in text
    assert keep_report(out, docs)[1] == [docs / "training.md"]  # again: the block is replaced, not added
    assert (docs / "training.md").read_text().count("so101-rl-report:probe -->") == 2


def test_cli_by_tag(tmp_path, capsys):
    runs_dir = tmp_path / "runs"
    for s in range(3):
        fake_run(runs_dir, f"a-s{s}", seed=s, tags=("sweep:a",))
    fake_run(runs_dir, "other", seed=9)
    cli.main(["--tag", "sweep:a", "--runs-dir", str(runs_dir), "--out", str(tmp_path / "rep")])
    assert "3 runs, 1 seed groups" in capsys.readouterr().out
    assert "a-s2" in (tmp_path / "rep" / "report.md").read_text()
    assert "other" not in (tmp_path / "rep" / "report.md").read_text()
    with pytest.raises(SystemExit, match="no runs"):
        cli.main(["--tag", "nothing", "--runs-dir", str(runs_dir)])


# --- the regression check ------------------------------------------------------------------------------------------


def test_baseline_from_three_seeds_and_the_check(tmp_path):
    probes = [fake_run(tmp_path, f"probe-s{s}", seed=s, success=v) for s, v in enumerate((0.23, 0.14, 0.26))]
    baseline = make_baseline([load_run_data(p) for p in probes])
    assert baseline["threshold"] == pytest.approx(0.04)  # the worst seed minus 10 points
    assert baseline["iqm"] == pytest.approx(np.mean([0.23, 0.14, 0.26]))
    assert baseline["setting"]["steps"] == 30_000 and baseline["setting"]["algo"] == "sac"

    ok = fake_run(tmp_path, "nightly-ok", seed=0, success=0.05)
    broken = fake_run(tmp_path, "nightly-broken", seed=0, success=0.0)
    other = fake_run(tmp_path, "nightly-td3", algo="td3", success=0.5)
    result = check_baseline([load_run_data(ok)], baseline)
    assert result["passed"]
    result = check_baseline([load_run_data(p) for p in (broken, other)], baseline)
    assert not result["passed"]
    assert [r["passed"] for r in result["runs"]] == [False, False]
    assert result["runs"][1]["problem"] == "algo is 'td3', the baseline's is 'sac'"

    with pytest.raises(ValueError, match="one setting"):
        make_baseline([load_run_data(p) for p in (*probes, other)])


def test_cli_baseline(tmp_path, capsys):
    probes = [str(fake_run(tmp_path, f"probe-s{s}", seed=s, success=v)) for s, v in enumerate((0.23, 0.14, 0.26))]
    baseline = tmp_path / "baselines" / "probe.json"
    cli.main([*probes, "--out", str(tmp_path / "r1"), "--baseline", str(baseline), "--update-baseline"])
    assert "threshold 4 %" in capsys.readouterr().out and baseline.is_file()

    ok = fake_run(tmp_path, "nightly-ok", seed=0, success=0.2)
    cli.main([str(ok), "--out", str(tmp_path / "r2"), "--baseline", str(baseline)])
    assert "Regression check passed." in capsys.readouterr().out
    assert "**passed**" in (tmp_path / "r2" / "report.md").read_text()

    broken = fake_run(tmp_path, "nightly-broken", seed=0, success=0.01)
    with pytest.raises(SystemExit, match="Regression check failed"):
        cli.main([str(broken), "--out", str(tmp_path / "r3"), "--baseline", str(baseline)])
    assert "below the threshold" in capsys.readouterr().out
    assert "**FAILED**" in (tmp_path / "r3" / "report.md").read_text()

    with pytest.raises(SystemExit, match="needs --baseline"):
        cli.main([str(ok), "--update-baseline"])
