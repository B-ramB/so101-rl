"""Static reports of experiments: what differed, the numbers per run and per seed group, the plots, a conclusion.

    report = build_report([Path("runs/a-s0"), Path("runs/a-s1"), ...], title="SAC vs TD3")
    write_report(report, Path("reports/sac-vs-td3"))      # report.md, report.json and the PNGs
    keep_report(Path("reports/sac-vs-td3"))               # copy to docs/results/, fill the docs' report blocks

The command is `so101-rl-report` (`so101_rl.cli.report`). A report reads only what the run folders hold: config.json
(settings, result, the #18 benchmark summary), eval/benchmark_<which>.csv (per-episode distances), progress.csv (the
eval curve) and eval/goal_map_<which>.png (#21). Nothing is trained or run.

Seed groups are runs whose settings differ only in their seed (and code commit): `group_runs`. Per group with at least
3 seeds: the interquartile mean and a 95 % bootstrap interval of the benchmark success and of the steps to the first
eval at 90 %, and between groups the probability of improvement (`so101_rl.stats`). Fewer seeds: "not conclusive".

The nightly regression check (`check_baseline`) compares runs with a stored baseline (tests/baselines/*.json) and
fails below its threshold; `make_baseline` measures one from a few seeds.
"""

import dataclasses
import json
import os
import shutil
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from so101_rl.evaluate import benchmark_paths, goal_map_paths, read_rows
from so101_rl.runs import DISCARDED, REAL_TESTED, VALIDATED, read_run, write_json
from so101_rl.stats import MIN_SEEDS, bootstrap_ci, iqm, probability_of_improvement
from so101_rl.viz.compare import NOT_SETTINGS, _flatten, differences, read_progress

REPORT_FORMAT = 1
BASELINE_FORMAT = 1
TARGET = 0.9  # eval success that counts as "learned" for steps-to-target (the #4 target)
SUCCESS_KEY = "eval/success_rate"
STEPS_KEY = "time/total_timesteps"
ELAPSED_KEY = "time/time_elapsed"
NOT_A_GROUP = ("seed", "eval.seed", "git")  # settings that may differ inside a seed group
NOT_CONCLUSIVE = "not conclusive"
DOC_BLOCK = "<!-- so101-rl-report:{name} -->"  # a kept report fills the doc between this and the closing marker
DOC_BLOCK_END = "<!-- /so101-rl-report:{name} -->"
BASELINE_MARGIN = 0.10  # the threshold is the worst measured seed minus this (about the 95 % half-width at N = 100)


# --- the runs ------------------------------------------------------------------------------------------------------


@dataclasses.dataclass
class RunData:
    """What a report needs of one run folder."""

    path: Path
    config: dict
    row: dict  # the registry row (so101_rl.runs.read_run)
    which: str | None  # the benchmarked model: "best", "final" or None
    benchmark: dict | None  # its summary
    distances: list[float]  # final distance per benchmark episode (m)
    eval_steps: list[int]  # the eval curve: env steps ...
    eval_success: list[float]  # ... and eval success there
    eval_minutes: list[float]  # wall time at each eval (interpolated from the rollout rows), min
    group: str = ""

    @property
    def name(self) -> str:
        return self.row["name"]

    @property
    def seed(self) -> int | None:
        return self.config.get("seed")

    @property
    def success(self) -> float | None:
        return ((self.benchmark or {}).get("success") or {}).get("rate")

    @property
    def ci95(self) -> list[float] | None:
        return ((self.benchmark or {}).get("success") or {}).get("ci95")

    @property
    def median_distance(self) -> float | None:
        return ((self.benchmark or {}).get("metrics") or {}).get("final_distance", {}).get("median")

    @property
    def steps_to_target(self) -> int | None:
        """The env steps of the first eval with success >= 90 %; None if no eval got there."""
        for step, success in zip(self.eval_steps, self.eval_success, strict=True):
            if success >= TARGET - 1e-9:
                return step
        return None

    @property
    def wall_time_s(self) -> float | None:
        return self.row.get("wall_time_s")

    @property
    def steps_per_s(self) -> float | None:
        done, wall = self.row.get("steps_done"), self.wall_time_s
        return done / wall if done and wall else None

    def goal_map(self) -> Path | None:
        """The run's goal map PNG for the benchmarked model, or for any model; None if it has none."""
        for which in (self.which, "best", "final"):
            if which:
                png = goal_map_paths(self.path, which)[2]
                if png.is_file():
                    return png
        return None


def load_run_data(path: Path) -> RunData:
    """A run folder as `RunData`. Raises FileNotFoundError when it has no config.json."""
    path = Path(path)
    row = read_run(path)
    if "problem" in row:
        raise FileNotFoundError(f"{path} is not a run folder: {row['problem']}")
    config = json.loads((path / "config.json").read_text())
    which, summary = row.get("benchmark_which"), None
    distances: list[float] = []
    if which:
        summary = (config.get("benchmark") or {}).get(which)
        csv_path = benchmark_paths(path, which)[0]
        if csv_path.is_file():
            distances = [r["final_distance"] for r in read_rows(csv_path) if r.get("final_distance") is not None]
    progress = read_progress(path)
    steps, success = progress.get(SUCCESS_KEY, ([], []))
    minutes: list[float] = []
    if steps and ELAPSED_KEY in progress:
        t_steps, elapsed = progress[ELAPSED_KEY]
        minutes = (np.interp(steps, t_steps, elapsed) / 60.0).tolist()
    return RunData(path, config, row, which, summary, distances, list(steps), list(success), minutes)


# --- groups --------------------------------------------------------------------------------------------------------


def settings(config: Mapping[str, Any]) -> dict[str, Any]:
    """The run's settings as dotted keys, without what is not a setting (`NOT_SETTINGS`)."""
    return {key: value for key, value in _flatten(dict(config)).items() if key.split(".", 1)[0] not in NOT_SETTINGS}


def _value_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, sort_keys=True, default=str)


def group_runs(runs: Sequence[RunData]) -> dict[str, list[RunData]]:
    """Seed groups: runs whose settings differ only in `NOT_A_GROUP` (seed, eval seed, code commit), in the order of
    their first run. A group is named by the settings that set it apart, e.g. `algo=td3`; "all" when there is one."""
    varying = [key for key in differences([run.config for run in runs]) if key not in NOT_A_GROUP]
    varying = [key for key in varying if key.split(".", 1)[0] not in NOT_SETTINGS]
    groups: dict[str, list[RunData]] = {}
    for run in runs:
        flat = settings(run.config)
        label = ", ".join(f"{key}={_value_text(flat.get(key))}" for key in varying) or "all"
        run.group = label
        groups.setdefault(label, []).append(run)
    return groups


def group_stats(runs: Sequence[RunData]) -> dict[str, Any]:
    """The numbers of one seed group; the intervals only with at least `MIN_SEEDS` runs (else `conclusive` is False)."""
    successes = [run.success for run in runs if run.success is not None]
    to_target = [run.steps_to_target for run in runs]
    walls = [run.wall_time_s for run in runs if run.wall_time_s]
    rates = [run.steps_per_s for run in runs if run.steps_per_s]
    distances = [run.median_distance for run in runs if run.median_distance is not None]
    conclusive = len(runs) >= MIN_SEEDS and len(successes) == len(runs)
    stats: dict[str, Any] = {
        "runs": [run.name for run in runs],
        "seeds": [run.seed for run in runs],
        "conclusive": conclusive,
        "success": {"values": successes, "iqm": iqm(successes) if successes else None, "ci95": None},
        "steps_to_target": {
            "values": to_target,
            "reached": sum(step is not None for step in to_target),
            "iqm": None,
            "ci95": None,
        },
        "median_distance": float(np.median(distances)) if distances else None,
        "wall_time_s": float(np.mean(walls)) if walls else None,
        "steps_per_s": float(np.mean(rates)) if rates else None,
        "commits": sorted({(run.config.get("git") or {}).get("so101-rl") or "?" for run in runs}),
    }
    if conclusive:
        stats["success"]["ci95"] = list(bootstrap_ci(successes))
    reached = [step for step in to_target if step is not None]
    if reached and len(reached) == len(runs):
        stats["steps_to_target"]["iqm"] = iqm(reached)
        if conclusive:
            stats["steps_to_target"]["ci95"] = list(bootstrap_ci(reached))
    return stats


def comparisons(groups: Mapping[str, Sequence[RunData]], stats: Mapping[str, Mapping]) -> list[dict[str, Any]]:
    """P(X > Y) of the benchmark success for every pair of conclusive groups."""
    names = [name for name in groups if stats[name]["conclusive"]]
    pairs = []
    for i, x in enumerate(names):
        for y in names[i + 1 :]:
            result = probability_of_improvement(stats[x]["success"]["values"], stats[y]["success"]["values"])
            lower, upper = result["ci95"]
            verdict = f"{x} is better" if lower > 0.5 else f"{y} is better" if upper < 0.5 else "no clear difference"
            pairs.append({"x": x, "y": y, "p": result["p"], "ci95": result["ci95"], "verdict": verdict})
    return pairs


# --- the report ----------------------------------------------------------------------------------------------------


@dataclasses.dataclass
class Report:
    title: str
    runs: list[RunData]
    groups: dict[str, list[RunData]]
    stats: dict[str, dict[str, Any]]
    pairs: list[dict[str, Any]]
    differ: list[str]  # the settings (and commits) that differ between the runs
    date: str
    source: str  # how the runs were picked, e.g. "--tag sweep:probe-algo"
    baseline: dict | None = None  # the result of check_baseline, if one ran


def build_report(paths: Sequence[Path], title: str, source: str = "", include_discarded: bool = False) -> Report:
    """Read the runs and compute every number of the report. Raises ValueError without runs."""
    runs = [load_run_data(path) for path in paths]
    if not include_discarded:
        runs = [run for run in runs if run.row["status"] != DISCARDED]
    if not runs:
        raise ValueError("no runs to report on")
    groups = group_runs(runs)
    from so101_rl.plots import MAX_GROUPS

    if len(groups) > MAX_GROUPS:
        raise ValueError(f"{len(groups)} seed groups; a report shows at most {MAX_GROUPS} (one color each)")
    stats = {name: group_stats(members) for name, members in groups.items()}
    differ = [
        key
        for key in differences([run.config for run in runs])
        if key.split(".", 1)[0] not in NOT_SETTINGS and key != "eval.seed"  # the eval seed follows the seed
    ]
    return Report(
        title=title,
        runs=runs,
        groups=groups,
        stats=stats,
        pairs=comparisons(groups, stats),
        differ=differ,
        date=datetime.now().isoformat(timespec="seconds"),
        source=source,
    )


# --- cells ---------------------------------------------------------------------------------------------------------

DASH = "-"


def _pct(value: float | None, digits: int = 0) -> str:
    return DASH if value is None else f"{value * 100:.{digits}f} %"


def _interval(values: Sequence[float] | None, scale: float = 100.0, digits: int = 0) -> str:
    return "" if not values else f" [{values[0] * scale:.{digits}f}, {values[1] * scale:.{digits}f}]"


def _cm(meters: float | None) -> str:
    return DASH if meters is None else f"{meters * 100:.2f} cm"


def _steps(value: float | None) -> str:
    return DASH if value is None else f"{value / 1000:.0f}k"


def _minutes(seconds: float | None) -> str:
    return DASH if seconds is None else f"{seconds / 60:.1f} min"


def _rate(value: float | None) -> str:
    return DASH if value is None else f"{value:.0f}"


def _status(run: RunData) -> str:
    status = run.row["status"]
    return {VALIDATED: "validated", REAL_TESTED: "real-tested"}.get(status, status)


def _table(head: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    def line(cells):
        return "| " + " | ".join(str(c).replace("|", "\\|") for c in cells) + " |"

    return "\n".join([line(head), "|" + "---|" * len(head), *(line(row) for row in rows)])


def group_table(report: Report) -> str:
    """One row per seed group: IQM and interval when conclusive, else "not conclusive (n seeds)"."""
    rows = []
    for name, stats in report.stats.items():
        n = len(stats["runs"])
        success, to_target = stats["success"], stats["steps_to_target"]
        if stats["conclusive"]:
            success_text = _pct(success["iqm"]) + _interval(success["ci95"])
        else:
            single = success["values"][0] if n == 1 and success["values"] else None
            success_text = f"{_pct(single)}, {NOT_CONCLUSIVE} ({n} seed{'s' if n != 1 else ''})"
        if to_target["reached"] < n:
            target_text = f"{to_target['reached']} of {n} seeds reached it"
        elif stats["conclusive"]:
            target_text = _steps(to_target["iqm"]) + _interval(to_target["ci95"], scale=1e-3)
        else:
            target_text = _steps(to_target["iqm"])
        rows.append(
            [
                f"`{name}`",
                ", ".join(DASH if s is None else str(s) for s in stats["seeds"]),
                success_text,
                target_text,
                _cm(stats["median_distance"]),
                _minutes(stats["wall_time_s"]),
                _rate(stats["steps_per_s"]),
            ]
        )
    head = [
        "Group",
        "Seeds",
        "Benchmark success, IQM [95 % CI]",
        f"Steps to {TARGET * 100:.0f} % eval success, IQM [95 % CI]",
        "Median final distance",
        "Wall time (mean)",
        "Env steps/s",
    ]
    return _table(head, rows)


def runs_table(report: Report) -> str:
    rows = []
    for run in report.runs:
        to_target = run.steps_to_target
        rows.append(
            [
                run.name,
                f"`{run.group}`",
                DASH if run.seed is None else str(run.seed),
                (_pct(run.success) + _interval(run.ci95) + (" (final)" if run.which == "final" else ""))
                if run.success is not None
                else DASH,
                _cm(run.median_distance),
                "not reached" if to_target is None else _steps(to_target),
                _minutes(run.wall_time_s),
                _rate(run.steps_per_s),
                _status(run),
            ]
        )
    head = [
        "Run",
        "Group",
        "Seed",
        "Benchmark success [95 % Wilson]",
        "Median final distance",
        f"Steps to {TARGET * 100:.0f} %",
        "Wall time",
        "Env steps/s",
        "Status",
    ]
    return _table(head, rows)


def pairs_table(report: Report) -> str:
    rows = [
        [f"`{pair['x']}`", f"`{pair['y']}`", f"{pair['p']:.2f}" + _interval(pair["ci95"], 1.0, 2), pair["verdict"]]
        for pair in report.pairs
    ]
    return _table(["X", "Y", "P(X > Y) [95 % CI]", "Reading"], rows)


def differ_text(report: Report) -> str:
    """The settings that differ, with their values per run; or that nothing does."""
    if not report.differ:
        return "The runs have the same settings."
    lines = []
    for key in report.differ:
        values = []
        for run in report.runs:
            text = _value_text(settings(run.config).get(key))
            if key == "git.so101-rl" or key == "git.so101-core":
                text = text[:7]
            if text not in values:
                values.append(text)
        lines.append(f"- `{key}`: {', '.join(values)}")
    return "\n".join(lines)


def _shared(report: Report) -> str:
    first = report.runs[0].config
    parts = [f"env `{first.get('env_id', '?').rsplit(':', 1)[-1]}`"]
    for key, label in (("algo", "algo"), ("steps", "steps"), ("n_envs", "envs"), ("device", "device")):
        if key not in report.differ and first.get(key) is not None:
            value = f"{first[key]:,}".replace(",", " ") if isinstance(first[key], int) else first[key]
            parts.append(f"{label} {value}")
    return ", ".join(parts)


# --- writing -------------------------------------------------------------------------------------------------------

PLOTS = (
    ("eval_success.png", "Eval success vs env steps"),
    ("success_vs_time.png", "Eval success vs wall time"),
    ("final_distance.png", "Final distance per benchmark episode"),
)


def markdown(report: Report, goal_maps: Sequence[tuple[str, str]] = ()) -> str:
    """report.md. `goal_maps`: (run name, image path relative to the report)."""
    commits = sorted({f"{(run.config.get('git') or {}).get('so101-rl', '?')[:7]}" for run in report.runs})
    parts = [
        f"# {report.title}",
        "",
        f"Written by `so101-rl-report` on {report.date[:16].replace('T', ' ')} from {len(report.runs)} runs"
        + (f" ({report.source})" if report.source else "")
        + f": {_shared(report)}; so101-rl {', '.join(commits)}.",
        "",
        "## What differs",
        "",
        differ_text(report),
        "",
        "## Seed groups",
        "",
        (
            "Runs that differ only in their seed. With at least 3 seeds: the interquartile mean (IQM) over the seeds and a "
            "95 % bootstrap interval (rliable's recommendations for few runs). With fewer the numbers are "
            f'"{NOT_CONCLUSIVE}": a single seed says little about a setting.'
        ),
        "",
        group_table(report),
        "",
    ]
    if report.pairs:
        parts += [
            "### Which group is better",
            "",
            (
                "The probability that a run of X has a higher benchmark success than a run of Y (0.5: no difference), with "
                "a 95 % bootstrap interval. Only an interval that excludes 0.5 is a difference."
            ),
            "",
            pairs_table(report),
            "",
        ]
    parts += [
        "## Runs",
        "",
        (
            "Benchmark: 100 held-out episodes per run (`so101-rl-eval`, the best model unless marked final). Steps to "
            f"{TARGET * 100:.0f} %: the first training evaluation (10 episodes) at {TARGET * 100:.0f} % or more."
        ),
        "",
        runs_table(report),
        "",
        "## Plots",
        "",
    ]
    for file, title in PLOTS:
        parts += [f"![{title}]({file})", ""]
    parts += ["## Goal maps", ""]
    if goal_maps:
        parts += [f"![Goal map of {name}]({image})\n" for name, image in goal_maps]
    else:
        parts += ["No run has a goal map yet: `uv run so101-rl-eval runs/<name> --grid` makes one.", ""]
    if report.baseline is not None:
        parts += ["## Regression check", "", baseline_text(report.baseline), ""]
    parts += ["## Conclusion", "", "_To fill in: what the experiment showed, and what to try next._", ""]
    return "\n".join(parts)


def report_json(report: Report) -> dict[str, Any]:
    return {
        "format": REPORT_FORMAT,
        "title": report.title,
        "date": report.date,
        "source": report.source,
        "differ": report.differ,
        "groups": report.stats,
        "group_table": group_table(report),
        "comparisons": report.pairs,
        "runs": [
            {
                "name": run.name,
                "group": run.group,
                "seed": run.seed,
                "which": run.which,
                "success": run.success,
                "ci95": run.ci95,
                "median_distance": run.median_distance,
                "steps_to_target": run.steps_to_target,
                "wall_time_s": run.wall_time_s,
                "steps_per_s": run.steps_per_s,
                "status": run.row["status"],
                "git": run.config.get("git"),
            }
            for run in report.runs
        ],
        "baseline": report.baseline,
    }


def write_report(report: Report, out: Path) -> Path:
    """report.md, report.json, the plots and the goal maps into `out` (made if needed). Returns report.md's path."""
    from so101_rl.plots import eval_success_figure, final_distance_figure, success_vs_time_figure

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    eval_success_figure(report, out / PLOTS[0][0])
    success_vs_time_figure(report, out / PLOTS[1][0])
    final_distance_figure(report, out / PLOTS[2][0])
    maps = []
    for run in report.runs:
        png = run.goal_map()
        if png is not None:
            target = out / "goal_maps" / f"{run.name}.png"
            target.parent.mkdir(exist_ok=True)
            shutil.copyfile(png, target)
            maps.append((run.name, target.relative_to(out).as_posix()))
    path = out / "report.md"
    path.write_text(markdown(report, maps))
    write_json(out / "report.json", report_json(report))
    return path


def keep_report(out: Path, docs: Path) -> tuple[Path, list[Path]]:
    """Copy the report folder to `docs`/results/<name>/ and fill every report block for it in `docs`/*.md.

    A block is the text between `<!-- so101-rl-report:<name> -->` and `<!-- /so101-rl-report:<name> -->`; it gets the
    seed-group table, the eval curve and a link to the full report. Returns the copy and the docs it changed.
    """
    out, docs = Path(out), Path(docs)
    name = out.name
    kept = docs / "results" / name
    if kept.exists():
        shutil.rmtree(kept)
    shutil.copytree(out, kept)
    data = json.loads((out / "report.json").read_text())
    changed = []
    start, end = DOC_BLOCK.format(name=name), DOC_BLOCK_END.format(name=name)
    for doc in sorted(docs.glob("*.md")):
        text = doc.read_text()
        if start not in text or end not in text:
            continue
        before, rest = text.split(start, 1)
        _, after = rest.split(end, 1)
        doc.write_text(before + start + "\n" + doc_block(kept, doc.parent, data) + end + after)
        changed.append(doc)
    return kept, changed


def doc_block(kept: Path, doc_dir: Path, data: Mapping[str, Any]) -> str:
    """What a kept report puts into a doc: a generated note, the group table, the eval curve, a link."""
    link = Path(os.path.relpath(kept, doc_dir)).as_posix()
    table = data["group_table"]
    return (
        f"_Generated by `so101-rl-report --keep` from [{data['title']}]({link}/report.md) "
        f"({data['date'][:10]}); edit the report, not this block._\n\n"
        f"{table}\n\n![Eval success vs env steps]({link}/eval_success.png)\n"
    )


# --- the nightly regression check ---------------------------------------------------------------------------------


def make_baseline(runs: Sequence[RunData], margin: float = BASELINE_MARGIN, description: str = "") -> dict[str, Any]:
    """A baseline from runs of one setting (several seeds): their benchmark successes, and the threshold below which
    a new run fails, the worst of them minus `margin`. Raises ValueError for runs of different settings or without a
    benchmark."""
    if not runs:
        raise ValueError("no runs to make a baseline from")
    if len(group_runs(runs)) != 1:
        raise ValueError("a baseline needs runs of one setting (differing only in seed)")
    missing = [run.name for run in runs if run.success is None]
    if missing:
        raise ValueError(f"runs without a benchmark: {', '.join(missing)}")
    first = runs[0].config
    successes = {run.name: run.success for run in runs}
    worst = min(successes.values())
    return {
        "format": BASELINE_FORMAT,
        "description": description,
        "setting": {key: first.get(key) for key in ("env_id", "algo", "steps", "n_envs", "env_kwargs", "algo_kwargs")},
        "benchmark_episodes": (runs[0].benchmark or {}).get("episodes"),
        "successes": successes,
        "iqm": iqm(successes.values()),
        "margin": margin,
        "threshold": max(0.0, round(worst - margin, 4)),
        "date": datetime.now().isoformat(timespec="seconds"),
        "git": first.get("git"),
    }


def check_baseline(runs: Sequence[RunData], baseline: Mapping[str, Any]) -> dict[str, Any]:
    """Whether every run keeps the baseline's success: {"passed": bool, "runs": [{name, success, passed, problem}]}.

    A run of another setting, or without a benchmark, fails with its problem stated.
    """
    results = []
    for run in runs:
        problem = None
        for key, want in baseline["setting"].items():
            have = run.config.get(key)
            if key in ("env_kwargs", "algo_kwargs"):
                have, want = have or {}, want or {}
            if have != want:
                problem = f"{key} is {have!r}, the baseline's is {want!r}"
                break
        if problem is None and run.success is None:
            problem = "no benchmark"
        passed = problem is None and run.success >= baseline["threshold"]
        results.append({"name": run.name, "success": run.success, "passed": passed, "problem": problem})
    return {
        "passed": bool(results) and all(r["passed"] for r in results),
        "threshold": baseline["threshold"],
        "iqm": baseline["iqm"],
        "runs": results,
    }


def baseline_text(result: Mapping[str, Any]) -> str:
    verdict = "**passed**" if result["passed"] else "**FAILED**"
    lines = [
        (
            f"{verdict}: benchmark success must be at least {_pct(result['threshold'])} (the baseline's worst seed minus "
            f"the margin; its IQM is {_pct(result['iqm'])})."
        ),
        "",
    ]
    for run in result["runs"]:
        mark = "ok" if run["passed"] else "below" if run["problem"] is None else run["problem"]
        lines.append(f"- {run['name']}: {_pct(run['success'])} ({mark})")
    return "\n".join(lines)
