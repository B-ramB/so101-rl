"""Train a grid of runs (several seeds per setting), each benchmarked, and list them together.

Run with:
    uv run so101-rl-sweep sweep.yaml --dry-run          # the runs it would train, and what it does with each
    uv run so101-rl-sweep sweep.yaml                    # one run at a time
    uv run so101-rl-sweep sweep.yaml --jobs 3           # three runs in parallel (each its own process)
    uv run so101-rl-runs --tag sweep:<name>             # the results, also while it runs
    uv run so101-rl-sweep sweep.yaml --report           # and a report at the end (so101-rl-report)

A sweep file is a base RunConfig plus a grid (see docs/runs.md):

    name: action-cost
    base: {steps: 60000}
    grid:
      algo: [sac, td3]
      env_kwargs.action_cost: [0, 0.05]
      seed: [0, 1, 2]

Every run is an `so101-rl-train` process with `--benchmark` (the sweep's `benchmark`, 100 episodes by default), named
`<sweep>-<setting>-s<seed>` and tagged `sweep:<name>`. Its output goes to train.log in its folder, next to a copy of
the sweep file.

Ctrl+C stops every run (their benchmarks too). Run the same command again to resume: finished runs are skipped, a
missing benchmark is run, and the sweep's interrupted runs are deleted and trained again. A folder that is not part of
the sweep is never touched.
"""

import argparse
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from so101_rl.runs import filter_runs, format_table, list_runs, read_run, sort_runs

LOG_DIR = ".sweeps"  # in the runs dir: logs of runs whose folder does not exist yet (hidden from so101-rl-runs)
POLL_S = 0.2
STOP_GRACE_S = 0.6  # after Ctrl+C: a second SIGINT this much later skips the runs' benchmarks
STOP_TIMEOUT_S = 60.0  # then they get this long to save and exit before they are terminated


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="so101-rl-sweep", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("sweep", type=Path, help="the sweep file (YAML)")
    parser.add_argument("--jobs", type=int, default=1, help="runs in parallel (default: %(default)s)")
    parser.add_argument("--dry-run", action="store_true", help="list the runs and what would happen, then stop")
    parser.add_argument("--runs-dir", type=Path, help="where run folders go (default: runs/ in this project)")
    parser.add_argument("--rerun", action="store_true", help="also record each run for Rerun (rerun.rrd)")
    parser.add_argument(
        "--report",
        action="store_true",
        help="write the sweep's report at the end (so101-rl-report) into reports/sweep-<name>/ next to the runs dir",
    )
    return parser


@dataclass
class Job:
    index: int
    name: str
    action: str
    folder: Path
    command: list[str]
    log: Path
    process: subprocess.Popen | None = None
    started: float = 0.0
    returncode: int | None = None
    lines: list[str] = field(default_factory=list)


def main(argv: list[str] | None = None) -> None:
    from so101_rl.sweep import BENCHMARK, BLOCKED, RETRAIN, SKIP, expand, load_sweep, plan, train_args

    args = build_parser().parse_args(argv)
    if args.jobs < 1:
        sys.exit("--jobs must be at least 1")
    try:
        sweep = load_sweep(args.sweep)
        runs = expand(sweep)
    except (OSError, ValueError) as e:
        sys.exit(str(e))
    if args.runs_dir is not None:
        runs_dir = args.runs_dir
    else:
        from so101_rl.training import default_runs_dir

        runs_dir = default_runs_dir()
    decisions = plan(sweep, runs, runs_dir)

    width = max(len(run.name) for run in runs)
    print(f"Sweep {sweep.name}: {len(runs)} runs -> {runs_dir}")
    for run, action, why in decisions:
        print(f"  {run.name.ljust(width)}  {action:9}  {why}".rstrip())
    if args.dry_run:
        print("\nDry run: nothing started.")
        return

    jobs = []
    for run, action, _ in decisions:
        if action in (SKIP, BLOCKED):
            continue
        folder = runs_dir / run.name
        if action == BENCHMARK:
            command = ["-m", "so101_rl.cli.evaluate", str(folder), "--episodes", str(sweep.benchmark)]
        else:
            command = ["-m", "so101_rl.cli.train", *train_args(run, runs_dir, sweep.benchmark, args.rerun)]
        log = runs_dir / LOG_DIR / sweep.name / f"{run.name}.log"
        jobs.append(Job(len(jobs) + 1, run.name, action, folder, [sys.executable, *command], log))

    for job in jobs:
        if job.action == RETRAIN:
            shutil.rmtree(job.folder)  # plan() checked: this sweep's own run, interrupted
    if jobs:
        runs_dir.mkdir(parents=True, exist_ok=True)
        stopped = run_jobs(jobs, args.jobs, sweep.source)
    else:
        print("\nNothing to do: every run is done.")
        stopped = False

    rows = sort_runs(filter_runs(list_runs(runs_dir), tags=[sweep.tag], include_discarded=True), "success")
    if rows:
        print("\n" + format_table(rows))
    print(f"\nList them again with: uv run so101-rl-runs --tag {sweep.tag}")
    if stopped:
        print("Stopped. Run the same command again to resume.")
        sys.exit(130)
    if args.report:
        from so101_rl.cli import report

        print()
        try:  # a report that cannot be written does not undo the sweep: say why and carry on
            out = runs_dir.parent / "reports" / f"sweep-{sweep.name}"  # reports/ next to runs/
            report.main(
                ["--tag", sweep.tag, "--runs-dir", str(runs_dir), "--out", str(out), "--title", f"Sweep {sweep.name}"]
            )
        except SystemExit as e:
            if e.code:
                print(f"No report: {e.code}")
    failed = [job for job in jobs if job.returncode]
    if failed:
        names = ", ".join(job.name for job in failed)
        sys.exit(f"{len(failed)} run(s) failed: {names}. Their output is in train.log (or {LOG_DIR}/).")


def run_jobs(jobs: list[Job], parallel: int, sweep_file: Path | None) -> bool:
    """Run the jobs, at most `parallel` at a time; True when Ctrl+C stopped them."""
    pending, running = list(jobs), []
    total = len(jobs)
    try:
        while pending or running:
            while pending and len(running) < parallel:
                job = pending.pop(0)
                start(job, total)
                running.append(job)
            time.sleep(POLL_S)
            for job in [job for job in running if job.process.poll() is not None]:
                running.remove(job)
                finish(job, total, sweep_file)
    except KeyboardInterrupt:
        stop(running, total, sweep_file)
        return True
    return False


def start(job: Job, total: int) -> None:
    job.log.parent.mkdir(parents=True, exist_ok=True)
    out = job.log.open("a")
    try:
        job.process = subprocess.Popen(job.command, stdout=out, stderr=subprocess.STDOUT)
    finally:
        out.close()
    job.started = time.monotonic()
    what = "benchmarking" if job.action == "benchmark" else "training"
    print(f"[{job.index}/{total}] {what} {job.name}", flush=True)


def finish(job: Job, total: int, sweep_file: Path | None) -> None:
    job.returncode = job.process.returncode
    minutes = (time.monotonic() - job.started) / 60
    if job.folder.is_dir():
        log = job.folder / "train.log"
        with log.open("a") as out:
            out.write(job.log.read_text())
        job.log.unlink()
        if sweep_file is not None:
            shutil.copyfile(sweep_file, job.folder / "sweep.yaml")
        row = read_run(job.folder)
        detail = row["status"]
        if row.get("benchmark_success") is not None:
            lower, upper = row["benchmark_ci95"]
            detail += f", benchmark {row['benchmark_success'] * 100:.0f} % [{lower * 100:.0f}, {upper * 100:.0f}]"
    else:
        log = job.log
        detail = "no run folder"
    if job.returncode:
        print(f"[{job.index}/{total}] {job.name} FAILED (exit {job.returncode}, {detail}); see {log}", flush=True)
    else:
        print(f"[{job.index}/{total}] {job.name} done in {minutes:.1f} min: {detail}", flush=True)


def stop(running: list[Job], total: int, sweep_file: Path | None) -> None:
    """After Ctrl+C: the runs saved what they had (they got the SIGINT too); a second SIGINT skips their benchmarks.
    Wait for them to exit, terminate any that do not. Another Ctrl+C terminates them at once."""
    print(f"\nStopping {len(running)} run(s)...", flush=True)
    try:
        for job in running:
            job.process.send_signal(signal.SIGINT)  # when the terminal's Ctrl+C did not reach it
        time.sleep(STOP_GRACE_S)
        for job in running:
            if job.process.poll() is None:
                job.process.send_signal(signal.SIGINT)  # skips the benchmark that starts after training stops
        deadline = time.monotonic() + STOP_TIMEOUT_S
        while any(job.process.poll() is None for job in running) and time.monotonic() < deadline:
            time.sleep(POLL_S)
    except KeyboardInterrupt:
        pass
    for job in running:
        if job.process.poll() is None:
            job.process.terminate()
            job.process.wait()
        finish(job, total, sweep_file)


if __name__ == "__main__":
    main()
