"""Write a static report of an experiment: what differs, the numbers per run and per seed group, plots, goal maps.

Run with:
    uv run so101-rl-report --tag sweep:probe-algo                   # every run with the tag, into reports/sweep-probe-algo/
    uv run so101-rl-report runs/a-s0 runs/a-s1 runs/b-s0 --name a-vs-b --title "A vs B"
    uv run so101-rl-report --tag sweep:probe-algo --keep            # also copy it to docs/results/ (to commit it)

    # the nightly regression check: fail when the run's benchmark falls below the baseline
    uv run so101-rl-report runs/nightly-probe --baseline tests/baselines/reach_probe.json
    uv run so101-rl-report runs/probe-s0 runs/probe-s1 runs/probe-s2 --baseline tests/baselines/reach_probe.json \\
        --update-baseline                                           # measure the baseline again from these seeds

The report is report.md (readable on GitHub, pasteable into Notion), report.json and PNGs in reports/<name>/
(git-ignored). It reads only the run folders: benchmark them first (`so101-rl-eval`, done by so101-rl-train), and add
goal maps with `so101-rl-eval --grid`. See docs/reports.md.
"""

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

from so101.utils.paths import find_project_root, pretty

from so101_rl.report import build_report, check_baseline, keep_report, make_baseline, write_report
from so101_rl.runs import filter_runs, list_runs, write_json
from so101_rl.training import default_runs_dir


def default_reports_dir() -> Path:
    """reports/ at the root of the project you run in (git-ignored)."""
    return find_project_root() / "reports"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="so101-rl-report", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("runs", nargs="*", type=Path, help="run folders (or use --tag)")
    parser.add_argument("--tag", action="append", default=[], help="the runs with this tag (repeat: all of them)")
    parser.add_argument("--runs-dir", type=Path, help="where --tag looks (default: runs/ in this project)")
    parser.add_argument("--all", action="store_true", help="include discarded runs")
    parser.add_argument("--name", help="the report's folder name (default: the tag, or report-<date>)")
    parser.add_argument("--title", help="the report's title (default: from the name)")
    parser.add_argument("--out", type=Path, help="the report's folder (default: reports/<name>/)")
    parser.add_argument("--keep", action="store_true", help="copy the report to docs/results/<name>/ to commit it")
    parser.add_argument("--baseline", type=Path, help="check the runs against this baseline (exit 1 if one is below)")
    parser.add_argument("--update-baseline", action="store_true", help="with --baseline: write it from these runs")
    return parser


def percent(value: float) -> str:
    return f"{value * 100:.0f} %"


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", text).strip("-") or "report"


def pick_runs(args: argparse.Namespace) -> tuple[list[Path], str]:
    """The run folders and how they were picked."""
    paths = list(args.runs)
    source = []
    if args.tag:
        runs_dir = args.runs_dir or default_runs_dir()
        rows = filter_runs(list_runs(runs_dir), tags=args.tag, include_discarded=args.all)
        paths += [row["path"] for row in rows if row["path"] not in paths]
        source.append(" ".join(f"--tag {tag}" for tag in args.tag))
    return paths, ", ".join(source)


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.update_baseline and not args.baseline:
        sys.exit("--update-baseline needs --baseline <file>")
    paths, source = pick_runs(args)
    if not paths:
        sys.exit("no runs: give run folders or a --tag that some runs have")
    name = slug(args.name or (args.tag[0] if args.tag else f"report-{datetime.now():%Y%m%d-%H%M}"))
    out = args.out or default_reports_dir() / name
    title = args.title or name

    try:
        report = build_report(paths, title, source, include_discarded=args.all)
    except (FileNotFoundError, ValueError) as e:
        sys.exit(str(e))

    if args.update_baseline:
        try:
            baseline = make_baseline(report.runs, description=f"made by so101-rl-report --update-baseline from {title}")
        except ValueError as e:
            sys.exit(f"cannot make a baseline: {e}")
        args.baseline.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.baseline, baseline)
        print(
            f"Wrote {pretty(args.baseline)}: IQM {percent(baseline['iqm'])} over {len(baseline['successes'])} runs, "
            f"threshold {percent(baseline['threshold'])}."
        )
    elif args.baseline:
        try:
            baseline = json.loads(args.baseline.read_text())
        except (OSError, json.JSONDecodeError) as e:
            sys.exit(f"cannot read the baseline {args.baseline}: {e}")
        report.baseline = check_baseline(report.runs, baseline)

    path = write_report(report, out)
    print(f"Wrote {pretty(path)} ({len(report.runs)} runs, {len(report.groups)} seed groups).")
    if args.keep:
        kept, docs = keep_report(out, find_project_root() / "docs")
        print(f"Kept it in {pretty(kept)}" + (f"; updated {', '.join(pretty(d) for d in docs)}." if docs else "."))

    if report.baseline is not None:
        result = report.baseline
        for run in result["runs"]:
            state = "ok" if run["passed"] else (run["problem"] or "below the threshold")
            success = "-" if run["success"] is None else percent(run["success"])
            print(f"{run['name']}: benchmark {success}, threshold {percent(result['threshold'])}: {state}")
        if not result["passed"]:
            sys.exit("Regression check failed: see the report's 'Regression check' section.")
        print("Regression check passed.")


if __name__ == "__main__":
    main()
