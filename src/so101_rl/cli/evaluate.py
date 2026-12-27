"""Benchmark trained policies on their task's held-out episodes: success with a 95 % interval, and where it fails.

Run with:
    uv run so101-rl-eval runs/<name>                          # best model, 100 episodes (seeds 20 000 ... 20 099)
    uv run so101-rl-eval runs/a runs/b runs/c --final         # final models, one row per run
    uv run so101-rl-eval runs/<name> --episodes 200 --force   # more episodes; rerun even when stored
    uv run so101-rl-eval runs/<name> --spec-kwargs '{"env_kwargs": {"success_m": 0.01}}'   # a stricter reach
    uv run so101-rl-eval runs/* --json                        # the summaries as JSON, for scripts
    uv run so101-rl-eval runs/<name> --grid                   # the goal map: where in the goal space it fails
    uv run so101-rl-eval runs/a runs/b --grid --view          # the maps side by side in Rerun (--save <rrd>: a file)

Every run gets the same episodes, in the env it trained on (its env kwargs and safety limits), with deterministic
actions. Results go to eval/benchmark_<which>.csv and .json in the run folder and into its config.json. A run whose
stored benchmark still matches (same model, episodes, seeds, spec and code) is not run again: `(cached)`. What is
measured comes from the task's EvalSpec; see docs/evaluation.md.

--grid runs one episode per goal of the task's grid instead (the goal map) and writes eval/goal_map_<which>.csv,
.json and .png; cached the same way.
"""

import argparse
import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from so101_rl.cli.train import json_object
from so101_rl.evaluate import benchmark, default_which, goal_map, goal_map_paths

DASH = "-"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="so101-rl-eval", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("runs", nargs="+", type=Path, help="run folders, e.g. runs/reach-sac-s0")
    which = parser.add_mutually_exclusive_group()
    which.add_argument("--best", action="store_true", help="the best model (default; the final one if there is none)")
    which.add_argument("--final", action="store_true", help="the final model (model.zip)")
    parser.add_argument("--episodes", type=int, help="episodes (default: the task's, 100)")
    parser.add_argument("--seed0", type=int, help="first seed (default: the task's, 20 000)")
    parser.add_argument(
        "--spec-kwargs",
        type=json_object,
        default={},
        help='override fields of the task\'s EvalSpec as JSON, e.g. \'{"env_kwargs": {"success_m": 0.01}}\'',
    )
    parser.add_argument("--json", action="store_true", help="print the summaries as a JSON list instead of a table")
    parser.add_argument("--force", action="store_true", help="run even when a matching benchmark is stored")
    grid = parser.add_argument_group("goal map")
    grid.add_argument("--grid", action="store_true", help="map the task's goal grid instead of the benchmark")
    grid.add_argument("--view", action="store_true", help="with --grid: show the maps in the Rerun viewer")
    grid.add_argument("--save", type=Path, help="with --grid: write the maps to this Rerun .rrd file")
    return parser


# --- the table ----------------------------------------------------------------------------------------------------

COLUMNS = (  # (header, width); the run name's width is set per call, the last column is not padded
    ("model", 5),
    ("N", 5),
    ("success [95 % interval]", 24),
    ("validated", 9),
    ("distance cm mean/median/p90", 27),
    ("steps to success", 16),
    ("smoothness", 10),
    ("safety steps", 0),
)


def _number(value: Any, digits: int, scale: float = 1.0) -> str:
    return DASH if value is None else f"{value * scale:.{digits}f}"


def row_cells(summary: Mapping[str, Any], cached: bool = False) -> list[str]:
    """One run's summary as the table's cells (after the run name)."""
    success = summary.get("success")
    if success is None:
        success_text = DASH
    else:
        lower, upper = success["ci95"]
        success_text = f"{success['rate'] * 100:.1f} % [{lower * 100:.1f}, {upper * 100:.1f}]"
    validated = {True: "yes", False: "no", None: DASH}[summary.get("validated")]
    metrics = summary.get("metrics", {})
    distance = metrics.get("final_distance")
    distance_text = (
        DASH
        if distance is None
        else " / ".join(_number(distance.get(stat), 2, 100.0) for stat in ("mean", "median", "p90"))
    )
    to_success = metrics.get("steps_to_success", {}).get("mean")
    smoothness = metrics.get("smoothness", {}).get("mean")
    safety = ", ".join(f"{key} {counts['steps']}" for key, counts in summary.get("safety", {}).items()) or DASH
    if cached:
        safety += "  (cached)"
    return [
        summary["which"],
        str(summary["episodes"]),
        success_text,
        validated,
        distance_text,
        _number(to_success, 1),
        _number(smoothness, 3),
        safety,
    ]


def format_row(name: str, cells: list[str], name_width: int) -> str:
    parts = [name.ljust(name_width)]
    for (_, width), cell in zip(COLUMNS, cells, strict=True):
        parts.append(cell.ljust(width) if width else cell)
    return "  ".join(parts).rstrip()


def header(name_width: int) -> str:
    return format_row("run", [title for title, _ in COLUMNS], name_width)


def summary_line(summary: Mapping[str, Any], cached: bool = False) -> str:
    """One run's result as a single line with its header, e.g. after training."""
    width = len(summary["run"])
    return f"{header(width)}\n{format_row(summary['run'], row_cells(summary, cached), width)}"


GRID_COLUMNS = (  # (header, width), as COLUMNS
    ("model", 5),
    ("cells", 5),
    ("tested", 6),
    ("success [95 % interval]", 24),
    ("distance cm median/p90", 22),
    ("files", 0),
)


def grid_cells(result, cached: bool = False) -> list[str]:
    """One run's goal map as the --grid table's cells (after the run name)."""
    summary = result.summary
    success = summary.get("success")
    if success is None:
        success_text = DASH
    else:
        lower, upper = success["ci95"]
        success_text = f"{success['rate'] * 100:.1f} % [{lower * 100:.1f}, {upper * 100:.1f}]"
    distance = summary.get("final_distance") or {}
    distance_text = " / ".join(_number(distance.get(stat), 2, 100.0) for stat in ("median", "p90"))
    png = goal_map_paths(result.run, result.which)[2]
    files = f"{png.parent.as_posix()}/goal_map_{result.which}.{{csv,json,png}}"
    return [
        result.which,
        str(summary["cells"]),
        str(summary["reachable"]),
        success_text,
        distance_text,
        files + ("  (cached)" if cached else ""),
    ]


def format_grid_row(name: str, cells: list[str], name_width: int) -> str:
    parts = [name.ljust(name_width)]
    for (_, width), cell in zip(GRID_COLUMNS, cells, strict=True):
        parts.append(cell.ljust(width) if width else cell)
    return "  ".join(parts).rstrip()


# --- the command --------------------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if (args.view or args.save) and not args.grid:
        sys.exit("--view and --save show the goal map: add --grid")
    if args.grid:
        if args.episodes is not None or args.seed0 is not None:
            sys.exit("--grid runs one episode per grid goal: set the grid with --spec-kwargs, not --episodes/--seed0")
        main_grid(args)
        return
    if args.episodes is not None and args.episodes < 1:
        sys.exit("--episodes must be at least 1")
    if args.seed0 is not None and args.seed0 < 0:
        sys.exit("--seed0 must be 0 or more")

    log = sys.stderr if args.json else sys.stdout
    name_width = max(len("run"), *(len(run.name) for run in args.runs))
    if not args.json:
        print(header(name_width), flush=True)
    summaries, failed = [], 0
    for run in args.runs:
        which = "final" if args.final else "best"
        if not args.final and not args.best and (run / "config.json").is_file():
            which = default_which(run)
            if which == "final":
                print(f"{run.name}: no best model yet, benchmarking the final one.", file=log, flush=True)
        try:
            result = benchmark(
                run,
                which,
                episodes=args.episodes,
                seed0=args.seed0,
                spec_overrides=args.spec_kwargs or None,
                force=args.force,
            )
        except (FileNotFoundError, ValueError, TypeError) as e:
            print(f"{run.name}: {e}", file=sys.stderr, flush=True)
            failed += 1
            continue
        except KeyboardInterrupt:
            print(f"\nStopped during {run.name}; finished runs keep their benchmark.", file=sys.stderr, flush=True)
            sys.exit(130)
        summaries.append(result.summary)
        if not args.json:
            print(format_row(run.name, row_cells(result.summary, result.cached), name_width), flush=True)

    if args.json:
        print(json.dumps(summaries, indent=2))
    if failed:
        sys.exit(1)


def main_grid(args: argparse.Namespace) -> None:
    """so101-rl-eval --grid: a goal map per run, a table, and the Rerun view if asked."""
    log = sys.stderr if args.json else sys.stdout
    name_width = max(len("run"), *(len(run.name) for run in args.runs))
    if not args.json:
        print(format_grid_row("run", [title for title, _ in GRID_COLUMNS], name_width), flush=True)
    maps, failed = [], 0
    for run in args.runs:
        which = "final" if args.final else "best"
        if not args.final and not args.best and (run / "config.json").is_file():
            which = default_which(run)
            if which == "final":
                print(f"{run.name}: no best model yet, mapping the final one.", file=log, flush=True)
        try:
            result = goal_map(run, which, spec_overrides=args.spec_kwargs or None, force=args.force)
        except (FileNotFoundError, ValueError, TypeError) as e:
            print(f"{run.name}: {e}", file=sys.stderr, flush=True)
            failed += 1
            continue
        except KeyboardInterrupt:
            print(f"\nStopped during {run.name}; finished runs keep their map.", file=sys.stderr, flush=True)
            sys.exit(130)
        maps.append(result)
        if not args.json:
            print(format_grid_row(run.name, grid_cells(result, result.cached), name_width), flush=True)

    if args.json:
        print(json.dumps([result.summary for result in maps], indent=2))
    if maps and (args.view or args.save):
        from so101.utils.paths import pretty

        from so101_rl.viz.goal_map import goal_map_recording

        goal_map_recording(maps, rrd=args.save, view=args.view)
        if args.save is not None:
            print(f"Saved {pretty(args.save)}. Open it with: uv run rerun {pretty(args.save)}", file=log)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
