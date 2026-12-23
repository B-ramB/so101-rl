"""List every training run in one table, and edit a run's tags, notes or discarded flag.

Run with:
    uv run so101-rl-runs                                     # every run in runs/, newest first
    uv run so101-rl-runs --env reach --algo sac --tag baseline --sort success --limit 10
    uv run so101-rl-runs --status real-tested                # the runs tried on the real arm
    uv run so101-rl-runs --tag sweep:action-cost --markdown  # a table to paste into Notion or a doc
    uv run so101-rl-runs --csv runs.csv                      # every column, unformatted, for a spreadsheet
    uv run so101-rl-runs tag runs/<name> baseline candidate  # add tags
    uv run so101-rl-runs untag runs/<name> candidate         # remove one
    uv run so101-rl-runs note runs/<name> "reaches, but jerky near the base"
    uv run so101-rl-runs discard runs/<name>                 # hide it from the list (--undo brings it back)

A run's status: running, interrupted, trained, validated (its benchmark validated, see so101-rl-eval), real-tested (a
validation/real_*.json from so101-rl-play --real), discarded (by hand). Folders without a readable config.json are
listed as incomplete. Discarded runs are hidden unless --all or --status discarded. See docs/runs.md.
"""

import argparse
import csv
import sys
from pathlib import Path

from so101_rl.runs import (
    CSV_COLUMNS,
    SORTS,
    STATUSES,
    csv_record,
    edit_metadata,
    filter_runs,
    format_markdown,
    format_table,
    list_runs,
    sort_runs,
)

COMMANDS = ("tag", "untag", "note", "discard")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="so101-rl-runs", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--runs-dir", type=Path, help="where the run folders are (default: runs/ in this project)")
    parser.add_argument("--env", help="only this env: the short name (reach) or the id (So101Reach-v0)")
    parser.add_argument("--algo", help="only this algorithm (sac, td3, ppo)")
    parser.add_argument("--tag", action="append", default=[], help="only runs with this tag (repeat: all of them)")
    parser.add_argument("--status", choices=STATUSES, help="only runs with this status")
    parser.add_argument("--all", action="store_true", help="also list discarded runs")
    parser.add_argument("--sort", choices=SORTS, default="date", help="(default: %(default)s, newest first)")
    parser.add_argument("--limit", type=int, help="at most N rows")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--markdown", action="store_true", help="print a markdown table")
    output.add_argument("--csv", type=Path, metavar="FILE", help="write every column to FILE ('-' for stdout)")
    return parser


def build_edit_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="so101-rl-runs", description="Edit a run's metadata in its config.json.")
    commands = parser.add_subparsers(dest="command", required=True)
    tag = commands.add_parser("tag", help="add tags")
    tag.add_argument("run", type=Path)
    tag.add_argument("tags", nargs="+")
    untag = commands.add_parser("untag", help="remove tags")
    untag.add_argument("run", type=Path)
    untag.add_argument("tags", nargs="+")
    note = commands.add_parser("note", help="set the notes (replaces them; '' clears them)")
    note.add_argument("run", type=Path)
    note.add_argument("text")
    discard = commands.add_parser("discard", help="mark runs discarded")
    discard.add_argument("runs", type=Path, nargs="+")
    discard.add_argument("--undo", action="store_true", help="take the discarded mark off again")
    return parser


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] in COMMANDS:
        edit(build_edit_parser().parse_args(argv))
    else:
        show(build_parser().parse_args(argv))


def edit(args: argparse.Namespace) -> None:
    try:
        if args.command == "discard":
            for run in args.runs:
                config = edit_metadata(run, discarded=not args.undo)
                print(f"{run.name}: {config['status']}")
            return
        if args.command == "tag":
            config = edit_metadata(args.run, add_tags=args.tags)
        elif args.command == "untag":
            config = edit_metadata(args.run, remove_tags=args.tags)
        else:
            config = edit_metadata(args.run, notes=args.text)
    except (FileNotFoundError, KeyError, ValueError) as e:
        sys.exit(str(e).strip("'\""))
    print(f"{args.run.name}: tags {', '.join(config['tags']) or 'none'}; notes: {config.get('notes') or 'none'}")


def show(args: argparse.Namespace) -> None:
    if args.limit is not None and args.limit < 1:
        sys.exit("--limit must be at least 1")
    if args.runs_dir is not None:
        runs_dir = args.runs_dir
    else:
        from so101.utils.paths import find_project_root

        runs_dir = find_project_root() / "runs"
    rows = list_runs(runs_dir)
    kept = filter_runs(rows, args.env, args.algo, args.tag, args.status, include_discarded=args.all)
    kept = sort_runs(kept, args.sort)
    shown = kept[: args.limit] if args.limit else kept

    if args.csv is not None:
        write_csv(args.csv, shown)
        if str(args.csv) != "-":
            print(f"Wrote {len(shown)} runs to {args.csv}.")
        return
    if not rows:
        print(f"No runs in {runs_dir}. Train one with: uv run so101-rl-train")
        return
    print(format_markdown(shown) if args.markdown else format_table(shown))
    hidden_discarded = sum(r["status"] == "discarded" for r in rows) if not (args.all or args.status) else 0
    notes = [f"{len(shown)} of {len(rows)} runs"]
    if hidden_discarded:
        notes.append(f"{hidden_discarded} discarded hidden (--all)")
    if not args.markdown:
        print("\n" + "; ".join(notes) + ".")


def write_csv(path: Path, rows) -> None:
    """The rows' `CSV_COLUMNS`, unformatted; '-' writes to stdout."""
    out = sys.stdout if str(path) == "-" else path.open("w", newline="")
    try:
        writer = csv.DictWriter(out, fieldnames=list(CSV_COLUMNS), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(csv_record(row))
    finally:
        if out is not sys.stdout:
            out.close()


if __name__ == "__main__":
    main()
