"""Compare how the arm followed its commands with how the sim follows the same commands.

Run with:
    uv run so101-rl-tracking runs/<name>                                # its newest recorded --real run
    uv run so101-rl-tracking runs/<name>/validation/real_<date>.json    # this one (a sim_<date>.json works too)

Needs a run played with `so101-rl-play --goal`, which records every step. The commands that were sent to the arm are
sent to the simulated arm again, from the same start pose, and three tables (markdown) compare the two: the joint error
while the arm holds a goal, what that does to the height of the tip, and the lag. Nothing moves and nothing is written.
See docs/real-arm.md, "Does the sim follow like the arm?".
"""

import argparse
import sys
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="so101-rl-tracking", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("record", type=Path, help="a run folder, or a validation record (.json) in one")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    from so101.utils.paths import pretty

    from so101_rl.tracking import compare, find_record, format_comparison, read_motion

    try:
        record, recording = find_record(args.record)
        motion = read_motion(recording)
        hz = record["settings"]["control_hz"]
        result = compare(motion, record["goals"], hz)
    except (FileNotFoundError, ValueError) as e:
        sys.exit(str(e))
    print(f"{pretty(recording)}: {len(record['goals'])} goals, {len(motion.time)} steps at {hz} Hz.")
    print("replay: the sim given the same commands.\n")
    print(format_comparison(result, record["kind"]))


if __name__ == "__main__":
    main()
