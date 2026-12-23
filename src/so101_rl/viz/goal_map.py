"""The goal map in Rerun: the arm at home and every grid goal as a point colored by where the policy ended up.

    uv run so101-rl-eval runs/<name> --grid --view          # the viewer
    uv run so101-rl-eval runs/<name> --grid --save map.rrd  # a file

Per run, next to each other along y (as in `so101-rl-compare`'s race):

    map_<i>/...            the follower URDF in use, at home (every joint 0)
    map_<i>/goals/reached  goals the tip ended within success_m of (green), labelled with the final distance in cm
    map_<i>/goals/near     missed by less than NEAR_M (amber)
    map_<i>/goals/missed   missed by NEAR_M or more (red)
    map_<i>/goals/unreachable   grid goals not like the training goals: not tested (grey, small)
    map_<i>/label          the run's name
    summary                a table of the runs' counts
"""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from so101.conventions import GRIPPER
from so101.description import RobotDescription
from so101.viz.rerun_arm import ArmModel

from so101_rl.envs.reach import GRIPPER_TARGET
from so101_rl.sim import ARM_JOINTS
from so101_rl.viz.recording import CRITICAL, GOOD, close, connect, new_recording, rgb, spawn_viewer

NEAR_M = 0.05  # m: a miss closer than this is "near" (amber), farther is red
SPACING = 0.8  # m between the maps of two runs, along y
POINT_RADIUS = 0.008  # m
UNREACHABLE_RADIUS = 0.004  # m
LABEL_HEIGHT = 0.6  # m above the base
NEAR = "#c98500"  # amber, between GOOD and CRITICAL
GREY = "#9c9c9c"


CLASSES = {"reached": GOOD, "near": NEAR, "missed": CRITICAL}  # tested goals: entity -> color


def goal_class(row: dict, success_m: float) -> str | None:
    """ "reached" (final distance < success_m), "near" (< NEAR_M), "missed", or None for a goal that was not tested."""
    distance = row.get("final_distance")
    if not row["reachable"] or distance is None:
        return None
    if distance < success_m:
        return "reached"
    return "near" if distance < NEAR_M else "missed"


def log_goal_map(rec: rr.RecordingStream, index: int, label: str, rows: Sequence[dict], success_m: float) -> None:
    """One run's map at slot `index`: the arm at home, the goals by class (see the module docstring)."""
    arm = f"map_{index}"
    offset = np.array([0.0, index * SPACING, 0.0])
    model = ArmModel(arm, RobotDescription.load().follower_urdf, recording=rec)
    model.log_placement(offset.tolist())
    model.log_positions({joint: 0.0 for joint in ARM_JOINTS} | {GRIPPER: GRIPPER_TARGET})
    rec.log(
        f"{arm}/label",
        rr.Points3D([offset + (0.0, 0.0, LABEL_HEIGHT)], labels=[label], radii=[0.0]),
        static=True,
    )
    goals = np.array([[row["goal_x"], row["goal_y"], row["goal_z"]] for row in rows]).reshape(-1, 3) + offset
    classes = [goal_class(row, success_m) for row in rows]
    for name, color in CLASSES.items():
        picked = [i for i, cls in enumerate(classes) if cls == name]
        rec.log(
            f"{arm}/goals/{name}",
            rr.Points3D(
                goals[picked] if picked else np.zeros((0, 3)),
                radii=POINT_RADIUS,
                colors=rgb(color),
                labels=[f"{rows[i]['final_distance'] * 100:.1f} cm" for i in picked],
            ),
            static=True,
        )
    untested = [i for i, cls in enumerate(classes) if cls is None]
    rec.log(
        f"{arm}/goals/unreachable",
        rr.Points3D(goals[untested] if untested else np.zeros((0, 3)), radii=UNREACHABLE_RADIUS, colors=rgb(GREY)),
        static=True,
    )


def summary_markdown(maps: Sequence) -> str:
    """One row per run: tested goals, reached, near and missed, and where to find the files."""
    lines = [
        "# Goal map",
        "",
        "| Run | Model | Grid goals | Tested | Reached | Near (< 5 cm) | Missed |",
        "|---|---|---|---|---|---|---|",
    ]
    for result in maps:
        success_m = result.summary.get("success_m") or 0.0
        classes = [goal_class(row, success_m) for row in result.rows]
        counts = {name: classes.count(name) for name in CLASSES}
        tested = sum(counts.values())
        lines.append(
            f"| {result.run.name} | {result.which} | {len(result.rows)} | {tested} | {counts['reached']} | "
            f"{counts['near']} | {counts['missed']} |"
        )
    lines += ["", "Green: reached. Amber: missed by less than 5 cm. Red: missed by more. Grey: not tested."]
    return "\n".join(lines) + "\n"


def goal_map_recording(maps: Sequence, rrd: Path | None = None, view: bool = True) -> None:
    """Write the maps (`so101_rl.evaluate.GoalMap`s) to `rrd` and/or the viewer, side by side."""
    if not maps:
        raise ValueError("no goal maps to show")
    rec = new_recording("goal map: " + ", ".join(result.run.name for result in maps))
    if view:
        spawn_viewer(rec)
    layout = rrb.Blueprint(
        rrb.Horizontal(
            rrb.Spatial3DView(origin="/", name="Goal map", contents=["+ /**", "- /summary"]),
            rrb.TextDocumentView(origin="/summary", name="Summary"),
            column_shares=[3, 1],
        ),
        collapse_panels=True,
    )
    connect(rec, rrd, view, layout)
    try:
        for index, result in enumerate(maps):
            success_m = result.summary.get("success_m") or 0.0
            log_goal_map(rec, index, f"{result.run.name} ({result.which})", result.rows, success_m)
        rec.log("summary", rr.TextDocument(summary_markdown(maps), media_type=rr.MediaType.MARKDOWN), static=True)
    finally:
        close(rec)
