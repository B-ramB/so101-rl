"""Run a trained reach policy through SafeFollower: in the MuJoCo sim, or on the real follower.

Run with:
    uv run so101-rl-play runs/<name>                        # best model, 10 random goals, MuJoCo viewer
    uv run so101-rl-play runs/<name> --episodes 0           # new goals until Ctrl+C
    uv run so101-rl-play runs/<name> --no-viewer -n 100     # no viewer, as fast as possible: just the distances
    uv run so101-rl-play runs/<name> --rerun                # also in Rerun: per joint the policy's command vs the arm
    uv run so101-rl-play runs/<name> --no-viewer --save play.rrd   # the Rerun recording to a file
    uv run so101-rl-play runs/<name> --sim  --goal 0.25 0 0.15 --goal 0.2 0.1 0.1   # these goals in the sim first,
    uv run so101-rl-play runs/<name> --real --goal 0.25 0 0.15 --goal 0.2 0.1 0.1   # then on the real arm

The arm is SafeFollower(MujocoFollower(scene="scene_reach.xml")), or with --real SafeFollower(RealFollower) as
so101-teleop builds it, with the current so101_config/safety.json. Each goal (the red marker in the sim) gets
--seconds, and the arm moves on from where it is, without a reset, as the real arm does. Each goal's tip position (FK
of the measured joints) and final tip-to-goal distance are printed. At the end the arm moves slowly (0.03 rad per
step) to its rest pose, then the torque goes off.

--goal X Y Z (m, the arm's base frame, repeatable) replaces the random goals. Goals are checked before anything
moves: inside the region the run trained on (x >= 0.05, z >= --min-height, 0.12 <= r <= 0.45 m) and inside the
workspace of safety.json. --real needs --goal and asks before the arm moves; see docs/real-arm.md.

With --goal the run is recorded in the run folder: validation/real_<date>.json (--real; the run becomes
real-tested) or validation/sim_<date>.json, for a sim/real comparison per goal (docs/runs.md). Every step is next to it
as a Rerun recording with the same name (.rrd; --save writes it elsewhere, --no-save skips it, --no-record skips both).
--measure asks for a ruler measurement after each goal on the real arm.

--rerun / --save use so101-core's Rerun Visualizer: per joint what the policy sent to SafeFollower, what SafeFollower
sent on and what the arm measured, as positions and velocities, plus the sim's reported velocity and effort. A Policy
tab adds the policy's actions, the tip-to-goal distance and the goals.

On macOS the MuJoCo viewer needs mjpython; the command restarts itself under it.
"""

import argparse
import os
import sys
from pathlib import Path

MJPYTHON_ENV = "MJPYTHON_BIN"  # mjpython sets this for the Python it starts
DEFAULT_MIN_HEIGHT = 0.05  # m: the lowest goal z by default, the bottom of the reach goal region


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="so101-rl-play", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("run", type=Path, help="the run folder, e.g. runs/reach-sac-s0")
    where = parser.add_mutually_exclusive_group()
    where.add_argument("--sim", action="store_true", help="run in the MuJoCo sim (the default)")
    where.add_argument("--real", action="store_true", help="run on the real follower; needs --goal (docs/real-arm.md)")
    parser.add_argument(
        "--goal",
        type=float,
        nargs=3,
        action="append",
        metavar=("X", "Y", "Z"),
        help="a goal for the gripper tip in m, base frame (repeat for more); replaces the random goals and -n",
    )
    parser.add_argument(
        "--measure", action="store_true", help="--real: ask for a ruler measurement of each goal, for the record"
    )
    parser.add_argument(
        "--no-record",
        action="store_true",
        help="don't write the validation record and its Rerun recording of --goal runs",
    )
    parser.add_argument(
        "--min-height",
        type=float,
        default=DEFAULT_MIN_HEIGHT,
        help="the lowest goal z in m; can only raise the run's goal region (default: %(default)s)",
    )
    parser.add_argument("--final", action="store_true", help="play the final model instead of the best one")
    parser.add_argument(
        "-n", "--episodes", type=int, default=10, help="goals to reach, 0 for no end (default: %(default)s)"
    )
    parser.add_argument("--seconds", type=float, help="seconds per goal (default: the run's episode length)")
    parser.add_argument("--seed", type=int, help="seed for the goals (default: different goals every time)")
    parser.add_argument("--no-viewer", action="store_true", help="no MuJoCo viewer: run as fast as possible (sim only)")
    parser.add_argument("--rerun", action="store_true", help="also watch it in Rerun, in real time (see above)")
    saving = parser.add_mutually_exclusive_group()
    saving.add_argument("--save", type=Path, help="write the Rerun recording to this .rrd file")
    saving.add_argument(
        "--no-save",
        action="store_true",
        help="don't write the Rerun recording of --goal runs, only the validation record",
    )
    return parser


def restart_under_mjpython(argv: list[str]) -> None:
    """On macOS MuJoCo's viewer only runs under mjpython: replace this process with this command under mjpython.

    Does nothing on other platforms, or when already under mjpython.
    """
    if sys.platform != "darwin" or MJPYTHON_ENV in os.environ:
        return
    mjpython = Path(sys.executable).with_name("mjpython")
    if not mjpython.is_file():
        sys.exit(
            f"On macOS the MuJoCo viewer needs mjpython, and there is none next to {sys.executable}. Use --no-viewer."
        )
    os.execv(mjpython, [str(mjpython), "-m", "so101_rl.cli.play", *argv])


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else list(argv)
    args = build_parser().parse_args(argv)
    if args.episodes < 0:
        sys.exit("--episodes must be 0 or more")
    if args.seconds is not None and args.seconds <= 0:
        sys.exit("--seconds must be above 0")
    if args.real and not args.goal:
        sys.exit("--real needs the goals to reach: --goal X Y Z (m), once per goal. See docs/real-arm.md.")
    if args.measure and not args.real:
        sys.exit("--measure is for the real arm (--real): the sim's tip position is exact.")
    if args.real and args.no_viewer:
        sys.exit("--no-viewer is for the sim; the real arm has no MuJoCo viewer and always runs in real time.")
    if not args.real and not args.no_viewer:
        restart_under_mjpython(argv)
    play(args)


def real_follower():
    """The bare real follower as so101-teleop builds it: so101_config/arm_config.json, its calibration, and the joint
    mapping from visualization.json; no camera. Exits with a hint when `so101-setup` has not run.

    Tests replace this with a `MujocoFollower`: everything but the hardware adapter, which so101-core tests.
    """
    from so101.config import load_config
    from so101.hardware.devices import make_follower_device
    from so101.utils.paths import VIS_CONFIG_PATH
    from so101.viz.config import VisualizationConfig

    config = load_config(roles=("follower",))
    vis = VisualizationConfig(VIS_CONFIG_PATH)  # the joint mapping between the arm's degrees and radians
    robot, _ = make_follower_device(config, False, vis.joint_calibration)
    return robot


def play(args: argparse.Namespace) -> list[float]:
    """Play the run as `args` says; returns each finished goal's final distance (m)."""
    # Imported only now, after any restart under mjpython: torch, SB3 and MuJoCo take about a second.
    import numpy as np
    from so101.safety import SafeFollower, SafetyLimits
    from so101.utils.paths import SAFETY_CONFIG_PATH, pretty
    from so101.utils.prompts import ask_yes_no

    from so101_rl.policy import (
        RETURN_STEP,
        goal_problems,
        limit_differences,
        load_run,
        make_reach_io,
        model_path,
        random_goals,
        reach_settings,
        run_limits,
        run_policy,
    )

    run, real = args.run, args.real
    viewer = not real and not args.no_viewer
    keep = bool(args.goal) and not args.no_record  # the validation record
    auto_save = keep and args.save is None and not args.no_save  # its Rerun recording, next to it
    record = args.rerun or args.save is not None or auto_save
    if not (run / "config.json").is_file():
        sys.exit(f"No run at {run}: it has no config.json.")
    best = not args.final and model_path(run, best=True).is_file()
    if not args.final and not best:
        print(f"{run.name}: no best model yet, playing the final one.")
    try:
        model, config = load_run(run, best=best)
        settings = reach_settings(config)
        limits = SafetyLimits.load()
        io = make_reach_io(settings, limits)
    except (FileNotFoundError, ValueError) as e:
        sys.exit(str(e))

    differences = limit_differences(run_limits(config), limits)
    if differences:
        print(
            f"Warning: {pretty(SAFETY_CONFIG_PATH)} has other limits than {run.name} trained with; "
            "playing with the current ones:\n  " + "\n  ".join(differences),
            file=sys.stderr,
        )

    hz, seconds, success_m = settings["control_hz"], args.seconds or settings["episode_s"], settings["success_m"]
    if args.goal:
        problems = goal_problems(args.goal, settings["goal_region"], io.workspace, args.min_height)
        if problems:
            sys.exit("Not moving: " + "\n  ".join(["some goals cannot be used:", *problems]))
        goals = [np.array(goal, dtype=np.float64) for goal in args.goal]
        total = len(goals)
    else:
        total = args.episodes or None
        goals = random_goals(io, settings["goal_region"], seed=args.seed, n=total)

    model_name = "best model" if best else "final model"
    if real:
        print(f"{run.name} ({model_name}) will move the REAL follower to {total} goal(s), {seconds:g} s each (m):")
        for i, goal in enumerate(goals, start=1):
            print(f"  {i}. [{', '.join(f'{v:.3f}' for v in goal)}]")
        print(f"Safety limits and workspace: {pretty(SAFETY_CONFIG_PATH)}")
        print("Keep a hand near the arm. Ctrl+C stops it; the arm then moves slowly to its rest pose.")
        if not ask_yes_no("Move the real arm?", default=False):
            sys.exit("Nothing moved.")
        follower = real_follower()
        sim = None
    else:
        from so101.sim.follower import MujocoFollower

        from so101_rl.envs.reach import SCENE
        from so101_rl.sim import install_scene

        # joint_state: the sim also reports joint velocities and efforts, for the Rerun plots.
        sim = follower = MujocoFollower(control_hz=hz, viewer=viewer, scene=install_scene(SCENE), joint_state=record)
    robot = SafeFollower(follower, limits, workspace=settings["workspace"])
    recorder, save = None, args.save
    if keep:
        from so101_rl.validation import ValidationRecorder, ask_ruler_cm

        recorder = ValidationRecorder(robot, success_m, ask_ruler=ask_ruler_cm if args.measure else None)
        if auto_save:
            save = recorder.path(run, "real" if real else "sim", ".rrd")
            save.parent.mkdir(exist_ok=True)

    visualizer = log = None
    if record:
        from so101.viz.rerun_arm import Visualizer

        from so101_rl.viz.play import PolicyLog, play_views

        visualizer = Visualizer(
            leader_model=False,
            command_label="policy",
            app_id="so101_rl_play",
            spawn=args.rerun,
            save=save,
            extra_views=play_views(),
        )
        log = PolicyLog(visualizer, success_m)

    stepped = False  # whether the recording has any step in it

    def on_goal(i, goal) -> None:
        if sim is not None:
            sim.data.mocap_pos[sim.model.body("goal").mocapid[0]] = goal  # the viewer shows it at the next step
        if log is not None:
            log.goal(i, goal)

    def on_step(step) -> None:
        nonlocal stepped
        stepped = True
        if recorder is not None:
            recorder.step(step)
        if visualizer is not None:
            # In the sim on its own clock: each step advances it by whole physics steps, not exactly 1/hz. The real
            # arm: the wall clock.
            visualizer.log_step(step.measured, step.requested, step.sent, t=sim.data.time if sim is not None else None)
            log.step(step)

    def on_result(i, goal, distance) -> None:
        count = f"{i + 1}/{total}" if total else f"{i + 1}"
        result = "reached" if distance < success_m else "missed"
        print(f"goal {count} [{_xyz(goal)}] m: tip [{_xyz(io.ee)}] m, {distance * 100:.1f} cm, {result}", flush=True)
        if log is not None:
            log.result(i, goal, distance)
        if recorder is not None:
            recorder.result(i, goal, distance, io.ee)

    goals_text = f"{total} goals" if args.goal else f"{total} random goals" if total else "random goals until Ctrl+C"
    shown = [name for name, on in (("the MuJoCo viewer", viewer), ("Rerun", args.rerun)) if on]
    where = "on the real arm" if real else f"in {' and '.join(shown)}" if shown else "without a viewer"
    print(f"Playing {run.name} ({model_name}): {goals_text}, {seconds:g} s each, {where}. Ctrl+C to stop.", flush=True)
    try:
        distances = run_policy(
            robot,
            model,
            io,
            goals,
            hz,
            seconds,
            realtime=real or viewer or args.rerun,  # watched or real: real time. Otherwise as fast as the sim goes.
            on_goal=on_goal,
            on_result=on_result,
            on_step=on_step if record or recorder is not None else None,
            return_step=RETURN_STEP,
        )
    finally:
        if visualizer is not None:
            visualizer.close()
        if auto_save and not stepped:  # e.g. the arm did not connect: an empty recording
            save.unlink(missing_ok=True)
            save = None
    if save is not None:
        print(f"Saved {pretty(save)}. Open it with: uv run rerun {pretty(save)}")
    if recorder is not None:
        from so101_rl.training import limits_to_dict
        from so101_rl.validation import hardware_files, sha256

        path = recorder.write(
            run,
            "real" if real else "sim",
            model_file=model_path(run, best=best),
            planned=total,
            safety={
                "path": str(pretty(SAFETY_CONFIG_PATH)),
                "sha256": sha256(SAFETY_CONFIG_PATH),
                "limits": limits_to_dict(limits),
                "task_workspace": _workspace_dict(settings["workspace"]),
            },
            settings={"control_hz": hz, "seconds_per_goal": seconds, "success_m": success_m},
            hardware=hardware_files() if real else None,
            recording=save,
        )
        if path is not None:
            print(f"Recorded {pretty(path)}.")

    if distances:
        reached = sum(d < success_m for d in distances)
        print(
            f"\n{len(distances)} goals: {reached} reached (within {success_m * 100:g} cm), final distance mean "
            f"{sum(distances) / len(distances) * 100:.1f} cm, max {max(distances) * 100:.1f} cm."
        )
    return distances


def _workspace_dict(workspace) -> dict | None:
    import dataclasses

    return None if workspace is None else dataclasses.asdict(workspace)


def _xyz(point) -> str:
    return ", ".join(f"{v:.3f}" for v in point)


if __name__ == "__main__":
    main()
