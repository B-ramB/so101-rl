"""Watch a trained reach policy in the MuJoCo sim, through SafeFollower as on the real arm.

Run with:
    uv run so101-rl-play runs/<name>                        # best model, 10 random goals, MuJoCo viewer
    uv run so101-rl-play runs/<name> --episodes 0           # new goals until Ctrl+C
    uv run so101-rl-play runs/<name> --no-viewer -n 100     # no viewer, as fast as possible: just the distances

The arm is SafeFollower(MujocoFollower(scene="scene_reach.xml")) with the current so101_config/safety.json. A new
random goal (the red marker) comes every --seconds, and the arm moves on from where it is, without a reset, as the
real arm would. Each goal's final tip-to-goal distance is printed. At the end the arm moves to its rest pose.

On macOS the MuJoCo viewer needs mjpython; the command restarts itself under it.
"""

import argparse
import os
import sys
from pathlib import Path

MJPYTHON_ENV = "MJPYTHON_BIN"  # mjpython sets this for the Python it starts


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="so101-rl-play", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("run", type=Path, help="the run folder, e.g. runs/reach-sac-s0")
    parser.add_argument("--final", action="store_true", help="play the final model instead of the best one")
    parser.add_argument(
        "-n", "--episodes", type=int, default=10, help="goals to reach, 0 for no end (default: %(default)s)"
    )
    parser.add_argument("--seconds", type=float, help="seconds per goal (default: the run's episode length)")
    parser.add_argument("--seed", type=int, help="seed for the goals (default: different goals every time)")
    parser.add_argument("--no-viewer", action="store_true", help="no MuJoCo viewer: run as fast as possible")
    return parser


def restart_under_mjpython(argv: list[str]) -> None:
    """On macOS MuJoCo's viewer only runs under mjpython: replace this process with this command under mjpython.

    Does nothing on other platforms, or when already under mjpython.
    """
    if sys.platform != "darwin" or MJPYTHON_ENV in os.environ:
        return
    mjpython = Path(sys.executable).with_name("mjpython")
    if not mjpython.is_file():
        sys.exit(f"On macOS the MuJoCo viewer needs mjpython, and there is none next to {sys.executable}. Use --no-viewer.")
    os.execv(mjpython, [str(mjpython), "-m", "so101_rl.cli.play", *argv])


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else list(argv)
    args = build_parser().parse_args(argv)
    if args.episodes < 0:
        sys.exit("--episodes must be 0 or more")
    if args.seconds is not None and args.seconds <= 0:
        sys.exit("--seconds must be above 0")
    if not args.no_viewer:
        restart_under_mjpython(argv)
    play(args)


def play(args: argparse.Namespace) -> list[float]:
    """Play the run as `args` says; returns each finished goal's final distance (m)."""
    # Imported only now, after any restart under mjpython: torch, SB3 and MuJoCo take about a second.
    from so101.paths import SAFETY_CONFIG_PATH, pretty
    from so101.safety import SafeFollower, SafetyLimits
    from so101.sim.follower import MujocoFollower

    from so101_rl.envs.reach import SCENE
    from so101_rl.policy import (
        limit_differences,
        load_run,
        make_reach_io,
        model_path,
        random_goals,
        reach_settings,
        run_limits,
        run_policy,
    )
    from so101_rl.sim import install_scene

    run, viewer = args.run, not args.no_viewer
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
    total = args.episodes or None
    goals = random_goals(io, settings["goal_region"], seed=args.seed, n=total)
    sim = MujocoFollower(control_hz=hz, viewer=viewer, scene=install_scene(SCENE))
    robot = SafeFollower(sim, limits, workspace=settings["workspace"])

    def show_goal(i, goal) -> None:
        sim.data.mocap_pos[sim.model.body("goal").mocapid[0]] = goal  # the viewer shows it at the next step

    def report(i, goal, distance) -> None:
        count = f"{i + 1}/{total}" if total else f"{i + 1}"
        where = ", ".join(f"{v:.3f}" for v in goal)
        result = "reached" if distance < success_m else "missed"
        print(f"goal {count} [{where}] m: {distance * 100:.1f} cm, {result}", flush=True)

    model_name = "best model" if best else "final model"
    goals_text = f"{total} random goals" if total else "random goals until Ctrl+C"
    where = "in the MuJoCo viewer" if viewer else "without a viewer"
    print(f"Playing {run.name} ({model_name}): {goals_text}, {seconds:g} s each, {where}. Ctrl+C to stop.", flush=True)
    distances = run_policy(robot, model, io, goals, hz, seconds, realtime=viewer, on_goal=show_goal, on_result=report)

    if distances:
        reached = sum(d < success_m for d in distances)
        print(
            f"\n{len(distances)} goals: {reached} reached (within {success_m * 100:g} cm), final distance mean "
            f"{sum(distances) / len(distances) * 100:.1f} cm, max {max(distances) * 100:.1f} cm."
        )
    return distances


if __name__ == "__main__":
    main()
