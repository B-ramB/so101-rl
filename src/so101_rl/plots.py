"""Static figures (PNG) for run folders and reports: matplotlib on the Agg canvas, so it runs headless.

    goal_map_figure(rows, summary, "runs/<name>/eval/goal_map_best.png")   # so101-rl-eval --grid

No pyplot: every figure is a `Figure` on its own Agg canvas, so nothing global changes and no display is needed.

Colors follow the dataviz reference palette on a light surface: one-hue sequential ramps for magnitudes (blue for
success, orange for distance, the second sequential context), grey for cells without data, and every value written in
its cell, so the figure reads without relying on color.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.figure import Figure

SURFACE = "#ffffff"
INK = "#191919"  # primary text
INK_2 = "#666666"  # secondary text: axis titles, ticks, notes
NO_DATA = "#efefef"  # a cell without data (the diverging midpoint grey)
BLUE_RAMP = ("#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e")  # steps 100-700
ORANGE_RAMP = ("#fde6d8", "#f9c4a5", "#f69c6c", "#f47230", "#d2581b", "#a84313", "#7a300d")
DPI = 150
FONT = {"family": "sans-serif", "size": 9}
DISTANCE_TOP_CM = 5.0  # the distance scale ends here (a miss by 5 cm or more is a clear miss), the same for every map


def _figure(width: float, height: float) -> Figure:
    fig = Figure(figsize=(width, height), dpi=DPI, facecolor=SURFACE)
    FigureCanvasAgg(fig)
    return fig


def _save(fig: Figure, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.tmp.png")
    fig.savefig(tmp, facecolor=SURFACE)
    tmp.replace(path)
    return path


def _ramp(name: str, steps: Sequence[str]) -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list(name, list(steps))


def _ink_on(color: Any) -> str:
    """Text color on a fill: white on dark fills, the primary ink on light ones (WCAG relative luminance)."""
    channels = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in to_rgb(color)]
    luminance = 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]
    return "#ffffff" if luminance < 0.3 else INK


def _style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=INK_2, length=0, labelsize=8)


def _heatmap(ax, values: np.ndarray, texts: list[list[str]], cmap, vmin: float, vmax: float, xs, ys):
    """`values` (len(ys), len(xs)) as cells with a 2 px surface gap; NaN cells grey. `texts` written in each cell."""
    masked = np.ma.masked_invalid(values)
    cmap = cmap.with_extremes(bad=NO_DATA)
    mesh = ax.pcolormesh(masked, cmap=cmap, vmin=vmin, vmax=vmax, edgecolors=SURFACE, linewidth=2)
    for j in range(values.shape[0]):
        for i in range(values.shape[1]):
            fill = NO_DATA if np.isnan(values[j, i]) else cmap(min(1.0, (values[j, i] - vmin) / (vmax - vmin or 1.0)))
            color = INK_2 if np.isnan(values[j, i]) else _ink_on(fill)
            ax.text(i + 0.5, j + 0.5, texts[j][i], ha="center", va="center", color=color, fontsize=8)
    ax.set_xticks(np.arange(len(xs)) + 0.5, [f"{x * 100:.4g}" for x in xs])
    ax.set_yticks(np.arange(len(ys)) + 0.5, [f"{y * 100:.4g}" for y in ys])
    ax.set_xlabel("goal radius (cm from the base's axis)", color=INK_2, fontsize=8)
    ax.set_ylabel("goal height (cm above the table)", color=INK_2, fontsize=8)
    _style(ax)
    return mesh


def goal_map_figure(rows: Sequence[Mapping[str, Any]], summary: Mapping[str, Any], path: Path) -> Path:
    """Two panels over radius x height, each cell over the grid's angles: the success rate (successes / reachable
    goals) and the median final distance. Cells without a reachable goal are grey. Written to `path`."""
    from so101_rl.evaluate import goal_map_cells

    cells = goal_map_cells(rows)
    xs = sorted({cell["radius"] for cell in cells})
    ys = sorted({cell["height"] for cell in cells})
    success = np.full((len(ys), len(xs)), np.nan)
    distance = np.full((len(ys), len(xs)), np.nan)
    success_text = [["-"] * len(xs) for _ in ys]
    distance_text = [["-"] * len(xs) for _ in ys]
    for cell in cells:
        i, j = xs.index(cell["radius"]), ys.index(cell["height"])
        if cell["reachable"]:
            success[j, i] = cell["success_rate"]
            success_text[j][i] = f"{cell['successes']}/{cell['reachable']}"
        if cell["median_distance"] is not None:
            distance[j, i] = cell["median_distance"] * 100
            distance_text[j][i] = f"{cell['median_distance'] * 100:.1f}"

    success_m = summary.get("success_m")
    fig = _figure(10.0, 4.8)
    left, right = fig.subplots(1, 2, gridspec_kw={"wspace": 0.25})
    with_font = {"fontdict": FONT}
    mesh = _heatmap(left, success, success_text, _ramp("success", BLUE_RAMP), 0.0, 1.0, xs, ys)
    left.set_title("Success: goals reached / reachable goals", loc="left", color=INK, **with_font)
    bar = fig.colorbar(mesh, ax=left, orientation="horizontal", fraction=0.05, pad=0.16)
    bar.set_ticks([0, 0.5, 1.0], labels=["0 %", "50 %", "100 %"])
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=INK_2, labelsize=8, length=0)

    mesh = _heatmap(right, distance, distance_text, _ramp("distance", ORANGE_RAMP), 0.0, DISTANCE_TOP_CM, xs, ys)
    right.set_title("Median final distance (cm), reachable goals", loc="left", color=INK, **with_font)
    bar = fig.colorbar(mesh, ax=right, orientation="horizontal", fraction=0.05, pad=0.16, extend="max")
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=INK_2, labelsize=8, length=0)
    if success_m:
        bar.ax.axvline(success_m * 100, color=INK, linewidth=1)
        bar.ax.text(
            success_m * 100,
            1.3,
            f"success {success_m * 100:g} cm",
            color=INK_2,
            fontsize=7,
            ha="center",
            transform=bar.ax.get_xaxis_transform(),
        )

    grid = summary["grid"]
    angles = np.degrees(grid["angle"][:2])
    reached = summary.get("success") or {}
    head = f"Goal map: {summary['run']} ({summary['which']} model)"
    if reached:
        head += f", {reached['successes']} of {reached['episodes']} reachable goals reached ({reached['rate']:.0%})"
    fig.suptitle(head, x=0.06, ha="left", color=INK, fontsize=11)
    note = (
        f"Each cell: {grid['angle'][2]} goals at angles {angles[0]:.0f} to {angles[1]:.0f} deg, one episode each, "
        f"all from the start pose of seed {grid['start_seed']}.\n"
        f"Grey: no goal in the cell is like the training goals ({summary['cells'] - summary['reachable']} of "
        f"{summary['cells']} grid goals left out)."
    )
    fig.text(0.06, 0.012, note, color=INK_2, fontsize=7.5, ha="left")
    fig.subplots_adjust(left=0.07, right=0.98, top=0.86, bottom=0.15)
    return _save(fig, path)


# --- reports (so101-rl-report) -------------------------------------------------------------------------------------

# The categorical slots of the reference palette (light surface), in their fixed order: seed group i keeps slot i in
# every figure of a report. More groups than slots is an error, never a generated color.
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
MAX_GROUPS = len(SERIES)
GRIDLINE = "#e7e7e7"
AXIS = "#c2c2c2"


def _axes(fig: Figure, xlabel: str, ylabel: str):
    ax = fig.add_subplot(1, 1, 1)
    _style(ax)
    ax.spines["bottom"].set_visible(True)
    ax.spines["bottom"].set_color(AXIS)
    ax.grid(axis="y", color=GRIDLINE, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel, color=INK_2, fontsize=8)
    ax.set_ylabel(ylabel, color=INK_2, fontsize=8)
    return ax


def _percent_axis(ax) -> None:
    ax.set_ylim(-0.03, 1.03)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0 %", "25 %", "50 %", "75 %", "100 %"])


def _target_line(ax, target: float) -> None:
    ax.axhline(target, color=INK_2, linewidth=0.8, linestyle=(0, (4, 3)))
    ax.text(
        1.0, target, f" {target * 100:.0f} %", color=INK_2, fontsize=7, va="center", transform=ax.get_yaxis_transform()
    )


def _legend(ax, n: int, handles=None) -> None:
    """For 2+ groups: one row above the plot, where it never covers data."""
    if n >= 2:
        ax.legend(
            handles=handles,
            loc="lower left",
            bbox_to_anchor=(0.0, 1.0),
            ncol=min(n, 4),
            frameon=False,
            fontsize=8,
            labelcolor=INK,
            borderaxespad=0.3,
            handlelength=1.6,
        )


def _title(fig: Figure, title: str, subtitle: str) -> None:
    fig.text(0.07, 0.95, title, color=INK, fontsize=10.5, ha="left")
    fig.text(0.07, 0.905, subtitle, color=INK_2, fontsize=8, ha="left")
    fig.subplots_adjust(left=0.08, right=0.93, top=0.8, bottom=0.12)


def eval_success_figure(report, path: Path) -> Path:
    """Eval success (10 episodes per evaluation) against env steps: per seed group the mean over its seeds as a line,
    and the min-max of the seeds as a band. The steps are those every seed of the group evaluated at."""
    from so101_rl.report import TARGET

    fig = _figure(8.0, 4.2)
    ax = _axes(fig, "env steps", "eval success")
    for color, (name, runs) in zip(SERIES, report.groups.items(), strict=False):
        common = sorted(set.intersection(*(set(run.eval_steps) for run in runs))) if runs else []
        if not common:
            continue
        table = np.array(
            [[dict(zip(run.eval_steps, run.eval_success, strict=True))[s] for s in common] for run in runs]
        )
        steps = np.array(common)
        label = f"{name} ({len(runs)} seed{'s' if len(runs) != 1 else ''})"
        if len(runs) > 1:
            ax.fill_between(steps, table.min(axis=0), table.max(axis=0), color=color, alpha=0.15, linewidth=0)
        ax.plot(steps, table.mean(axis=0), color=color, linewidth=2, label=label)
    _percent_axis(ax)
    _target_line(ax, TARGET)
    ax.xaxis.set_major_formatter(lambda x, _: f"{x / 1000:.0f}k")
    _legend(ax, len(report.groups))
    _title(
        fig,
        "Eval success vs env steps",
        "per seed group: the mean over its seeds (line) and the lowest to highest seed (band)",
    )
    return _save(fig, path)


def success_vs_time_figure(report, path: Path) -> Path:
    """Eval success against wall-clock minutes, one thin line per run in its group's color."""
    from so101_rl.report import TARGET

    fig = _figure(8.0, 4.2)
    ax = _axes(fig, "wall time (min)", "eval success")
    colors = dict(zip(report.groups, SERIES, strict=False))
    labelled: set[str] = set()
    for run in report.runs:
        if not run.eval_minutes:
            continue
        label = None if run.group in labelled else run.group
        labelled.add(run.group)
        ax.plot(run.eval_minutes, run.eval_success, color=colors[run.group], linewidth=1.5, label=label, alpha=0.9)
    _percent_axis(ax)
    ax.set_xlim(left=0)
    _target_line(ax, TARGET)
    _legend(ax, len(report.groups))
    _title(fig, "Eval success vs wall time", "one line per run, in its seed group's color")
    return _save(fig, path)


def final_distance_figure(report, path: Path) -> Path:
    """The final tip-to-goal distance of every benchmark episode, one box per run (median, quartiles, 1.5 IQR
    whiskers, outliers as dots), in its group's color, with the success radius as a line."""
    fig = _figure(8.0, 4.2)
    runs = [run for run in report.runs if run.distances]
    ax = _axes(fig, "", "final distance (cm)")
    colors = dict(zip(report.groups, SERIES, strict=False))
    if runs:
        boxes = ax.boxplot(
            [np.asarray(run.distances) * 100 for run in runs],
            widths=0.5,
            patch_artist=True,
            medianprops={"color": INK, "linewidth": 1.5},
            whiskerprops={"color": INK_2, "linewidth": 1},
            capprops={"color": INK_2, "linewidth": 1},
            flierprops={"marker": "o", "markersize": 3, "markerfacecolor": INK_2, "markeredgewidth": 0},
        )
        for patch, run in zip(boxes["boxes"], runs, strict=True):
            patch.set_facecolor(colors[run.group])
            patch.set_edgecolor(SURFACE)
        ax.set_xticks(range(1, len(runs) + 1), [run.name for run in runs], rotation=20, ha="right", fontsize=7)
        success_m = _success_m(runs[0].config)
        if success_m:
            ax.axhline(success_m * 100, color=INK_2, linewidth=0.8, linestyle=(0, (4, 3)))
            ax.text(
                1.0,
                success_m * 100,
                f" {success_m * 100:g} cm",
                color=INK_2,
                fontsize=7,
                va="center",
                transform=ax.get_yaxis_transform(),
            )
    if len(report.groups) >= 2:
        from matplotlib.patches import Patch

        _legend(ax, len(report.groups), [Patch(color=colors[name], label=name) for name in report.groups])
    _title(fig, "Final distance per benchmark episode", "100 held-out episodes per run; the line is the success radius")
    fig.subplots_adjust(bottom=0.2)
    return _save(fig, path)


def _success_m(config: Mapping[str, Any]) -> float | None:
    """The run's success radius, for a reach run (None for other envs)."""
    try:
        from so101_rl.policy import reach_settings

        return float(reach_settings(dict(config))["success_m"])
    except (ValueError, KeyError, TypeError):
        return None
