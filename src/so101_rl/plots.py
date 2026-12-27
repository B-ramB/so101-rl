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
