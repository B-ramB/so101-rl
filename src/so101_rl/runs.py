"""The run registry: every run folder's metadata, its status, and one row per run for `so101-rl-runs`.

    from so101_rl.runs import list_runs, edit_metadata
    rows = list_runs("runs")                               # one dict per folder, incomplete ones included
    edit_metadata("runs/reach-sac-s0", add_tags=["baseline"], notes="the 300k reference")

A run's life, as `status` in its config.json:

    running -> trained | interrupted -> validated (#18 benchmark) -> real-tested (validation/real_*.json)
    discarded                              set by hand (`so101-rl-runs discard`), whatever came before

The status is derived from what is in the folder and stored whenever that changes (`refresh_status`), so config.json
alone says where a run is. Reading derives it again: a run whose training process is gone reads as interrupted, and an
old config.json without a status reads as trained or interrupted from its result.

This module reads only JSON (no torch, no Stable-Baselines3), so listing 100 runs takes a fraction of a second. It also
holds the file helpers the rest of so101-rl writes run folders with (`write_json`, `load_config`).
"""

import json
import math
import os
import socket
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

CONFIG = "config.json"
VALIDATION_DIR = "validation"

RUNNING = "running"
INTERRUPTED = "interrupted"
TRAINED = "trained"
VALIDATED = "validated"
REAL_TESTED = "real-tested"
DISCARDED = "discarded"
INCOMPLETE = "incomplete"  # no readable config.json: listed, never an error
STATUSES = (RUNNING, INTERRUPTED, TRAINED, VALIDATED, REAL_TESTED, DISCARDED, INCOMPLETE)

SORTS = ("date", "success", "steps")


# --- files --------------------------------------------------------------------------------------------------------


def write_json(path: Path, data: dict | list) -> None:
    """Write atomically, so a reader never sees half a file."""
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    os.replace(tmp, path)


def load_config(run: Path) -> dict:
    """A run's config.json."""
    return json.loads((Path(run) / CONFIG).read_text())


def check_tag(tag: str) -> str:
    """A tag as stored: stripped, not empty, without a comma (tags are joined with commas in tables)."""
    if not isinstance(tag, str) or not tag.strip():
        raise ValueError(f"a tag must be a non-empty string, got {tag!r}")
    if "," in tag:
        raise ValueError(f"a tag cannot contain a comma: {tag!r}")
    return tag.strip()


# --- status -------------------------------------------------------------------------------------------------------


def process_info() -> dict[str, Any]:
    """This process, as a running run records it: so a reader can tell a live run from a crashed one."""
    return {"pid": os.getpid(), "host": socket.gethostname()}


def _alive(process: Mapping[str, Any] | None) -> bool:
    """Whether the training process recorded in config.json may still be running. Another host: assume it is."""
    if not process or not isinstance(process.get("pid"), int):
        return False
    if process.get("host") != socket.gethostname():
        return True
    try:
        os.kill(process["pid"], 0)
    except ProcessLookupError:
        return False
    except PermissionError:  # it exists, as another user
        return True
    return True


def derive_status(config: Mapping[str, Any], validations: Sequence[str] = ()) -> str:
    """The status a run has now, from its config.json and the names of its validation records.

    discarded wins; then real-tested (a validation/real_*.json), validated (a benchmark that validated), and else
    what training left: trained, interrupted, or running while its process lives.
    """
    if config.get("discarded"):
        return DISCARDED
    if any(name.startswith("real_") for name in validations):
        return REAL_TESTED
    if any((summary or {}).get("validated") for summary in (config.get("benchmark") or {}).values()):
        return VALIDATED
    result = config.get("result")
    if result is None:
        return RUNNING if _alive(config.get("process")) else INTERRUPTED
    return INTERRUPTED if result.get("interrupted") else TRAINED


def validation_files(run: Path) -> list[str]:
    """The validation records of a run (`validation/{real,sim}_<date>.json`), oldest first."""
    folder = Path(run) / VALIDATION_DIR
    if not folder.is_dir():
        return []
    return sorted(p.name for p in folder.glob("*.json") if p.name.startswith(("real_", "sim_")))


def refresh_status(run: Path, config: dict | None = None) -> dict:
    """Derive the status and store it in config.json (`config`, if given, is what gets written). Returns the config."""
    run = Path(run)
    config = config if config is not None else load_config(run)
    config["status"] = derive_status(config, validation_files(run))
    write_json(run / CONFIG, config)
    return config


def edit_metadata(
    run: Path,
    add_tags: Iterable[str] = (),
    remove_tags: Iterable[str] = (),
    notes: str | None = None,
    discarded: bool | None = None,
) -> dict:
    """Change a run's tags, notes or discarded flag in its config.json (atomically) and return the new config.

    Raises FileNotFoundError when there is no config.json, KeyError when a tag to remove is not there.
    """
    run = Path(run)
    if not (run / CONFIG).is_file():
        raise FileNotFoundError(f"No run at {run}: it has no {CONFIG}.")
    config = load_config(run)
    tags = list(config.get("tags") or [])
    for tag in map(check_tag, add_tags):
        if tag not in tags:
            tags.append(tag)
    for tag in map(check_tag, remove_tags):
        if tag not in tags:
            raise KeyError(f"{run.name} has no tag {tag!r} (tags: {', '.join(tags) or 'none'})")
        tags.remove(tag)
    config["tags"] = tags
    if notes is not None:
        config["notes"] = notes
    if discarded is not None:
        if discarded:
            config["discarded"] = True
        else:
            config.pop("discarded", None)
    return refresh_status(run, config)


# --- rows ---------------------------------------------------------------------------------------------------------


def _short_env(env_id: str) -> str:
    bare = env_id.rsplit(":", 1)[-1]
    name = bare.removeprefix("So101")
    if "-v" in name:
        name = name[: name.rindex("-v")]
    return (name or bare).lower()


def _benchmark(config: Mapping[str, Any]) -> tuple[str | None, dict | None]:
    """The benchmark the registry shows: the best model's, else the final one's."""
    stored = config.get("benchmark") or {}
    for which in ("best", "final"):
        summary = stored.get(which)
        if summary:
            return which, summary
    return None, None


def _latest_real(run: Path, validations: Sequence[str]) -> dict | None:
    """The summary of the newest validation/real_*.json, or None. A record that cannot be read is skipped."""
    for name in reversed([n for n in validations if n.startswith("real_")]):
        try:
            record = json.loads((run / VALIDATION_DIR / name).read_text())
        except (OSError, json.JSONDecodeError):
            continue
        return {"file": name, "date": record.get("date"), **(record.get("summary") or {})}
    return None


def read_run(run: Path) -> dict[str, Any]:
    """One registry row for a run folder. A folder without a readable config.json is an `incomplete` row."""
    run = Path(run)
    row: dict[str, Any] = {"name": run.name, "path": run, "status": INCOMPLETE, "tags": [], "notes": ""}
    try:
        config = load_config(run)
    except (OSError, ValueError) as e:
        row["problem"] = f"{type(e).__name__}: {e}" if (run / CONFIG).exists() else f"no {CONFIG}"
        return row
    if not isinstance(config, dict):
        row["problem"] = f"{CONFIG} is not a JSON object"
        return row
    validations = validation_files(run)
    result = config.get("result") or {}
    which, bench = _benchmark(config)
    success = (bench or {}).get("success") or {}
    real = _latest_real(run, validations)
    row |= {
        "date": config.get("started"),
        "env": _short_env(str(config.get("env_id", ""))),
        "env_id": config.get("env_id"),
        "algo": config.get("algo"),
        "seed": config.get("seed"),
        "steps": config.get("steps"),
        "steps_done": result.get("steps_done"),
        "wall_time_s": result.get("wall_time_s"),
        "status": derive_status(config, validations),
        "best_eval_success": result.get("best_success_rate"),
        "benchmark_which": which,
        "benchmark_episodes": success.get("episodes"),
        "benchmark_success": success.get("rate"),
        "benchmark_ci95": success.get("ci95"),
        "validated": (bench or {}).get("validated"),
        "real": real,
        "tags": list(config.get("tags") or []),
        "notes": config.get("notes") or "",
        "git": config.get("git") or {},
    }
    return row


def list_runs(runs_dir: Path) -> list[dict[str, Any]]:
    """A row (`read_run`) for every folder in `runs_dir`, by name; hidden folders are left out."""
    runs_dir = Path(runs_dir)
    if not runs_dir.is_dir():
        return []
    return [read_run(p) for p in sorted(runs_dir.iterdir()) if p.is_dir() and not p.name.startswith(".")]


def filter_runs(
    rows: Iterable[Mapping[str, Any]],
    env: str | None = None,
    algo: str | None = None,
    tags: Sequence[str] = (),
    status: str | None = None,
    include_discarded: bool = False,
) -> list[Mapping[str, Any]]:
    """The rows that match every filter given. env matches the short name (`reach`) or the id. Discarded runs only
    with `include_discarded` or `status="discarded"`."""
    kept = []
    for row in rows:
        if status is not None and row["status"] != status:
            continue
        if status is None and not include_discarded and row["status"] == DISCARDED:
            continue
        if env is not None and env.lower() not in (
            str(row.get("env", "")).lower(),
            str(row.get("env_id", "")).lower(),
            str(row.get("env_id", "")).rsplit(":", 1)[-1].lower(),
        ):
            continue
        if algo is not None and row.get("algo") != algo.lower():
            continue
        if any(tag not in row["tags"] for tag in tags):
            continue
        kept.append(row)
    return kept


def sort_runs(rows: Iterable[Mapping[str, Any]], by: str = "date") -> list[Mapping[str, Any]]:
    """Newest first (date), highest benchmark success first (success), most steps first (steps). Rows without the
    value go last, by name."""
    if by not in SORTS:
        raise ValueError(f"sort must be one of {list(SORTS)}, got {by!r}")
    key = {"date": "date", "success": "benchmark_success", "steps": "steps_done"}[by]
    rows = sorted(rows, key=lambda row: row["name"])
    present = [row for row in rows if row.get(key) is not None]
    missing = [row for row in rows if row.get(key) is None]
    return sorted(present, key=lambda row: row[key], reverse=True) + missing


# --- cells --------------------------------------------------------------------------------------------------------

DASH = "-"


def _percent(value: float | None) -> str:
    return DASH if value is None else f"{value * 100:.0f} %"


def short_commit(commit: str | None) -> str:
    """`3cae094…-dirty` -> `3cae094*`: 7 characters, `*` for uncommitted changes."""
    if not commit:
        return DASH
    return commit[:7] + ("*" if commit.endswith("-dirty") else "")


def benchmark_cell(row: Mapping[str, Any]) -> str:
    rate, ci = row.get("benchmark_success"), row.get("benchmark_ci95")
    if rate is None:
        return DASH
    text = f"{rate * 100:.0f} %"
    if ci:
        text += f" [{ci[0] * 100:.0f}, {ci[1] * 100:.0f}]"
    return text + (" final" if row.get("benchmark_which") == "final" else "")


def real_cell(row: Mapping[str, Any]) -> str:
    real = row.get("real")
    if not real or not real.get("goals"):
        return DASH
    text = f"{real.get('reached', 0)}/{real['goals']}"
    error = real.get("mean_ruler_cm")
    if error is None and real.get("mean_distance_m") is not None:
        error = real["mean_distance_m"] * 100
    if error is not None:
        text += f" {error:.1f} cm"
    return text


def _steps(row: Mapping[str, Any]) -> str:
    done, planned = row.get("steps_done"), row.get("steps")
    value = done if done is not None else planned
    if value is None:
        return DASH
    return f"{value / 1000:.0f}k" if value >= 1000 else str(value)


def _wall(seconds: float | None) -> str:
    if seconds is None:
        return DASH
    return f"{seconds / 60:.0f} min" if seconds < 5940 else f"{seconds / 3600:.1f} h"


def _date(text: str | None) -> str:
    return DASH if not text else text.replace("T", " ")[:16]


TABLE_COLUMNS = (
    "run",
    "date",
    "env",
    "algo",
    "seed",
    "steps",
    "wall",
    "status",
    "eval best",
    "benchmark [95 %]",
    "real (error)",
    "tags",
    "commits rl/core",
)


def table_cells(row: Mapping[str, Any]) -> list[str]:
    """The row as the terminal and markdown table's cells, in `TABLE_COLUMNS` order."""
    git = row.get("git") or {}
    return [
        row["name"],
        _date(row.get("date")),
        row.get("env") or DASH,
        row.get("algo") or DASH,
        DASH if row.get("seed") is None else str(row["seed"]),
        _steps(row),
        _wall(row.get("wall_time_s")),
        row["status"],
        _percent(row.get("best_eval_success")),
        benchmark_cell(row),
        real_cell(row),
        ", ".join(row.get("tags") or []) or DASH,
        f"{short_commit(git.get('so101-rl'))}/{short_commit(git.get('so101-core'))}" if git else DASH,
    ]


def format_table(rows: Sequence[Mapping[str, Any]]) -> str:
    """Aligned columns for the terminal."""
    cells = [list(TABLE_COLUMNS), *(table_cells(row) for row in rows)]
    widths = [max(len(line[i]) for line in cells) for i in range(len(TABLE_COLUMNS))]
    return "\n".join("  ".join(c.ljust(w) for c, w in zip(line, widths, strict=True)).rstrip() for line in cells)


def format_markdown(rows: Sequence[Mapping[str, Any]]) -> str:
    """A GitHub / Notion markdown table."""

    def line(cells: Sequence[str]) -> str:
        return "| " + " | ".join(c.replace("|", "\\|") for c in cells) + " |"

    return "\n".join(
        [line(TABLE_COLUMNS), line(["---"] * len(TABLE_COLUMNS)), *(line(table_cells(row)) for row in rows)]
    )


CSV_COLUMNS = (
    "name",
    "date",
    "env",
    "env_id",
    "algo",
    "seed",
    "steps",
    "steps_done",
    "wall_time_s",
    "status",
    "best_eval_success",
    "benchmark_which",
    "benchmark_episodes",
    "benchmark_success",
    "benchmark_ci95_low",
    "benchmark_ci95_high",
    "validated",
    "real_date",
    "real_goals",
    "real_reached",
    "real_success",
    "real_mean_distance_m",
    "real_mean_ruler_cm",
    "tags",
    "notes",
    "git_so101_rl",
    "git_so101_core",
    "problem",
)


def csv_record(row: Mapping[str, Any]) -> dict[str, Any]:
    """The row as plain values for `CSV_COLUMNS`: numbers unformatted, tags joined with `;`."""
    ci = row.get("benchmark_ci95") or [None, None]
    real = row.get("real") or {}
    git = row.get("git") or {}
    record = {key: row.get(key) for key in CSV_COLUMNS}
    record |= {
        "benchmark_ci95_low": ci[0],
        "benchmark_ci95_high": ci[1],
        "real_date": real.get("date"),
        "real_goals": real.get("goals"),
        "real_reached": real.get("reached"),
        "real_success": real.get("success"),
        "real_mean_distance_m": real.get("mean_distance_m"),
        "real_mean_ruler_cm": real.get("mean_ruler_cm"),
        "tags": ";".join(row.get("tags") or []),
        "git_so101_rl": git.get("so101-rl"),
        "git_so101_core": git.get("so101-core"),
    }
    return {
        key: ("" if value is None or (isinstance(value, float) and math.isnan(value)) else value)
        for key, value in record.items()
    }
