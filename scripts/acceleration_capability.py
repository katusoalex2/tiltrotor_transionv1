"""Dynamic corridor, case 6: the largest and smallest acceleration at every corridor cell.

Usage (from the project folder):

    python scripts/acceleration_capability.py            2 m/s x 5 deg grid (about 15 minutes)
    python scripts/acceleration_capability.py --quick    4 m/s x 10 deg grid (about 4 minutes)
    python scripts/acceleration_capability.py --show     print the last saved results and redraw the figures
    python scripts/acceleration_capability.py --no-open  do not open the figures

At every (airspeed, front-rotor elevation) cell the longitudinal trim is
solved with a prescribed acceleration along the level flight path: the forces
give that acceleration, the pitch moment balances and the pitch rate is zero
(quasi-steady flight). Marching the acceleration up and down from a passing
value and bisecting the first failure gives the largest and smallest
acceleration the aircraft can hold at that cell, for two sets of limits:

    usable     the control margins of the usable corridor (static_corridor.py)
    trimmable  the physical limits only

The static corridor is the slice a = 0 of this map. Cells outside it can still
be flown while the speed changes: past the upper edge only while slowing down
(largest acceleration below zero), and where the smallest acceleration is above
zero, only while speeding up. Every point is a trim; no optimiser is used.

The trims start from the static-corridor grid (run static_corridor.py first for
the fastest search; without it the default seeds are used).

Outputs in results/acceleration/ (quick/ for --quick):
    acceleration_capability.png   largest and smallest usable acceleration maps
    dynamic_corridor.png          the static corridor inside the accelerating and decelerating corridors
    acceleration_capability.csv   per cell: both limits for both corridors, what limits them and the
                                  trim (pitch, rotor speeds, V-tail) at each limit
    acceleration_capability.json  grid, settings and headline numbers
"""

import argparse
import csv
from contextlib import nullcontext
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from scripts import transition_study as study

FOLDER = study.RESULTS / "acceleration"
ACCEL_LIMIT = 8.0      # m/s^2 searched each way (about 0.8 g)
COARSE_STEP = 0.5      # m/s^2 between march points
RESOLUTION = 0.1       # m/s^2 bisection resolution (the trim tolerance is 0.05 m/s^2)
START_CANDIDATES = (0.0, 1.0, -1.0, 2.0, -2.0, 3.0, -3.0, 4.0, -4.0, 6.0, -6.0, 8.0, -8.0)
KINDS = ("usable", "trimmable")
CONTOURS = (1.0, 2.0)  # m/s^2 levels drawn as accelerating / decelerating corridors


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------

def march_edge(check, explain, start, *, direction, limit, coarse=COARSE_STEP, resolution=RESOLUTION):
    """Step the acceleration from a passing (value, trim, info) until a confirmed failure, then bisect.

    A single failure is checked one step further before it is accepted (a solver
    branch change can fail one point). Returns (edge, status, limiting, trim).
    """
    good = start
    beyond = (lambda value: value > limit + 1e-9) if direction > 0 else (lambda value: value < limit - 1e-9)
    while not beyond(good[0] + 0.5 * direction * resolution):
        value = good[0] + direction * coarse
        value = min(value, limit) if direction > 0 else max(value, limit)
        ok, trim, info = check(value, (study.trim_guess(good[1]),))
        if ok:
            good = (value, trim, info)
            continue
        bad = (value, trim, info)
        probe = value + direction * coarse
        if not beyond(probe):
            ok, trim, info = check(probe, (study.trim_guess(good[1]), study.trim_guess(bad[1])))
            if ok:
                good = (probe, trim, info)
                continue
        while abs(bad[0] - good[0]) > resolution:
            middle = 0.5 * (good[0] + bad[0])
            ok, trim, info = check(middle, (study.trim_guess(good[1]),))
            if ok:
                good = (middle, trim, info)
            else:
                bad = (middle, trim, info)
        limiting = explain(bad[1], bad[2]) or ["force_moment_balance"]
        return good[0], "edge_found", "+".join(limiting), good[1]
    return good[0], "search_limit", "", good[1]


def acceleration_range(check, explain, seeds, candidates):
    """Largest and smallest acceleration with a passing trim, or None if no candidate passes."""
    attempt_seeds, start = tuple(seeds), None
    for value in dict.fromkeys(round(float(c), 6) for c in candidates):
        ok, trim, info = check(value, attempt_seeds)
        if ok:
            start = (value, trim, info)
            break
        if trim["max_normalized_residual"] < 0.1:  # continue from the closest attempt
            attempt_seeds = (study.trim_guess(trim), *seeds)
    if start is None:
        return None
    return {
        "max": march_edge(check, explain, start, direction=1, limit=ACCEL_LIMIT),
        "min": march_edge(check, explain, start, direction=-1, limit=-ACCEL_LIMIT),
    }


def cell_task(setup, speed, elevation, physical_seeds, usable_seeds, hints=()):
    """Both acceleration ranges at one cell (runs in a worker process).

    ``hints`` are extra starting accelerations (from neighbouring cells, on the retry pass).
    """
    context = study.use_setup(setup)
    aircraft, dynamics, limits, margins = (context[k] for k in ("aircraft", "dynamics", "limits", "margins"))
    tilt = study.deflection_rad_from_tilt_deg(elevation)

    def trimmable(acceleration, seeds):
        return study.trim_cell(aircraft, dynamics, limits, speed, tilt, seeds, acceleration=acceleration)

    def usable(acceleration, seeds):
        return study.usable_cell(aircraft, dynamics, limits, margins, speed, tilt, seeds, acceleration=acceleration)

    row = {"airspeed_mps": float(speed), "front_tilt_deg": float(elevation)}
    physical = acceleration_range(
        trimmable, lambda trim, electrical: study.active_constraints(aircraft, limits, trim, electrical),
        physical_seeds, (*hints, *START_CANDIDATES),
    )
    _record(row, "trimmable", physical)
    if physical is None:  # tighter limits cannot pass either
        _record(row, "usable", None)
        return row
    low, high = physical["min"][0], physical["max"][0]
    inside = [min(max(0.0, low), high), 0.5 * (low + high), *[h for h in hints if low <= h <= high],
              *np.linspace(low, high, 5)]
    _record(row, "usable", acceleration_range(usable, lambda trim, info: info["violations"],
                                              (*usable_seeds, *physical_seeds), inside))
    return row


def retry_tasks(setup, rows, speed_step, elevation_step):
    """Cells without a range next to cells with one: start again from the neighbours' ranges and trims.

    A narrow range can fall between the standard starting accelerations.
    """
    by_cell = {(row["airspeed_mps"], row["front_tilt_deg"]): row for row in rows}
    tasks = []
    for (speed, elevation), row in by_cell.items():
        missing = [kind for kind in KINDS if not np.isfinite(row[f"{kind}_max_accel_mps2"])]
        if not missing:
            continue
        hints, seeds = [], []
        for dv, de in ((speed_step, 0), (-speed_step, 0), (0, elevation_step), (0, -elevation_step)):
            neighbour = by_cell.get((speed + dv, elevation + de))
            if neighbour is None:
                continue
            for kind in missing:
                low, high = neighbour[f"{kind}_min_accel_mps2"], neighbour[f"{kind}_max_accel_mps2"]
                if not np.isfinite(high):
                    continue
                hints += [0.5 * (low + high), low + 0.25 * (high - low), high - 0.25 * (high - low)]
                for side in ("min", "max"):
                    prefix = f"{kind}_{side}"
                    seeds.append((np.deg2rad(neighbour[f"{prefix}_pitch_deg"]),
                                  neighbour[f"{prefix}_front_rpm"] / study.RPM_PER_RAD_S,
                                  neighbour[f"{prefix}_rear_rpm"] / study.RPM_PER_RAD_S,
                                  np.deg2rad(neighbour[f"{prefix}_vtail_deg"])))
        if hints:
            tasks.append((setup, speed, elevation, tuple(seeds), tuple(seeds), tuple(hints)))
    return tasks


def _record(row, kind, found):
    for side in ("max", "min"):
        prefix = f"{kind}_{side}"
        if found is None:
            row |= {f"{prefix}_accel_mps2": np.nan, f"{prefix}_status": "no_trim", f"{prefix}_limit": "",
                    f"{prefix}_pitch_deg": np.nan, f"{prefix}_front_rpm": np.nan, f"{prefix}_rear_rpm": np.nan,
                    f"{prefix}_vtail_deg": np.nan}
            continue
        value, status, limiting, trim = found[side]
        row |= {f"{prefix}_accel_mps2": float(value), f"{prefix}_status": status, f"{prefix}_limit": limiting,
                f"{prefix}_pitch_deg": float(trim["pitch_deg"]), f"{prefix}_front_rpm": float(trim["front_motor_rpm"]),
                f"{prefix}_rear_rpm": float(trim["rear_motor_rpm"]),
                f"{prefix}_vtail_deg": float(trim["tail_deflection_deg"])}


# ---------------------------------------------------------------------------
# Seeds from the static corridor
# ---------------------------------------------------------------------------

def static_seeds(aircraft):
    """Trimmed (physical) and scheduled (usable) trims of the saved static grid, by (speed, elevation).

    Empty if the grid is missing or was made for another aircraft configuration.
    """
    summary_path, grid_path = study.OUTPUT / "summary.json", study.OUTPUT / "static_corridor.csv"
    if not (summary_path.exists() and grid_path.exists()):
        return {}, {}
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("aircraft_signature") != study.aircraft_signature(aircraft):
        return {}, {}
    physical, usable = {}, {}
    with grid_path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            key = (float(row["airspeed_mps"]), float(row["front_tilt_deg"]))
            if row["static_trim_found"] == "True":
                physical[key] = study.grid_seed({name: float(row[name]) for name in
                                                 ("pitch_deg", "front_rpm_per_motor", "rear_rpm_per_motor",
                                                  "vtail_deg")})
            values = [row[name] for name in ("schedule_pitch_deg", "schedule_front_rpm", "schedule_rear_rpm",
                                             "schedule_vtail_deg")]
            if all(value not in ("", "nan") for value in values):
                usable[key] = study.schedule_seed({name: float(row[name]) for name in
                                                   ("schedule_pitch_deg", "schedule_front_rpm",
                                                    "schedule_rear_rpm", "schedule_vtail_deg")})
    return physical, usable


def nearest_seeds(table, speed, elevation, count=2):
    """Trims of the closest grid speeds at the same elevation (exact cell first)."""
    column = sorted((abs(key[0] - speed), key) for key in table if key[1] == elevation)
    return tuple(table[key] for _, key in column[:count])


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

def run(quick, workers):
    aircraft = study.load_aircraft_parameters()
    margins = study.ControlMargins()
    setup = study.CorridorSetup(aircraft, margins, 0.0)
    speeds = np.arange(0.0, 60.01, 4.0 if quick else 2.0)
    elevations = np.arange(0.0, 90.01, 10.0 if quick else 5.0)
    physical_seeds, usable_seeds = static_seeds(aircraft)
    if not physical_seeds:
        print("No matching static corridor grid: run scripts/static_corridor.py first for faster seeding.")
    tasks = [(setup, float(v), float(e), nearest_seeds(physical_seeds, v, e), nearest_seeds(usable_seeds, v, e))
             for e in elevations for v in speeds]
    pool_size = study.worker_count(workers, len(tasks))
    print(f"Acceleration capability: {len(speeds)} speeds x {len(elevations)} rotor angles on "
          f"{pool_size} worker(s)...", flush=True)
    started = time.perf_counter()
    with (study.ProcessPoolExecutor(max_workers=pool_size) if pool_size > 1 else nullcontext()) as pool:
        rows = study.run_tasks(cell_task, tasks, pool_size, pool=pool,
                               on_done=study._progress_printer(True, len(tasks), "cells",
                                                               every=max(1, len(tasks) // 10)))
        retries = retry_tasks(setup, rows, float(speeds[1] - speeds[0]), float(elevations[1] - elevations[0]))
        if retries:
            print(f"  retrying {len(retries)} cells from their neighbours' ranges...", flush=True)
            index = {(row["airspeed_mps"], row["front_tilt_deg"]): i for i, row in enumerate(rows)}
            for retried in study.run_tasks(cell_task, retries, pool_size, pool=pool,
                                             on_done=study._progress_printer(True, len(retries), "retry cells")):
                old = rows[index[(retried["airspeed_mps"], retried["front_tilt_deg"])]]
                for kind in KINDS:
                    if np.isfinite(retried[f"{kind}_max_accel_mps2"]) and not np.isfinite(
                            old[f"{kind}_max_accel_mps2"]):
                        old.update({key: value for key, value in retried.items() if key.startswith(kind)})
    print(f"Finished in {(time.perf_counter() - started) / 60:.1f} min.", flush=True)

    folder = FOLDER / "quick" if quick else FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    study.write_csv(folder / "acceleration_capability.csv", rows)
    summary = {
        "aircraft_signature": study.aircraft_signature(aircraft),
        "control_margins": study.asdict(margins),
        "definition": "quasi-steady trim along a level path: forces give the acceleration, pitch moment "
                      "balanced, pitch rate zero",
        "search": {"limit_mps2": ACCEL_LIMIT, "coarse_step_mps2": COARSE_STEP, "resolution_mps2": RESOLUTION},
        "speeds_mps": list(map(float, speeds)), "elevations_deg": list(map(float, elevations)),
        "headline": headline(rows),
    }
    with (folder / "acceleration_capability.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=1, default=float)
    plot(folder, rows, quick)
    return summary, rows, folder


def headline(rows):
    """Counts of the static and extended corridors, and the extremes of the usable acceleration."""
    def finite(key):
        return [row for row in rows if np.isfinite(row[key])]

    usable = finite("usable_max_accel_mps2")
    static = [row for row in usable if row["usable_min_accel_mps2"] <= 0.0 <= row["usable_max_accel_mps2"]]
    result = {
        "cells": len(rows),
        "usable_static_cells": len(static),
        "usable_accelerating_only_cells": sum(row["usable_min_accel_mps2"] > 0.0 for row in usable),
        "usable_decelerating_only_cells": sum(row["usable_max_accel_mps2"] < 0.0 for row in usable),
        "trimmable_cells_any_acceleration": len(finite("trimmable_max_accel_mps2")),
    }
    if usable:
        best = max(usable, key=lambda row: row["usable_max_accel_mps2"])
        worst = min(usable, key=lambda row: row["usable_min_accel_mps2"])
        result |= {
            "largest_usable_acceleration": {k: best[k] for k in ("airspeed_mps", "front_tilt_deg",
                                                                 "usable_max_accel_mps2", "usable_max_limit")},
            "largest_usable_deceleration": {k: worst[k] for k in ("airspeed_mps", "front_tilt_deg",
                                                                  "usable_min_accel_mps2", "usable_min_limit")},
        }
    return result


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def _grid(rows, key):
    speeds = sorted({row["airspeed_mps"] for row in rows})
    elevations = sorted({row["front_tilt_deg"] for row in rows})
    values = np.full((len(elevations), len(speeds)), np.nan)
    for row in rows:
        values[elevations.index(row["front_tilt_deg"]), speeds.index(row["airspeed_mps"])] = float(row[key])
    return np.array(speeds), np.array(elevations), values


def _static_boundaries():
    path = study.OUTPUT / "summary.json"
    if not path.exists():
        return None
    summary = json.loads(path.read_text(encoding="utf-8"))
    if summary.get("aircraft_signature") != study.aircraft_signature(study.load_aircraft_parameters()):
        return None
    if summary.get("status") != "static_corridor":
        return None
    return summary.get("boundaries")


def plot(folder, rows, quick):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    from scripts.corridor_plots import INK, INK_SECONDARY, _style
    from scripts.study_plots import DASHED, HIGH, LOW, _axes_style, draw_corridor, save_figure

    # Diverging scale: decelerating (blue) - neutral grey at zero - accelerating (red).
    diverging = LinearSegmentedColormap.from_list("accel", [LOW, "#9dbde6", "#ececec", "#f3a5a6", HIGH])
    norm = TwoSlopeNorm(vmin=-6.0, vcenter=0.0, vmax=6.0)
    boundaries = _static_boundaries()
    speeds, elevations, top = _grid(rows, "usable_max_accel_mps2")
    _, _, bottom = _grid(rows, "usable_min_accel_mps2")
    step_v = speeds[1] - speeds[0] if len(speeds) > 1 else 1.0
    step_e = elevations[1] - elevations[0] if len(elevations) > 1 else 1.0
    edges_v = np.append(speeds - step_v / 2, speeds[-1] + step_v / 2)
    edges_e = np.append(elevations - step_e / 2, elevations[-1] + step_e / 2)
    corridor_label = "Static usable corridor (a = 0)"

    with plt.rc_context(_style()):
        fig, axes = plt.subplots(1, 2, figsize=(15, 6.6), sharey=True, constrained_layout=True)
        panels = ((axes[0], top, "Largest usable acceleration", "how hard it can speed up", (0.0, *CONTOURS)),
                  (axes[1], bottom, "Smallest usable acceleration", "how hard it can slow down",
                   (0.0, *(-c for c in CONTOURS))))
        for axis, values, name, meaning, levels in panels:
            _axes_style(axis)
            mesh = axis.pcolormesh(edges_v, edges_e, values, cmap=diverging, norm=norm, shading="flat",
                                   edgecolor="white", linewidth=0.4)
            lines = axis.contour(speeds, elevations, np.ma.masked_invalid(values), levels=sorted(levels),
                                 colors=INK, linewidths=0.9,
                                 linestyles=["dashed" if level == 0.0 else "solid" for level in sorted(levels)])
            axis.clabel(lines, fmt=lambda level: f"{level:+g}" if level else "0", fontsize=8, inline_spacing=3)
            if boundaries:
                draw_corridor(axis, boundaries, "usable", color=INK_SECONDARY, linewidth=1.0, zorder=4)
            axis.set_title(f"{name} ({meaning})", loc="left")
            axis.set_xlabel("True airspeed (m/s)")
            axis.set_xlim(edges_v[0], edges_v[-1])
        axes[0].set_ylabel("Front rotor elevation (deg)")
        colorbar = fig.colorbar(mesh, ax=axes, shrink=0.85, pad=0.01)
        colorbar.set_label("Acceleration along the path (m/s²)   blue = slowing down, red = speeding up")
        legend = [Line2D([], [], color=INK_SECONDARY, linewidth=1.0),
                  Line2D([], [], color=INK, linewidth=0.9, linestyle=DASHED),
                  Line2D([], [], color=INK, linewidth=0.9),
                  Patch(facecolor="white", edgecolor="#c2c2c2")]
        fig.legend(legend, [corridor_label, "a = 0 contour", "±1 and ±2 m/s² contours",
                            "blank: no usable trim at any acceleration"],
                   loc="outside lower center", ncol=4, frameon=False, fontsize=9)
        fig.suptitle("Dynamic corridor · acceleration capability at every cell (quasi-steady trim, level path, "
                     "control margins kept)", x=0.01, ha="left", fontsize=12, color=INK)
        save_figure(fig, folder / "acceleration_capability.png")
        plt.close(fig)

        # Categorical map: 1 constant speed possible, 2 only while speeding up, 3 only while slowing down.
        from matplotlib.colors import BoundaryNorm, ListedColormap

        exists = np.isfinite(top)
        category = np.full(top.shape, np.nan)
        category[exists & (bottom <= 0.0) & (top >= 0.0)] = 1
        category[exists & (bottom > 0.0)] = 2
        category[exists & (top < 0.0)] = 3
        colors = ["#cfcfcf", "#f3a5a6", "#9dbde6"]
        fig, axis = plt.subplots(figsize=(10.5, 7.0), constrained_layout=True)
        _axes_style(axis)
        axis.pcolormesh(edges_v, edges_e, category, cmap=ListedColormap(colors),
                        norm=BoundaryNorm([0.5, 1.5, 2.5, 3.5], 3), shading="flat", edgecolor="white",
                        linewidth=0.6)
        if boundaries:
            draw_corridor(axis, boundaries, "usable", color=INK, linewidth=1.4, zorder=4)
        axis.set_xlabel("True airspeed (m/s)")
        axis.set_ylabel("Front rotor elevation (deg)")
        axis.set_xlim(edges_v[0], edges_v[-1])
        counts = [int(np.sum(category == value)) for value in (1, 2, 3)]
        handles = [Patch(facecolor=color, edgecolor="white") for color in colors]
        handles += [Patch(facecolor="white", edgecolor="#c2c2c2"), Line2D([], [], color=INK, linewidth=1.4)]
        labels = [f"Constant speed possible ({counts[0]} cells)",
                  f"Only while speeding up: smallest acceleration > 0 ({counts[1]})",
                  f"Only while slowing down: largest acceleration < 0 ({counts[2]})",
                  "No usable trim at any acceleration (within ±8 m/s²)",
                  "Static usable corridor edge (fine grid)"]
        fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False, fontsize=9)
        axis.set_title("Dynamic corridor · where the aircraft can be while its speed changes "
                       "(usable margins, level path)", loc="left", fontsize=11)
        save_figure(fig, folder / "dynamic_corridor.png")
        plt.close(fig)


# ---------------------------------------------------------------------------
# Console
# ---------------------------------------------------------------------------

def _pair(row, kind):
    low, high = row[f"{kind}_min_accel_mps2"], row[f"{kind}_max_accel_mps2"]
    if not np.isfinite(low):
        return "      -      "
    return f"{low:+5.1f}..{high:+4.1f}"


def print_results(summary, rows, folder):
    speeds = [s for s in (0.0, 10.0, 20.0, 30.0, 40.0, 50.0) if s in {row["airspeed_mps"] for row in rows}]
    width = 14 + 14 * len(speeds)
    print()
    print("=" * width)
    print(" USABLE ACCELERATION RANGE (m/s², smallest..largest; level path, control margins kept)")
    print("=" * width)
    print(f" {'Rotor (deg)':<13}" + "".join(f"{f'{s:g} m/s':^14}" for s in speeds))
    print("-" * width)
    by_cell = {(row["airspeed_mps"], row["front_tilt_deg"]): row for row in rows}
    for elevation in sorted({row["front_tilt_deg"] for row in rows}, reverse=True):
        if elevation % 10:
            continue
        cells = [_pair(by_cell[(speed, elevation)], "usable") for speed in speeds]
        print(f" {elevation:>8.0f}     " + "".join(f"{cell:^14}" for cell in cells))
    print("-" * width)
    head = summary["headline"]
    print(f" Cells with a usable trim at constant speed: {head['usable_static_cells']} of {head['cells']}; "
          f"only while speeding up: {head['usable_accelerating_only_cells']}; "
          f"only while slowing down: {head['usable_decelerating_only_cells']}")
    for key, word in (("largest_usable_acceleration", "max"), ("largest_usable_deceleration", "min")):
        if key in head:
            best = head[key]
            print(f" {key.replace('_', ' ').capitalize()}: {best[f'usable_{word}_accel_mps2']:+.1f} m/s² at "
                  f"{best['airspeed_mps']:g} m/s, {best['front_tilt_deg']:g} deg (limited by "
                  f"{best[f'usable_{word}_limit'] or 'search limit'})")
    print("=" * width)
    print(f" Files: {folder}")


def _numeric_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for key, value in row.items():
            try:
                row[key] = float(value)
            except ValueError:
                pass
    return rows


def main():
    from scripts.result_viewer import open_result

    parser = argparse.ArgumentParser(description="Largest and smallest acceleration at every corridor cell.")
    parser.add_argument("--quick", action="store_true", help="4 m/s x 10 deg grid")
    parser.add_argument("--show", action="store_true",
                        help="print the last saved results and redraw the figures over the current static corridor")
    parser.add_argument("--no-open", action="store_true", help="do not open the figures")
    parser.add_argument("--workers", type=int, default=None, help="parallel processes (default: CPU cores - 1)")
    args = parser.parse_args()
    folder = FOLDER / "quick" if args.quick else FOLDER
    if args.show:
        path = folder / "acceleration_capability.json"
        if not path.exists():
            print("No saved results. Run without --show first.")
            return
        summary = json.loads(path.read_text(encoding="utf-8"))
        rows = _numeric_rows(folder / "acceleration_capability.csv")
        plot(folder, rows, args.quick)
    else:
        summary, rows, folder = run(args.quick, args.workers)
    print_results(summary, rows, folder)
    if not args.no_open:
        for name in ("acceleration_capability.png", "dynamic_corridor.png"):
            figure = folder / name
            if figure.exists():
                open_result(figure)


if __name__ == "__main__":
    main()
