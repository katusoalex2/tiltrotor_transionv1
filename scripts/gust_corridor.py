"""Dynamic corridor, case 3: 1-cos gusts injected at every usable cell (gust-tolerant corridor).

Usage (from the project folder):

    python scripts/gust_corridor.py            2 m/s x 5 deg grid (several minutes)
    python scripts/gust_corridor.py --quick    4 m/s x 10 deg grid
    python scripts/gust_corridor.py --show     only print the last saved results
    python scripts/gust_corridor.py --no-open  do not open the figures

At every usable cell of the static corridor the scheduled PID + allocation
controller holds the cell (airspeed, height and front-rotor elevation fixed) and a
discrete 1-cos gust hits the aircraft one second in:

    directions   headwind, tailwind (horizontal), up, down (vertical)
    durations    1, 2 and 4 s (time from calm to calm; the peak is halfway)
    amplitude    the largest tolerated peak, found per direction and duration by
                 bisection between 0 and 5 m/s to 0.25 m/s (5 m/s is flown first,
                 then 2 m/s, then the halves of the remaining interval)

A run passes when the aircraft stays within the limits of scripts/pass_criteria.py
throughout - pitch within +/-25 deg, height within 3 m, no wing stall (angle of
attack above the stall angle for more than 0.5 s at or above the stall-check speed)
- and has recovered to within 1 m of height and 1 m/s of airspeed 6 s after the
gust. A run that loses control (pitch beyond 60 deg, height error beyond 20 m) is
stopped there.

A cell tolerates an amplitude when every direction and duration passes at it; the
gust-tolerant corridor at an amplitude is the set of such cells.

Outputs in figures/transition_study/dynamic/gusts/ (quick/ for --quick):
    gust_corridor.png        largest tolerated gust per cell, overall and per direction
    gust_pitch_rate.png      peak body pitch rate per cell in the 5 m/s gusts, overall and per direction
                             (roll and yaw rates are zero by construction in this longitudinal model)
    gust_runs.csv            every flown run: peak excursions (pitch, pitch rate, angle of attack, height)
                             and pass/fail with the reason
    gust_cells.csv           per cell: largest tolerated amplitude overall and per direction
    gust_corridor.json       settings and headline numbers
"""

import argparse
import csv
import json
import os
import sys
import time
import webbrowser
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from scripts import pass_criteria as criteria
from scripts import transition_study as study
from scripts.dynamic_transitions import closed_loop_setup, static_boundaries, trim_state
from scripts.stability_margins import hold_reference, usable_cells
from src.simulation.runner import simulate
from src.wind import OneMinusCosineGust

FOLDER = study.OUTPUT / "dynamic" / "gusts"
HEIGHT_M = 100.0
GUST_START_S = 1.0
RECOVERY_S = 6.0
MAX_AMPLITUDE_MPS = 5.0          # largest gust flown; a cell passing it is reported as tolerating 5 m/s
FIRST_PROBE_MPS = 2.0            # flown after a 5 m/s failure
AMPLITUDE_RESOLUTION_MPS = 0.25
HEADLINE_MPS = (2.0, 3.5, 5.0)   # amplitudes the headline counts cells at
DURATIONS_S = (1.0, 2.0, 4.0)
DIRECTIONS = {"headwind": (-1.0, 0.0), "tailwind": (1.0, 0.0), "up": (0.0, 1.0), "down": (0.0, -1.0)}
RECOVERY_LIMITS = {"recovered_height_m": 1.0, "recovered_speed_mps": 1.0}

_SETUP = {}


def _setup():
    if not _SETUP:
        _SETUP.update(closed_loop_setup())
    return _SETUP


def gust_run(setup, speed, elevation, direction, amplitude, duration):
    """Fly one gust at one cell; returns the peak excursions and whether it passed (and why not)."""
    sx, sz = DIRECTIONS[direction]
    gust = OneMinusCosineGust(GUST_START_S, duration, horizontal_mps=sx * amplitude, vertical_mps=sz * amplitude)
    reference = hold_reference(speed, elevation, HEIGHT_M)
    aircraft = setup["aircraft"]
    log = simulate(setup["plant"], setup["controller"], lambda t, m: reference, gust,
                   trim_state(setup["tables"], speed, elevation, HEIGHT_M),
                   duration_s=GUST_START_S + duration + RECOVERY_S, record_every=2,
                   stop=criteria.lost_control_stop(HEIGHT_M))
    height_error = log["height_m"] - HEIGHT_M
    pitch = np.rad2deg(log["pitch_rad"])
    pitch_rate = np.rad2deg(np.asarray(log["pitch_rate_rad_s"], dtype=float))
    pitch_accel = np.gradient(pitch_rate, log["time_s"]) if len(pitch_rate) > 1 else np.zeros_like(pitch_rate)
    stall = criteria.stall_summary(log, aircraft)
    reasons = criteria.limit_reasons(log, aircraft, HEIGHT_M)
    if log["status"] != "completed" or (
            abs(height_error[-1]) > RECOVERY_LIMITS["recovered_height_m"]
            or abs(log["airspeed_mps"][-1] - speed) > RECOVERY_LIMITS["recovered_speed_mps"]):
        if not reasons or reasons[0] not in ("diverged", "lost_control"):
            reasons.append("not_recovered")
    return {
        "airspeed_mps": float(speed), "front_tilt_deg": float(elevation), "direction": direction,
        "amplitude_mps": float(amplitude), "duration_s": float(duration),
        "passed": not reasons, "reasons": "+".join(reasons),
        "max_height_error_m": float(np.max(np.abs(height_error))),
        "max_pitch_deg": float(np.max(pitch)), "min_pitch_deg": float(np.min(pitch)),
        "max_pitch_rate_deg_s": float(np.max(np.abs(pitch_rate))),
        "max_pitch_accel_deg_s2": float(np.max(np.abs(pitch_accel))),
        "max_alpha_deg": stall["max_alpha_deg"], "stall_time_s": stall["stall_time_s"],
        "min_airspeed_mps": float(np.min(log["airspeed_mps"])), "max_airspeed_mps": float(np.max(log["airspeed_mps"])),
        "saturated_fraction": float(np.mean(log["saturated"])),
    }


def tolerated_amplitude(setup, speed, elevation, direction, duration):
    """Largest gust amplitude one cell passes in one direction and duration, and the runs flown.

    MAX_AMPLITUDE_MPS is flown first; if it fails, FIRST_PROBE_MPS, then the middle of the
    interval between the largest passing and the smallest failing amplitude (on the
    AMPLITUDE_RESOLUTION_MPS grid) until the two are one grid step apart. Passing is
    assumed to be monotonic in the amplitude (a stronger gust of the same shape and
    direction is never easier).
    """
    runs = []

    def passes(amplitude):
        runs.append(gust_run(setup, speed, elevation, direction, amplitude, duration))
        return runs[-1]["passed"]

    if passes(MAX_AMPLITUDE_MPS):
        return MAX_AMPLITUDE_MPS, runs
    passing, failing, probe = 0.0, MAX_AMPLITUDE_MPS, FIRST_PROBE_MPS
    while failing - passing > AMPLITUDE_RESOLUTION_MPS + 1e-9:
        if passes(probe):
            passing = probe
        else:
            failing = probe
        probe = AMPLITUDE_RESOLUTION_MPS * np.floor(0.5 * (passing + failing) / AMPLITUDE_RESOLUTION_MPS + 0.5)
        if not passing < probe < failing:
            break
    return passing, runs


def cell_task(speed, elevation):
    """Every gust direction and duration at one cell (runs in a worker process)."""
    setup = _setup()
    runs = []
    for direction in DIRECTIONS:
        for duration in DURATIONS_S:
            runs.extend(tolerated_amplitude(setup, speed, elevation, direction, duration)[1])
    return runs


def cell_summary(runs):
    """Largest amplitude every direction/duration passes at (overall and per direction), and what limits it."""
    combos = {}
    for run in runs:
        combos.setdefault((run["direction"], run["duration_s"]), []).append(run)
    # Bisection keeps every passing amplitude below every failing one: the largest pass is the tolerance.
    tolerated = {key: max((run["amplitude_mps"] for run in flown if run["passed"]), default=0.0)
                 for key, flown in combos.items()}
    first = runs[0]
    row = {"airspeed_mps": first["airspeed_mps"], "front_tilt_deg": first["front_tilt_deg"],
           "tolerated_gust_mps": min(tolerated.values())}
    for direction in DIRECTIONS:
        row[f"{direction}_tolerated_mps"] = min(value for (name, _), value in tolerated.items() if name == direction)
    weakest = min(tolerated, key=lambda key: (tolerated[key], key[1]))
    failures = [run for run in combos[weakest] if not run["passed"]]
    if failures:
        failure = min(failures, key=lambda run: run["amplitude_mps"])
        row["first_failure"] = (f"{failure['direction']} {failure['amplitude_mps']:g} m/s "
                                f"{failure['duration_s']:g} s: {failure['reasons']}")
        row["limiting_reason"] = failure["reasons"].split("+")[0]   # the most severe limit broken
    else:
        row["first_failure"], row["limiting_reason"] = "", ""
    return row


def run(quick, workers):
    speeds = np.arange(0.0, 50.01, 4.0 if quick else 2.0)
    elevations = np.arange(0.0, 90.01, 10.0 if quick else 5.0)
    cells = usable_cells(speeds, elevations)
    pool = study.worker_count(workers, len(cells))
    print(f"Gusts at {len(cells)} usable cells ({len(DIRECTIONS)} directions x {len(DURATIONS_S)} durations, "
          f"tolerated amplitude by bisection to {AMPLITUDE_RESOLUTION_MPS:g} m/s) on {pool} worker(s)...", flush=True)
    started = time.perf_counter()
    results = study.run_tasks(cell_task, cells, pool,
                              on_done=study._progress_printer(True, len(cells), "cells", every=max(1, len(cells) // 5)))
    print(f"Finished in {(time.perf_counter() - started) / 60:.1f} min.", flush=True)
    runs = [run for cell in results for run in cell]
    cells_rows = [cell_summary(cell) for cell in results]
    folder = FOLDER / "quick" if quick else FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    study.write_csv(folder / "gust_runs.csv", runs)
    study.write_csv(folder / "gust_cells.csv", cells_rows)
    headline = {f"cells_tolerating_{a:g}_mps": sum(row["tolerated_gust_mps"] >= a for row in cells_rows)
                for a in HEADLINE_MPS}
    headline["cells"] = len(cells_rows)
    headline["median_tolerated_mps"] = float(np.median([row["tolerated_gust_mps"] for row in cells_rows]))
    headline["flown_runs"] = len(runs)
    headline["failed_runs"] = sum(not run["passed"] for run in runs)
    reasons = [row["limiting_reason"] for row in cells_rows if row["limiting_reason"]]
    headline["limiting_reasons"] = {reason: reasons.count(reason) for reason in sorted(set(reasons))}
    peaks = pitch_rate_peaks(runs)
    held = [peak["max_pitch_rate_deg_s"] for peak in peaks.get("all", {}).values() if peak["passed"]]
    headline["pitch_rate_at_max_gust_deg_s"] = {
        "amplitude_mps": MAX_AMPLITUDE_MPS, "cells_passing": len(held),
        "median": float(np.median(held)) if held else np.nan,
        "p95": float(np.percentile(held, 95)) if held else np.nan, "max": float(max(held, default=np.nan))}
    summary = {"gust": {"start_s": GUST_START_S, "max_amplitude_mps": MAX_AMPLITUDE_MPS,
                        "first_probe_mps": FIRST_PROBE_MPS, "resolution_mps": AMPLITUDE_RESOLUTION_MPS,
                        "durations_s": DURATIONS_S, "directions": list(DIRECTIONS), "recovery_s": RECOVERY_S},
               "pass_limits": criteria.describe() | RECOVERY_LIMITS
                              | {"stall_check_speed_mps": criteria.stall_check_speed(study.load_aircraft_parameters())},
               "controller": "scheduled PID + allocation (src/control/scheduled_pid.py)",
               "speeds_mps": list(map(float, speeds)), "elevations_deg": list(map(float, elevations)),
               "headline": headline}
    with (folder / "gust_corridor.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=1, default=float)
    plot(folder, cells_rows, speeds, elevations)
    plot_pitch_rate(folder, runs, speeds, elevations)
    return summary, cells_rows, folder


def pitch_rate_peaks(runs, amplitude=MAX_AMPLITUDE_MPS):
    """Largest pitch rate of the runs flown at ``amplitude`` and whether they all passed.

    Every cell flies MAX_AMPLITUDE_MPS first, in every direction and duration, so that amplitude
    gives a like-for-like map. Returns ``{direction: {(speed, elevation): entry}}`` with one more
    key, "all", for the worst over the directions; ``entry`` holds max_pitch_rate_deg_s and passed.
    """
    peaks = {}
    for run in runs:
        if abs(float(run["amplitude_mps"]) - amplitude) > 1e-9:
            continue
        cell = (float(run["airspeed_mps"]), float(run["front_tilt_deg"]))
        passed = run["passed"] in (True, "True", 1.0)
        for group in (run["direction"], "all"):
            entry = peaks.setdefault(group, {}).setdefault(cell, {"max_pitch_rate_deg_s": 0.0, "passed": True})
            entry["max_pitch_rate_deg_s"] = max(entry["max_pitch_rate_deg_s"], float(run["max_pitch_rate_deg_s"]))
            entry["passed"] = entry["passed"] and passed
    return peaks


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

def plot(folder, rows, speeds, elevations):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap

    from scripts.corridor_plots import INK, INK_SECONDARY, SEQUENTIAL, _style
    from scripts.study_plots import _axes_style, draw_corridor, save_figure

    boundaries = static_boundaries()
    step_v, step_e = speeds[1] - speeds[0], elevations[1] - elevations[0]
    edges_v = np.append(speeds - step_v / 2, speeds[-1] + step_v / 2)
    edges_e = np.append(elevations - step_e / 2, elevations[-1] + step_e / 2)
    # Sequential blue, light -> dark = tolerates stronger gusts, one step per bisection resolution.
    steps = np.arange(0.0, MAX_AMPLITUDE_MPS + 1e-9, AMPLITUDE_RESOLUTION_MPS)
    cmap = LinearSegmentedColormap.from_list("gust_tolerance", SEQUENTIAL, N=len(steps))
    norm = BoundaryNorm(np.append(steps - AMPLITUDE_RESOLUTION_MPS / 2, steps[-1] + AMPLITUDE_RESOLUTION_MPS / 2),
                        cmap.N)

    def grid(key):
        values = np.full((len(elevations), len(speeds)), np.nan)
        for row in rows:
            i = int(np.argmin(np.abs(elevations - row["front_tilt_deg"])))
            j = int(np.argmin(np.abs(speeds - row["airspeed_mps"])))
            values[i, j] = float(row[key])
        return values

    with plt.rc_context(_style()):
        fig = plt.figure(figsize=(15, 11), constrained_layout=True)
        grid_spec = fig.add_gridspec(2, 4, height_ratios=[1.35, 1.0])
        main = fig.add_subplot(grid_spec[0, :])
        small = [fig.add_subplot(grid_spec[1, k], sharey=main) for k in range(4)]
        counts = ", ".join(f"≥ {a:g} m/s: {sum(row['tolerated_gust_mps'] >= a for row in rows)}" for a in HEADLINE_MPS)
        for axis, key, title in [(main, "tolerated_gust_mps",
                                  "Largest gust tolerated in every direction and duration   ·   "
                                  f"{len(rows)} usable cells; cells tolerating {counts}")] + [
                (axis, f"{direction}_tolerated_mps", direction.capitalize() + " gusts")
                for axis, direction in zip(small, DIRECTIONS)]:
            _axes_style(axis)
            mesh = axis.pcolormesh(edges_v, edges_e, grid(key), cmap=cmap, norm=norm, shading="flat",
                                   edgecolor="white", linewidth=0.4)
            draw_corridor(axis, boundaries, "usable", color=INK_SECONDARY, linewidth=1.0, zorder=4)
            axis.set_title(title, loc="left", fontsize=11 if axis is main else 9.5)
            axis.set_xlim(edges_v[0], edges_v[-1])
            axis.set_xlabel("True airspeed (m/s)")
        main.set_ylabel("Front rotor elevation (deg)")
        small[0].set_ylabel("Front rotor elevation (deg)")
        colorbar = fig.colorbar(mesh, ax=main, fraction=0.03, pad=0.01, ticks=np.arange(0, MAX_AMPLITUDE_MPS + 0.5, 1))
        colorbar.ax.set_yticklabels([f"{t:g}" for t in np.arange(0, MAX_AMPLITUDE_MPS, 1)]
                                    + [f"≥{MAX_AMPLITUDE_MPS:g}"])
        colorbar.set_label("Largest tolerated gust peak (m/s)", color=INK_SECONDARY)
        colorbar.outline.set_visible(False)
        durations = ", ".join(f"{d:g}" for d in DURATIONS_S)
        fig.suptitle(f"Dynamic corridor · case 3 · 1-cos gusts at every usable cell (durations {durations} s; "
                     f"pass = pitch ≤ {criteria.PITCH_LIMIT_DEG:g}°, no stall longer than "
                     f"{criteria.STALL_DWELL_S:g} s, height within {criteria.HEIGHT_LIMIT_M:g} m, "
                     f"recovered in {RECOVERY_S:g} s)", x=0.01, ha="left", fontsize=11.5, color=INK)
        save_figure(fig, folder / "gust_corridor.png")
        plt.close(fig)


def plot_pitch_rate(folder, runs, speeds, elevations):
    """Peak pitch rate per cell in the MAX_AMPLITUDE_MPS gusts: worst overall and per direction."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap
    from matplotlib.lines import Line2D

    from scripts.corridor_plots import INK, INK_SECONDARY, SEQUENTIAL, _style
    from scripts.study_plots import _axes_style, draw_corridor, save_figure

    peaks = pitch_rate_peaks(runs)
    if not peaks:
        return
    boundaries = static_boundaries()
    step_v, step_e = speeds[1] - speeds[0], elevations[1] - elevations[0]
    edges_v = np.append(speeds - step_v / 2, speeds[-1] + step_v / 2)
    edges_e = np.append(elevations - step_e / 2, elevations[-1] + step_e / 2)
    held = [entry["max_pitch_rate_deg_s"] for entry in peaks["all"].values() if entry["passed"]]
    top = 5.0 * np.ceil(np.percentile(held, 95) / 5.0) if held else 30.0   # brighter cells beyond: "over" colour
    bounds = np.linspace(0.0, top, 11)
    cmap = LinearSegmentedColormap.from_list("pitch_rate", SEQUENTIAL, N=len(bounds) - 1).with_extremes(over=INK)
    norm = BoundaryNorm(bounds, cmap.N)   # values above the top bound take the "over" colour

    def grid(group):
        values = np.full((len(elevations), len(speeds)), np.nan)
        failed = []
        for (speed, elevation), entry in peaks.get(group, {}).items():
            i = int(np.argmin(np.abs(elevations - elevation)))
            j = int(np.argmin(np.abs(speeds - speed)))
            values[i, j] = entry["max_pitch_rate_deg_s"]
            if not entry["passed"]:
                failed.append((speed, elevation))
        return values, failed

    with plt.rc_context(_style()):
        fig = plt.figure(figsize=(15, 11), constrained_layout=True)
        grid_spec = fig.add_gridspec(2, 4, height_ratios=[1.35, 1.0])
        main = fig.add_subplot(grid_spec[0, :])
        small = [fig.add_subplot(grid_spec[1, k], sharey=main) for k in range(4)]
        median = float(np.median(held)) if held else np.nan
        for axis, group, title in [(main, "all", f"Largest pitch rate in any {MAX_AMPLITUDE_MPS:g} m/s gust "
                                                  f"(every direction and duration)   ·   median over the cells "
                                                  f"that pass: {median:.1f} deg/s")] + [
                (axis, direction, direction.capitalize() + " gusts") for axis, direction in zip(small, DIRECTIONS)]:
            _axes_style(axis)
            values, failed = grid(group)
            mesh = axis.pcolormesh(edges_v, edges_e, values, cmap=cmap, norm=norm, shading="flat",
                                   edgecolor="white", linewidth=0.4)
            if failed:
                axis.scatter(*zip(*failed), s=70 if axis is main else 22, facecolors="none", edgecolors="#d03b3b",
                             linewidths=1.2, zorder=5)
            draw_corridor(axis, boundaries, "usable", color=INK_SECONDARY, linewidth=1.0, zorder=4)
            axis.set_title(title, loc="left", fontsize=11 if axis is main else 9.5)
            axis.set_xlim(edges_v[0], edges_v[-1])
            axis.set_xlabel("True airspeed (m/s)")
        main.set_ylabel("Front rotor elevation (deg)")
        small[0].set_ylabel("Front rotor elevation (deg)")
        colorbar = fig.colorbar(mesh, ax=main, fraction=0.03, pad=0.01, extend="max")
        colorbar.set_label("Peak pitch rate |q| (deg/s)", color=INK_SECONDARY)
        colorbar.outline.set_visible(False)
        main.legend([Line2D([], [], marker="o", linestyle="none", markerfacecolor="none", markeredgecolor="#d03b3b",
                            markersize=9)],
                    [f"A {MAX_AMPLITUDE_MPS:g} m/s gust breaks a pass limit here"], loc="lower right", frameon=False,
                    fontsize=9)
        durations = ", ".join(f"{d:g}" for d in DURATIONS_S)
        fig.suptitle(f"Dynamic corridor · case 3 · body pitch rate in {MAX_AMPLITUDE_MPS:g} m/s 1-cos gusts "
                     f"(durations {durations} s) while holding each usable cell. Roll and yaw rates are zero by "
                     "construction: the model is longitudinal.", x=0.01, ha="left", fontsize=11.5, color=INK)
        save_figure(fig, folder / "gust_pitch_rate.png")
        plt.close(fig)


# ---------------------------------------------------------------------------
# Console
# ---------------------------------------------------------------------------

def print_results(summary, rows, folder):
    head = summary["headline"]
    width = 100
    print()
    print("=" * width)
    print(" DYNAMIC CORRIDOR CASE 3 · gust-tolerant corridor (1-cos gusts while holding each usable cell)")
    print("=" * width)
    print(f" Usable cells: {head['cells']}; tolerating every 2 m/s gust: {head['cells_tolerating_2_mps']}, "
          f"3.5 m/s: {head['cells_tolerating_3.5_mps']}, 5 m/s: {head['cells_tolerating_5_mps']}; "
          f"median {head.get('median_tolerated_mps', np.nan):g} m/s ({head['flown_runs']} runs flown, "
          f"{head.get('failed_runs', '?')} failed)")
    print(f" What limits the cells that fail: "
          + ", ".join(f"{reason} {count}" for reason, count in head["limiting_reasons"].items()))
    rate = head.get("pitch_rate_at_max_gust_deg_s")
    if rate:
        print(f" Peak pitch rate in the {rate['amplitude_mps']:g} m/s gusts, over the {rate['cells_passing']} cells that "
              f"pass them: median {rate['median']:.1f} deg/s, 95th percentile {rate['p95']:.1f}, largest "
              f"{rate['max']:.1f} (roll and yaw rates are zero in this longitudinal model)")
    print("-" * width)
    speeds = sorted({row["airspeed_mps"] for row in rows})
    shown = [s for s in speeds if s % 10 == 0]
    print(f" {'Rotor (deg)':<13}" + "".join(f"{f'{s:g} m/s':>10}" for s in shown) + "   (largest tolerated gust, m/s)")
    by_cell = {(row["airspeed_mps"], row["front_tilt_deg"]): row for row in rows}
    for elevation in sorted({row["front_tilt_deg"] for row in rows}, reverse=True):
        if elevation % 15:
            continue
        cells = []
        for speed in shown:
            row = by_cell.get((speed, elevation))
            cells.append("-" if row is None else f"{row['tolerated_gust_mps']:g}")
        print(f" {elevation:>8.0f}     " + "".join(f"{cell:>10}" for cell in cells))
    print("=" * width)
    print(f" Files: {folder}")


def _read_rows(path):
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
    parser = argparse.ArgumentParser(description="Gust-tolerant corridor (dynamic corridor case 3).")
    parser.add_argument("--quick", action="store_true", help="4 m/s x 10 deg grid")
    parser.add_argument("--show", action="store_true", help="only print the last saved results")
    parser.add_argument("--no-open", action="store_true", help="do not open the figure")
    parser.add_argument("--workers", type=int, default=None, help="parallel processes (default: CPU cores - 1)")
    args = parser.parse_args()
    folder = FOLDER / "quick" if args.quick else FOLDER
    if args.show:
        path = folder / "gust_corridor.json"
        if not path.exists():
            print("No saved results. Run without --show first.")
            return
        summary, rows = json.loads(path.read_text(encoding="utf-8")), _read_rows(folder / "gust_cells.csv")
    else:
        summary, rows, folder = run(args.quick, args.workers)
    print_results(summary, rows, folder)
    for name in ("gust_corridor.png", "gust_pitch_rate.png"):
        figure = folder / name
        if not args.no_open and figure.exists():
            os.startfile(figure) if hasattr(os, "startfile") else webbrowser.open(figure.as_uri())


if __name__ == "__main__":
    main()
