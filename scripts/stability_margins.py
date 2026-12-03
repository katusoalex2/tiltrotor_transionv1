"""Dynamic corridor, case 5: closed-loop poles and stability margins at every usable trim point.

Usage (from the project folder):

    python scripts/stability_margins.py            2 m/s x 5 deg grid (a few minutes)
    python scripts/stability_margins.py --quick    4 m/s x 10 deg grid
    python scripts/stability_margins.py --show     print the last saved results and redraw the figure
    python scripts/stability_margins.py --no-open  do not open the figures

At every usable cell of the static corridor the scheduled PID + allocation
controller (src/control/scheduled_pid.py) holds the cell: airspeed, height and
front-rotor elevation fixed. The closed loop is flown for 15 s to settle onto its
exact equilibrium (the trim schedule meets the trim tolerance, not zero) and is
then linearised - the plant with its actuators exactly (CasADi), the controller
by finite differences (src/control/linear_analysis.py). Per cell:

    closed loop   eigenvalues: stable or not, smallest damping ratio, slowest pole
    open loop     the airframe with actuators and no controller: unstable modes
    margins       loop-at-a-time gain margin, phase margin and vector margin at each
                  actuator input (front rotors, rear rotors, V-tail), the others closed;
                  a negative gain margin is a lower margin (the gain may only fall by that
                  much), as with an unstable airframe in hover

The stability corridor is the set of cells that are stable with gain margin
>= 6 dB and phase margin >= 45 deg in every actuator loop (the usual flight
control requirement). A loop whose actuator does nothing at that cell (V-tail
in hover, rear rotors stopped in cruise) has no crossover and does not count.

Outputs in figures/transition_study/dynamic/stability/ (quick/ for --quick):
    stability_margins.png    damping, phase margin, gain margin and the stability corridor
    stability_margins.csv    per cell: poles summary and every loop's margins
    stability_margins.json   settings and headline numbers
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

from scripts import transition_study as study
from scripts.dynamic_transitions import closed_loop_setup, static_boundaries, trim_state
from src.control.linear_analysis import (
    closed_loop_matrix, controller_linearization, damping_and_frequency, loop_margins,
)
from src.simulation.longitudinal import air_data
from src.simulation.runner import simulate
from src.wind import CalmAir

FOLDER = study.OUTPUT / "dynamic" / "stability"
SETTLE_S = 15.0
HEIGHT_M = 100.0
GM_REQUIRED_DB, PM_REQUIRED_DEG = 6.0, 45.0
GM_COLOUR_TOP_DB = 20.0            # gain margins above this share the darkest colour in the figure
CHANNELS = ("front", "rear", "vtail")
DYNAMIC_STATES = slice(1, None)    # all but the north position (a pure integrator nothing feeds back)

_SETUP = {}


def _setup():
    if not _SETUP:
        _SETUP.update(closed_loop_setup())
    return _SETUP


def hold_reference(speed, elevation, height=HEIGHT_M):
    tilt = float(np.deg2rad(90.0 - elevation))
    return {"speed_mps": float(speed), "acceleration_mps2": 0.0, "height_m": height, "tilt_rad": tilt}


def analyse_cell(speed, elevation):
    """Settle, linearise and measure one cell (runs in a worker process)."""
    setup = _setup()
    plant, controller = setup["plant"], setup["controller"]
    reference = hold_reference(speed, elevation)
    log = simulate(plant, controller, lambda t, m: reference, CalmAir(), trim_state(setup["tables"], speed, elevation),
                   duration_s=SETTLE_S, record_every=50)
    row = {"airspeed_mps": float(speed), "front_tilt_deg": float(elevation), "settle_status": log["status"]}
    x, z, command = log["final_state"], log["final_integrators"], log["final_command"]
    drift = np.asarray(plant.rhs(x, command, np.zeros(2))).ravel()[2:6]
    row["settled"] = bool(log["status"] == "completed" and np.all(np.abs(drift) < 1e-3)
                          and abs(x[1] - HEIGHT_M) < 0.05 and abs(np.hypot(x[2], x[3]) - speed) < 0.05)
    row["settle_drift"] = float(np.max(np.abs(drift)))
    # An equilibrium with an actuator or the pitch command at its limit freezes integrators
    # (anti-windup): their poles sit at zero and the linearisation holds only on that side.
    _, _, info = controller.law(air_data(x, np.zeros(2)), reference, z)
    row["saturated_at_trim"] = bool(info["saturated"])
    row["pitch_limited_at_trim"] = bool(info["pitch_limited"])
    ap, bp, _ = plant.linearize(x, command)
    d, c, b, a = controller_linearization(controller, x, z, reference)
    keep = DYNAMIC_STATES
    ap_k, bp_k = ap[keep, keep], bp[keep, :3]
    d_k, b_k = d[:, keep], b[:, keep]
    closed = closed_loop_matrix(ap_k, bp_k, d_k, c, b_k, a)
    poles = np.linalg.eigvals(closed)
    damping, frequency = damping_and_frequency(poles)
    oscillatory = np.abs(poles.imag) > 1e-6
    row |= {
        "stable": bool(np.max(poles.real) < -1e-6),
        "max_real_part": float(np.max(poles.real)),
        "min_damping": float(np.min(damping[oscillatory])) if oscillatory.any() else 1.0,
        "min_damping_freq_rad_s": float(frequency[oscillatory][np.argmin(damping[oscillatory])])
        if oscillatory.any() else np.nan,
        "slowest_pole": float(np.max(poles.real[poles.real < 0])) if np.any(poles.real < 0) else np.nan,
    }
    open_poles = np.linalg.eigvals(ap_k)
    row["open_loop_unstable_modes"] = int(np.sum(open_poles.real > 1e-6))
    row["open_loop_max_real_part"] = float(np.max(open_poles.real))
    margins = loop_margins(ap_k, bp_k, d_k, c, b_k, a)
    for name, result in zip(CHANNELS, margins):
        for key, value in result.items():
            row[f"{name}_{key}"] = value
    active = [result for result in margins if result["active"]]
    row["worst_gain_margin_db"] = float(min((abs(r["gain_margin_db"]) for r in active), default=np.inf))
    row["worst_phase_margin_deg"] = float(min((r["phase_margin_deg"] for r in active), default=np.inf))
    row["worst_vector_margin"] = float(min((r["vector_margin"] for r in active), default=np.inf))
    row["meets_requirements"] = bool(row["stable"] and row["worst_gain_margin_db"] >= GM_REQUIRED_DB
                                     and row["worst_phase_margin_deg"] >= PM_REQUIRED_DEG)
    return row


def usable_cells(speeds, elevations):
    from src.control.trim_schedule import TrimSchedule

    schedule = TrimSchedule()
    return [(float(v), float(e)) for e in elevations for v in speeds if schedule.is_usable(v, e)]


def run(quick, workers):
    speeds = np.arange(0.0, 50.01, 4.0 if quick else 2.0)
    elevations = np.arange(0.0, 90.01, 10.0 if quick else 5.0)
    cells = usable_cells(speeds, elevations)
    pool = study.worker_count(workers, len(cells))
    print(f"Stability margins at {len(cells)} usable cells on {pool} worker(s)...", flush=True)
    started = time.perf_counter()
    rows = study.run_tasks(analyse_cell, cells, pool,
                           on_done=study._progress_printer(True, len(cells), "cells", every=max(1, len(cells) // 5)))
    print(f"Finished in {(time.perf_counter() - started) / 60:.1f} min.", flush=True)
    folder = FOLDER / "quick" if quick else FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    study.write_csv(folder / "stability_margins.csv", rows)
    stable = [r for r in rows if r["stable"]]
    summary = {
        "requirements": {"gain_margin_db": GM_REQUIRED_DB, "phase_margin_deg": PM_REQUIRED_DEG},
        "settle_s": SETTLE_S, "speeds_mps": list(map(float, speeds)), "elevations_deg": list(map(float, elevations)),
        "controller": "scheduled PID + allocation (src/control/scheduled_pid.py)",
        "headline": {
            "cells": len(rows), "stable": len(stable),
            "meet_requirements": sum(r["meets_requirements"] for r in rows),
            "not_settled": sum(not r["settled"] for r in rows),
            "held_at_a_limit": [(r["airspeed_mps"], r["front_tilt_deg"]) for r in rows
                                if r["saturated_at_trim"] or r["pitch_limited_at_trim"]],
            "open_loop_unstable_cells": sum(r["open_loop_unstable_modes"] > 0 for r in rows),
            # Margins and damping of an unstable closed loop mean nothing: these are over the stable cells.
            "worst_phase_margin_deg": min((r["worst_phase_margin_deg"] for r in stable), default=np.nan),
            "worst_gain_margin_db": min((r["worst_gain_margin_db"] for r in stable), default=np.nan),
            "lowest_damping": min((r["min_damping"] for r in stable), default=np.nan),
        },
    }
    with (folder / "stability_margins.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=1, default=float)
    plot(folder, rows, speeds, elevations)
    return summary, rows, folder


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

def plot(folder, rows, speeds, elevations):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    from scripts.corridor_plots import INK, INK_SECONDARY, _style
    from scripts.study_plots import _axes_style, draw_corridor, save_figure

    boundaries = static_boundaries()
    step_v, step_e = speeds[1] - speeds[0], elevations[1] - elevations[0]
    edges_v = np.append(speeds - step_v / 2, speeds[-1] + step_v / 2)
    edges_e = np.append(elevations - step_e / 2, elevations[-1] + step_e / 2)

    def grid(key, transform=float):
        values = np.full((len(elevations), len(speeds)), np.nan)
        for row in rows:
            i = int(np.argmin(np.abs(elevations - row["front_tilt_deg"])))
            j = int(np.argmin(np.abs(speeds - row["airspeed_mps"])))
            values[i, j] = transform(row[key])
        return values

    blues = LinearSegmentedColormap.from_list("seq", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    # (title, values, colour range, colour-bar extension, requirement lines on the colour bar). Margins
    # above the top of the range (inactive loops have infinite margins) take the darkest colour.
    panels = [
        ("Smallest closed-loop damping ratio", grid("min_damping"), (0.0, 1.0), "neither", []),
        ("Worst phase margin over the actuator loops (deg)", grid("worst_phase_margin_deg"), (0.0, 90.0), "max",
         [PM_REQUIRED_DEG]),
        ("Worst gain margin over the actuator loops (dB)", grid("worst_gain_margin_db"), (0.0, GM_COLOUR_TOP_DB),
         "max", [GM_REQUIRED_DB]),
    ]
    category = np.full((len(elevations), len(speeds)), np.nan)
    for row in rows:
        i = int(np.argmin(np.abs(elevations - row["front_tilt_deg"])))
        j = int(np.argmin(np.abs(speeds - row["airspeed_mps"])))
        category[i, j] = 1 if row["meets_requirements"] else (2 if row["stable"] else 3)
    status_colors = ["#0aac23", "#fbb315", "#dc3c3d"]   # status palette: good / warning / critical
    held = [(row["airspeed_mps"], row["front_tilt_deg"]) for row in rows
            if row["saturated_at_trim"] or row["pitch_limited_at_trim"]]

    with plt.rc_context(_style()):
        fig, axes = plt.subplots(2, 2, figsize=(15, 11.5), sharex=True, sharey=True, constrained_layout=True)
        for axis, (title, values, (low, high), extend, requirements) in zip(axes.ravel(), panels):
            _axes_style(axis)
            # pcolormesh masks inf like NaN; an infinite margin (no crossover) is drawn as "above the range".
            values = np.where(np.isposinf(values), high + 1.0, values)
            mesh = axis.pcolormesh(edges_v, edges_e, values, cmap=blues, vmin=low, vmax=high, shading="flat",
                                   edgecolor="white", linewidth=0.4)
            draw_corridor(axis, boundaries, "usable", color=INK_SECONDARY, linewidth=1.0, zorder=4)
            axis.set_title(title, loc="left", fontsize=10.5)
            colorbar = fig.colorbar(mesh, ax=axis, shrink=0.85, pad=0.01, extend=extend)
            colorbar.outline.set_visible(False)
            for requirement in requirements:   # the requirement, marked on the colour bar
                colorbar.ax.axhline(requirement, color=INK, linewidth=1.4)
        axis = axes[1, 1]
        _axes_style(axis)
        axis.pcolormesh(edges_v, edges_e, category, cmap=ListedColormap(status_colors),
                        norm=BoundaryNorm([0.5, 1.5, 2.5, 3.5], 3), shading="flat", edgecolor="white", linewidth=0.4)
        draw_corridor(axis, boundaries, "usable", color=INK, linewidth=1.2, zorder=4)
        counts = [int(np.sum(category == value)) for value in (1, 2, 3)]
        handles = [Patch(facecolor=color, edgecolor="white") for color in status_colors]
        labels = [f"Pass ({counts[0]})", f"Stable, low margins ({counts[1]})", f"Unstable ({counts[2]})"]
        if held:   # the linearisation holds only on one side of the limit there
            axis.scatter(*zip(*held), s=90, facecolor="none", edgecolor=INK, linewidth=1.4, zorder=5)
            handles.append(Line2D([], [], marker="o", linestyle="none", markersize=9, markerfacecolor="none",
                                  markeredgecolor=INK, markeredgewidth=1.4))
            labels.append(f"Held at a limit ({len(held)}): integrators\nfrozen, so a pole sits at zero")
        axis.legend(handles, labels, loc="lower left", fontsize=8.5, frameon=True, framealpha=0.95,
                    edgecolor="#e7e7e7")
        axis.set_title(f"Stability corridor: pass = stable with ≥ {GM_REQUIRED_DB:g} dB and ≥ {PM_REQUIRED_DEG:g}° "
                       "in every actuator loop", loc="left", fontsize=10.5)
        for axis in axes[-1]:
            axis.set_xlabel("True airspeed (m/s)")
        for axis in axes[:, 0]:
            axis.set_ylabel("Front rotor elevation (deg)")
        for axis in axes.ravel():
            axis.set_xlim(edges_v[0], edges_v[-1])
        fig.suptitle("Dynamic corridor · case 5 · linearised closed loop at every usable trim point "
                     "(scheduled PID + allocation holding the cell)", x=0.01, ha="left", fontsize=12, color=INK)
        save_figure(fig, folder / "stability_margins.png")
        plt.close(fig)


# ---------------------------------------------------------------------------
# Console
# ---------------------------------------------------------------------------

def _number(row, key, fmt):
    value = float(row[key])
    return "  inf" if np.isinf(value) else ("    -" if np.isnan(value) else fmt.format(value))


def print_results(summary, rows, folder):
    head = summary["headline"]
    width = 112
    print()
    print("=" * width)
    print(" DYNAMIC CORRIDOR CASE 5 · closed-loop stability at every usable trim point (loop-at-a-time margins)")
    print("=" * width)
    print(f" Cells: {head['cells']}, stable: {head['stable']}, meeting {GM_REQUIRED_DB:g} dB / {PM_REQUIRED_DEG:g} deg: "
          f"{head['meet_requirements']}, not settled: {head['not_settled']}, open-loop unstable airframe at "
          f"{head['open_loop_unstable_cells']} cells")
    print(f" Over the stable cells: worst phase margin {head['worst_phase_margin_deg']:.1f} deg, worst gain margin "
          f"{head['worst_gain_margin_db']:.1f} dB, lowest damping ratio {head['lowest_damping']:.2f}")
    held = head.get("held_at_a_limit", [])
    if held:
        print(f" Equilibrium with an actuator or the pitch command at its limit (integrators frozen, zero poles): "
              + ", ".join(f"{v:g} m/s {e:g} deg" for v, e in held))
    print("-" * width)
    print(f" {'Speed':>6}{'Rotor':>7}{'Stable':>8}{'Damping':>9}{'Front PM':>10}{'Front GM':>10}{'Rear PM':>9}"
          f"{'Rear GM':>9}{'Tail PM':>9}{'Tail GM':>9}{'Open-loop':>11}")
    print(f" {'m/s':>6}{'deg':>7}{'':>8}{'min':>9}{'deg':>10}{'dB':>10}{'deg':>9}{'dB':>9}{'deg':>9}{'dB':>9}"
          f"{'unstable':>11}")
    print("-" * width)
    for row in rows:
        if row["front_tilt_deg"] % 30 or row["airspeed_mps"] % 10:
            continue
        print(f" {row['airspeed_mps']:>6.0f}{row['front_tilt_deg']:>7.0f}{'yes' if row['stable'] else 'NO':>8}"
              f"{row['min_damping']:>9.2f}"
              + "".join(f"{_number(row, f'{ch}_phase_margin_deg', '{:5.0f}'):>9}"
                        f"{_number(row, f'{ch}_gain_margin_db', '{:5.1f}'):>9}" for ch in CHANNELS)
              + f"{row['open_loop_unstable_modes']:>11}")
    print("=" * width)
    print(f" Files: {folder}")


def _read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for key, value in row.items():
            if value in ("True", "False"):
                row[key] = value == "True"
                continue
            try:
                row[key] = float(value)
            except ValueError:
                pass
    return rows


def main():
    parser = argparse.ArgumentParser(description="Closed-loop stability margins over the corridor (case 5).")
    parser.add_argument("--quick", action="store_true", help="4 m/s x 10 deg grid")
    parser.add_argument("--show", action="store_true", help="print the last saved results and redraw the figure")
    parser.add_argument("--no-open", action="store_true", help="do not open the figure")
    parser.add_argument("--workers", type=int, default=None, help="parallel processes (default: CPU cores - 1)")
    args = parser.parse_args()
    folder = FOLDER / "quick" if args.quick else FOLDER
    if args.show:
        path = folder / "stability_margins.json"
        if not path.exists():
            print("No saved results. Run without --show first.")
            return
        summary, rows = json.loads(path.read_text(encoding="utf-8")), _read_rows(folder / "stability_margins.csv")
        plot(folder, rows, np.array(summary["speeds_mps"]), np.array(summary["elevations_deg"]))
    else:
        summary, rows, folder = run(args.quick, args.workers)
    print_results(summary, rows, folder)
    figure = folder / "stability_margins.png"
    if not args.no_open and figure.exists():
        os.startfile(figure) if hasattr(os, "startfile") else webbrowser.open(figure.as_uri())


if __name__ == "__main__":
    main()
