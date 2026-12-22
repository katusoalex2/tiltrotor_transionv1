"""Dynamic corridor, cases 1 and 2: closed-loop transitions hover -> cruise and cruise -> hover.

Usage (from the project folder):

    python scripts/dynamic_transitions.py              forward and back at 20, 25 and 35 m/s (about 1 minute)
    python scripts/dynamic_transitions.py --show       only print the last saved results
    python scripts/dynamic_transitions.py --no-open    do not open the figures

Each run flies the longitudinal model (actuator lags and rate limits, tail pitch
damping) with the scheduled PID + allocation controller (src/control/scheduled_pid.py)
at constant altitude in calm air:

    Case 1  hover -> cruise: start in hover trim, speed up along the forward path and
            finish at the cruise speed with the rotors at 0 deg.
    Case 2  cruise -> hover: start in cruise trim with the rotors at 0 deg, slow down
            along the back path and finish in hover at 90 deg.

The front-rotor elevation follows the measured airspeed along a path through the
usable corridor (src/control/transition_schedule.py, CorridorPath): a fixed fraction
of the way across the band (forward 0.3, back 0.5), smoothed over elevation, kept 10 %
of the band width from either edge and never steeper than 40 deg per m/s. When the
path would reach 0 deg above the cruise speed it is capped 0.3 m/s below it, so the
rotors are forward before the aircraft reaches cruise (forward) and stay forward until
it slows (back). The command never reverses the transition and moves at most at half
the tilt rate. The speed reference runs from start to end speed in one profile and
never asks for more than half the case 6 acceleration capability, half the tilt rate
or 1 m/s^3 of jerk. Run scripts/acceleration_capability.py first; without its map only
the tilt-rate and nominal limits apply.

A run passes when it reaches the end state (mean of the last 5 s within 1 m/s and 2 deg)
and stays within the limits of scripts/pass_criteria.py: pitch within +/-25 deg, height
within 3 m, and no wing stall (angle of attack above the stall angle for more than
0.5 s at or above the stall-check speed). A run that loses control (pitch beyond
60 deg or height error beyond 20 m) is stopped there.

Outputs in results/closed_loop/:
    transitions_corridor.png   every run drawn over the static corridor
    transitions_forward.png    time histories of the case 1 runs
    transitions_back.png       time histories of the case 2 runs
    transitions_rates.png      pitch rate and pitch acceleration of every run (roll and yaw rates are zero
                               by construction in this longitudinal, symmetric-flight model)
    transitions.csv            one row per run: completion, duration, peak values and margins
    transitions.json           settings and the same summary
    runs/<run>.csv             time history of each run (10 Hz)
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from scripts import pass_criteria as criteria
from scripts import transition_study as study
from scripts.corridor_plots import inside_corridor
from src.control.scheduled_pid import PIDGains, ScheduledPIDController, ScheduleTables
from src.control.transition_schedule import AccelerationCapability, CorridorPath, TiltCommand, plan_speed_profile
from src.simulation.longitudinal import ActuatorLimits, LongitudinalPlant
from src.simulation.runner import simulate
from src.wind import CalmAir

OUTPUT = study.RESULTS / "closed_loop"
HEIGHT_M = 100.0
TARGETS_MPS = (20.0, 25.0, 35.0)
FORWARD_FRACTION, BACK_FRACTION = 0.3, 0.5
NOMINAL_ACCEL = 1.0
TILT_COMMAND_FRACTION = 0.5   # elevation command moves at most at half the actuator rate
ENTRY_BELOW_CRUISE_MPS = 0.3  # the path reaches 0 deg at least this far below the cruise speed
SETTLE_S = 10.0
RUN_COLORS = {20.0: "#257de0", 25.0: "#f47230", 35.0: "#00b894"}   # categorical slots 1-3


# ---------------------------------------------------------------------------
# Set-up shared by the closed-loop cases
# ---------------------------------------------------------------------------

def closed_loop_setup(aircraft=None, gains=PIDGains()):
    """Plant, schedule tables, controller and limits for the configured aircraft."""
    aircraft = aircraft or study.load_aircraft_parameters()
    trim_limits = study.study_limits(aircraft)
    limits = ActuatorLimits(trim_limits.front_omega, trim_limits.rear_omega, aircraft.vtail_max_deflection_rad)
    plant = LongitudinalPlant(aircraft, limits, low_speed_full_load_mps=study.LOW_SPEED_FULL_LOAD)
    tables = ScheduleTables(aircraft, low_speed_full_load_mps=study.LOW_SPEED_FULL_LOAD)
    controller = ScheduledPIDController(tables, limits.lower(), limits.upper(), gains)
    return {"aircraft": aircraft, "trim_limits": trim_limits, "limits": limits, "plant": plant,
            "tables": tables, "controller": controller}


def static_boundaries():
    summary = json.loads((study.OUTPUT / "summary.json").read_text(encoding="utf-8"))
    return summary["boundaries"]


def capability_map():
    current_signature = study.aircraft_signature(study.load_aircraft_parameters())
    for folder in (study.RESULTS / "acceleration", study.RESULTS / "acceleration" / "quick"):
        path = folder / "acceleration_capability.csv"
        if path.exists():
            summary_path = folder / "acceleration_capability.json"
            if not summary_path.exists():
                continue
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            if summary.get("aircraft_signature") == current_signature:
                return AccelerationCapability(path), path
            print(f"Ignoring stale acceleration map: {path}")
    return None, None


def trim_state(tables, speed, elevation, height=HEIGHT_M):
    trim, _, _, _ = tables.lookup(speed, elevation)
    return np.array([0.0, height, speed, 0.0, trim[0], 0.0, trim[1], trim[2], trim[3],
                     np.deg2rad(90.0 - elevation)])


def transition_reference(path, profile, direction, start_elevation, tilt_rate_deg_s, height_m=HEIGHT_M):
    """Reference for a transition: the speed profile, constant height, and the elevation along the
    path at the measured airspeed (never reversing, at most half the tilt rate)."""
    tilt = TiltCommand(path, direction, start_elevation, TILT_COMMAND_FRACTION * tilt_rate_deg_s)

    def reference(t, m):
        speed, accel = profile.at(t)
        elevation = tilt(t, m["forward_airspeed_mps"])
        return {"speed_mps": speed, "acceleration_mps2": accel, "height_m": height_m,
                "tilt_rad": float(np.deg2rad(90.0 - elevation))}

    return reference


def transition_plan(boundaries, capability, direction, cruise_mps, tilt_rate_deg_s):
    """Path and speed profile of one transition.

    The path reaches 0 deg at most ENTRY_BELOW_CRUISE_MPS below the cruise speed, so a
    forward run has the rotors forward before it reaches cruise (the elevation follows
    the measured speed, which lags the reference) and a back run keeps them forward
    until it has started to slow down. The speed profile runs from the start speed to
    the end speed in one piece, with no overshoot.
    """
    fraction = FORWARD_FRACTION if direction == "forward" else BACK_FRACTION
    path = CorridorPath(boundaries, fraction, speed_cap_mps=cruise_mps - ENTRY_BELOW_CRUISE_MPS)
    rules = dict(nominal_mps2=NOMINAL_ACCEL, capability=capability, tilt_rate_deg_s=tilt_rate_deg_s)
    start, end = (0.0, cruise_mps) if direction == "forward" else (cruise_mps, 0.0)
    return path, plan_speed_profile(path, start_mps=start, end_mps=end, **rules)


# ---------------------------------------------------------------------------
# Runs and their evaluation
# ---------------------------------------------------------------------------

def transition_run(setup, boundaries, capability, direction, cruise_mps, wind=None):
    aircraft, tables = setup["aircraft"], setup["tables"]
    tilt_rate = float(np.rad2deg(aircraft.max_tilt_rate))
    path, profile = transition_plan(boundaries, capability, direction, cruise_mps, tilt_rate)
    start, start_elevation = (0.0, 90.0) if direction == "forward" else (cruise_mps, 0.0)
    x0 = trim_state(tables, start, start_elevation)
    reference = transition_reference(path, profile, direction, start_elevation, tilt_rate)

    log = simulate(setup["plant"], setup["controller"], reference, wind or CalmAir(), x0,
                   duration_s=profile.duration_s + SETTLE_S, stop=criteria.lost_control_stop(HEIGHT_M))
    return {"name": f"{direction}_{cruise_mps:g}", "direction": direction, "cruise_mps": cruise_mps,
            "path_fraction": path.fraction, "profile": profile, "log": log, "path": path}


def moving_average(values, samples):
    """Centred moving average over ``samples`` points.

    The window never exceeds the series (a run stopped early can be shorter than the window),
    and near the ends each point is the mean of the samples inside its window, not pulled to 0.
    """
    values = np.asarray(values, dtype=float)
    window = np.ones(max(1, min(int(samples), len(values))))
    return np.convolve(values, window, mode="same") / np.convolve(np.ones(len(values)), window, mode="same")


def pitch_rate_and_acceleration(log):
    """Pitch rate (deg/s) and pitch acceleration (deg/s^2, its time derivative) along a run.

    These are the only body rates of the longitudinal model: in symmetric flight the roll
    and yaw rates are zero by construction.
    """
    rate = np.rad2deg(np.asarray(log["pitch_rate_rad_s"], dtype=float))
    time = np.asarray(log["time_s"], dtype=float)
    accel = np.gradient(rate, time) if len(rate) > 1 else np.zeros_like(rate)
    return rate, accel


def evaluate(run, setup, boundaries):
    """Completion, timing, peak excursions and margins of one run.

    The time inside the usable and trimmable corridors is measured against their outlines
    in ``boundaries`` (static summary.json), at the boundary resolution.
    """
    log, limits, aircraft = run["log"], setup["limits"], setup["aircraft"]
    forward = run["direction"] == "forward"
    end_speed, end_elevation = (run["cruise_mps"], 0.0) if forward else (0.0, 90.0)
    speed, elevation = log["airspeed_mps"], log["elevation_deg"]
    # Completion uses averaged airspeed (signed forward airspeed), so turbulence does not decide it:
    # a 1 s moving average for the time the end state is reached, the last 5 s for the final check.
    forward_speed = log["forward_airspeed_mps"]
    smoothed = moving_average(forward_speed, round(1.0 / max(log["time_s"][1] - log["time_s"][0], 1e-6)))
    reached = (np.abs(smoothed - end_speed) < 1.0) & (np.abs(elevation - end_elevation) < 2.0)
    done_index = int(np.argmax(reached)) if reached.any() else None
    final = log["time_s"] >= log["time_s"][-1] - 5.0
    settled = (abs(float(np.mean(forward_speed[final])) - end_speed) < 1.0
               and abs(float(np.mean(elevation[final])) - end_elevation) < 2.0)
    stall = criteria.stall_summary(log, aircraft)
    usable = inside_corridor(boundaries, "usable", speed, elevation)
    trimmable = inside_corridor(boundaries, "physical", speed, elevation)
    height_error = log["height_m"] - HEIGHT_M
    pitch_rate, pitch_accel = pitch_rate_and_acceleration(log)
    row = {
        "run": run["name"], "case": 1 if forward else 2, "direction": run["direction"],
        "cruise_mps": run["cruise_mps"], "path_fraction": run["path_fraction"], "status": log["status"],
        "completed": bool(log["status"] == "completed" and settled),
        "transition_time_s": float(log["time_s"][done_index]) if done_index is not None else np.nan,
        "reference_duration_s": run["profile"].duration_s,
        "max_height_error_m": float(np.max(np.abs(height_error))),
        "height_loss_m": float(-min(np.min(height_error), 0.0)),
        "max_speed_error_mps": float(np.max(np.abs(log["ref_speed_mps"] - log["forward_airspeed_mps"]))),
        "max_pitch_deg": float(np.rad2deg(np.max(log["pitch_rad"]))),
        "min_pitch_deg": float(np.rad2deg(np.min(log["pitch_rad"]))),
        "max_pitch_rate_deg_s": float(np.max(np.abs(pitch_rate))),
        "max_pitch_accel_deg_s2": float(np.max(np.abs(pitch_accel))),
        "max_alpha_deg": stall["max_alpha_deg"],
        "stall_margin_deg": stall["stall_margin_deg"],
        "stall_time_s": stall["stall_time_s"],
        "stalled": stall["stalled"],
        "lost_control": criteria.lost_control(log, HEIGHT_M),
        "max_front_rpm_fraction": float(np.max(log["front_omega"]) / limits.front_omega_max),
        "max_rear_rpm_fraction": float(np.max(log["rear_omega"]) / limits.rear_omega_max),
        "max_vtail_fraction": float(np.max(np.abs(log["vtail_rad"])) / limits.tail_max_rad),
        "saturated_fraction": float(np.mean(log["saturated"])),
        "max_tilt_rate_deg_s": float(np.max(np.abs(np.gradient(elevation, log["time_s"])))),
        "time_in_usable_fraction": float(np.mean(usable)),
        "time_in_trimmable_fraction": float(np.mean(trimmable)),
    }
    row["within_limits"] = bool(not row["lost_control"]
                                and max(row["max_pitch_deg"], -row["min_pitch_deg"]) <= criteria.PITCH_LIMIT_DEG
                                and not row["stalled"]
                                and row["max_height_error_m"] <= criteria.HEIGHT_LIMIT_M)
    row["passed"] = row["completed"] and row["within_limits"]
    return row


def save_history(path, log, every=10):
    keys = ["time_s", "airspeed_mps", "forward_airspeed_mps", "ref_speed_mps", "ref_acceleration_mps2", "height_m",
            "climb_rate_mps", "elevation_deg", "pitch_rad", "pitch_cmd_rad", "pitch_rate_rad_s", "pitch_accel_cmd",
            "alpha",
            "front_omega", "rear_omega", "vtail_rad", "front_pair_thrust_n", "rear_pair_thrust_n", "wing_lift_n",
            "accel_x_cmd", "accel_z_cmd", "saturated"]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(keys)
        for k in range(0, len(log["time_s"]), every):
            writer.writerow([f"{float(log[key][k]):.6g}" for key in keys])


def run_all():
    study.ensure_static_study()
    setup = closed_loop_setup()
    boundaries = static_boundaries()
    capability, capability_path = capability_map()
    if capability is None:
        print("No acceleration capability map: run scripts/acceleration_capability.py for the capability limit.")
    started = time.perf_counter()
    runs = []
    for direction in ("forward", "back"):
        for target in TARGETS_MPS:
            print(f"Simulating {direction} transition at {target:g} m/s...", flush=True)
            runs.append(transition_run(setup, boundaries, capability, direction, target))
    print(f"{len(runs)} closed-loop transitions in {time.perf_counter() - started:.0f} s.")
    rows = [evaluate(run, setup, boundaries) for run in runs]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "runs").mkdir(exist_ok=True)
    for run in runs:
        save_history(OUTPUT / "runs" / f"{run['name']}.csv", run["log"])
    study.write_csv(OUTPUT / "transitions.csv", rows)
    summary = {
        "aircraft_signature": study.aircraft_signature(setup["aircraft"]),
        "height_m": HEIGHT_M, "settle_s": SETTLE_S, "nominal_acceleration_mps2": NOMINAL_ACCEL,
        "path_fraction": {"forward": FORWARD_FRACTION, "back": BACK_FRACTION},
        "path_rules": {"smoothing_deg": 5.0, "edge_margin": 0.1, "max_slope_deg_per_mps": 40.0,
                       "entry_below_cruise_mps": ENTRY_BELOW_CRUISE_MPS},
        "pass_criteria": criteria.describe() | {"stall_check_speed_mps": criteria.stall_check_speed(setup["aircraft"])},
        "acceleration_rules": {"capability_fraction": 0.5, "tilt_rate_fraction": 0.5, "jerk_mps3": 1.0},
        "capability_map": str(capability_path) if capability_path else None,
        "controller": "scheduled PID + allocation (src/control/scheduled_pid.py)",
        "pass_scope": "Dynamic replay using wind-tunnel thrust and configured actuator limits.",
        "gains": study.asdict(setup["controller"].gains),
        "actuators": study.asdict(setup["plant"].actuators), "runs": rows,
    }
    with (OUTPUT / "transitions.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=1, default=float)
    plot_corridor(runs, boundaries)
    for direction in ("forward", "back"):
        plot_histories([run for run in runs if run["direction"] == direction], direction, setup)
    plot_rates(runs)
    return summary


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def plot_corridor(runs, boundaries):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    from scripts.corridor_plots import INK, INK_SECONDARY, _style
    from scripts.study_plots import BASE_FILL, DASHED, _axes_style, draw_corridor, save_figure

    with plt.rc_context(_style()):
        fig, axis = plt.subplots(figsize=(11, 7.2), constrained_layout=True)
        _axes_style(axis)
        draw_corridor(axis, boundaries, "usable", color=INK_SECONDARY, linewidth=1.2, fill=BASE_FILL, zorder=1)
        draw_corridor(axis, boundaries, "physical", color="#9c9c9c", linewidth=1.0, linestyle=DASHED, zorder=1)
        for run in runs:
            log = run["log"]
            style = "-" if run["direction"] == "forward" else DASHED
            axis.plot(log["airspeed_mps"], log["elevation_deg"], color=RUN_COLORS[run["cruise_mps"]],
                      linestyle=style, linewidth=2.0, zorder=3)
        for target, color in RUN_COLORS.items():
            axis.annotate(f"{target:g} m/s", (target, 0.0), xytext=(0, -14), textcoords="offset points",
                          ha="center", fontsize=8.5, color=INK)
        axis.set_xlabel("True airspeed (m/s)")
        axis.set_ylabel("Front rotor elevation (deg)")
        axis.set_xlim(-1, 50)
        handles = [Patch(facecolor=BASE_FILL, edgecolor=INK_SECONDARY),
                   Line2D([], [], color="#9c9c9c", linestyle=DASHED, linewidth=1.0),
                   Line2D([], [], color=INK, linewidth=2.0), Line2D([], [], color=INK, linewidth=2.0, linestyle=DASHED)]
        handles += [Line2D([], [], color=color, linewidth=2.5) for color in RUN_COLORS.values()]
        labels = ["Static usable corridor", "Static trimmable edge", "Case 1: hover → cruise",
                  "Case 2: cruise → hover"] + [f"Cruise speed {target:g} m/s" for target in RUN_COLORS]
        fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False, fontsize=9)
        axis.set_title("Dynamic corridor · closed-loop transitions over the static corridor "
                       "(scheduled PID + allocation, constant altitude, calm air)", loc="left", fontsize=11)
        save_figure(fig, OUTPUT / "transitions_corridor.png")
        plt.close(fig)


def plot_histories(runs, direction, setup):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    from scripts.corridor_plots import INK, INK_SECONDARY, _style
    from scripts.study_plots import DASHED, save_figure

    limits, aircraft = setup["limits"], setup["aircraft"]
    check_speed = criteria.stall_check_speed(aircraft)
    panels = [
        ("Airspeed (m/s)", lambda log: log["airspeed_mps"], lambda log: log["ref_speed_mps"]),
        ("Front rotor elevation (deg)", lambda log: log["elevation_deg"], None),
        ("Pitch attitude (deg)", lambda log: np.rad2deg(log["pitch_rad"]), lambda log: np.rad2deg(log["pitch_cmd_rad"])),
        (f"Wing angle of attack at or above {check_speed:.1f} m/s (deg)",
         lambda log: np.where(log["airspeed_mps"] >= check_speed, np.rad2deg(log["alpha"]), np.nan), None),
        ("Height error (m)", lambda log: log["height_m"] - HEIGHT_M, None),
        ("Front rotor speed (% of limit)", lambda log: 100 * log["front_omega"] / limits.front_omega_max, None),
        ("Rear rotor speed (% of limit)", lambda log: 100 * log["rear_omega"] / limits.rear_omega_max, None),
        ("V-tail deflection (% of travel)", lambda log: 100 * log["vtail_rad"] / limits.tail_max_rad, None),
    ]
    with plt.rc_context(_style()):
        fig, axes = plt.subplots(4, 2, figsize=(13, 11), sharex=True, constrained_layout=True)
        for axis, (title, value, reference) in zip(axes.ravel(), panels):
            for run in runs:
                log, color = run["log"], RUN_COLORS[run["cruise_mps"]]
                if reference is not None:
                    axis.plot(log["time_s"], reference(log), color=color, linewidth=0.9, linestyle=DASHED, alpha=0.8)
                axis.plot(log["time_s"], value(log), color=color, linewidth=1.6)
            axis.set_title(title, loc="left", fontsize=10)
            axis.grid(color="#e7e7e7", linewidth=0.6)
            axis.set_axisbelow(True)
        axes[1, 1].axhline(aircraft.wing_stall_angle_deg, color=INK_SECONDARY, linewidth=0.9, linestyle=DASHED)
        axes[1, 1].annotate("stall", (0.01, aircraft.wing_stall_angle_deg), xycoords=("axes fraction", "data"),
                            xytext=(0, 3), textcoords="offset points", fontsize=8, color=INK_SECONDARY)
        for axis in axes[-1]:
            axis.set_xlabel("Time (s)")
        handles = [Line2D([], [], color=color, linewidth=2) for color in RUN_COLORS.values()]
        handles.append(Line2D([], [], color=INK, linewidth=0.9, linestyle=DASHED))
        labels = [f"Cruise speed {target:g} m/s" for target in RUN_COLORS] + ["Reference / command"]
        fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False, fontsize=9)
        name = "Case 1 · hover → cruise" if direction == "forward" else "Case 2 · cruise → hover"
        fig.suptitle(f"{name} · closed-loop time histories (constant altitude, calm air)", x=0.01, ha="left",
                     fontsize=12, color=INK)
        save_figure(fig, OUTPUT / f"transitions_{direction}.png")
        plt.close(fig)


def plot_rates(runs):
    """Pitch rate and pitch acceleration of every run: against time and against airspeed."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    from scripts.corridor_plots import INK, INK_SECONDARY, _style
    from scripts.study_plots import DASHED, save_figure

    columns = [("forward", "Case 1 · hover → cruise"), ("back", "Case 2 · cruise → hover")]
    with plt.rc_context(_style()):
        fig, axes = plt.subplots(3, 2, figsize=(13, 10.5), constrained_layout=True)
        for column, (direction, name) in enumerate(columns):
            group = [run for run in runs if run["direction"] == direction]
            for run in group:
                log, color = run["log"], RUN_COLORS[run["cruise_mps"]]
                rate, accel = pitch_rate_and_acceleration(log)
                axes[0, column].plot(log["time_s"], rate, color=color, linewidth=1.6)
                axes[1, column].plot(log["time_s"], accel, color=color, linewidth=1.6)
                axes[2, column].plot(log["airspeed_mps"], rate, color=color, linewidth=1.6)
            axes[0, column].set_title(f"{name} · pitch rate q (deg/s)", loc="left", fontsize=10)
            axes[1, column].set_title(f"{name} · pitch acceleration dq/dt (deg/s²)", loc="left", fontsize=10)
            axes[2, column].set_title(f"{name} · pitch rate against airspeed (deg/s)", loc="left", fontsize=10)
            axes[0, column].set_xlabel("Time (s)")
            axes[1, column].set_xlabel("Time (s)")
            axes[2, column].set_xlabel("True airspeed (m/s)")
            if direction == "back":
                axes[2, column].invert_xaxis()   # read left to right in flight order (slowing down)
        for axis in axes.ravel():
            axis.axhline(0.0, color=INK_SECONDARY, linewidth=0.6)
            axis.grid(color="#e7e7e7", linewidth=0.6)
            axis.set_axisbelow(True)
        handles = [Line2D([], [], color=color, linewidth=2) for color in RUN_COLORS.values()]
        labels = [f"Cruise speed {target:g} m/s" for target in RUN_COLORS]
        fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, fontsize=9)
        fig.suptitle("Cases 1 and 2 · body pitch rate during the closed-loop transitions (constant altitude, calm air)\n"
                     "Roll and yaw rates are zero by construction: the model is longitudinal (symmetric flight).",
                     x=0.01, ha="left", fontsize=11.5, color=INK)
        save_figure(fig, OUTPUT / "transitions_rates.png")
        plt.close(fig)


# ---------------------------------------------------------------------------
# Console
# ---------------------------------------------------------------------------

def print_summary(summary):
    rows = summary["runs"]
    width = 134
    print()
    print("=" * width)
    print(" DYNAMIC CORRIDOR CASES 1 AND 2 · closed-loop transitions (scheduled PID + allocation, calm air)")
    print("=" * width)
    print(f" {'Run':<16}{'Pass':>6}{'Time s':>8}{'Height':>9}{'Pitch deg':>13}{'q max':>8}{'AoA max':>9}{'Stall':>8}"
          f"{'Stall':>8}{'Front':>8}{'Rear':>7}{'Tail':>7}{'Sat':>6}{'In usable':>11}{'Path f':>8}")
    print(f" {'':<16}{'':>6}{'':>8}{'err m':>9}{'min..max':>13}{'deg/s':>8}{'deg':>9}{'margin':>8}{'time s':>8}"
          f"{'rpm %':>8}{'rpm %':>7}{'%':>7}{'%':>6}{'%':>11}{'':>8}")
    print("-" * width)
    for row in rows:
        print(f" {row['run']:<16}{'yes' if row['passed'] else 'NO':>6}{row['transition_time_s']:>8.1f}"
              f"{row['max_height_error_m']:>9.2f}{row['min_pitch_deg']:>6.1f}..{row['max_pitch_deg']:<5.1f}"
              f"{row.get('max_pitch_rate_deg_s', np.nan):>8.1f}"
              f"{row['max_alpha_deg']:>9.1f}{row['stall_margin_deg']:>8.1f}{row.get('stall_time_s', np.nan):>8.2f}"
              f"{100 * row['max_front_rpm_fraction']:>8.0f}{100 * row['max_rear_rpm_fraction']:>7.0f}"
              f"{100 * row['max_vtail_fraction']:>7.0f}{100 * row['saturated_fraction']:>6.1f}"
              f"{100 * row['time_in_usable_fraction']:>11.0f}{row['path_fraction']:>8.2f}")
    print("=" * width)
    criteria_text = summary.get("pass_criteria")
    if criteria_text:
        print(f" Pass: pitch within {criteria_text['pitch_limit_deg']:g} deg, height within "
              f"{criteria_text['height_limit_m']:g} m, no stall longer than {criteria_text['stall_dwell_s']:g} s at or "
              f"above {criteria_text['stall_check_speed_mps']:.1f} m/s; stall margin = stall angle - peak angle of "
              "attack (strict).")
    print(f" Files: {OUTPUT}")


def main():
    from scripts.result_viewer import open_result

    parser = argparse.ArgumentParser(description="Closed-loop transitions (dynamic corridor cases 1 and 2).")
    parser.add_argument("--show", action="store_true", help="only print the last saved results")
    parser.add_argument("--no-open", action="store_true", help="do not open the figures")
    args = parser.parse_args()
    if args.show:
        path = OUTPUT / "transitions.json"
        if not path.exists():
            print("No saved results. Run without --show first.")
            return
        summary = json.loads(path.read_text(encoding="utf-8"))
    else:
        summary = run_all()
    print_summary(summary)
    if not args.no_open:
        for name in ("transitions_corridor.png", "transitions_forward.png", "transitions_back.png",
                     "transitions_rates.png"):
            figure = OUTPUT / name
            if figure.exists():
                open_result(figure)


if __name__ == "__main__":
    main()
