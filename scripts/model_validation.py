"""Validation checks of the aircraft model behind the static transition corridor.

Usage (from the project folder, after scripts/static_corridor.py):

    python scripts/model_validation.py                        run the checks, save a report and a figure
    python scripts/model_validation.py --flight-data FILE.csv also compare measured steady points
                                                              with the trim schedule
    python scripts/model_validation.py --no-open              do not open the figure

The only measured data in the project is the propeller thrust table, so the
model is checked against physics it must obey and against that table:

1. Wind-tunnel static thrust, reference RPM, and hover thrust reserve.
2. Thrust-data coverage: where the corridor uses thrust outside the measured
   inflow range (the model extrapolates the last slope, or holds the static
   value for flow from behind the disk).
3. Mass properties: radii of gyration against typical aircraft values.
4. Static pitch stability in wing-borne flight, with and without the rotor
   in-plane force and the tail downwash.
5. Hover download and cruise lift-to-drag ratio against typical values.
6. V-tail position relative to the rotor slipstreams.
7. Agreement of the rigid-body and CasADi force models.

Flight-data CSV (steady, level segments): columns airspeed_mps and
front_tilt_deg, plus any of pitch_deg, front_rpm, rear_rpm, vtail_deg.

Outputs in results/verification/: validation.json and
thrust_data_coverage.png.
"""

import argparse
import csv
import json
import sys
from dataclasses import replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from scripts import transition_study as study
from src.configuration.aircraft_models import build_aircraft_dynamics
from src.dynamics.nacelle import deflection_rad_from_tilt_deg
from src.dynamics.rotor import thrust_at_inflow
from src.dynamics.state import AircraftState
from src.dynamics.transition_trajectory import RPM_PER_RAD_S, longitudinal_loads

OUTPUT = study.RESULTS / "verification"
RADIUS_OF_GYRATION_TYPICAL = {"x": (0.20, 0.30), "y": (0.30, 0.40), "z": (0.35, 0.45)}  # Roskam, propeller aircraft
DOWNLOAD_TYPICAL = (0.05, 0.15)  # share of weight, tiltrotors with wings under the rotors


def verdict(value, low, high, *, impossible_above=None):
    if impossible_above is not None and value > impossible_above:
        return "IMPOSSIBLE"
    return "ok" if low <= value <= high else "CHECK"


# ---------------------------------------------------------------------------
# 1. Wind-tunnel propulsion capacity
# ---------------------------------------------------------------------------

def propeller_check(aircraft, corridor):
    rho, area, diameter = aircraft.air_density, aircraft.prop_disk_area_m2, aircraft.prop_diameter_m
    omega = aircraft.thrust_reference_omega
    thrust = aircraft.wind_tunnel_thrust[0][1]
    revolutions = omega / (2 * np.pi)
    capacity = study.hover_thrust_check(aircraft, study.study_limits(aircraft))
    result = {
        "reference_rpm": omega * RPM_PER_RAD_S,
        "static_thrust_n": thrust,
        "disk_loading_n_m2": thrust / area,
        "thrust_coefficient_ct": thrust / (rho * revolutions**2 * diameter**4),
        "wind_tunnel_thrust_table": aircraft.wind_tunnel_thrust,
        "gross_hover_capacity_n": capacity["max_total_thrust_n"],
        "aircraft_weight_n": capacity["weight_n"],
        "gross_thrust_to_weight": capacity["max_total_thrust_n"] / capacity["weight_n"],
    }
    hover = [row for row in corridor if float(row["front_tilt_deg"]) == 90 and float(row["airspeed_mps"]) == 0
             and study._truthy(row["static_trim_found"])]
    if hover:
        row = hover[0]
        hover_thrust = float(row["front_pair_thrust_n"]) + float(row["rear_pair_thrust_n"])
        result["hover"] = {
            "total_rotor_thrust_n": hover_thrust,
            "front_rpm": float(row["front_rpm_per_motor"]),
            "rear_rpm": float(row["rear_rpm_per_motor"]),
            "gross_thrust_reserve_n": result["gross_hover_capacity_n"] - hover_thrust,
            "gross_thrust_reserve_fraction": 1 - hover_thrust / result["gross_hover_capacity_n"],
        }
    return result


# ---------------------------------------------------------------------------
# 2. Thrust-data coverage
# ---------------------------------------------------------------------------

def equivalent_inflows(rows, reference_omega, *, speed_key, rpm_keys=("front_rpm_per_motor", "rear_rpm_per_motor")):
    """Inflow at the reference RPM that gives each rotor's advance ratio (what the thrust table is read at)."""
    front, rear = [], []
    for row in rows:
        speed = float(row[speed_key])
        alpha = np.deg2rad(float(row["pitch_deg"]))
        deflection = np.deg2rad(90.0 - float(row["front_tilt_deg"]))
        for rpm_key, axial, out in ((rpm_keys[0], speed * np.sin(deflection - alpha), front),
                                    (rpm_keys[1], -speed * np.sin(alpha), rear)):
            omega = float(row[rpm_key]) / RPM_PER_RAD_S
            if omega > 0.05 * reference_omega:
                out.append(axial * reference_omega / omega)
    return np.array(front), np.array(rear)


def coverage_check(aircraft, corridor, upper):
    measured = aircraft.wind_tunnel_thrust[-1][0]
    reference = aircraft.thrust_reference_omega
    trimmed = [row for row in corridor if study._truthy(row["static_trim_found"])]
    front, rear = equivalent_inflows(trimmed, reference, speed_key="airspeed_mps")
    edge_front, _edge_rear = equivalent_inflows(upper, reference, speed_key="max_airspeed_mps")
    both = np.concatenate((front, rear))
    # Classify each trim only when every active rotor is within measured inflow.
    supported = 0
    for row in trimmed:
        f, r = equivalent_inflows([row], reference, speed_key="airspeed_mps")
        inflow = np.concatenate((f, r))
        supported += bool(np.all((inflow >= aircraft.wind_tunnel_thrust[0][0]) & (inflow <= measured)))
    return {
        "trim_points": len(trimmed),
        "trim_points_with_all_active_rotors_in_measured_inflow": supported,
        "active_rotor_threshold_fraction_of_reference_rpm": 0.05,
        "measured_inflow_range_mps": [aircraft.wind_tunnel_thrust[0][0], measured],
        "front_equivalent_inflow_max_mps": float(front.max()) if front.size else np.nan,
        "share_of_rotor_points_beyond_measured": float(np.mean(both > measured)) if both.size else np.nan,
        "share_of_rotor_points_with_reverse_axial_flow": float(np.mean(both < 0)) if both.size else np.nan,
        "upper_boundary_points": len(upper),
        "upper_boundary_points_beyond_measured": int(np.sum(edge_front > measured)),
        "upper_boundary_front_equivalent_inflow_mps": [float(np.min(edge_front)), float(np.max(edge_front))]
        if edge_front.size else [],
        "_front": front, "_rear": rear, "_edge": edge_front,
    }


# ---------------------------------------------------------------------------
# 3. Mass properties
# ---------------------------------------------------------------------------

def inertia_check(aircraft):
    mass, span, length = aircraft.mass, aircraft.wingspan, aircraft.fuselage_length_m
    radii = {
        "x": np.sqrt(aircraft.inertia_xx / mass) / (span / 2),
        "y": np.sqrt(aircraft.inertia_yy / mass) / (length / 2),
        "z": 4 * np.sqrt(aircraft.inertia_zz / mass) / (span + length),
    }
    typical_inertia = {
        "x": [mass * (r * span / 2) ** 2 for r in RADIUS_OF_GYRATION_TYPICAL["x"]],
        "y": [mass * (r * length / 2) ** 2 for r in RADIUS_OF_GYRATION_TYPICAL["y"]],
        "z": [mass * (r * (span + length) / 4) ** 2 for r in RADIUS_OF_GYRATION_TYPICAL["z"]],
    }
    return {axis: {"configured_kg_m2": getattr(aircraft, f"inertia_{axis}{axis}"),
                   "radius_of_gyration_ratio": radii[axis],
                   "typical_ratio": RADIUS_OF_GYRATION_TYPICAL[axis],
                   "typical_inertia_kg_m2": typical_inertia[axis],
                   "verdict": verdict(radii[axis], *RADIUS_OF_GYRATION_TYPICAL[axis])}
            for axis in ("x", "y", "z")}


# ---------------------------------------------------------------------------
# 4. Static pitch stability in wing-borne flight
# ---------------------------------------------------------------------------

def static_margin(aircraft, speed, elevation=0.0):
    """Stick-fixed static margin (fraction of MAC) at a level trim: -dM/dalpha / (dL/dalpha * MAC)."""
    dynamics = build_aircraft_dynamics(aircraft, low_speed_full_load_mps=study.LOW_SPEED_FULL_LOAD)
    limits = study.study_limits(aircraft)
    tilt = deflection_rad_from_tilt_deg(elevation)
    trim = study.trim_point(dynamics, limits, speed, tilt)
    if not trim["feasible"]:
        return None
    pitch, front, rear, tail = study.trim_guess(trim)

    def loads(delta):
        state = AircraftState(pos=np.array([0.0, 0.0, -100.0]), vel=np.array([speed, 0.0, 0.0]),
                              att=np.array([0.0, pitch + delta, 0.0]), tilt=tilt)
        dynamics.step(state, np.zeros(3), front, front, rear, rear, tilt, tail, tail, 0.01)
        diagnostic = dynamics.last_diagnostics
        return diagnostic["moment_body"][1], diagnostic["force_body"][2]

    step = np.deg2rad(0.5)
    (moment_up, z_up), (moment_down, z_down) = loads(step), loads(-step)
    moment_slope = (moment_up - moment_down) / (2 * step)
    lift_slope = -(z_up - z_down) / (2 * step)
    return {"speed_mps": speed, "trim_pitch_deg": trim["alpha_deg"], "trim_vtail_deg": trim["tail_deflection_deg"],
            "pitch_stiffness_nm_per_rad": moment_slope,
            "static_margin_mac": -moment_slope / (lift_slope * aircraft.wing_mean_chord_m)}


def stability_check(aircraft, speeds=(20.0, 25.0, 30.0, 35.0, 40.0)):
    without = replace(aircraft, prop_solidity=0.0, vtail_downwash_factor=0.0, vtail_dynamic_pressure_ratio=1.0)
    rows = []
    for speed in speeds:
        full, plain = static_margin(aircraft, speed), static_margin(without, speed)
        if full:
            rows.append(full | {"static_margin_without_rotor_inplane_and_tail_wake_mac":
                                plain["static_margin_mac"] if plain else np.nan})
    return rows


# ---------------------------------------------------------------------------
# 5-7. Download, cruise L/D, tail vs slipstreams, model agreement
# ---------------------------------------------------------------------------

def performance_check(aircraft, corridor):
    weight = aircraft.mass * aircraft.gravity
    result = {}
    hover = [row for row in corridor if float(row["front_tilt_deg"]) == 90 and float(row["airspeed_mps"]) == 0
             and study._truthy(row["static_trim_found"])]
    if hover:
        share = -float(hover[0]["wing_vertical_share"])
        result["hover_download_share_of_weight"] = share
        result["hover_download_verdict"] = verdict(share, *DOWNLOAD_TYPICAL)
    cruise = [row for row in corridor if float(row["front_tilt_deg"]) == 0
              and study._truthy(row["usable_with_margins"])]
    if cruise:
        def horizontal_thrust(row):
            pitch = np.deg2rad(float(row["schedule_pitch_deg"]))
            return (float(row["schedule_front_pair_thrust_n"]) * np.cos(pitch)
                    - float(row["schedule_rear_pair_thrust_n"]) * np.sin(pitch))
        best = min(cruise, key=horizontal_thrust)
        speed = float(best["airspeed_mps"])
        thrust = horizontal_thrust(best)
        result["minimum_horizontal_thrust_cruise"] = {
            "airspeed_mps": speed,
            "horizontal_rotor_thrust_n": thrust,
            "weight_to_horizontal_rotor_thrust": weight / max(thrust, 1e-9),
            "front_rpm": float(best["schedule_front_rpm"]),
            "rear_rpm": float(best["schedule_rear_rpm"]),
        }
    return result


def tail_slipstream_check(aircraft):
    radius = aircraft.prop_diameter_m / 2
    inner_edge = min(abs(y) for _x, y, _z, _t in aircraft.motor_positions) - radius
    contracted_edge = inner_edge + radius * (1 - 1 / np.sqrt(2))
    tip = aircraft.vtail_tip_y_m
    return {"vtail_half_span_m": tip, "slipstream_inner_edge_m": inner_edge,
            "contracted_slipstream_inner_edge_m": contracted_edge, "gap_m": inner_edge - tip,
            "vtail_in_rotor_slipstream": bool(inner_edge < tip)}


def model_agreement(aircraft, samples=1000, seed=1):
    dynamics = build_aircraft_dynamics(aircraft, low_speed_full_load_mps=study.LOW_SPEED_FULL_LOAD)
    load = longitudinal_loads(aircraft, study.LOW_SPEED_FULL_LOAD, exact_kinematics=True)
    rng = np.random.default_rng(seed)
    worst = np.zeros(3)
    for _ in range(samples):
        speed, path, pitch = rng.uniform(0, 50), rng.uniform(-0.15, 0.15), rng.uniform(-0.3, 0.4)
        tilt, front, rear, tail = rng.uniform(0, np.pi / 2), *rng.uniform(0, 600, 2), rng.uniform(-0.35, 0.35)
        pitch_rate = rng.uniform(-0.5, 0.5)
        state = AircraftState(pos=np.array([0.0, 0.0, -100.0]),
                              vel=speed * np.array([np.cos(path), 0.0, -np.sin(path)]),
                              att=np.array([0.0, pitch, 0.0]), omega=np.array([0.0, pitch_rate, 0.0]), tilt=tilt)
        dynamics.step(state, np.zeros(3), front, front, rear, rear, tilt, tail, tail, 0.01)
        diagnostic = dynamics.last_diagnostics
        rigid = np.array([diagnostic["acceleration_ned"][0], -diagnostic["acceleration_ned"][2],
                          diagnostic["moment_body"][1]])
        symbolic = np.asarray(load([speed * np.cos(path), speed * np.sin(path), 0, pitch, pitch_rate],
                                   [tilt, front, rear, tail])).ravel()[:3]
        worst = np.maximum(worst, np.abs(rigid - symbolic))
    return {"random_states": samples, "max_difference": float(np.max(worst)),
            "max_acceleration_difference_mps2": float(np.max(worst[:2])),
            "max_pitch_moment_difference_nm": float(worst[2]),
            "verdict": "ok" if np.max(worst) < 1e-6 else "CHECK"}


def optimized_trajectory_check(aircraft, path):
    """Independently evaluate every optimizer node with the rigid-body plant."""
    if not path.is_file():
        return None
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        return None
    dynamics = build_aircraft_dynamics(aircraft, low_speed_full_load_mps=study.LOW_SPEED_FULL_LOAD)
    errors, loads = [], []
    for row in rows:
        vx, vz, pitch, height, elevation, front, rear, tail = (float(row[key]) for key in (
            "vx_mps", "vz_mps", "pitch", "altitude_m", "nacelle_angle_deg", "front_rotor_rpm",
            "rear_rotor_rpm", "vtail_deflection_rad"))
        tilt = deflection_rad_from_tilt_deg(elevation)
        state = AircraftState(pos=np.array([0.0, 0.0, -height]), vel=np.array([vx, 0.0, -vz]),
                              att=np.array([0.0, pitch, 0.0]), tilt=tilt)
        dynamics.step(state, np.zeros(3), front/RPM_PER_RAD_S, front/RPM_PER_RAD_S,
                      rear/RPM_PER_RAD_S, rear/RPM_PER_RAD_S, tilt, tail, tail, 0.01)
        diagnostic = dynamics.last_diagnostics
        actual = np.array([diagnostic["acceleration_ned"][0], -diagnostic["acceleration_ned"][2],
                           diagnostic["moment_body"][1]])
        expected = np.array([float(row[key]) for key in ("acceleration_x", "acceleration_up", "pitch_moment_n_m")])
        errors.append(np.abs(actual-expected))
        loads.append(actual)
    worst = np.max(errors, axis=0)
    return {"nodes": len(rows), "max_acceleration_difference_mps2": float(max(worst[:2])),
            "max_pitch_moment_difference_nm": float(worst[2]),
            "max_rigid_body_pitch_moment_nm": float(np.max(np.abs(np.asarray(loads)[:, 2]))),
            "final_airspeed_mps": float(rows[-1]["airspeed"]),
            "maximum_altitude_loss_m": max(0.0, float(rows[0]["altitude_m"]) - min(float(r["altitude_m"]) for r in rows)),
            "verdict": "ok" if np.max(worst) < 1e-6 else "CHECK",
            "scope": "Instantaneous force and moment comparison at zero pitch rate, consistent with quasi-steady optimizer formulation."}


def flight_data_check(path):
    from src.control.trim_schedule import TrimSchedule

    schedule = TrimSchedule()
    with open(path, newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    quantities = [q for q in ("pitch_deg", "front_rpm", "rear_rpm", "vtail_deg")
                  if rows and q in rows[0]]
    errors = {q: [] for q in quantities}
    outside = 0
    for row in rows:
        predicted = schedule.trim(float(row["airspeed_mps"]), float(row["front_tilt_deg"]))
        if not np.isfinite(predicted["pitch_deg"]):
            outside += 1
            continue
        for q in quantities:
            if row[q] not in ("", None):
                errors[q].append(float(row[q]) - predicted[q])
    return {"points": len(rows), "outside_trimmable_corridor": outside,
            "errors": {q: {"count": len(e), "mean": float(np.mean(e)), "rms": float(np.sqrt(np.mean(np.square(e)))),
                           "max_abs": float(np.max(np.abs(e)))} for q, e in errors.items() if e}}


# ---------------------------------------------------------------------------
# Figure and report
# ---------------------------------------------------------------------------

def plot_coverage(path, aircraft, coverage):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scripts.corridor_plots import (
        AXIS_LINE, GRIDLINE, INK, INK_SECONDARY, TRIM_LIMIT, USABLE_LIMIT, _style, save_figure,
    )

    samples = aircraft.wind_tunnel_thrust
    measured = samples[-1][0]
    inflow = np.linspace(min(-5.0, float(np.min(np.concatenate((coverage["_front"], coverage["_rear"])))) if coverage["_front"].size and coverage["_rear"].size else -5.0), max(60.0, float(np.nanmax(coverage["_front"])) + 2 if coverage["_front"].size else 60),
                         400)
    thrust = np.array([thrust_at_inflow(samples, v) for v in inflow])
    with plt.rc_context(_style()):
        fig, (top, bottom) = plt.subplots(2, 1, figsize=(11, 7.5), sharex=True, constrained_layout=True,
                                          gridspec_kw={"height_ratios": [2.2, 1]})
        top.axvspan(inflow[0], 0, color="#f3f3f3", zorder=0)
        top.axvspan(measured, inflow[-1], color="#f3f3f3", zorder=0)
        inside = (inflow >= 0) & (inflow <= measured)
        top.plot(inflow[inside], thrust[inside], color=INK, linewidth=2)
        top.plot(inflow[inflow >= measured], thrust[inflow >= measured], color=INK, linewidth=2, linestyle=(0, (4, 2)))
        top.plot(inflow[inflow <= 0], thrust[inflow <= 0], color=INK, linewidth=2, linestyle=(0, (4, 2)))
        top.scatter(*zip(*samples), s=40, color="white", edgecolor=INK, linewidths=1.5, zorder=3)
        top.annotate("wind-tunnel samples", samples[2], xytext=(10, 12), textcoords="offset points", color=INK,
                     fontsize=9)
        top.text(measured + 1, max(thrust) * 0.92, "extrapolated: last slope continued", color=INK_SECONDARY,
                 fontsize=9)
        top.text(inflow[0] + 0.3, max(thrust) * 0.15, "held at\nstatic value", color=INK_SECONDARY, fontsize=8)
        top.set_ylabel("Max thrust per motor at reference RPM (N)")
        top.set_title("Where the corridor reads the propeller thrust table · thrust is read at the inflow with the "
                      "same advance ratio at the reference RPM", loc="left")
        top.grid(color=GRIDLINE, linewidth=0.6)
        bins = np.arange(np.floor(inflow[0]), inflow[-1] + 2, 2.0)
        bottom.hist(coverage["_front"], bins=bins, color=TRIM_LIMIT, edgecolor="white", linewidth=0.8,
                    label="front rotors, every trimmed grid point")
        if coverage["_edge"].size:
            bottom.scatter(coverage["_edge"], np.full(coverage["_edge"].size, -0.5), marker="|", s=120,
                           color=USABLE_LIMIT, linewidths=1.5, label="front rotors on the upper boundary", zorder=3,
                           clip_on=False)
        bottom.axvline(measured, color=AXIS_LINE, linewidth=1)
        bottom.axvline(0, color=AXIS_LINE, linewidth=1)
        bottom.set_xlabel("Equivalent inflow at the reference RPM (m/s)")
        bottom.set_ylabel("Grid points")
        bottom.grid(axis="y", color=GRIDLINE, linewidth=0.6)
        bottom.legend(frameon=False, fontsize=8, loc="upper right")
        save_figure(fig, path, dpi=150)
        plt.close(fig)


def plot_validation_summary(path, aircraft, corridor, report):
    """Show the numerical corridor and the limitations of its input data."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scripts.corridor_plots import _style, save_figure

    trimmed = [row for row in corridor if study._truthy(row["static_trim_found"])]
    speeds = np.array([float(row["airspeed_mps"]) for row in trimmed])
    tilts = np.array([float(row["front_tilt_deg"]) for row in trimmed])
    reference = aircraft.thrust_reference_omega
    measured = aircraft.wind_tunnel_thrust[-1][0]
    classes, rpm_utilization = [], []
    limits = study.study_limits(aircraft)
    for row in trimmed:
        f, r = equivalent_inflows([row], reference, speed_key="airspeed_mps")
        inflows = np.concatenate((f, r))
        classes.append(2 if np.any(inflows > measured) else 1 if np.any(inflows < 0) else 0)
        rpm_utilization.append(100 * max(
            float(row["front_rpm_per_motor"]) / (limits.front_omega * RPM_PER_RAD_S),
            float(row["rear_rpm_per_motor"]) / (limits.rear_omega * RPM_PER_RAD_S),
        ))
    propeller = report["propeller"]
    with plt.rc_context(_style()):
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
        coverage, rotor_speed, hover, stability = axes.ravel()
        colors = ["#258779", "#d8a041", "#a34f43"]
        for condition, label in enumerate(("Within measured inflow", "Reverse axial flow", "Above measured inflow")):
            mask = np.asarray(classes) == condition
            coverage.scatter(speeds[mask], tilts[mask], s=16, color=colors[condition], label=label)
        coverage.legend(loc="lower left", fontsize=8, frameon=False)
        coverage.set_title("Wind-tunnel data coverage", loc="left")
        points = rotor_speed.scatter(speeds, tilts, c=rpm_utilization, s=16, cmap="viridis", vmin=0, vmax=100)
        colorbar = fig.colorbar(points, ax=rotor_speed, shrink=0.83, ticks=[0, 25, 50, 75, 100])
        colorbar.set_label("Peak rotor speed (% of pair limit)")
        rotor_speed.set_title("Wind-tunnel RPM limit utilization", loc="left")
        for axis in (coverage, rotor_speed):
            axis.set_xlabel("Airspeed (m/s)")
            axis.set_ylabel("Front rotor elevation (deg)")
            axis.set_ylim(-4, 94)
        thrusts = [propeller["aircraft_weight_n"], propeller.get("hover", {}).get("total_rotor_thrust_n", 0),
                   propeller["gross_hover_capacity_n"]]
        labels = ["Aircraft\nweight", "Trim rotor\nthrust", "Wind-tunnel\ngross capacity"]
        bars = hover.bar(labels, thrusts, color=["#607080", colors[1], colors[0]], width=0.62)
        hover.bar_label(bars, fmt="%.1f N", padding=4)
        hover.set_ylim(0, max(thrusts)*1.2)
        hover.set_ylabel("Force (N)")
        hover.set_title("Hover force balance", loc="left")
        rows = report["stability"]
        if rows:
            stability.plot([r["speed_mps"] for r in rows], [100*r["static_margin_mac"] for r in rows],
                           "o-", color=colors[0], label="Configured model")
        stability.axhline(0, color="#607080", linestyle="--", linewidth=1)
        stability.set_xlabel("Airspeed (m/s)")
        stability.set_ylabel("Static margin (% MAC)")
        stability.set_title("Longitudinal static stability", loc="left")
        stability.set_ylim(bottom=min(-1, stability.get_ylim()[0]))
        fig.suptitle("Tiltrotor model verification · thrust-based corridor", fontsize=16)
        save_figure(fig, path, dpi=170)
        plt.close(fig)


def _fmt(value, digits=2):
    return f"{value:.{digits}f}" if isinstance(value, (int, float)) and np.isfinite(value) else "-"


def print_report(report):
    width = 100
    print()
    print("=" * width)
    print(" MODEL VALIDATION CHECKS")
    print("=" * width)
    prop = report["propeller"]
    print(" 1. Wind-tunnel propulsion capacity")
    print(f"    Measured static thrust {prop['static_thrust_n']:.1f} N per rotor at {prop['reference_rpm']:.0f} RPM; "
          f"gross capacity {prop['gross_hover_capacity_n']:.1f} N vs {prop['aircraft_weight_n']:.1f} N weight.")
    print(f"    Measured static thrust coefficient CT = {prop['thrust_coefficient_ct']:.3f}.")
    if "hover" in prop:
        hover = prop["hover"]
        print(f"    Hover trim requires {hover['total_rotor_thrust_n']:.1f} N; "
              f"gross thrust reserve {hover['gross_thrust_reserve_n']:.1f} N "
              f"({hover['gross_thrust_reserve_fraction']:.1%} of gross capacity).")
    cov = report["thrust_coverage"]
    print(f" 2. Thrust-data coverage (measured inflow {cov['measured_inflow_range_mps'][0]:g}-"
          f"{cov['measured_inflow_range_mps'][1]:g} m/s)")
    print(f"    {cov['share_of_rotor_points_beyond_measured']:.0%} of rotor operating points use thrust beyond the "
          f"measured inflow (front rotors up to {_fmt(cov['front_equivalent_inflow_max_mps'], 0)} m/s),")
    print(f"    {cov['share_of_rotor_points_with_reverse_axial_flow']:.0%} see flow from behind the disk (static value "
          f"held); {cov['upper_boundary_points_beyond_measured']} of {cov['upper_boundary_points']} upper-boundary "
          "points rely on extrapolated thrust.")
    print(" 3. Mass properties (radius of gyration / reference length; typical for propeller aircraft)")
    for axis, values in report["inertia"].items():
        low, high = values["typical_inertia_kg_m2"]
        print(f"    I{axis}{axis} = {values['configured_kg_m2']:g} kg m^2: ratio {values['radius_of_gyration_ratio']:.2f} "
              f"(typical {values['typical_ratio'][0]}-{values['typical_ratio'][1]} -> {low:.1f}-{high:.1f} kg m^2)"
              f"  [{values['verdict']}]")
    print(" 4. Static pitch stability, rotors forward (static margin, % of mean aerodynamic chord; + = stable)")
    for row in report["stability"]:
        print(f"    {row['speed_mps']:4.0f} m/s: {100 * row['static_margin_mac']:+6.1f} % "
              f"(without rotor in-plane force and tail downwash: "
              f"{100 * row['static_margin_without_rotor_inplane_and_tail_wake_mac']:+6.1f} %)")
    perf = report["performance"]
    if "hover_download_share_of_weight" in perf:
        print(f" 5. Hover download {perf['hover_download_share_of_weight']:.0%} of weight (typical "
              f"{DOWNLOAD_TYPICAL[0]:.0%}-{DOWNLOAD_TYPICAL[1]:.0%})  [{perf['hover_download_verdict']}]")
    if "minimum_horizontal_thrust_cruise" in perf:
        cruise = perf["minimum_horizontal_thrust_cruise"]
        print(f"    Minimum horizontal thrust for usable cruise: {cruise['airspeed_mps']:.0f} m/s, "
              f"{cruise['horizontal_rotor_thrust_n']:.1f} N; weight / thrust {cruise['weight_to_horizontal_rotor_thrust']:.1f}.")
    tail = report["tail_slipstream"]
    print(f" 6. V-tail half-span {tail['vtail_half_span_m']:.2f} m vs rotor slipstream inner edge "
          f"{tail['slipstream_inner_edge_m']:.2f} m: "
          + ("the tail sits in a rotor slipstream" if tail["vtail_in_rotor_slipstream"]
             else f"tail outside the slipstreams ({100 * tail['gap_m']:.0f} cm gap"
                  + (", marginal" if tail["gap_m"] < 0.05 else "") + "); only the wing wake is modelled at the tail"))
    agreement = report["model_agreement"]
    print(f" 7. Rigid-body vs CasADi model: max difference {agreement['max_difference']:.1e} over "
          f"{agreement['random_states']} random states  [{agreement['verdict']}]")
    if "flight_data" in report:
        data = report["flight_data"]
        print(f" Flight data: {data['points']} points, {data['outside_trimmable_corridor']} outside the corridor")
        for name, values in data["errors"].items():
            print(f"    {name:<20} mean {values['mean']:+.2f}  RMS {values['rms']:.2f}  max {values['max_abs']:.2f}"
                  f"  (measured - model, {values['count']} points)")
    else:
        print(" Flight data: none given (use --flight-data FILE.csv with steady, level test points).")
    print("=" * width)


def json_finite(value):
    """Represent unbounded or undefined model outputs as JSON null."""
    if isinstance(value, dict):
        return {key: json_finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_finite(item) for item in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value


def main():
    from scripts.result_viewer import open_result

    parser = argparse.ArgumentParser(description="Validation checks of the corridor aircraft model.")
    parser.add_argument("--flight-data", type=Path, help="CSV of measured steady, level points")
    parser.add_argument("--no-open", action="store_true", help="do not open the figure")
    args = parser.parse_args()
    aircraft = study.load_aircraft_parameters()
    study.ensure_static_study(require_trim=False)
    summary_path = study.OUTPUT / "summary.json"
    if summary_path.exists():
        current_study = json.loads(summary_path.read_text(encoding="utf-8"))
        if current_study.get("aircraft_signature") != study.aircraft_signature(aircraft):
            raise SystemExit("Static-study summary is stale for the current aircraft YAML; rerun static_corridor.py.")
        if current_study.get("status") == "hover_thrust_insufficient":
            report = {
                "aircraft_signature": study.aircraft_signature(aircraft),
                "corridor_status": "hover_thrust_insufficient",
                "hover_thrust_check": current_study.get("hover_thrust_check"),
                "propeller": propeller_check(aircraft, []),
                "inertia": inertia_check(aircraft),
                "component_mass_sum_kg": sum(dict(aircraft.component_masses_kg).values()),
                "component_masses_are_provisional": True,
                "note": "Static trim and route validation were blocked by the configured hover-thrust limit; no prior corridor CSV was reused.",
            }
            OUTPUT.mkdir(parents=True, exist_ok=True)
            with (OUTPUT / "validation.json").open("w", encoding="utf-8") as stream:
                json.dump(json_finite(report), stream, indent=2, allow_nan=False)
                stream.write("\n")
            print("MODEL VALIDATION SUMMARY (hover-blocked)")
            print(f"  Signature: {report['aircraft_signature']}")
            print(f"  Hover: {report['hover_thrust_check']['max_total_thrust_n']:.1f} N available / "
                  f"{report['hover_thrust_check']['weight_n']:.1f} N required")
            print(f"  Wind-tunnel reference RPM: {report['propeller']['reference_rpm']:.0f}")
            print(f"  Provisional component mass sum: {report['component_mass_sum_kg']:.2f} kg")
            print(f"  Report: {OUTPUT / 'validation.json'}")
            return
    corridor_path = study.OUTPUT / "static_corridor.csv"
    if not corridor_path.exists():
        print("Run scripts/static_corridor.py first (the checks use its trim grid).")
        return
    with corridor_path.open(newline="", encoding="utf-8") as stream:
        corridor = list(csv.DictReader(stream))
    with (study.OUTPUT / "upper_boundary.csv").open(newline="", encoding="utf-8") as stream:
        upper = list(csv.DictReader(stream))
    coverage = coverage_check(aircraft, corridor, upper)
    report = {
        "aircraft_signature": study.aircraft_signature(aircraft),
        "corridor_status": "static_corridor",
        "propulsion_limit_basis": "wind-tunnel thrust-vs-inflow curve at measured reference RPM",
        "propeller": propeller_check(aircraft, corridor),
        "thrust_coverage": {key: value for key, value in coverage.items() if not key.startswith("_")},
        "inertia": inertia_check(aircraft),
        "geometry": {"wing_mean_aerodynamic_chord_m": aircraft.wing_mean_chord_m, "wing_area_m2": aircraft.wing_area, "effective_static_thrust_coefficient": aircraft.static_thrust_coefficient, "rotor_rpm_limit": aircraft.rotor_omega_limit * RPM_PER_RAD_S},
        "component_mass_sum_kg": sum(value for _, value in aircraft.component_masses_kg),
        "mass_kg": aircraft.mass,
        "input_validation_status": "provisional mass properties; extrapolated thrust and wash require measurements",
        "stability": stability_check(aircraft),
        "performance": performance_check(aircraft, corridor),
        "tail_slipstream": tail_slipstream_check(aircraft),
        "model_agreement": model_agreement(aircraft),
    }
    if args.flight_data:
        report["flight_data"] = flight_data_check(args.flight_data)
    trajectory = optimized_trajectory_check(aircraft, study.RESULTS / "trajectory" / "optimized_transition_curves.csv")
    if trajectory is not None:
        report["optimized_trajectory"] = trajectory
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "validation.json").open("w", encoding="utf-8") as stream:
        json.dump(json_finite(report), stream, indent=2, allow_nan=False)
    plot_coverage(OUTPUT / "thrust_data_coverage.png", aircraft, coverage)
    plot_validation_summary(OUTPUT / "verification_summary.png", aircraft, corridor, report)
    print_report(report)
    if trajectory is not None:
        print(f" Optimized trajectory: {trajectory['nodes']} nodes, maximum plant acceleration difference "
              f"{trajectory['max_acceleration_difference_mps2']:.3e} m/s², "
              f"pitch-moment difference {trajectory['max_pitch_moment_difference_nm']:.3e} N m [{trajectory['verdict']}]")
    print(f" Files: {OUTPUT}")
    if not args.no_open:
        open_result(OUTPUT / "verification_summary.png")
        open_result(OUTPUT / "thrust_data_coverage.png")


if __name__ == "__main__":
    main()
