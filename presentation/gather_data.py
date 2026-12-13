"""Collect the numbers the presentation quotes, straight from the project code and saved results.

Run from the project root with the project's .venv:  python <this file> <output.json>
"""
import json
import sys
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

from scripts import transition_study as study  # noqa: E402
from src.aero.slipstream import wing_slipstream_fractions  # noqa: E402
from src.aero.wing_polar import wing_lift_drag_coefficients  # noqa: E402
from src.control.scheduled_pid import PIDGains, ScheduleTables  # noqa: E402
from src.control.transition_schedule import CorridorPath  # noqa: E402
from src.control.trim_schedule import TrimSchedule  # noqa: E402
from src.dynamics.rotor import thrust_at_speed_and_inflow  # noqa: E402
from src.simulation.longitudinal import ActuatorDynamics  # noqa: E402
from src.wind.longitudinal import dryden_intensities  # noqa: E402

out = {}
a = study.load_aircraft_parameters()
limits = study.study_limits(a)
front_fraction, rear_fraction = wing_slipstream_fractions(a)
out["aircraft"] = {
    "mass": a.mass, "weight": a.mass * a.gravity, "Iyy": a.inertia_yy, "Ixx": a.inertia_xx, "Izz": a.inertia_zz,
    "span": a.wingspan, "wing_area": a.wing_area, "AR": a.wing_aspect_ratio, "mac": a.wing_mean_chord_m,
    "x_ac": a.wing_aerodynamic_center_x_m, "CL0": a.wing_lift_coefficient_zero, "CLa": a.wing_lift_slope,
    "stall_deg": a.wing_stall_angle_deg, "CD0": a.wing_drag_coeff, "CD90": a.wing_drag_coeff_90,
    "oswald": a.oswald_efficiency, "Cm0": a.wing_pitch_moment_zero,
    "tail_area": a.vtail_area, "tail_arm": a.vtail_arm_length, "tail_dihedral_deg": a.vtail_dihedral_deg,
    "tail_max_defl_deg": float(np.rad2deg(a.vtail_max_deflection_rad)), "tail_CLa": a.vtail_lift_slope,
    "tail_CLmax": a.vtail_max_lift_coefficient, "tail_AR": a.vtail_aspect_ratio, "tail_eta": a.vtail_dynamic_pressure_ratio,
    "downwash_factor": a.vtail_downwash_factor, "fuselage_CdA": a.fuselage_drag_area_m2,
    "prop_D": a.prop_diameter_m, "prop_solidity": a.prop_solidity, "prop_cd0": a.prop_blade_drag_coeff,
    "prop_mean_pitch_deg": float(np.rad2deg(a.prop_mean_blade_pitch_rad)),
    "omega_ref": a.thrust_reference_omega, "rpm_ref": a.thrust_reference_omega * 30 / np.pi,
    "wind_tunnel": a.wind_tunnel_thrust, "max_tilt_rate_deg_s": float(np.rad2deg(a.max_tilt_rate)),
    "pivot_xz": list(a.tilt_pivot_xz_m), "motor_positions": [list(map(float, p[:3])) + [bool(p[3])] for p in a.motor_positions],
    "front_wash_fraction": front_fraction, "rear_wash_fraction": rear_fraction,
    "front_rpm_limit": limits.front_omega * 30 / np.pi, "rear_rpm_limit": limits.rear_omega * 30 / np.pi,
    "tail_limit_deg": float(np.rad2deg(limits.tail_rad)), "pitch_limit_deg": limits.pitch_limit_deg,
    "kv": a.motor_kv_rpm_per_volt, "kq": a.propeller_torque_coefficient_nm_s2_rad2, "R_motor": a.motor_resistance_ohm,
    "I0": a.motor_no_load_current_a, "esc_eff": a.esc_efficiency, "R_batt": a.battery_internal_resistance_ohm,
    "cells": a.battery_cells, "root_chord": a.root_chord, "tip_chord": a.tip_chord,
    "stall_check_speed": study.stall_check_speed(a, study.ControlMargins()),
    "fuselage_length": a.fuselage_length_m,
}
act = ActuatorDynamics()
out["actuators"] = {"motor_tau": act.motor_time_constant_s, "servo_tau": act.servo_time_constant_s,
                    "servo_rate_deg_s": float(np.rad2deg(act.servo_rate_limit_rad_s)), "tilt_tau": act.tilt_time_constant_s}
out["gains"] = study.asdict(PIDGains())
out["dryden"] = {level: dict(zip(("sigma_u", "sigma_w", "L_u", "L_w"), map(float, dryden_intensities(100.0, level))))
                 for level in ("light", "moderate")}

# Wing polar and thrust map samples for native charts.
alphas = np.arange(-20.0, 90.01, 1.0)
cl, cd = wing_lift_drag_coefficients(np.deg2rad(alphas), cl_zero=a.wing_lift_coefficient_zero,
                                     lift_slope_per_rad=a.wing_lift_slope, stall_angle_rad=np.deg2rad(a.wing_stall_angle_deg),
                                     cd_zero=a.wing_drag_coeff, aspect_ratio=a.wing_aspect_ratio,
                                     oswald_efficiency=a.oswald_efficiency, cd_90=a.wing_drag_coeff_90)
out["polar"] = {"alpha_deg": alphas.tolist(), "CL": np.asarray(cl).tolist(), "CD": np.asarray(cd).tolist()}
inflow = np.arange(0.0, 25.01, 0.5)
out["thrust_map"] = {"inflow": inflow.tolist()}
for share in (1.0, 0.85, 0.7):
    omega = share * a.thrust_reference_omega
    out["thrust_map"][f"{share:g}"] = [float(thrust_at_speed_and_inflow(a.wind_tunnel_thrust, omega, a.thrust_reference_omega, v))
                                       for v in inflow]

# Static corridor edges at a few elevations (main band and low-speed region).
summary = json.loads((study.OUTPUT / "summary.json").read_text(encoding="utf-8"))
b = summary["boundaries"]
out["static_summary"] = {k: summary[k] for k in ("static_points", "static_trim_found", "usable_points",
                                                    "required_pitch_moment_nm", "stall_margin_applies_above_mps")}
out["static_summary"]["hover_thrust"] = summary["hover_thrust_check"]
edges = {}
for kind in ("physical_upper", "physical_lower", "usable_upper", "usable_lower"):
    rows = {}
    for row in b[kind]:
        rows.setdefault(float(row["front_tilt_deg"]), []).append(row)
    edges[kind] = {}
    for e in (0.0, 30.0, 45.0, 60.0, 75.0, 90.0):
        if e in rows:
            key = "max_airspeed_mps" if "upper" in kind else "min_airspeed_mps"
            edges[kind][f"{e:g}"] = sorted(float(r[key]) for r in rows[e] if r.get(key) not in (None, ""))
out["edges"] = edges
out["gap_closure"] = {k: b.get(k) for k in ("usable_gap_closure", "physical_gap_closure")}

# Control effectiveness (scheduled B) and trim along the 25 m/s transition paths, and at three cells.
tables = ScheduleTables(a, low_speed_full_load_mps=study.LOW_SPEED_FULL_LOAD)
schedule = TrimSchedule()
scale = np.array([np.deg2rad(10.0), 100.0, 100.0, np.deg2rad(10.0)])   # the controller's allocation units
paths = {}
for direction, fraction in (("forward", 0.3), ("back", 0.5)):
    path = CorridorPath(b, fraction, speed_cap_mps=25.0 - 0.3)
    rows = []
    for v in np.arange(0.0, 25.01, 0.5):
        e = float(path.elevation_deg(v))
        trim, B, trimmable, usable = tables.lookup(v, e)
        Bs = B * scale
        share = schedule.trim(v, e)["wing_vertical_share"]
        rows.append({"V": float(v), "e": e, "pitch_deg": float(np.rad2deg(trim[0])),
                     "front_rpm": float(trim[1] * 30 / np.pi), "rear_rpm": float(trim[2] * 30 / np.pi),
                     "tail_deg": float(np.rad2deg(trim[3])),
                     "qdot_front": float(Bs[2, 1]), "qdot_rear": float(Bs[2, 2]), "qdot_tail": float(Bs[2, 3]),
                     "az_front": float(Bs[1, 1]), "az_rear": float(Bs[1, 2]), "az_tail": float(Bs[1, 3]),
                     "az_pitch": float(Bs[1, 0]), "ax_pitch": float(Bs[0, 0]),
                     "wing_share": float(share) if np.isfinite(share) else None})
    paths[direction] = rows
out["paths"] = paths
cells = {}
for name, (v, e) in {"hover": (0.0, 90.0), "conversion": (12.0, 60.0), "cruise": (25.0, 0.0)}.items():
    trim, B, _, _ = tables.lookup(v, e)
    cells[name] = {"V": v, "e": e, "B_scaled": (B * scale).tolist(), "B": B.tolist(),
                   "trim": {"pitch_deg": float(np.rad2deg(trim[0])), "front_rpm": float(trim[1] * 30 / np.pi),
                            "rear_rpm": float(trim[2] * 30 / np.pi), "tail_deg": float(np.rad2deg(trim[3]))},
                   "wing_share": schedule.trim(v, e)["wing_vertical_share"],
                   "battery_current": schedule.trim(v, e)["battery_current_a"]}
out["cells"] = cells
Path(sys.argv[1]).write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
print("written", sys.argv[1])
for name, cell in cells.items():
    print(name, cell["trim"], "wing share", cell["wing_share"])
    print("   B scaled rows a_x, a_z, qdot; cols pitch(10deg), front(100rad/s), rear(100rad/s), tail(10deg)")
    for row in cell["B_scaled"]:
        print("   ", " ".join(f"{x:9.3f}" for x in row))
print("edges", json.dumps(edges))
print("gap", out["gap_closure"])
print("derived", {k: round(out["aircraft"][k], 4) for k in ("wing_area", "AR", "mac", "x_ac", "tail_arm", "tail_dihedral_deg",
                                                            "fuselage_CdA", "front_wash_fraction", "rear_wash_fraction",
                                                            "prop_mean_pitch_deg", "stall_check_speed")})
print("dryden", out["dryden"])
