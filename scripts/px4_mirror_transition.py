"""Run the PX4-inspired controller with the 6-DOF wind-tunnel-thrust plant.

Rotor caps are set at the wind-tunnel reference RPM and the plant applies the
measured thrust-vs-inflow curve. Electrical limits are intentionally not used.
This is a controls research simulation, not flight validation.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts import transition_study as study
from src.allocation.allocator import ControlAllocator
from src.configuration.aircraft_models import build_aircraft_dynamics
from src.configuration.aircraft_parameters import load_aircraft_parameters
from src.control.px4_mirror import AttitudeRateController, PX4ControlMirror
from src.dynamics.rotor import thrust_at_speed_and_inflow
from src.dynamics.state import AircraftState
from src.simulation.px4_mirror import PX4MirrorSimulation


OUTPUT_ROOT = PROJECT_ROOT / "results" / "px4_mirror"
DT_S = 0.02
DURATION_S = 32.0
TARGET_ALTITUDE_M = 100.0
TARGET_SPEED_MPS = 30.0


def tail_effectiveness(dynamics, state, wind_earth):
    """Numerically linearize the project's nonlinear two-surface V-tail model."""
    aero = dynamics.aero
    if aero is None:
        return np.zeros((3, 2))
    epsilon = 1e-3
    wing_lift = float(aero.last_wing.get("lift", 0.0))
    result = np.zeros((3, 2))
    for index in range(2):
        def moment(delta):
            surfaces = [0.0, 0.0]
            surfaces[index] = delta
            _force, value = aero.compute_tail_forces(
                state.vel, wind_earth, state.att, *surfaces,
                wing_lift_n=wing_lift, pitch_rate=float(state.omega[1]),
            )
            return value
        result[:, index] = (moment(epsilon) - moment(-epsilon)) / (2.0 * epsilon)
    return result


def scenario_aircraft(name):
    return load_aircraft_parameters()


def thrust_caps(aircraft, scenario):
    reference_omega = aircraft.thrust_reference_omega
    front_omega = rear_omega = reference_omega
    thrust_at_limit = lambda omega: float(thrust_at_speed_and_inflow(
        aircraft.wind_tunnel_thrust, omega, reference_omega, 0.0,
    ))
    return np.array([
        thrust_at_limit(front_omega), thrust_at_limit(front_omega),
        thrust_at_limit(rear_omega), thrust_at_limit(rear_omega),
    ])


def make_controller(aircraft, caps):
    reference_omega = aircraft.thrust_reference_omega
    # Calibrate the allocator's local quadratic map at the reference RPM using
    # the measured zero-inflow thrust; the plant itself still uses the full
    # wind-tunnel inflow table.
    reference_thrust = float(aircraft.wind_tunnel_thrust[0][1])
    k_effective = reference_thrust / reference_omega**2
    allocator = ControlAllocator(
        k_thrust=k_effective,
        max_omega=reference_omega,
        motor_positions=aircraft.motor_positions,
        tilt_pivot_xz=aircraft.tilt_pivot_xz_m,
    )
    return PX4ControlMirror(
        allocator,
        rotor_max_thrust_n=caps,
        tail_limit_rad=aircraft.vtail_max_deflection_rad,
        rate_controller=AttitudeRateController(
            mc_kp=(2.0, 20.0, 1.2), mc_ki=(0.0, 0.0, 0.0), mc_kd=(0.15, 1.0, 0.1),
            mc_torque_limit_nm=(4.0, 10.0, 2.0),
            fw_kp=(1.5, 14.0, 1.0), fw_ki=(0.0, 0.0, 0.0), fw_kd=(0.12, 0.8, 0.08),
            fw_torque_limit_nm=(3.0, 8.0, 1.5),
        ),
        transition_airspeed_mps=15.0,
        return_airspeed_mps=12.0,
        phase_one_duration_s=5.0,
        phase_two_duration_s=10.0,
        transition_elevation_deg=75.0,
        backtransition_duration_s=4.0,
    )


def run(scenario: str):
    aircraft = scenario_aircraft(scenario)
    dynamics = build_aircraft_dynamics(aircraft, low_speed_full_load_mps=2.5)
    caps = thrust_caps(aircraft, scenario)
    controller = make_controller(aircraft, caps)
    simulation = PX4MirrorSimulation(dynamics, controller)
    state = AircraftState(pos=np.array([0.0, 0.0, -TARGET_ALTITUDE_M]))
    wind = np.zeros(3)
    steps = int(round(DURATION_S / DT_S))
    speed_integral = 0.0
    stop_reason = "duration_complete"

    for index in range(steps):
        time_s = index * DT_S
        altitude = -float(state.pos[2])
        climb_rate = -float(state.vel[2])
        airspeed = float(np.linalg.norm(state.vel - wind))
        altitude_error = TARGET_ALTITUDE_M - altitude
        accel_up = float(np.clip(0.8 * altitude_error + 1.5 * climb_rate, -2.0, 2.0))
        tilt_deflection = float(state.tilt)
        vertical_fraction = 0.5 * (1.0 + np.cos(tilt_deflection))
        vertical_demand = max(aircraft.mass * (aircraft.gravity + accel_up) - state.lift, 0.0)
        altitude_thrust = vertical_demand / max(vertical_fraction, 0.45)
        speed_error = TARGET_SPEED_MPS - airspeed
        speed_integral = float(np.clip(speed_integral + speed_error * DT_S, -15.0, 15.0))
        forward_assist = float(np.clip(0.9 * speed_error + 0.08 * speed_integral, 0.0, 35.0)
                                * np.sin(tilt_deflection))
        collective = altitude_thrust + forward_assist

        attitude_rate_sp = np.array([
            np.clip(-3.0 * state.att[0], -0.35, 0.35),
            np.clip(-6.0 * state.att[1], -0.80, 0.80),
            np.clip(-2.0 * state.att[2], -0.30, 0.30),
        ])
        state, command = simulation.step(
            state, {"mode": "FW", "altitude_m": TARGET_ALTITUDE_M}, DT_S, time_s,
            wind_earth=wind,
            mc_rate_setpoint_rad_s=attitude_rate_sp,
            fw_rate_setpoint_rad_s=attitude_rate_sp,
            mc_thrust_n=collective,
            fw_thrust_n=collective,
            tail_effectiveness=tail_effectiveness(dynamics, state, wind),
        )
        if (abs(-float(state.pos[2]) - TARGET_ALTITUDE_M) > 20.0
                or np.max(np.abs(state.att)) > np.deg2rad(60.0)):
            stop_reason = "lost_control_stop"
            break

    rows = simulation.rows
    if not rows:
        raise RuntimeError("simulation produced no samples")
    output_folder = OUTPUT_ROOT / scenario
    output_folder.mkdir(parents=True, exist_ok=True)
    csv_path = output_folder / "px4_mirror_transition.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    altitude = np.asarray([row["altitude_m"] for row in rows])
    speed = np.asarray([row["airspeed_mps"] for row in rows])
    pitch = np.asarray([row["pitch_deg"] for row in rows])
    times = np.asarray([row["time_s"] for row in rows])
    stall_speed = study.stall_check_speed(aircraft, study.ControlMargins())
    alpha = np.asarray([state_value for state_value in [r["pitch_deg"] for r in rows]])
    altitude_loss = max(0.0, TARGET_ALTITUDE_M - float(np.min(altitude)))
    altitude_gain = max(0.0, float(np.max(altitude)) - TARGET_ALTITUDE_M)
    completed_transition = (rows[-1]["mode"] == "FW"
                            and abs(rows[-1]["tilt_elevation_deg"]) < 2.0)
    summary = {
        "scenario": scenario,
        "aircraft_signature": study.aircraft_signature(aircraft),
        "mass_kg": aircraft.mass,
        "component_mass_sum_kg": sum(value for _, value in aircraft.component_masses_kg),
        "wind_tunnel_thrust_table_preserved": aircraft.wind_tunnel_thrust,
        "rotor_max_thrust_caps_n": caps.tolist(),
        "simulation_duration_s": float(times[-1]),
        "stop_reason": stop_reason,
        "final_mode": rows[-1]["mode"],
        "final_airspeed_mps": float(speed[-1]),
        "final_tilt_elevation_deg": float(rows[-1]["tilt_elevation_deg"]),
        "transition_complete": bool(completed_transition),
        "altitude_loss_m": float(altitude_loss),
        "altitude_gain_m": float(altitude_gain),
        "maximum_abs_pitch_deg": float(np.max(np.abs(pitch))),
        "maximum_abs_pitch_rate_deg_s": float(np.max(np.abs(np.rad2deg(
            [row["pitch_rate_rad_s"] for row in rows])))),
        "allocation_saturated_fraction": float(np.mean([row["allocation_saturated"] for row in rows])),
        "stall_check_speed_mps": float(stall_speed),
        "propulsion_limit_basis": "measured wind-tunnel thrust-vs-inflow curve at reference RPM",
        "interpretation": "Propulsion uses the wind-tunnel thrust curve and reference RPM.",
    }
    with (output_folder / "summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)

    figure, axes = plt.subplots(4, 1, figsize=(10.5, 11), sharex=True, constrained_layout=True)
    axes[0].plot(times, speed, color="#1177aa", label="Airspeed")
    axes[0].axhline(TARGET_SPEED_MPS, color="#555", ls="--", lw=1, label="30 m/s target")
    axes[0].set_ylabel("Speed (m/s)")
    axes[1].plot(times, [row["tilt_elevation_deg"] for row in rows], color="#e87519")
    axes[1].set_ylabel("Front rotor elevation (deg)")
    axes[1].set_ylim(-3, 93)
    axes[2].plot(times, altitude - TARGET_ALTITUDE_M, color="#17804d")
    axes[2].axhline(-3, color="#a33", ls="--", lw=0.9)
    axes[2].axhline(3, color="#a33", ls="--", lw=0.9)
    axes[2].set_ylabel("Altitude change (m)")
    axes[3].plot(times, [row["front_pair_thrust_n"] for row in rows], label="Front pair")
    axes[3].plot(times, [row["rear_pair_thrust_n"] for row in rows], label="Rear pair")
    axes[3].plot(times, [row["wing_lift_n"] for row in rows], label="Wing lift")
    axes[3].set_ylabel("Lift / thrust (N)")
    axes[3].set_xlabel("Time (s)")
    axes[3].legend(ncol=3, fontsize=8)
    figure.suptitle(f"PX4-inspired 6-DOF transition · {scenario.replace('_', ' ')}")
    from scripts.corridor_plots import save_figure

    save_figure(figure, output_folder / "px4_mirror_transition.png", dpi=170)
    plt.close(figure)
    print(json.dumps(summary, indent=2))
    print(f"CSV: {csv_path}")
    print(f"Figure: {output_folder / 'px4_mirror_transition.png'}")
    return summary, rows


def main():
    from scripts.result_viewer import open_result

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=("wind_tunnel", "control_only"), default="wind_tunnel",
                        help="control_only is a compatibility alias; both use the wind-tunnel thrust model")
    parser.add_argument("--no-open", action="store_true", help="save figures without opening them")
    args = parser.parse_args()
    run(args.scenario)
    if not args.no_open:
        open_result(OUTPUT_ROOT / args.scenario / "px4_mirror_transition.png")


if __name__ == "__main__":
    main()
