"""Optimize a longitudinal tiltrotor transition and plot its model outputs."""

import argparse
import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import casadi as ca
import matplotlib
import numpy as np
from scipy.optimize import brentq

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.configuration.aircraft_parameters import load_aircraft_parameters
from src.dynamics.nacelle import tilt_deg_from_deflection_rad
from src.aero.wing_polar import wing_lift_drag_coefficients
from scripts.transition_study import LOW_SPEED_FULL_LOAD, hover_thrust_check, study_limits, trim_point, trim_guess
from src.configuration.aircraft_models import build_aircraft_dynamics
from src.dynamics.transition_trajectory import longitudinal_loads, RPM_PER_RAD_S
from src.dynamics.rotor import thrust_at_speed_and_inflow
from scripts.result_viewer import open_result
from scripts.corridor_plots import save_figure

OUTPUT = PROJECT_ROOT / "results" / "trajectory"


AIRCRAFT = load_aircraft_parameters()
if len(AIRCRAFT.motor_positions) != 4 or sum(position[3] for position in AIRCRAFT.motor_positions) != 2:
    raise ValueError("the reduced pair-thrust optimizer requires two tilting and two fixed rotors")
MASS_KG = AIRCRAFT.mass
WING_AREA_M2 = AIRCRAFT.wing_area
RHO_KG_M3 = AIRCRAFT.air_density
CL0 = AIRCRAFT.wing_lift_coefficient_zero
CL_ALPHA = AIRCRAFT.wing_lift_slope
MAX_ALPHA_RAD = np.deg2rad(AIRCRAFT.wing_stall_angle_deg)
VTAIL_LIMIT_RAD = AIRCRAFT.vtail_max_deflection_rad
CD0 = AIRCRAFT.wing_drag_coeff
ASPECT_RATIO = AIRCRAFT.wing_aspect_ratio
OSWALD_EFFICIENCY = AIRCRAFT.oswald_efficiency
MAX_PAIR_THRUST_N = 2 * AIRCRAFT.max_thrust_per_rotor
MAX_REAR_PAIR_THRUST_N = MAX_PAIR_THRUST_N * (
    1.0 - AIRCRAFT.rear_thrust_reserve_fraction
)
MAX_TILT_RATE_RAD_S = AIRCRAFT.max_tilt_rate
INITIAL_ALTITUDE_M = 100.0
MIN_ALTITUDE_M = 90.0
TARGET_SPEED_MPS = 20.0
DURATION_S = 30.0
SEGMENTS = 60
DT_S = DURATION_S / SEGMENTS
GRAVITY_MPS2 = AIRCRAFT.gravity
SCHEDULE_MIN_FORWARD_TILT_DEG = 15.0
SCHEDULE_MIN_FORWARD_TILT_RAD = np.deg2rad(SCHEDULE_MIN_FORWARD_TILT_DEG)
PRE_ACCELERATION_SEGMENTS = int(
    np.ceil(
        SCHEDULE_MIN_FORWARD_TILT_RAD
        / (MAX_TILT_RATE_RAD_S * DT_S)
    )
) + 1


def _validate_motor_speed_limit_fraction(motor_speed_limit_fraction):
    if (
        not np.isfinite(motor_speed_limit_fraction)
        or not 0.0 < motor_speed_limit_fraction <= 1.0
    ):
        raise ValueError("motor speed limit fraction must be in (0, 1]")
    return float(motor_speed_limit_fraction)


def build_transition_schedule_reference(time_s):
    """Reference a one-second nacelle pre-tilt before forward acceleration."""
    time_s = np.asarray(time_s, dtype=float)
    pre_acceleration_time_s = PRE_ACCELERATION_SEGMENTS * DT_S
    speed_fraction = np.clip(
        (time_s - pre_acceleration_time_s)
        / (DURATION_S - pre_acceleration_time_s),
        0.0,
        1.0,
    )
    speed_reference = TARGET_SPEED_MPS * speed_fraction
    tilt_reference = np.interp(
        time_s,
        [0.0, DT_S, pre_acceleration_time_s, DURATION_S],
        [0.0, 0.0, SCHEDULE_MIN_FORWARD_TILT_RAD, np.pi / 2.0],
    )
    return speed_reference, tilt_reference


def _omega_for_thrust(thrust, inflow, limit):
    """Invert the measured thrust curve at the requested axial inflow."""
    if thrust < 0 or not np.isfinite(thrust) or not np.isfinite(inflow):
        raise ValueError("thrust and inflow must be finite, thrust nonnegative")
    def residual(omega):
        return float(thrust_at_speed_and_inflow(
            AIRCRAFT.wind_tunnel_thrust, omega, AIRCRAFT.thrust_reference_omega, inflow,
        )) - thrust
    if thrust <= 1e-9:
        return 0.0
    if residual(limit) < -1e-7:
        raise RuntimeError("transition solution exceeds the configured rotor RPM limit")
    if residual(limit) <= 0:
        return limit
    return brentq(residual, 0.0, limit, xtol=1e-9)


def add_rotor_speed_outputs(data, motor_speed_limit_fraction=1.0):
    """Recover per-rotor RPM and reject thrust outside the active limits."""
    factor = _validate_motor_speed_limit_fraction(motor_speed_limit_fraction)
    front = np.asarray(data["tilting_pair_thrust_n"], dtype=float)
    rear = np.asarray(data["fixed_pair_thrust_n"], dtype=float)
    if front.shape != rear.shape or front.ndim != 1 or not all(
        np.all(np.isfinite(values) & (values >= 0)) for values in (front, rear)
    ):
        raise ValueError("pair thrust histories must be same-shaped, finite, and non-negative")
    front_limit = AIRCRAFT.rotor_omega_limit * factor
    rear_limit = front_limit * np.sqrt(1.0 - AIRCRAFT.rear_thrust_reserve_fraction)
    # A thrust-only request represents the static calibration condition.
    flow_keys = ("vx_mps", "vz_mps", "tilt_rad", "alpha_rad")
    if any(key in data for key in flow_keys) and not all(key in data for key in flow_keys):
        raise ValueError("velocity, tilt and angle of attack are required together")
    if all(key in data for key in flow_keys):
        vx, vz, tilt, alpha = (np.asarray(data[key], dtype=float) for key in flow_keys)
        if any(values.shape != front.shape or not np.all(np.isfinite(values))
               for values in (vx, vz, tilt, alpha)):
            raise ValueError("flow histories must be finite and match the thrust histories")
        speed = np.hypot(vx, vz)
        front_inflow = speed * np.sin(tilt - alpha)
        rear_inflow = -speed * np.sin(alpha)
    else:
        front_inflow = rear_inflow = np.zeros_like(front)
    result = dict(data)
    for name, thrust, inflow, limit in (
        ("front", front, front_inflow, front_limit),
        ("rear", rear, rear_inflow, rear_limit),
    ):
        rpm = RPM_PER_RAD_S * np.array([
            _omega_for_thrust(value / 2, velocity, limit)
            for value, velocity in zip(thrust, inflow)
        ])
        result[f"{name}_rotor_rpm"] = rpm
        result[f"{name}_rpm_limit"] = np.full_like(rpm, limit * RPM_PER_RAD_S)
        result[f"{name}_rpm_margin"] = limit * RPM_PER_RAD_S - rpm
    return result


LOAD = longitudinal_loads(AIRCRAFT, LOW_SPEED_FULL_LOAD, exact_kinematics=True, diagnostics=True)


def _loads_at_rpm(vx, vz, tilt, front_omega, rear_omega, pitch, tail):
    return LOAD(ca.vertcat(vx, vz, 0, pitch, 0), ca.vertcat(tilt, front_omega, rear_omega, tail))


def longitudinal_dynamics(vx, vz, tilt, tilting_pair_thrust, fixed_pair_thrust,
                          alpha_rad=0.0, vtail_deflection_rad=0.0):
    """Evaluate the shared rigid-body longitudinal loads from numeric pair thrusts."""
    speed = np.hypot(vx, vz)
    path = np.arctan2(vz, vx) if speed else 0.0
    pitch = path + alpha_rad
    front_omega = _omega_for_thrust(tilting_pair_thrust / 2, speed * np.sin(tilt - alpha_rad),
                                   AIRCRAFT.rotor_omega_limit)
    rear_omega = _omega_for_thrust(fixed_pair_thrust / 2, -speed * np.sin(alpha_rad),
                                  AIRCRAFT.rotor_omega_limit)
    y = np.asarray(_loads_at_rpm(vx, vz, tilt, front_omega, rear_omega, pitch,
                                 vtail_deflection_rad)).ravel()
    return _diagnostics(vx, vz, tilt, pitch, alpha_rad, y)


def _diagnostics(vx, vz, tilt, pitch, alpha, y):
    speed = np.hypot(vx, vz)
    pressure = 0.5 * RHO_KG_M3 * speed**2
    front, rear = y[5:7]
    vertical_force = MASS_KG * (GRAVITY_MPS2 + y[1])
    clean_cl, _ = wing_lift_drag_coefficients(
        alpha, cl_zero=CL0, lift_slope_per_rad=CL_ALPHA, stall_angle_rad=MAX_ALPHA_RAD,
        cd_zero=CD0, aspect_ratio=ASPECT_RATIO, oswald_efficiency=OSWALD_EFFICIENCY,
        cd_90=AIRCRAFT.wing_drag_coeff_90,
    )
    return {
        "airspeed": speed,
        "alpha_rad": alpha,
        "flight_path_angle": np.arctan2(vz, vx) if speed else 0.0,
        "lift_coefficient": float(clean_cl) if speed >= 0.5 else np.nan,
        "dynamic_pressure": pressure,
        "lift": y[8], "drag": y[18],
        "tail_lift_n": y[19], "tail_drag_n": y[20],
        "tail_vertical_force_n": y[11],
        "force_x_body": y[16], "force_z_body": y[17],
        "force_x_ned": MASS_KG * y[0], "force_z_ned": -vertical_force,
        "acceleration_x": y[0], "acceleration_up": y[1], "pitch": pitch,
        "wing_lift_vertical_n": y[9], "wing_drag_vertical_n": y[10],
        "rotor_inplane_vertical_n": y[21], "fuselage_vertical_n": y[22],
        "front_vertical_thrust_n": front * np.cos(tilt - pitch),
        "front_horizontal_thrust_n": front * np.sin(tilt - pitch),
        "fixed_vertical_thrust_n": rear * np.cos(pitch),
        "fixed_horizontal_thrust_n": -rear * np.sin(pitch),
        "wing_pitch_moment_n_m": y[12], "vtail_pitch_moment_n_m": y[15],
        "rotor_pitch_moment_n_m": y[13] + y[14], "pitch_moment_n_m": y[2],
        "required_vertical_force_n": vertical_force,
        "vertical_support_margin_n": MASS_KG * y[1],
        "vertical_force_balance_residual_n": (
            y[9] + y[10] + y[11] + y[21] + y[22]
            + front * np.cos(tilt - pitch) + rear * np.cos(pitch) - vertical_force
        ),
    }


def solve_transition(motor_speed_limit_fraction=1.0):
    """Optimize a quasi-steady pitch-balanced transition with shared plant loads."""
    from dataclasses import replace
    factor = _validate_motor_speed_limit_fraction(motor_speed_limit_fraction)
    limits = study_limits(AIRCRAFT)
    limits = replace(limits, front_omega=limits.front_omega * factor,
                     rear_omega=limits.rear_omega * factor)
    hover = hover_thrust_check(AIRCRAFT, limits)
    if hover["max_total_thrust_n"] < hover["weight_n"]:
        raise RuntimeError("Insufficient hover thrust at the configured rotor RPM limits")
    dynamics = build_aircraft_dynamics(AIRCRAFT, low_speed_full_load_mps=LOW_SPEED_FULL_LOAD)
    hover_trim = trim_point(dynamics, limits, 0, 0)
    if not hover_trim["feasible"]:
        raise RuntimeError("No feasible hover trim satisfies pitch-moment balance")
    pitch0, front0, rear0, tail0 = trim_guess(hover_trim)

    opti = ca.Opti()
    n = SEGMENTS + 1
    vx = opti.variable(n)
    vz = opti.variable(n)
    height = opti.variable(n)
    tilt = opti.variable(n)
    pitch = opti.variable(n)
    tail = opti.variable(n)
    front = opti.variable(n) * AIRCRAFT.rotor_omega_limit
    rear = opti.variable(n) * AIRCRAFT.rotor_omega_limit
    peak_loss = opti.variable()
    load = LOAD.map(n)(ca.vertcat(vx.T, vz.T, height.T, pitch.T, ca.MX.zeros(1, n)),
                       ca.vertcat(tilt.T, front.T, rear.T, tail.T))
    ax, az, moment = (load[i, :].T for i in range(3))

    opti.subject_to(vx[0] == 0)
    opti.subject_to(vz[0] == 0)
    opti.subject_to(height[0] == INITIAL_ALTITUDE_M)
    opti.subject_to(tilt[0] == 0)
    opti.subject_to(tail[0] == 0)
    opti.subject_to(ax[0] == 0)
    opti.subject_to(az[0] == 0)
    opti.subject_to(vx[-1] == TARGET_SPEED_MPS)
    opti.subject_to(vz[-1] == 0)
    opti.subject_to(height[-1] == INITIAL_ALTITUDE_M)
    opti.subject_to(tilt[-1] == np.pi / 2)
    opti.subject_to(ax[-1] == 0)
    opti.subject_to(az[-1] == 0)
    opti.subject_to(moment == 0)
    opti.subject_to(opti.bounded(0, vx, TARGET_SPEED_MPS))
    opti.subject_to(opti.bounded(-4, vz, 4))
    opti.subject_to(opti.bounded(MIN_ALTITUDE_M, height, 110))
    opti.subject_to(opti.bounded(0, tilt, np.pi / 2))
    opti.subject_to(opti.bounded(-np.deg2rad(limits.pitch_limit_deg), pitch, np.deg2rad(limits.pitch_limit_deg)))
    # Angle of attack is undefined at hover. Apply the clean-wing stall constraint
    # progressively as the wing begins to carry the aircraft.
    speed = ca.sqrt(vx**2 + vz**2 + 1e-12)
    u_body = vx * ca.cos(pitch) + vz * ca.sin(pitch)
    w_body = vx * ca.sin(pitch) - vz * ca.cos(pitch)
    incidence_allowance = ca.fmax(4-speed, 0)
    opti.subject_to(ca.fabs(w_body) <= np.tan(MAX_ALPHA_RAD) * u_body + incidence_allowance)
    opti.subject_to(opti.bounded(-limits.tail_rad, tail, limits.tail_rad))
    opti.subject_to(opti.bounded(0, front, limits.front_omega))
    opti.subject_to(opti.bounded(0, rear, limits.rear_omega))
    opti.subject_to(opti.bounded(-3, ax, 3))
    opti.subject_to(opti.bounded(-2, az, 2))
    tilt_rate = ca.diff(tilt) / DT_S
    opti.subject_to(opti.bounded(0, tilt_rate, MAX_TILT_RATE_RAD_S))
    opti.subject_to(tilt_rate[0] == 0)
    opti.subject_to(tilt_rate[-1] == 0)
    opti.subject_to(vx[1:PRE_ACCELERATION_SEGMENTS + 1] == 0)
    opti.subject_to(tilt[PRE_ACCELERATION_SEGMENTS] >= SCHEDULE_MIN_FORWARD_TILT_RAD)
    opti.subject_to(opti.bounded(-np.deg2rad(limits.pitch_rate_deg_s), ca.diff(pitch)/DT_S,
                                  np.deg2rad(limits.pitch_rate_deg_s)))
    opti.subject_to(opti.bounded(-np.deg2rad(limits.tail_rate_deg_s), ca.diff(tail)/DT_S,
                                  np.deg2rad(limits.tail_rate_deg_s)))
    for omega in (front, rear):
        slew = limits.motor_slew_rpm_s / RPM_PER_RAD_S
        opti.subject_to(opti.bounded(-slew, ca.diff(omega)/DT_S, slew))
    opti.subject_to(ca.diff(vx) >= 0)
    opti.subject_to(ca.diff(vx) == ax[:-1] * DT_S)
    opti.subject_to(ca.diff(vz) == az[:-1] * DT_S)
    opti.subject_to(ca.diff(height) == 0.5 * (vz[:-1] + vz[1:]) * DT_S)
    opti.subject_to(peak_loss >= 0)
    opti.subject_to(peak_loss >= INITIAL_ALTITUDE_M - height)

    time = np.linspace(0, DURATION_S, n)
    reference_speed, reference_tilt = build_transition_schedule_reference(time)
    ratio = AIRCRAFT.rotor_omega_limit
    opti.minimize(10 * peak_loss + 0.5 * ca.sumsqr((height-INITIAL_ALTITUDE_M)/10)
                  + ca.sumsqr((vx-reference_speed)/TARGET_SPEED_MPS)
                  + 0.3 * ca.sumsqr((tilt-reference_tilt)/(np.pi/2))
                  + 0.1 * ca.sumsqr(tilt_rate/MAX_TILT_RATE_RAD_S)
                  + 0.1 * ca.sumsqr(ca.diff(pitch))
                  + 0.1 * ca.sumsqr(tail/limits.tail_rad)
                  + 0.2 * (ca.sumsqr(ca.diff(front)/ratio) + ca.sumsqr(ca.diff(rear)/ratio))
                  + 0.1 * (ca.sumsqr(front/ratio) + ca.sumsqr(rear/ratio)))
    guesses = []
    seed = (pitch0, front0, rear0, tail0)
    for v, t in zip(reference_speed, reference_tilt):
        trim = trim_point(dynamics, limits, v, t, (seed,))
        if trim["feasible"]:
            seed = trim_guess(trim)
        guesses.append(seed)
    guess = np.asarray(guesses)
    for var, initial in ((vx, reference_speed), (vz, np.zeros(n)),
                         (height, np.full(n, INITIAL_ALTITUDE_M)), (tilt, reference_tilt),
                         (pitch, guess[:,0]), (front, guess[:,1]), (rear, guess[:,2]),
                         (tail, guess[:,3]), (peak_loss, 1)):
        opti.set_initial(var, initial)
    opti.solver("ipopt", {"expand": True, "print_time": False},
                {"print_level": 0, "max_iter": 2000, "tol": 1e-6,
                 "acceptable_tol": 1e-5})
    try:
        solution = opti.solve()
    except RuntimeError as error:
        raise RuntimeError(f"No converged transition satisfies the shared force and pitch-moment balance ({opti.stats().get('return_status')})") from error
    def values(variable):
        return np.asarray(solution.value(variable), dtype=float).ravel()
    speed_x, speed_z = values(vx), values(vz)
    pitch_values = values(pitch)
    front_values, rear_values = values(front), values(rear)
    result = {
        "time_s": time, "vx_mps": speed_x, "vz_mps": speed_z,
        "altitude_m": values(height), "tilt_rad": values(tilt),
        "alpha_rad": pitch_values - np.arctan2(speed_z, speed_x),
        "pitch_rad": pitch_values, "vtail_deflection_rad": values(tail),
        "tilt_rate_rad_s": np.append(values(tilt_rate), 0.0),
        "tilting_pair_thrust_n": np.maximum(values(load[5,:]), 0),
        "fixed_pair_thrust_n": np.maximum(values(load[6,:]), 0),
        "max_altitude_loss_m": max(0.0, INITIAL_ALTITUDE_M - min(values(height))),
    }
    stationary = np.hypot(speed_x, speed_z) < 1e-6
    result["alpha_rad"][stationary] = pitch_values[stationary]
    # Keep the actual optimized RPM controls, including spinning rotors producing
    # zero thrust at high advance ratio.
    for name, omega, limit in (("front", front_values, limits.front_omega),
                               ("rear", rear_values, limits.rear_omega)):
        if np.any(~np.isfinite(omega)) or np.any(omega < -1e-5) or np.any(omega > limit + 1e-5):
            raise RuntimeError("transition solution exceeds the configured rotor RPM limit")
        result[f"{name}_rotor_rpm"] = np.clip(omega, 0, limit) * RPM_PER_RAD_S
        result[f"{name}_rpm_limit"] = np.full(n, limit * RPM_PER_RAD_S)
        result[f"{name}_rpm_margin"] = result[f"{name}_rpm_limit"] - result[f"{name}_rotor_rpm"]
    return result


def add_model_outputs(data):
    model_keys = (
        "airspeed",
        "flight_path_angle",
        "lift_coefficient",
        "lift",
        "drag",
        "force_x_body",
        "force_z_body",
        "force_x_ned",
        "force_z_ned",
        "acceleration_x",
        "acceleration_up",
        "pitch",
        "wing_lift_vertical_n",
        "wing_drag_vertical_n",
        "rotor_inplane_vertical_n",
        "fuselage_vertical_n",
        "front_vertical_thrust_n",
        "front_horizontal_thrust_n",
        "fixed_vertical_thrust_n",
        "fixed_horizontal_thrust_n",
        "required_vertical_force_n",
        "vertical_support_margin_n",
        "vertical_force_balance_residual_n",
        "tail_lift_n",
        "tail_drag_n",
        "tail_vertical_force_n",
        "wing_pitch_moment_n_m",
        "vtail_pitch_moment_n_m",
        "rotor_pitch_moment_n_m",
        "pitch_moment_n_m",
    )
    outputs = {key: np.empty_like(data["time_s"]) for key in model_keys}
    for index in range(data["time_s"].size):
        vx, vz, tilt, alpha, pitch, tail, front, rear = (
            data[key][index] for key in ("vx_mps", "vz_mps", "tilt_rad", "alpha_rad",
                                         "pitch_rad", "vtail_deflection_rad",
                                         "front_rotor_rpm", "rear_rotor_rpm")
        )
        y = np.asarray(_loads_at_rpm(vx, vz, tilt, front/RPM_PER_RAD_S, rear/RPM_PER_RAD_S,
                                     pitch, tail)).ravel()
        point = _diagnostics(vx, vz, tilt, pitch, alpha, y)
        for key in model_keys:
            outputs[key][index] = float(point[key])
    return {**data, **outputs}


def plot_results(data):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    time = data["time_s"]
    tilt_deg = tilt_deg_from_deflection_rad(data["tilt_rad"])

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes[0, 0].plot(time, tilt_deg, label="Optimized")
    _, schedule_tilt_reference = build_transition_schedule_reference(time)
    axes[0, 0].plot(
        time,
        tilt_deg_from_deflection_rad(schedule_tilt_reference),
        "--",
        label="Pre-tilt schedule reference",
    )
    cosine = 45.0 * (1.0 + np.cos(np.pi * time / DURATION_S))
    axes[0, 0].plot(time, cosine, ":", label="Cosine reference")
    axes[0, 0].set_ylabel("Tilt (deg)")
    axes[0, 0].set_title("Optimized tilt schedule")
    axes[0, 0].legend()

    axes[0, 1].plot(
        time,
        -np.rad2deg(data["tilt_rate_rad_s"]),
        color="tab:orange",
    )
    axes[0, 1].axhline(
        np.rad2deg(MAX_TILT_RATE_RAD_S),
        color="black",
        linestyle=":",
        label="Rate limit",
    )
    axes[0, 1].axhline(-np.rad2deg(MAX_TILT_RATE_RAD_S), color="black", linestyle=":")
    axes[0, 1].set_ylabel("Tilt rate (deg/s)")
    axes[0, 1].set_title("Actuator-rate constraint")
    axes[0, 1].legend()

    axes[1, 0].plot(time, data["vx_mps"], label="Forward speed")
    axes[1, 0].plot(time, data["vz_mps"], label="Vertical speed")
    schedule_speed_reference, _ = build_transition_schedule_reference(time)
    axes[1, 0].plot(
        time,
        schedule_speed_reference,
        "--",
        label="Delayed speed reference",
    )
    axes[1, 0].axhline(TARGET_SPEED_MPS, color="black", linestyle=":", label="Target")
    axes[1, 0].set_ylabel("Velocity (m/s)")
    axes[1, 0].set_title("Optimized velocity")
    axes[1, 0].legend()

    axes[1, 1].plot(time, data["altitude_m"], color="tab:green")
    axes[1, 1].axhline(MIN_ALTITUDE_M, color="red", linestyle=":", label="Altitude floor")
    axes[1, 1].axhline(INITIAL_ALTITUDE_M, color="black", linestyle="--", label="Start/target")
    axes[1, 1].set_ylabel("Altitude (m)")
    axes[1, 1].set_title("Optimized altitude")
    axes[1, 1].legend()

    for axis in axes.flat:
        axis.set_xlabel("Time (s)")
        axis.grid(True, alpha=0.3)
    fig.suptitle("Optimized longitudinal transition corridor")
    fig.tight_layout()
    save_figure(fig,
        OUTPUT / "optimized_longitudinal_transition.png",
        dpi=160,
        bbox_inches="tight",
    )
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes[0, 0].plot(time, data["tilting_pair_thrust_n"], label="Tilting pair")
    axes[0, 0].plot(time, data["fixed_pair_thrust_n"], label="Fixed pair")
    axes[0, 0].plot(
        time,
        data["front_horizontal_thrust_n"],
        label="Front pair horizontal component",
    )
    axes[0, 0].axhline(MAX_PAIR_THRUST_N, color="black", linestyle=":")
    axes[0, 0].set_ylabel("Pair thrust (N)")
    axes[0, 0].set_title("Rotor thrust and front horizontal component")
    axes[0, 0].legend()

    axes[0, 1].plot(time, data["lift"], label="Lift")
    axes[0, 1].plot(time, data["drag"], label="Drag")
    axes[0, 1].set_ylabel("Aerodynamic force (N)")
    axes[0, 1].set_title("Wing forces")
    axes[0, 1].legend()

    axes[1, 0].plot(time, data["force_x_body"], label="Body X")
    axes[1, 0].plot(time, data["force_z_body"], label="Body Z")
    axes[1, 0].set_ylabel("Body force (N)")
    axes[1, 0].set_title("Resultant body-axis forces")
    axes[1, 0].legend()

    axes[1, 1].plot(time, data["acceleration_x"], label="Forward")
    axes[1, 1].plot(time, data["acceleration_up"], label="Upward")
    axes[1, 1].set_ylabel("Acceleration (m/s²)")
    axes[1, 1].set_title("Inertial acceleration")
    axes[1, 1].legend()

    for axis in axes.flat:
        axis.set_xlabel("Time (s)")
        axis.grid(True, alpha=0.3)
    fig.suptitle("Optimized force and acceleration curves")
    fig.tight_layout()
    save_figure(fig,
        OUTPUT / "optimized_transition_force_curves.png",
        dpi=160,
        bbox_inches="tight",
    )
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    axes[0].plot(time, np.where(data["airspeed"] >= 0.5, np.rad2deg(data["alpha_rad"]), np.nan), label="Angle of attack")
    axes[0].axhline(
        np.rad2deg(MAX_ALPHA_RAD),
        color="red",
        linestyle=":",
        label="Configured stall-angle limit",
    )
    axes[0].set_ylabel("Angle (deg)")
    axes[0].set_title("Angle of attack (stall bound applies above 4 m/s)")
    axes[0].legend()

    axes[1].plot(time, data["wing_lift_vertical_n"], label="Wing lift, vertical")
    axes[1].plot(time, data["wing_drag_vertical_n"], label="Wing drag, vertical")
    axes[1].plot(time, data["front_vertical_thrust_n"], label="Front thrust, vertical")
    axes[1].plot(time, data["fixed_vertical_thrust_n"], label="Rear thrust, vertical")
    axes[1].plot(time, data["tail_vertical_force_n"], label="V-tail, vertical")
    axes[1].plot(time, data["rotor_inplane_vertical_n"] + data["fuselage_vertical_n"], label="Rotor in-plane and fuselage")
    axes[1].plot(
        time,
        data["required_vertical_force_n"],
        "k--",
        label="Required vertical force",
    )
    axes[1].set_ylabel("Vertical force (N)")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_title("Wing/rotor vertical-support contributions")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    axes[0].grid(True, alpha=0.3)
    fig.tight_layout()
    save_figure(fig,
        OUTPUT / "optimized_transition_lift_support.png",
        dpi=160,
        bbox_inches="tight",
    )
    plt.close(fig)

    csv_columns = (
        "time_s",
        "nacelle_angle_deg",
        "nacelle_rate_deg_s",
        "alpha_rad",
        "vtail_deflection_rad",
        "vx_mps",
        "vz_mps",
        "altitude_m",
        "tilting_pair_thrust_n",
        "fixed_pair_thrust_n",
        "front_rotor_rpm",
        "front_rpm_limit",
        "front_rpm_margin",
        "rear_rotor_rpm",
        "rear_rpm_limit",
        "rear_rpm_margin",
        "airspeed",
        "lift_coefficient",
        "lift",
        "drag",
        "tail_lift_n",
        "tail_drag_n",
        "tail_vertical_force_n",
        "wing_pitch_moment_n_m",
        "vtail_pitch_moment_n_m",
        "rotor_pitch_moment_n_m",
        "pitch_moment_n_m",
        "wing_lift_vertical_n",
        "wing_drag_vertical_n",
        "rotor_inplane_vertical_n",
        "fuselage_vertical_n",
        "front_vertical_thrust_n",
        "front_horizontal_thrust_n",
        "fixed_vertical_thrust_n",
        "fixed_horizontal_thrust_n",
        "required_vertical_force_n",
        "vertical_support_margin_n",
        "vertical_force_balance_residual_n",
        "force_x_body",
        "force_z_body",
        "acceleration_x",
        "acceleration_up",
        "pitch",
    )
    csv_data = data | {
        "nacelle_angle_deg": tilt_deg,
        "nacelle_rate_deg_s": -np.rad2deg(data["tilt_rate_rad_s"]),
    }
    with open(
        OUTPUT / "optimized_transition_curves.csv",
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.writer(file)
        writer.writerow(csv_columns)
        writer.writerows(
            [csv_data[key][index] for key in csv_columns]
            for index in range(data["time_s"].size)
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-open", action="store_true", help="save figures without opening them")
    args = parser.parse_args()
    try:
        data = add_model_outputs(solve_transition())
    except RuntimeError as error:
        raise SystemExit(str(error)) from error
    plot_results(data)
    print(f"Maximum altitude loss: {data['max_altitude_loss_m']:.3f} m")
    print(f"Minimum altitude: {data['altitude_m'].min():.3f} m")
    print(f"Final airspeed: {data['vx_mps'][-1]:.3f} m/s")
    print(f"Maximum tilt rate: {np.rad2deg(np.max(np.abs(data['tilt_rate_rad_s']))):.3f} deg/s")
    print(f"Maximum absolute angle of attack above 4 m/s: {np.rad2deg(np.max(np.abs(data['alpha_rad'][data['airspeed'] >= 4]))):.3f} deg")
    print(f"Maximum wing lift: {data['lift'].max():.3f} N")
    print(
        f"Maximum absolute pitch-moment residual: "
        f"{np.abs(data['pitch_moment_n_m']).max():.3e} N m"
    )
    print(
        f"Maximum V-tail deflection: "
        f"{np.rad2deg(np.max(np.abs(data['vtail_deflection_rad']))):.3f} deg "
        f"(limit +/-{np.rad2deg(VTAIL_LIMIT_RAD):.2f} deg)"
    )
    print(
        f"Maximum front rotor RPM: {data['front_rotor_rpm'].max():.1f} / "
        f"{data['front_rpm_limit'][0]:.1f}"
    )
    print(
        f"Maximum rear rotor RPM: {data['rear_rotor_rpm'].max():.1f} / "
        f"{data['rear_rpm_limit'][0]:.1f} (reserve-adjusted limit)"
    )
    print(
        f"Minimum RPM margins: front={data['front_rpm_margin'].min():.1f}, "
        f"rear={data['rear_rpm_margin'].min():.1f}"
    )
    print(
        "Maximum vertical force-balance residual: "
        f"{np.abs(data['vertical_force_balance_residual_n']).max():.3e} N"
    )
    print("Propulsion constraint: measured wind-tunnel thrust curve and reference RPM limit")
    print(f"Saved results in {OUTPUT}")
    print(
        "Model scope: still-air symmetric flight with shared aerodynamic loads, "
        "V-tail rate limits, and quasi-steady pitch-moment balance. "
        "Pitch rotational dynamics and gust response require dynamic replay."
    )
    if not args.no_open:
        for name in ("optimized_longitudinal_transition.png", "optimized_transition_force_curves.png",
                     "optimized_transition_lift_support.png"):
            open_result(OUTPUT / name)


if __name__ == "__main__":
    main()
