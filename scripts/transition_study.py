"""Build the static (quasi-steady) transition corridor from trim physics.

No trajectory optimisation is performed. Every corridor point is a steady
longitudinal trim of the full rigid-body model (rotors with in-plane drag,
measured wind-tunnel thrust-vs-inflow, wing with rotor slipstream, fuselage drag,
V-tail in the wing wake, and reference-RPM limit), in level flight or along a
fixed flight-path angle, using the wind-tunnel thrust curve.

Outputs (results/static_trim/):
* the physical (trimmable) corridor and its upper/lower boundaries,
* the usable corridor: trims that keep control margins (RPM headroom, V-tail
  and pitch reserve, wing stall margin, pitch acceleration in both directions),
* a trim schedule over the grid (tail-centred trim, wing share,
  pitch authority) for gain scheduling, and trim maps of it.

Boundaries are located by trim continuation and bisection. Grid columns and
boundary searches run in parallel worker processes; several corridors (for
sensitivity or climb/descent studies) can share one worker pool.
"""

import sys
from pathlib import Path

# Add project root to path for imports
_project_root = Path(__file__).resolve().parents[1]
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

import csv
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import casadi as ca
import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.optimize import linprog, lsq_linear

from src.configuration.aircraft_models import build_aircraft_dynamics
from src.configuration.aircraft_parameters import AircraftParameters, load_aircraft_parameters
from src.dynamics.nacelle import (
    CRUISE_TILT_DEG, TILT_CONVENTION, deflection_rad_from_tilt_deg,
    tilt_deg_from_deflection_deg, tilt_deg_from_deflection_rad,
)
from src.dynamics.state import AircraftState
from src.dynamics.transition import solve_longitudinal_trim
from src.dynamics.transition_trajectory import (
    RPM_PER_RAD_S,
    TransitionLimits,
    longitudinal_loads,
    rotor_thrust_coefficients,
)


RESULTS = Path(__file__).resolve().parents[1] / "results"
OUTPUT = RESULTS / "static_trim"
TARGET_SPEED = 30.0
DURATION = 32.0
TRIM_TOLERANCE = 0.005
LOW_SPEED_FULL_LOAD = 2.5
GRID_SPEEDS_MPS = range(0, 61)  # covers the upper boundary (max ~59 m/s)


def study_limits(aircraft):
    """Use measured wind-tunnel reference RPM as the ceiling, without electrical derating."""
    front_omega = aircraft.rotor_omega_limit
    return TransitionLimits(
        front_omega=front_omega,
        rear_omega=front_omega * np.sqrt(1.0 - aircraft.rear_thrust_reserve_fraction),
        tail_rad=aircraft.vtail_max_deflection_rad - np.deg2rad(1.0),
        pitch_limit_deg=aircraft.max_pitch_attitude_deg,
    )


def aircraft_signature(aircraft):
    return hashlib.sha256(json.dumps(asdict(aircraft), sort_keys=True).encode("utf-8")).hexdigest()


def hover_thrust_check(aircraft, limits):
    """Estimate hover support from the static wind-tunnel thrust at reference RPM."""
    if not aircraft.wind_tunnel_thrust or len(aircraft.wind_tunnel_thrust) == 0:
        raise ValueError("Wind tunnel thrust data is required for hover check")
    
    weight = aircraft.mass * aircraft.gravity
    static_thrust_per_motor = aircraft.wind_tunnel_thrust[0][1]
    max_total_thrust_n = 2 * static_thrust_per_motor * (
        (limits.front_omega / aircraft.thrust_reference_omega)**2
        + (limits.rear_omega / aircraft.thrust_reference_omega)**2
    )
    
    return {
        "weight_n": weight,
        "max_total_thrust_n": max_total_thrust_n,
        "thrust_per_motor_n": static_thrust_per_motor,
        "unrestricted_total_thrust_n": 4 * static_thrust_per_motor,
        "data_source": "wind-tunnel static thrust at reference RPM; electrical limits excluded",
        "reference_rpm": aircraft.thrust_reference_omega * RPM_PER_RAD_S,
    }


def trim_guess(trim):
    return (
        np.deg2rad(trim["alpha_deg"]),
        trim["front_motor_rpm"] / RPM_PER_RAD_S,
        trim["rear_motor_rpm"] / RPM_PER_RAD_S,
        np.deg2rad(trim["tail_deflection_deg"]),
    )


def pitch_bounds_deg(limits, flight_path=0.0):
    """Pitch attitude bounds of a trim: the attitude limit, intersected with the clean-wing
    angle-of-attack bound (pitch = angle of attack + flight-path angle) when one is set."""
    low, high = -limits.pitch_limit_deg, limits.pitch_limit_deg
    if limits.alpha_limit_deg is not None:
        path = float(np.rad2deg(flight_path))
        low, high = max(low, path - limits.alpha_limit_deg), min(high, path + limits.alpha_limit_deg)
    return low, high


def trim_point(dynamics, limits, speed, tilt, seeds=(), *, retry_residual=0.1, tail_preference=0.0,
               flight_path=0.0, acceleration=0.0):
    """Trim one point, trying the given neighbour seeds first, then the default seed.

    Front and rear pair speeds are redundant for pitch trim, so the solver can
    stall on one branch of rear speed. If the best attempt is close
    (residual below ``retry_residual``), it is retried from the same pitch,
    front speed and tail angle with several rear speeds.

    With ``tail_preference`` > 0 the trim closest to a neutral V-tail is
    selected (see solve_longitudinal_trim) and then polished without the
    preference, so the returned trim balances exactly. ``flight_path`` is the
    flight-path angle in radians (positive = climb); ``acceleration`` (m/s^2,
    along the path) makes it a quasi-steady accelerating trim.
    """
    bounds = tuple(float(bound) for bound in np.deg2rad(pitch_bounds_deg(limits, flight_path)))

    def solve(seed, weight=tail_preference, rear_cap=None):
        return solve_longitudinal_trim(
            dynamics, float(speed), float(tilt),
            tail_limit_rad=limits.tail_rad, max_rotor_omega=limits.front_omega,
            max_rear_rotor_omega=limits.rear_omega if rear_cap is None else rear_cap,
            residual_tolerance=TRIM_TOLERANCE,
            initial_guess=seed, pitch_bounds_rad=bounds,
            tail_preference_weight=weight, flight_path_angle_rad=float(flight_path),
            acceleration_mps2=float(acceleration),
        )

    best = None
    for seed in (*seeds, None):
        result = solve(seed)
        if best is None or result["max_normalized_residual"] < best["max_normalized_residual"]:
            best = result
        if best["feasible"]:
            break
    if not best["feasible"] and best["max_normalized_residual"] < retry_residual:
        pitch, front, _rear, tail = trim_guess(best)
        for fraction in (0.95, 0.6, 0.25):
            result = solve((pitch, front, fraction * limits.rear_omega, tail))
            if result["max_normalized_residual"] < best["max_normalized_residual"]:
                best = result
            if best["feasible"]:
                break
    if tail_preference > 0.0 and best["max_normalized_residual"] < retry_residual:
        polished = None
        preferred = trim_guess(best)
        if preferred[2] <= 0.02 * limits.rear_omega:
            # The preferred trim has the rear rotors stopped: keep them stopped while polishing,
            # so numerical drift does not spin them up to a few hundred RPM.
            polished = solve(preferred, 0.0, rear_cap=max(preferred[2], 1e-3 * limits.rear_omega))
            if not polished["feasible"]:
                polished = None
        if polished is None:
            polished = solve(preferred, 0.0)
        if polished["max_normalized_residual"] <= best["max_normalized_residual"] or polished["feasible"]:
            best = polished
    return best


BOUNDARY_ELEVATIONS_DEG = np.arange(0.0, 90.01, 2.5)
UPPER_BOUNDARY_ELEVATIONS_DEG = BOUNDARY_ELEVATIONS_DEG  # older name
GRID_TILTS_DEG = range(0, 91, 5)  # nacelle deflection from vertical; 0 = hover, 90 = cruise
UPPER_SEARCH_MAX_SPEED = 120.0
UPPER_COARSE_STEP = 2.0
LOWER_COARSE_STEP = 1.0
UPPER_RESOLUTION = 0.1
MAX_SEARCH_STARTS = 6  # grid cells tried as starting points of one boundary search
TAIL_PREFERENCE = 0.02  # weight of the neutral-V-tail preference used for the trim schedule


def trim_cell(aircraft, dynamics, limits, speed, tilt, seeds=(), *, flight_path=0.0, acceleration=0.0):
    """Trim one point against measured-thrust, aerodynamic, and control limits."""
    trim = trim_point(dynamics, limits, speed, tilt, seeds, flight_path=flight_path, acceleration=acceleration)
    return bool(trim["feasible"]), trim, {}


def active_constraints(aircraft, limits, trim, electrical, *, tolerance=0.005, flight_path=0.0):
    """Name the limits that are saturated at a trim point."""
    active = []
    if trim["front_motor_rpm"] >= (1 - tolerance) * limits.front_omega * RPM_PER_RAD_S:
        active.append("front_rpm_limit")
    if trim["rear_motor_rpm"] >= (1 - tolerance) * limits.rear_omega * RPM_PER_RAD_S:
        active.append("rear_rpm_limit")
    if trim["rear_motor_rpm"] <= tolerance * limits.rear_omega * RPM_PER_RAD_S:
        active.append("rear_rotor_off")
    if trim["front_motor_rpm"] <= tolerance * limits.front_omega * RPM_PER_RAD_S:
        active.append("front_rotor_off")
    if abs(trim["tail_deflection_deg"]) >= np.rad2deg(limits.tail_rad) - 0.05:
        active.append("vtail_travel")
    low, high = pitch_bounds_deg(limits, flight_path)
    pitch = trim["alpha_deg"]  # body pitch
    if pitch >= high - 0.05 or pitch <= low + 0.05:
        at_attitude_limit = abs(pitch) >= limits.pitch_limit_deg - 0.05
        active.append("pitch_attitude_bound" if at_attitude_limit else "stall_alpha_bound")
    return active


def feasible_runs(column, key="static_trim_found"):
    """Split one grid column (sorted by speed) into contiguous runs where ``key`` is true."""
    runs, current = [], []
    for row in column:
        if row[key]:
            current.append(row)
        elif current:
            runs.append(current)
            current = []
    if current:
        runs.append(current)
    return runs


def grid_seed(row):
    return (np.deg2rad(row["pitch_deg"]), row["front_rpm_per_motor"] / RPM_PER_RAD_S,
            row["rear_rpm_per_motor"] / RPM_PER_RAD_S, np.deg2rad(row["vtail_deg"]))


def schedule_seed(row):
    return (np.deg2rad(row["schedule_pitch_deg"]), row["schedule_front_rpm"] / RPM_PER_RAD_S,
            row["schedule_rear_rpm"] / RPM_PER_RAD_S, np.deg2rad(row["schedule_vtail_deg"]))


def boundary_state(trim):
    return {
        "pitch_deg": trim["alpha_deg"],
        "front_rpm_per_motor": trim["front_motor_rpm"],
        "rear_rpm_per_motor": trim["rear_motor_rpm"],
        "vtail_deg": trim["tail_deflection_deg"],
    }


# ---------------------------------------------------------------------------
# Control margins: the usable corridor
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ControlMargins:
    """Margins a trim must keep so a controller still has authority around it.

    rpm_headroom          each motor at most (1 - headroom) of its RPM limit
                          (0.10 keeps about 19 % of thrust in reserve)
    vtail_reserve_deg     V-tail travel kept free at trim
    pitch_reserve_deg     pitch attitude kept below the attitude limit
    stall_margin_deg      clean-wing angle of attack kept below stall, applied
                          where the wing matters aerodynamically (see below)
    stall_check_weight_fraction
                          the stall margin applies above the speed at which the
                          whole wing at CL_max could carry this share of weight
    pitch_accel_rad_s2    pitch acceleration the actuators can still produce in
                          each direction at trim, with the vertical force kept
                          within +/-0.1 g (see pitch_authority); times the pitch
                          inertia it is the required moment. 1 rad/s^2
                          (57 deg/s^2) is what a 4 rad/s attitude loop asks for
                          on a 3.6 deg step (theta w^2).
    """

    rpm_headroom: float = 0.10
    vtail_reserve_deg: float = 5.0
    pitch_reserve_deg: float = 5.0
    stall_margin_deg: float = 3.0
    stall_check_weight_fraction: float = 0.25
    pitch_accel_rad_s2: float = 1.0

    def __post_init__(self):
        if not 0.0 <= self.rpm_headroom < 1.0:
            raise ValueError("rpm_headroom must be in [0, 1)")
        if min(self.vtail_reserve_deg, self.pitch_reserve_deg, self.stall_margin_deg, self.pitch_accel_rad_s2) < 0.0:
            raise ValueError("margins cannot be negative")
        if not 0.0 < self.stall_check_weight_fraction <= 1.0:
            raise ValueError("stall_check_weight_fraction must be in (0, 1]")


def required_pitch_moment(aircraft, margins):
    """Pitch moment (N m) the usable corridor requires in each direction: Iyy x required acceleration."""
    return margins.pitch_accel_rad_s2 * aircraft.inertia_yy


def stall_check_speed(aircraft, margins):
    """Speed above which the clean-wing stall margin is enforced.

    It is the speed at which the whole wing at its maximum lift coefficient
    could carry ``stall_check_weight_fraction`` of the weight. Below it the
    wing's aerodynamic loads are small and a stalled wing is benign.
    """
    cl_max = aircraft.wing_lift_coefficient_zero + aircraft.wing_lift_slope * np.deg2rad(aircraft.wing_stall_angle_deg)
    weight = aircraft.mass * aircraft.gravity
    return float(np.sqrt(
        2.0 * margins.stall_check_weight_fraction * weight / (aircraft.air_density * aircraft.wing_area * cl_max)
    ))


def usable_limits(aircraft, limits, margins, speed):
    """Actuator, attitude and angle-of-attack bounds of the usable corridor at ``speed``.

    The pitch attitude keeps the pitch reserve; above the stall-check speed the
    clean-wing angle of attack also keeps the stall margin (``alpha_limit_deg``;
    pitch minus flight-path angle). Returns the tightened limits and whether
    the stall margin applies.
    """
    stall_active = speed >= stall_check_speed(aircraft, margins)
    tight = replace(
        limits,
        front_omega=limits.front_omega * (1.0 - margins.rpm_headroom),
        rear_omega=limits.rear_omega * (1.0 - margins.rpm_headroom),
        tail_rad=limits.tail_rad - np.deg2rad(margins.vtail_reserve_deg),
        pitch_limit_deg=limits.pitch_limit_deg - margins.pitch_reserve_deg,
        alpha_limit_deg=aircraft.wing_stall_angle_deg - margins.stall_margin_deg if stall_active else None,
    )
    if (tight.tail_rad <= 0.0 or tight.pitch_limit_deg <= 0.0
            or (tight.alpha_limit_deg is not None and tight.alpha_limit_deg <= 0.0)):
        raise ValueError("margins leave no V-tail travel, pitch attitude or angle of attack")
    return tight, stall_active


AUTHORITY_VERTICAL_BAND = 0.10  # vertical force may change by this share of the weight (+/-0.1 g)


def pitch_authority(aircraft, dynamics, limits, speed, tilt, trim, *, flight_path=0.0):
    """Nose-up and nose-down pitch moment still available at a trim, in N m.

    The front and rear pair thrusts (as squared speed) and the V-tail are
    linearised around the trim with the rigid-body model. The largest moment
    change in each direction is found within the full actuator limits while
    the vertical force stays within +/-10 % of the weight (+/-0.1 g): in hover
    the collective must stay near the weight, so pitch comes from differential
    thrust; in wing-borne flight a V-tail correction may change the tail lift a
    little, as an elevator does. (Holding the vertical force exactly would
    understate the V-tail in fast flight, where the rear rotors cannot add net
    lift: their slipstream takes as much lift off the wing as they produce.)
    """
    pitch, front, rear, tail = trim_guess(trim)
    lower = np.array([0.0, 0.0, -limits.tail_rad])
    upper = np.array([limits.front_omega**2, limits.rear_omega**2, limits.tail_rad])
    x0 = np.clip(np.array([front**2, rear**2, tail]), lower, upper)
    span = upper - lower
    steps = np.array([0.02, 0.02, np.deg2rad(1.0) / span[2]]) * span
    velocity = float(speed) * np.array([np.cos(flight_path), 0.0, -np.sin(flight_path)])

    def response(x):
        front_omega, rear_omega = np.sqrt(max(x[0], 0.0)), np.sqrt(max(x[1], 0.0))
        state = AircraftState(
            pos=np.array([0.0, 0.0, -100.0]), vel=velocity.copy(),
            att=np.array([0.0, pitch, 0.0]), tilt=float(tilt),
        )
        dynamics.step(state, np.zeros(3), front_omega, front_omega, rear_omega, rear_omega,
                      float(tilt), float(x[2]), float(x[2]), 0.01)
        diagnostic = dynamics.last_diagnostics
        return np.array([-diagnostic["acceleration_ned"][2] * dynamics.mass, diagnostic["moment_body"][1]])

    jacobian = np.empty((2, 3))
    for index in range(3):
        high, low = x0.copy(), x0.copy()
        high[index] = min(x0[index] + steps[index], upper[index])
        low[index] = max(x0[index] - steps[index], lower[index])
        jacobian[:, index] = (response(high) - response(low)) / (high[index] - low[index])
    scaled = jacobian * span  # per unit of each actuator's full range
    bounds = list(zip((lower - x0) / span, (upper - x0) / span))
    band = AUTHORITY_VERTICAL_BAND * aircraft.mass * aircraft.gravity
    vertical = np.vstack((scaled[0], -scaled[0]))
    authority = []
    for sign in (1.0, -1.0):
        result = linprog(-sign * scaled[1], A_ub=vertical, b_ub=[band, band], bounds=bounds, method="highs")
        authority.append(max(0.0, -result.fun) if result.status == 0 else 0.0)
    return authority[0], authority[1]


MARGIN_NAMES = {
    "front_rpm_limit": "front_rpm_headroom",
    "rear_rpm_limit": "rear_rpm_headroom",
    "vtail_travel": "vtail_reserve",
    "pitch_attitude_bound": "pitch_reserve",
    "stall_alpha_bound": "stall_margin",
}


def usable_cell(aircraft, dynamics, limits, margins, speed, tilt, seeds=(), *, flight_path=0.0, acceleration=0.0):
    """Tail-centred trim within the usable limits, plus its pitch authority.

    Returns (usable, trim, info). ``info`` holds the nose-up/nose-down authority
    and the list of margins that are not met.
    """
    tight, _stall_active = usable_limits(aircraft, limits, margins, speed)
    trim = trim_point(dynamics, tight, speed, tilt, seeds, tail_preference=TAIL_PREFERENCE, flight_path=flight_path,
                      acceleration=acceleration)
    info = {"nose_up_nm": np.nan, "nose_down_nm": np.nan, "violations": []}
    if not trim["feasible"]:
        names = [MARGIN_NAMES.get(name, name)
                 for name in active_constraints(aircraft, tight, trim, info, flight_path=flight_path)]
        info["violations"] = names or ["no_trim_within_margins"]
        return False, trim, info
    nose_up, nose_down = pitch_authority(aircraft, dynamics, limits, speed, tilt, trim, flight_path=flight_path)
    info["nose_up_nm"], info["nose_down_nm"] = nose_up, nose_down
    needed = required_pitch_moment(aircraft, margins)
    if nose_up < needed:
        info["violations"].append("nose_up_authority")
    if nose_down < needed:
        info["violations"].append("nose_down_authority")
    return not info["violations"], trim, info


# ---------------------------------------------------------------------------
# Boundary search (continuation + bisection)
# ---------------------------------------------------------------------------

def speed_edge_from(check, explain, speed, seed, *, direction, max_speed, coarse_step, resolution, lookahead=2,
                    barrier=None):
    """March speed from a passing point (up if direction > 0, down otherwise) and
    bisect the first confirmed failure. Returns the last passing speed.

    ``check(speed, seeds)`` returns (ok, trim, info); ``explain(trim, info)``
    names the limits that make a point fail. ``barrier`` is the nearest speed
    in the march direction where the grid found no passing point: the march
    checks it instead of stepping over it, and a failure there counts as
    confirmed (no look-ahead), so a narrow gap the grid shows is kept.
    """
    key = "max_airspeed_mps" if direction > 0 else "min_airspeed_mps"
    clip = (lambda value: min(value, max_speed)) if direction > 0 else (lambda value: max(value, 0.0))
    at_end = (lambda value: value >= max_speed) if direction > 0 else (lambda value: value <= 0.0)

    def towards(value):
        """Clip a target speed and stop it at the barrier."""
        value = clip(value)
        if barrier is not None and direction * (value - barrier) > 0:
            return barrier
        return value

    ok, trim, info = check(speed, (seed,))
    if not ok:
        return None
    good = (speed, trim, info)
    while not at_end(good[0]):
        speed = towards(good[0] + direction * coarse_step)
        ok, trim, info = check(speed, (trim_guess(good[1]),))
        if ok:
            good = (speed, trim, info)
            if barrier is not None and speed == barrier:
                barrier = None  # the grid's failure there was a solver miss
            continue
        bad = (speed, trim, info)
        # A single miss can be a solver branch change; look ahead before accepting it,
        # unless the grid failed at the same speed too.
        recovered, previous = None, speed
        for step in range(1, 0 if speed == barrier else lookahead + 1):
            probe = towards(speed + direction * step * coarse_step)
            if probe == previous:
                break
            previous = probe
            ok, trim, info = check(probe, (trim_guess(good[1]), trim_guess(bad[1])))
            if ok:
                recovered = (probe, trim, info)
                break
        if recovered:
            good = recovered
            continue
        while abs(bad[0] - good[0]) > resolution:
            middle = 0.5 * (good[0] + bad[0])
            ok, trim, info = check(middle, (trim_guess(good[1]),))
            if ok:
                good = (middle, trim, info)
            else:
                bad = (middle, trim, info)
        limiting = explain(bad[1], bad[2]) or explain(good[1], good[2]) or ["force_moment_balance"]
        return {key: good[0], "status": "boundary_found",
                "limiting_constraints": "+".join(limiting),
                "residual_beyond_boundary": bad[1]["max_normalized_residual"]} | boundary_state(good[1])
    status = "search_limit_reached" if direction > 0 else "trims_at_zero_speed"
    return {key: good[0], "status": status, "limiting_constraints": ""} | boundary_state(good[1])


BOUNDARY_KINDS = ("physical_upper", "physical_lower", "usable_upper", "usable_lower")
GAP_SPEED_STEP = 0.5        # m/s, speed step of the gap-closure search
GAP_ANGLE_TOLERANCE = 0.1   # deg, elevation resolution of the gap-closure search


def _point_check(context, kind, tilt):
    """(check, explain) for one corridor kind at one nacelle deflection: ``check(speed, seeds)``
    returns (ok, trim, info) and ``explain(trim, info)`` names the limits that make a point fail."""
    aircraft, dynamics, limits, margins = (context[name] for name in ("aircraft", "dynamics", "limits", "margins"))
    path = context.get("flight_path", 0.0)
    if kind.startswith("usable"):
        def check(speed, seeds):
            return usable_cell(aircraft, dynamics, limits, margins, speed, tilt, seeds, flight_path=path)

        def explain(trim, info):
            return info["violations"]
    else:
        def check(speed, seeds):
            return trim_cell(aircraft, dynamics, limits, speed, tilt, seeds, flight_path=path)

        def explain(trim, info):
            return active_constraints(aircraft, limits, trim, info, flight_path=path)
    return check, explain


def _gap_at(context, kind, elevation, start_speed, seed, stop_speed=0.0):
    """Speeds (top, bottom) of the gap below the main band at ``elevation``, or None.

    Marches down from ``start_speed`` (inside the main band) to ``stop_speed`` in
    GAP_SPEED_STEP steps: the first failing speed is the top of the gap, the next passing
    one its bottom. If nothing passes again, there is no gap above ``stop_speed``.
    """
    check, _ = _point_check(context, kind, deflection_rad_from_tilt_deg(elevation))
    seeds, top = (seed,) if seed is not None else (), None
    for speed in np.arange(start_speed, max(stop_speed, 0.0) - 1e-9, -GAP_SPEED_STEP):
        ok, trim, _info = check(float(speed), seeds)
        if trim["max_normalized_residual"] < 0.1:
            seeds = (trim_guess(trim),)
        if top is None and not ok:
            top = float(speed)
        elif top is not None and ok:
            return top, float(speed)
    return None


def gap_closure(context, kind, lower_rows, upper_rows):
    """Where the gap between the main band and a slower region (the low-speed pocket) closes.

    Between an elevation whose main band has a lower edge above zero speed with a slower
    region below it, and the next elevation up, where the corridor reaches hover, the gap
    narrows and closes. The elevation is found by bisection to GAP_ANGLE_TOLERANCE; the
    point returned is the middle of the gap at the highest elevation that still has one.
    Figures use it to draw the outline around the pocket instead of a straight line
    across it.
    """
    lower = sorted((row for row in lower_rows if np.isfinite(float(row["min_airspeed_mps"]))),
                   key=lambda row: float(row["front_tilt_deg"]))
    closures = []
    for below, above in zip(lower, lower[1:]):
        if below.get("status") != "boundary_found" or above.get("status") != "trims_at_zero_speed":
            continue
        low_angle, high_angle = float(below["front_tilt_deg"]), float(above["front_tilt_deg"])
        edge = float(below["min_airspeed_mps"])
        pocket = [float(row["max_airspeed_mps"]) for row in upper_rows
                  if float(row["front_tilt_deg"]) == low_angle and np.isfinite(float(row["max_airspeed_mps"]))
                  and float(row["max_airspeed_mps"]) < edge]
        if not pocket:
            continue  # no slower region at this elevation: the edge simply turns to zero speed
        seed = (np.deg2rad(float(below["pitch_deg"])), float(below["front_rpm_per_motor"]) / RPM_PER_RAD_S,
                float(below["rear_rpm_per_motor"]) / RPM_PER_RAD_S, np.deg2rad(float(below["vtail_deg"])))
        # The gap lies between the pocket's top speed and the main band's edge, and narrows upwards.
        start, stop = edge + 1.0, max(pocket) - 1.0
        gap = _gap_at(context, kind, low_angle, start, seed, stop)
        if gap is None:
            continue
        while high_angle - low_angle > GAP_ANGLE_TOLERANCE:
            middle = 0.5 * (low_angle + high_angle)
            found = _gap_at(context, kind, middle, start, seed, stop)
            if found is None:
                high_angle = middle
            else:
                low_angle, gap = middle, found
        closures.append({"front_tilt_deg": low_angle, "airspeed_mps": 0.5 * (gap[0] + gap[1]),
                         "gap_top_mps": gap[0], "gap_bottom_mps": gap[1],
                         "limiting_constraints": below.get("limiting_constraints", "")})
    return closures


def boundary_search(context, kind, elevation, column):
    """Upper or lower edge of the physical or usable corridor at one rotor elevation.

    ``column`` is the nearest grid column, sorted by speed. Upper edges are
    found for every separate region of the column; the lower edge for the main
    band (the longest run), falling back to other runs if it does not pass at
    this exact angle.
    """
    tilt = deflection_rad_from_tilt_deg(elevation)
    check, explain = _point_check(context, kind, tilt)
    if kind.startswith("usable"):
        # Usable failures are mostly measured margin violations, not solver misses: look ahead
        # only one step. Gaps the grid shows are kept by the barrier in any case.
        flag, seed_of, lookahead = "usable_with_margins", schedule_seed, 1
    else:
        flag, seed_of, lookahead = "static_trim_found", grid_seed, 2

    runs = feasible_runs(column, flag)
    speeds = [float(row["airspeed_mps"]) for row in column]

    def grid_gap(row, direction):
        """The failing grid speed next to the end of a run, or None at the end of the column."""
        index = speeds.index(float(row["airspeed_mps"])) + direction
        return speeds[index] if 0 <= index < len(speeds) else None

    results = []
    if kind.endswith("upper"):
        reached = -np.inf
        for region, run in enumerate(runs):
            if run[-1]["airspeed_mps"] <= reached:
                continue  # already covered by the previous region's march at this angle
            edge = None
            for row in list(reversed(run))[:MAX_SEARCH_STARTS]:
                if row["airspeed_mps"] <= reached:
                    break
                edge = speed_edge_from(check, explain, float(row["airspeed_mps"]), seed_of(row), direction=1,
                                       max_speed=UPPER_SEARCH_MAX_SPEED, coarse_step=UPPER_COARSE_STEP,
                                       resolution=UPPER_RESOLUTION, lookahead=lookahead,
                                       barrier=grid_gap(run[-1], 1))
                if edge:
                    break
            if edge:
                reached = edge["max_airspeed_mps"]
                results.append({"front_tilt_deg": float(elevation), "region": region} | edge)
    else:
        for run in sorted(runs, key=len, reverse=True):
            edge = None
            for row in run[:MAX_SEARCH_STARTS]:  # slowest first
                edge = speed_edge_from(check, explain, float(row["airspeed_mps"]), seed_of(row), direction=-1,
                                       max_speed=UPPER_SEARCH_MAX_SPEED, coarse_step=LOWER_COARSE_STEP,
                                       resolution=UPPER_RESOLUTION, lookahead=lookahead,
                                       barrier=grid_gap(run[0], -1))
                if edge:
                    break
            if edge:
                results.append({"front_tilt_deg": float(elevation)} | edge)
                break
    return results


# ---------------------------------------------------------------------------
# Parallel execution
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CorridorSetup:
    """What defines one corridor: the aircraft, the control margins and the flight-path angle."""

    aircraft: AircraftParameters
    margins: ControlMargins = ControlMargins()
    flight_path_deg: float = 0.0


_CONTEXT = {}   # models of the setup in use in this process
_CONTEXTS = {}  # models built so far in this process, by setup


def use_setup(setup):
    """Make ``setup`` the current context of this process; its models are built once per process."""
    if setup not in _CONTEXTS:
        aircraft = setup.aircraft
        _CONTEXTS[setup] = dict(
            aircraft=aircraft,
            margins=setup.margins,
            limits=study_limits(aircraft),
            dynamics=build_aircraft_dynamics(aircraft, low_speed_full_load_mps=LOW_SPEED_FULL_LOAD),
            load=longitudinal_loads(aircraft, LOW_SPEED_FULL_LOAD),
            flight_path=float(np.deg2rad(setup.flight_path_deg)),
        )
    _CONTEXT.clear()
    _CONTEXT.update(_CONTEXTS[setup])
    return _CONTEXT


def _init_context(aircraft, margins, flight_path_deg=0.0):
    use_setup(CorridorSetup(aircraft, margins, float(flight_path_deg)))


def worker_count(workers, tasks):
    if workers is None:
        workers = max(1, (os.cpu_count() or 2) - 1)
    platform_limit = 61 if sys.platform == "win32" else tasks
    return max(1, min(int(workers), tasks, platform_limit))


def run_tasks(function, tasks, workers, on_done=None, pool=None):
    """Run ``function(*task)`` for each task: in ``pool`` if given, else in new worker processes
    when workers > 1, else in this process. Results keep the task order."""
    results = [None] * len(tasks)
    if pool is None and workers <= 1:
        for index, task in enumerate(tasks):
            results[index] = function(*task)
            if on_done:
                on_done(index, results[index])
        return results
    if pool is None:
        with ProcessPoolExecutor(max_workers=workers) as own_pool:
            return run_tasks(function, tasks, workers, on_done, own_pool)
    futures = {pool.submit(function, *task): index for index, task in enumerate(tasks)}
    for future in as_completed(futures):
        index = futures[future]
        results[index] = future.result()
        if on_done:
            on_done(index, results[index])
    return results


# ---------------------------------------------------------------------------
# Trim grid
# ---------------------------------------------------------------------------

SCHEDULE_FIELDS = (
    "schedule_pitch_deg", "schedule_front_rpm", "schedule_rear_rpm", "schedule_vtail_deg",
    "schedule_front_pair_thrust_n", "schedule_rear_pair_thrust_n", "wing_vertical_share",
    "nose_up_authority_nm", "nose_down_authority_nm",
)


def _load_state(speed, pitch, flight_path):
    """State of the CasADi longitudinal model: [forward speed, climb rate, height, pitch, pitch rate]."""
    return [speed * np.cos(flight_path), speed * np.sin(flight_path), 0.0, pitch, 0.0]


def _physical_row(aircraft, load, speed, tilt_deg, tilt, ok, trim, flight_path=0.0):
    pitch, front, rear, tail = trim_guess(trim)
    result = np.asarray(load(_load_state(speed, pitch, flight_path), [tilt, front, rear, tail])).ravel()
    return {
        "airspeed_mps": speed,
        "front_tilt_deg": int(tilt_deg_from_deflection_deg(tilt_deg)),
        "static_trim_found": bool(ok),
        "normalized_trim_residual": trim["max_normalized_residual"],
        "forward_force_residual_n": trim["acceleration_ned"][0] * aircraft.mass,
        "vertical_force_residual_up_n": -trim["acceleration_ned"][2] * aircraft.mass,
        "pitch_moment_residual_nm": trim["moment_body"][1],
        "pitch_deg": trim["alpha_deg"],
        "angle_of_attack_deg": trim["alpha_deg"] - np.rad2deg(flight_path) if speed >= 0.5 else np.nan,
        "effective_alpha_deg": np.rad2deg(result[4]) if speed >= 0.5 else np.nan,
        "front_pair_thrust_n": result[5],
        "rear_pair_thrust_n": result[6],
        "front_rpm_per_motor": trim["front_motor_rpm"],
        "rear_rpm_per_motor": trim["rear_motor_rpm"],
        "vtail_deg": trim["tail_deflection_deg"],
        "tail_travel_remaining_deg": aircraft.vtail_max_deflection_deg - abs(trim["tail_deflection_deg"]),
    }


def _schedule_row(aircraft, load, speed, tilt, trim, nose_up, nose_down, flight_path=0.0):
    pitch, front, rear, tail = trim_guess(trim)
    result = np.asarray(load(_load_state(speed, pitch, flight_path), [tilt, front, rear, tail])).ravel()
    return {
        "schedule_pitch_deg": trim["alpha_deg"],
        "schedule_front_rpm": trim["front_motor_rpm"],
        "schedule_rear_rpm": trim["rear_motor_rpm"],
        "schedule_vtail_deg": trim["tail_deflection_deg"],
        "schedule_front_pair_thrust_n": result[5],
        "schedule_rear_pair_thrust_n": result[6],
        # Net vertical wing force (lift and drag, incl. slipstream download) as a share of weight.
        "wing_vertical_share": (result[9] + result[10]) / (aircraft.mass * aircraft.gravity),
        "nose_up_authority_nm": nose_up,
        "nose_down_authority_nm": nose_down,
        # The clean wing's angle of attack is the pitch angle less the flight-path angle.
        "clean_wing_stalled": bool(speed >= 0.5 and abs(trim["alpha_deg"] - np.rad2deg(flight_path))
                                   > aircraft.wing_stall_angle_deg),
    }


def corridor_column(tilt_deg, speeds):
    """Trim every speed of one grid column (runs in a worker process).

    1. Physical trim by continuation up the column, then a backward pass that
       retries a failed cell next to a trimmed faster one.
    2. The usable flag: is there a trim within the usable limits (control margins)?
    3. For trimmed cells, the scheduled trim: the tail-centred trim within the
       physical limits, continued from the previous speed, with its rotor
       thrust, wing share and pitch authority. It is the natural trim branch and
       varies smoothly over the grid. (The trim that meets the margins can differ
       at the corridor edges: where the tail-centred trim breaks a margin, the
       margin check finds a trim with the V-tail deflected to hold, for example,
       the angle of attack at its limit. Scheduling that one would make the
       feedforward jump between neighbouring cells.)
    """
    context = _CONTEXT
    aircraft, dynamics, limits, margins, load = (
        context[name] for name in ("aircraft", "dynamics", "limits", "margins", "load"))
    path = context.get("flight_path", 0.0)
    tilt = np.deg2rad(tilt_deg)
    trims, seed = {}, None
    for speed in speeds:
        trims[speed] = trim_cell(aircraft, dynamics, limits, speed, tilt, (seed,) if seed else (), flight_path=path)
        if trims[speed][0]:
            seed = trim_guess(trims[speed][1])
    seed = None
    for speed in reversed(speeds):
        if trims[speed][0]:
            seed = trim_guess(trims[speed][1])
            continue
        if seed is None:
            continue
        retry = trim_cell(aircraft, dynamics, limits, speed, tilt, (seed,), flight_path=path)
        if retry[0]:
            trims[speed], seed = retry, trim_guess(retry[1])
        else:
            seed = None

    rows, previous_schedule = [], None
    for speed in speeds:
        ok, trim, _ = trims[speed]
        row = _physical_row(aircraft, load, speed, tilt_deg, tilt, ok, trim, path)
        if not ok:
            rows.append(row | {name: np.nan for name in SCHEDULE_FIELDS}
                        | {"clean_wing_stalled": False, "usable_with_margins": False, "margin_limits": ""})
            continue
        seeds = (trim_guess(trim),) if previous_schedule is None else (previous_schedule, trim_guess(trim))
        usable, usable_trim, info = usable_cell(aircraft, dynamics, limits, margins, speed, tilt, seeds,
                                                flight_path=path)
        # Schedule: the tail-centred trim within the physical limits (see the docstring).
        candidate = trim_point(dynamics, limits, speed, tilt, seeds, tail_preference=TAIL_PREFERENCE,
                               flight_path=path)
        if candidate["feasible"]:
            schedule = candidate
        elif usable:
            schedule = usable_trim
        else:
            schedule = trim
        nose_up, nose_down = pitch_authority(aircraft, dynamics, limits, speed, tilt, schedule, flight_path=path)
        previous_schedule = trim_guess(schedule)
        rows.append(row | _schedule_row(aircraft, load, speed, tilt, schedule, nose_up, nose_down,
                                        path)
                    | {"usable_with_margins": bool(usable), "margin_limits": "+".join(info["violations"])})
    return rows


def _column_task(setup, tilt_deg, speeds):
    use_setup(setup)
    return corridor_column(tilt_deg, speeds)


def _boundary_task(setup, kind, elevation, column):
    use_setup(setup)
    return kind, boundary_search(_CONTEXT, kind, elevation, column)


def _boundary_tasks(setup, corridor, elevations_deg):
    """Boundary searches of one corridor; each is seeded from the nearest grid column."""
    by_elevation = {}
    for row in corridor:
        by_elevation.setdefault(row["front_tilt_deg"], []).append(row)
    grid_elevations = np.array(sorted(by_elevation))
    tasks = []
    for elevation in elevations_deg:
        nearest = grid_elevations[np.argmin(abs(grid_elevations - elevation))]
        column = sorted(by_elevation[nearest], key=lambda row: row["airspeed_mps"])
        tasks.extend((setup, kind, float(elevation), column) for kind in BOUNDARY_KINDS)
    return tasks


def _collect_boundaries(results):
    collected = {kind: [] for kind in BOUNDARY_KINDS}
    for kind, rows in results:
        collected[kind].extend(rows)
    for rows in collected.values():
        rows.sort(key=lambda row: (row["front_tilt_deg"], row.get("region", 0)))
    return collected


CORRIDOR_KINDS = ("physical", "usable")


def _closure_task(setup, kind, lower, upper):
    use_setup(setup)
    return gap_closure(_CONTEXT, kind, lower, upper)


def _closure_tasks(setup, boundaries):
    return [(setup, kind, boundaries[f"{kind}_lower"], boundaries[f"{kind}_upper"]) for kind in CORRIDOR_KINDS]


def _store_closures(boundaries, results):
    """Add ``<kind>_gap_closure`` (see gap_closure) to the boundaries."""
    for kind, closures in zip(CORRIDOR_KINDS, results):
        boundaries[f"{kind}_gap_closure"] = closures
    return boundaries


def _progress_printer(enabled, total, label, every=1):
    finished = []

    def report(_index, _result):
        finished.append(_index)
        if enabled and (len(finished) % every == 0 or len(finished) == total):
            print(f"    {label}: {len(finished)}/{total} done", flush=True)

    return report


def static_corridor(aircraft, speeds=None, tilts_deg=GRID_TILTS_DEG, *, margins=None, workers=None, progress=False,
                    flight_path_deg=0.0, pool=None):
    """Trim grid over airspeed and nacelle deflection (see corridor_column)."""
    speeds = list(GRID_SPEEDS_MPS if speeds is None else speeds)
    tilts = list(tilts_deg)
    setup = CorridorSetup(aircraft, margins or ControlMargins(), float(flight_path_deg))
    workers = worker_count(workers, len(tilts))
    if progress:
        print(f"  trim grid: {len(tilts)} rotor angles x {len(speeds)} speeds on {workers} worker(s)", flush=True)
    report = _progress_printer(progress, len(tilts), "rotor angles")
    columns = run_tasks(_column_task, [(setup, tilt, speeds) for tilt in tilts], workers, report, pool)
    return [row for column in columns for row in column]


def corridor_boundaries(aircraft, corridor, elevations_deg=BOUNDARY_ELEVATIONS_DEG, *, margins=None, workers=None,
                        progress=False, flight_path_deg=0.0, pool=None):
    """Physical and usable upper/lower boundaries at each elevation (parallel searches)."""
    setup = CorridorSetup(aircraft, margins or ControlMargins(), float(flight_path_deg))
    tasks = _boundary_tasks(setup, corridor, elevations_deg)
    workers = worker_count(workers, len(tasks))
    if progress:
        print(f"  boundaries: {len(tasks)} searches on {workers} worker(s)", flush=True)
    report = _progress_printer(progress, len(tasks), "boundary searches", every=20)
    boundaries = _collect_boundaries(run_tasks(_boundary_task, tasks, workers, report, pool))
    closure_tasks = _closure_tasks(setup, boundaries)
    if progress:
        print(f"  checking {len(closure_tasks)} corridor gap closures...", flush=True)
    closures = run_tasks(_closure_task, closure_tasks, workers,
                         _progress_printer(progress, len(closure_tasks), "gap closures"), pool)
    return _store_closures(boundaries, closures)


def corridor_cases(setups, speeds, tilts_deg, elevations_deg, *, workers=None, progress=False):
    """Corridors and boundaries of several setups ({name: CorridorSetup}) on one worker pool.

    Returns {name: (corridor rows, boundaries)}. All grid columns run first,
    then all boundary searches, so the workers stay busy across cases.
    """
    names, speeds, tilts = list(setups), list(speeds), list(tilts_deg)
    column_tasks = [(setups[name], tilt, speeds) for name in names for tilt in tilts]
    column_owners = [name for name in names for _tilt in tilts]
    workers = worker_count(workers, len(column_tasks))
    with (ProcessPoolExecutor(max_workers=workers) if workers > 1 else nullcontext()) as pool:
        if progress:
            print(f"  trim grids: {len(names)} cases x {len(tilts)} rotor angles x {len(speeds)} speeds "
                  f"on {workers} worker(s)", flush=True)
        columns = run_tasks(_column_task, column_tasks, workers,
                            _progress_printer(progress, len(column_tasks), "grid columns", every=10), pool)
        corridors = {name: [] for name in names}
        for name, rows in zip(column_owners, columns):
            corridors[name].extend(rows)
        boundary_tasks, owners = [], []
        for name in names:
            tasks = _boundary_tasks(setups[name], corridors[name], elevations_deg)
            boundary_tasks.extend(tasks)
            owners.extend([name] * len(tasks))
        if progress:
            print(f"  boundaries: {len(boundary_tasks)} searches", flush=True)
        results = run_tasks(_boundary_task, boundary_tasks, workers,
                            _progress_printer(progress, len(boundary_tasks), "boundary searches", every=40), pool)
        by_case = {name: [] for name in names}
        for name, result in zip(owners, results):
            by_case[name].append(result)
        collected = {name: _collect_boundaries(by_case[name]) for name in names}
        closure_tasks = [task for name in names for task in _closure_tasks(setups[name], collected[name])]
        if progress:
            print(f"  checking {len(closure_tasks)} corridor gap closures...", flush=True)
        closures = run_tasks(_closure_task, closure_tasks, workers,
                             _progress_printer(progress, len(closure_tasks), "gap closures"), pool)
    for k, name in enumerate(names):
        _store_closures(collected[name], closures[k * len(CORRIDOR_KINDS):(k + 1) * len(CORRIDOR_KINDS)])
    return {name: (corridors[name], collected[name]) for name in names}


def trim_schedule_rows(corridor):
    """Regular-grid trim schedule for gain scheduling (NaN where there is no trim)."""
    rows = []
    for row in sorted(corridor, key=lambda row: (row["front_tilt_deg"], row["airspeed_mps"])):
        rows.append({
            "airspeed_mps": row["airspeed_mps"],
            "front_tilt_deg": row["front_tilt_deg"],
            "trimmable": row["static_trim_found"],
            "usable": row["usable_with_margins"],
            "pitch_deg": row["schedule_pitch_deg"],
            "front_rpm": row["schedule_front_rpm"],
            "rear_rpm": row["schedule_rear_rpm"],
            "vtail_deg": row["schedule_vtail_deg"],
            "front_pair_thrust_n": row["schedule_front_pair_thrust_n"],
            "rear_pair_thrust_n": row["schedule_rear_pair_thrust_n"],
            "wing_vertical_share": row["wing_vertical_share"],
            "nose_up_authority_nm": row["nose_up_authority_nm"],
            "nose_down_authority_nm": row["nose_down_authority_nm"],
            "clean_wing_stalled": row["clean_wing_stalled"],
            "margin_limits": row["margin_limits"],
        })
    return rows


def corridor_connected(cells_by_angle, speed_step=1.0):
    """True if cells link hover at 0 m/s to cruise (0 deg) through neighbouring grid cells.

    ``cells_by_angle`` maps rotor elevation to the speeds of passing cells.
    """
    cells = {(angle, speed) for angle, speeds in cells_by_angle.items() for speed in speeds}
    angles = sorted(cells_by_angle)
    if (90.0, 0.0) not in cells:
        return False
    neighbours_of = {angle: angles[max(i - 1, 0):i] + angles[i + 1:i + 2] for i, angle in enumerate(angles)}
    seen, stack = {(90.0, 0.0)}, [(90.0, 0.0)]
    while stack:
        angle, speed = stack.pop()
        if angle == 0.0:
            return True
        for cell in [(angle, speed - speed_step), (angle, speed + speed_step)] + \
                [(other, speed) for other in neighbours_of[angle]]:
            if cell in cells and cell not in seen:
                seen.add(cell)
                stack.append(cell)
    return False


def _truthy(value):
    return value is True or value == "True"


def corridor_metrics(corridor, boundaries, elevations_deg=None):
    """Headline numbers of one corridor, for the sensitivity and climb/descent studies.

    For the trimmable ("physical") and usable corridors: the minimum speed with
    the rotors forward (0 deg), the maximum speed with them up (90 deg), the
    fastest trim, and the width between the boundaries (main band) averaged
    over the searched elevations and at its narrowest (zero where an elevation
    has no trim). Plus hover current and connectivity.
    """
    metrics = {}
    hover = [row for row in corridor if float(row["front_tilt_deg"]) == 90.0 and float(row["airspeed_mps"]) == 0.0]
    hover_ok = bool(hover) and _truthy(hover[0]["static_trim_found"])
    if hover_ok and "battery_current_a" in hover[0]:
        metrics["hover_battery_current_a"] = float(hover[0]["battery_current_a"])
    metrics["hover_wing_vertical_share"] = float(hover[0]["wing_vertical_share"]) if hover_ok else np.nan
    speeds = sorted({float(row["airspeed_mps"]) for row in corridor})
    step = float(min(np.diff(speeds))) if len(speeds) > 1 else 1.0
    for kind, flag in (("physical", "static_trim_found"), ("usable", "usable_with_margins")):
        top, bottom = {}, {}
        for row in boundaries.get(f"{kind}_upper", []):
            angle = float(row["front_tilt_deg"])
            top[angle] = max(top.get(angle, -np.inf), float(row["max_airspeed_mps"]))
        for row in boundaries.get(f"{kind}_lower", []):
            bottom[float(row["front_tilt_deg"])] = float(row["min_airspeed_mps"])
        angles = sorted({float(angle) for angle in elevations_deg} if elevations_deg is not None
                        else set(top) | set(bottom))
        widths = [max(top[a] - bottom[a], 0.0) if a in top and a in bottom else 0.0 for a in angles]
        span = (angles[-1] - angles[0]) if len(angles) > 1 else 0.0
        metrics[f"{kind}_min_speed_at_0deg_mps"] = bottom.get(0.0, np.nan)
        metrics[f"{kind}_max_speed_at_90deg_mps"] = top.get(90.0, np.nan)
        metrics[f"{kind}_max_speed_mps"] = max(top.values()) if top else np.nan
        metrics[f"{kind}_mean_width_mps"] = float(np.trapezoid(widths, angles) / span) if span else np.nan
        metrics[f"{kind}_min_width_mps"] = float(min(widths)) if widths else np.nan
        cells = {}
        for row in corridor:
            if _truthy(row[flag]):
                cells.setdefault(float(row["front_tilt_deg"]), []).append(float(row["airspeed_mps"]))
        metrics[f"{kind}_points"] = sum(len(value) for value in cells.values())
        metrics[f"{kind}_hover"] = bool(hover) and _truthy(hover[0][flag])
        metrics[f"{kind}_connected"] = corridor_connected(cells, step)
    return metrics


def replay_trajectory(
    aircraft, dynamics, limits, time, motion, controls, *,
    step_s=0.02, planned_full_load_speed=LOW_SPEED_FULL_LOAD, stop_on_limit=False,
    plant_aircraft=None, wind_at=None, tilt_response_s=0.0, tail_reserve_rad=0.0, availability_at=None,
    initialize_from_plan=False,
):
    """Track the plan in the rigid-body integrator using bounded load feedback."""
    load = longitudinal_loads(aircraft, dynamics.aero.low_speed_full_load_mps)
    planned_load = longitudinal_loads(aircraft, planned_full_load_speed)
    plant_load = load if plant_aircraft is None else longitudinal_loads(
        plant_aircraft, dynamics.aero.low_speed_full_load_mps, exact_kinematics=True,
    )
    state_symbol = ca.SX.sym("state", 5)
    actuator_symbol = ca.SX.sym("actuator", 4)
    gradient = ca.Function("load_gradient", [state_symbol, actuator_symbol], [
        ca.jacobian(load(state_symbol, actuator_symbol)[:3], actuator_symbol)[:, 1:],
    ])
    planned_loads = np.asarray(planned_load.map(time.size)(motion, controls))
    motion_rate = np.vstack((
        planned_loads[:2], motion[1], motion[4], planned_loads[2] / aircraft.inertia_yy,
    ))
    reference = CubicHermiteSpline(time, motion.T, motion_rate.T)
    sample_times = np.linspace(0.0, time[-1], int(np.ceil(time[-1] / step_s)) + 1)
    dt = sample_times[1]
    n = len(sample_times)
    actual_motion = np.empty((5, n))
    actual_control = np.empty((4, n))
    actual_load = np.empty((plant_load.size_out(0)[0] + 1, n))
    nominal_state = reference(sample_times).T
    nominal_rate = reference.derivative()(sample_times).T
    nominal_controls = np.vstack([np.interp(sample_times, time, control) for control in controls])
    if initialize_from_plan:
        vx, climb, height, pitch, pitch_rate = motion[:, 0]
        state = AircraftState(
            pos=np.array([0.0, 0.0, -100.0 - height]), vel=np.array([vx, 0.0, -climb]),
            att=np.array([0.0, pitch, 0.0]), omega=np.array([0.0, pitch_rate, 0.0]),
            tilt=float(controls[0, 0]),
        )
    else:
        state = AircraftState(pos=np.array([0.0, 0.0, -100.0]))
    wind = np.zeros(3)
    previous_command = controls[1:, 0].copy()
    tail_bound = limits.tail_rad - tail_reserve_rad
    if not 0 < tail_bound <= limits.tail_rad:
        raise ValueError("tail reserve must be nonnegative and leave usable travel")
    static_lower = np.array([0.0, 0.0, -tail_bound])
    static_upper = np.array([limits.front_omega, limits.rear_omega, tail_bound])
    motor_rate = limits.motor_slew_rpm_s / RPM_PER_RAD_S
    permitted_change = dt * np.array([motor_rate, motor_rate, np.deg2rad(limits.tail_rate_deg_s)])
    command_scale = np.array([200.0, 200.0, 0.04])
    output_weights = np.array([1.0, 2.0, 10.0])
    regularizer = 0.01 * np.eye(3)
    model_discrepancy = 0.0
    for index in range(n):
        actual = np.array([state.vel[0], -state.vel[2], -state.pos[2] - 100.0, state.att[1], state.omega[1]])
        if wind_at is not None:
            wind[0] = wind_at(sample_times[index])
        air_state = actual.copy()
        air_state[0] -= wind[0]
        command = nominal_controls[:, index].copy()
        if tilt_response_s > 0:
            rate = (command[0] - state.tilt) * -np.expm1(-dt / tilt_response_s) / dt
            command[0] = state.tilt + dt * np.clip(rate, -aircraft.max_tilt_rate, aircraft.max_tilt_rate)
        if index:
            error = nominal_state[:, index] - actual
            target = nominal_rate[[0, 1, 4], index].copy()
            target[2] *= aircraft.inertia_yy
            target += [1.0 * error[0], 2.5 * error[1] + error[2],
                       aircraft.inertia_yy * (8.0 * error[4] + 14.0 * error[3])]
            lower = np.maximum(static_lower, previous_command - permitted_change)
            upper = np.minimum(static_upper, previous_command + permitted_change)
            command[1:] = np.clip(command[1:], lower, upper)
            for _ in range(2):
                local_load = np.asarray(load(air_state, command)).ravel()[:3]
                derivative = np.asarray(gradient(air_state, command)) * command_scale
                adjustment = lsq_linear(
                    np.vstack((output_weights[:, None] * derivative, regularizer)),
                    np.r_[output_weights * (target - local_load), np.zeros(3)],
                    bounds=((lower - command[1:]) / command_scale, (upper - command[1:]) / command_scale),
                ).x
                command[1:] += adjustment * command_scale
        previous_command = command[1:]
        applied = command.copy()
        if availability_at is not None:
            applied[1:3] *= np.sqrt(availability_at(sample_times[index]))
        tilt, front, rear, tail = applied
        next_state = dynamics.step(state, wind, front, front, rear, rear, tilt, tail, tail, dt)
        diag = dynamics.last_diagnostics
        forces = np.asarray(plant_load(air_state, applied)).ravel()
        measured = np.array([diag["acceleration_ned"][0], -diag["acceleration_ned"][2], diag["moment_body"][1]])
        model_discrepancy = max(model_discrepancy, float(np.max(np.abs(measured - forces[:3]))))
        forces[:3] = measured
        actual_motion[:, index] = actual
        actual_control[:, index] = command
        actual_load[:-1, index] = forces
        actual_load[-1, index] = (next_state.omega[1] - state.omega[1]) / dt
        if stop_on_limit and (
            abs(actual[4]) > np.deg2rad(limits.pitch_rate_deg_s)
            or abs(measured[0]) > limits.longitudinal_accel_mps2
            or abs(measured[1]) > limits.vertical_accel_mps2
            or abs(actual[2]) > limits.altitude_loss_m
        ):
            return (
                sample_times[:index + 1], actual_motion[:, :index + 1],
                actual_control[:, :index + 1], actual_load[:, :index + 1], model_discrepancy,
            )
        state = next_state
    return sample_times, actual_motion, actual_control, actual_load, model_discrepancy


def pitch_reserve(aircraft, limits, motion, controls, loads, wind):
    cosine = np.maximum(np.cos(controls[0]), 1e-10)
    front_coefficient, rear_coefficient = rotor_thrust_coefficients(
        aircraft, motion[0] - wind, motion[1], motion[3], controls[0],
        front_omega=limits.front_omega, rear_omega=limits.rear_omega,
    )
    front_max = 2 * front_coefficient * limits.front_omega**2
    rear_max = 2 * rear_coefficient * limits.rear_omega**2
    front, rear, arm = loads[5:8]
    nose_up = np.minimum(front_max - front, rear / cosine) * arm
    nose_down = np.minimum(front, (rear_max - rear) / cosine) * arm
    return np.minimum(nose_up, nose_down)


def path_rows(aircraft, limits, time, motion, controls, loads, *, wind_at=None):
    if len(time) < 2:
        time_delta = np.ones_like(time)
    else:
        time_delta = np.diff(time, prepend=time[0] - (time[1] - time[0]))
    rates = np.diff(controls, axis=1, prepend=controls[:, :1]) / time_delta
    wind = np.zeros_like(time) if wind_at is None else np.array([wind_at(t) for t in time])
    speed = np.hypot(motion[0] - wind, motion[1])
    reserve = pitch_reserve(aircraft, limits, motion, controls, loads, wind)
    return [{
        "time_s": time[i],
        "airspeed_mps": speed[i],
        "forward_speed_mps": motion[0, i],
        "wind_along_track_mps": wind[i],
        "climb_rate_mps": motion[1, i],
        "altitude_change_m": motion[2, i],
        "pitch_deg": np.rad2deg(motion[3, i]),
        "pitch_rate_deg_s": np.rad2deg(motion[4, i]),
        "front_tilt_deg": tilt_deg_from_deflection_rad(controls[0, i]),
        "tilt_rate_deg_s": -np.rad2deg(rates[0, i]),
        "front_rpm_per_motor": controls[1, i] * RPM_PER_RAD_S,
        "rear_rpm_per_motor": controls[2, i] * RPM_PER_RAD_S,
        "front_slew_rpm_s": rates[1, i] * RPM_PER_RAD_S,
        "rear_slew_rpm_s": rates[2, i] * RPM_PER_RAD_S,
        "vtail_deg": np.rad2deg(controls[3, i]),
        "vtail_rate_deg_s": np.rad2deg(rates[3, i]),
        "forward_acceleration_mps2": loads[0, i],
        "upward_acceleration_mps2": loads[1, i],
        "pitch_moment_nm": loads[2, i],
        "freestream_alpha_deg": np.rad2deg(loads[3, i]) if speed[i] >= 0.5 else np.nan,
        "effective_alpha_deg": np.rad2deg(loads[4, i]) if speed[i] >= 0.5 else np.nan,
        "net_front_pair_thrust_n": loads[5, i],
        "net_rear_pair_thrust_n": loads[6, i],
        "front_vertical_thrust_n": loads[5, i] * np.cos(controls[0, i] - motion[3, i]),
        "rear_vertical_thrust_n": loads[6, i] * np.cos(motion[3, i]),
        "wing_vertical_lift_n": loads[9, i],
        "wing_vertical_drag_n": loads[10, i],
        "vtail_vertical_force_n": loads[11, i],
        "wing_pitch_moment_nm": loads[12, i],
        "front_pitch_moment_nm": loads[13, i],
        "rear_pitch_moment_nm": loads[14, i],
        "vtail_pitch_moment_nm": loads[15, i],
        "pitch_acceleration_rad_s2": loads[16, i] if len(loads) > 16 else float("nan"),
        "differential_pitch_reserve_nm": reserve[i],
    } for i in range(len(time))]


def write_csv(path, rows, *, fieldnames=None):
    if fieldnames is None:
        fieldnames = list(dict.fromkeys(key for row in rows for key in row))  # union, first-seen order
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, restval="")
        writer.writeheader()
        writer.writerows(rows)


def dynamic_summary(aircraft, limits, rows):
    def peak(key):
        return max(abs(row[key]) for row in rows)

    last = rows[-1]
    wingborne_rows = [row for row in rows if row["airspeed_mps"] >= limits.wingborne_speed_mps]
    effective_stall_margin = aircraft.wing_stall_angle_deg - max(
        abs(row["effective_alpha_deg"]) for row in wingborne_rows
    )
    summary = {
        "altitude_loss_m": max(0.0, -min(row["altitude_change_m"] for row in rows)),
        "altitude_gain_m": max(row["altitude_change_m"] for row in rows),
        "max_climb_or_descent_mps": peak("climb_rate_mps"),
        "max_forward_acceleration_mps2": peak("forward_acceleration_mps2"),
        "max_vertical_acceleration_mps2": peak("upward_acceleration_mps2"),
        "max_pitch_deg": peak("pitch_deg"),
        "max_pitch_rate_deg_s": peak("pitch_rate_deg_s"),
        "max_tilt_rate_deg_s": peak("tilt_rate_deg_s"),
        "max_motor_slew_rpm_s": max(peak("front_slew_rpm_s"), peak("rear_slew_rpm_s")),
        "max_vtail_rate_deg_s": peak("vtail_rate_deg_s"),
        "max_vtail_deg": peak("vtail_deg"),
        "front_rpm_headroom": limits.front_omega * RPM_PER_RAD_S - peak("front_rpm_per_motor"),
        "rear_rpm_headroom": limits.rear_omega * RPM_PER_RAD_S - peak("rear_rpm_per_motor"),
        "minimum_pitch_reserve_nm": min(row["differential_pitch_reserve_nm"] for row in rows),
        "effective_stall_margin_wingborne_deg": effective_stall_margin,
        "effective_alpha_max_below_wingborne_deg": max(
            abs(row["effective_alpha_deg"]) for row in rows if 0.5 <= row["airspeed_mps"] < limits.wingborne_speed_mps
        ),
        "terminal_speed_mps": last["airspeed_mps"],
        "terminal_tilt_deg": last["front_tilt_deg"],
        "terminal_altitude_change_m": last["altitude_change_m"],
        "terminal_climb_rate_mps": last["climb_rate_mps"],
        "terminal_pitch_rate_deg_s": last["pitch_rate_deg_s"],
        "terminal_forward_acceleration_mps2": last["forward_acceleration_mps2"],
    }
    tolerance = 1e-5
    checks = {
        "altitude": max(summary["altitude_loss_m"], summary["altitude_gain_m"]) <= limits.altitude_loss_m + tolerance,
        "climb_rate": summary["max_climb_or_descent_mps"] <= limits.climb_rate_mps + tolerance,
        "forward_acceleration": summary["max_forward_acceleration_mps2"] <= limits.longitudinal_accel_mps2 + tolerance,
        "vertical_acceleration": summary["max_vertical_acceleration_mps2"] <= limits.vertical_accel_mps2 + tolerance,
        "pitch": summary["max_pitch_deg"] <= limits.pitch_limit_deg + tolerance,
        "pitch_rate": summary["max_pitch_rate_deg_s"] <= limits.pitch_rate_deg_s + tolerance,
        "tilt_rate": summary["max_tilt_rate_deg_s"] <= np.rad2deg(aircraft.max_tilt_rate) + tolerance,
        "motor_slew": summary["max_motor_slew_rpm_s"] <= limits.motor_slew_rpm_s + tolerance,
        "vtail_rate": summary["max_vtail_rate_deg_s"] <= limits.tail_rate_deg_s + tolerance,
        "vtail_travel": summary["max_vtail_deg"] <= np.rad2deg(limits.tail_rad) + tolerance,
        "motor_headroom": min(summary["front_rpm_headroom"], summary["rear_rpm_headroom"]) >= -tolerance,
        "pitch_reserve": summary["minimum_pitch_reserve_nm"] >= limits.pitch_reserve_nm - tolerance,
        "stall_margin": effective_stall_margin >= limits.stall_reserve_deg - tolerance,
        "terminal_tracking": (
            abs(last["airspeed_mps"] - TARGET_SPEED) <= 0.15
            and abs(last["front_tilt_deg"] - CRUISE_TILT_DEG) <= tolerance
            and abs(last["altitude_change_m"]) <= 0.15
            and abs(last["climb_rate_mps"]) <= 0.10
            and abs(last["pitch_rate_deg_s"]) <= 1.0
            and abs(last["forward_acceleration_mps2"]) <= 0.15
        ),
    }
    summary["checks"] = checks
    summary["passed"] = all(checks.values())
    return summary


def check_static_path(dynamics, limits, rows, *, stride=1):
    """Re-solve trim at sampled path coordinates without rounding to grid cells."""
    indices = sorted({*range(0, len(rows), stride), len(rows) - 1})
    seed = ()
    for index in indices:
        row = rows[index]
        speed = row["airspeed_mps"]
        tilt = deflection_rad_from_tilt_deg(np.clip(row["front_tilt_deg"], 0, 90))
        motion_seed = (np.deg2rad(row["pitch_deg"]), row["front_rpm_per_motor"] / RPM_PER_RAD_S,
                       row["rear_rpm_per_motor"] / RPM_PER_RAD_S, np.deg2rad(row["vtail_deg"]))
        trim = trim_point(dynamics, limits, speed, tilt, (*seed, motion_seed))
        if trim["feasible"]:
            seed = (trim_guess(trim),)
        row["static_trim_found_at_sample"] = bool(trim["feasible"])
        row["static_trim_residual_at_sample"] = trim["max_normalized_residual"]
    for row in rows:
        row.setdefault("static_trim_found_at_sample", "")
        row.setdefault("static_trim_residual_at_sample", "")
    failed = [rows[index]["time_s"] for index in indices if not rows[index]["static_trim_found_at_sample"]]
    return {"points_checked": len(indices), "trim_found": len(indices) - len(failed), "failed_times_s": failed}


BOUNDARY_FILES = {
    "physical_upper": "upper_boundary.csv",
    "physical_lower": "lower_boundary.csv",
    "usable_upper": "usable_upper_boundary.csv",
    "usable_lower": "usable_lower_boundary.csv",
}


def ensure_static_study(*, workers=None, require_trim=True):
    """Regenerate missing or outdated level-flight inputs before a dependent study."""
    aircraft = load_aircraft_parameters()
    summary_path = OUTPUT / "summary.json"
    files = ("static_corridor.csv", "trim_schedule.csv", *BOUNDARY_FILES.values())
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        summary = {}
    current = (summary.get("aircraft_signature") == aircraft_signature(aircraft)
               and summary.get("flight_path_angle_deg") == 0.0
               and summary.get("tilt_convention") == TILT_CONVENTION)
    blocked = current and summary.get("status") == "hover_thrust_insufficient"
    ready = (current and summary.get("status") == "static_corridor"
             and "boundaries" in summary and all((OUTPUT / name).is_file() for name in files))
    if not (ready or blocked):
        print("Static trim inputs are missing or outdated. Recomputing the full static corridor...", flush=True)
        main(workers=workers, progress=True)
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if require_trim and summary.get("status") == "hover_thrust_insufficient":
        raise SystemExit("The configured aircraft has insufficient hover thrust; see the static trim summary.")
    return summary


def main(grid_speeds=GRID_SPEEDS_MPS, grid_tilts=GRID_TILTS_DEG,
         boundary_elevations=BOUNDARY_ELEVATIONS_DEG, *, margins=None, workers=None, progress=False,
         flight_path_deg=0.0):
    """Compute the corridors, boundaries and trim schedule; write CSV, JSON and PNG files to OUTPUT."""
    margins = margins or ControlMargins()
    aircraft = load_aircraft_parameters()
    limits = study_limits(aircraft)
    OUTPUT.mkdir(parents=True, exist_ok=True)

    hover = hover_thrust_check(aircraft, limits)
    stall_speed = stall_check_speed(aircraft, margins)
    context = {
        "aircraft_signature": aircraft_signature(aircraft),
        "aircraft_mass_kg": aircraft.mass,
        "inertia_yy_kg_m2": aircraft.inertia_yy,
        "flight_path_angle_deg": float(flight_path_deg),
        "wind_tunnel_thrust": aircraft.wind_tunnel_thrust,
        "thrust_reference_rpm": aircraft.thrust_reference_omega * RPM_PER_RAD_S,
        "hover_thrust_check": hover,
        "propulsion_limit_basis": "wind-tunnel thrust-vs-inflow table at reference RPM; no electrical derating",
        "electrical_limits_used_for_feasibility": False,
        "tilt_convention": TILT_CONVENTION,
        "front_rpm_limit": limits.front_omega * RPM_PER_RAD_S,
        "rear_rpm_limit": limits.rear_omega * RPM_PER_RAD_S,
        "vtail_limit_deg": np.rad2deg(limits.tail_rad),
        "pitch_bound_deg": limits.pitch_limit_deg,
        "wing_stall_angle_deg": aircraft.wing_stall_angle_deg,
        "fuselage_drag_area_m2": aircraft.fuselage_drag_area_m2,
        "rotor_inplane_force": {"solidity": aircraft.prop_solidity, "blade_drag_coeff": aircraft.prop_blade_drag_coeff,
                                "mean_blade_pitch_deg": np.rad2deg(aircraft.prop_mean_blade_pitch_rad)},
        "vtail_wake": {"downwash_factor": aircraft.vtail_downwash_factor,
                       "dynamic_pressure_ratio": aircraft.vtail_dynamic_pressure_ratio},
        "trim_tolerance": TRIM_TOLERANCE,
        "low_speed_load_blend_mps": [0.5, LOW_SPEED_FULL_LOAD],
        "control_margins": asdict(margins),
        "required_pitch_moment_nm": required_pitch_moment(aircraft, margins),
        "stall_margin_applies_above_mps": stall_speed,
        "trim_schedule_rule": ("tail-centred trim within the physical limits: V-tail as close to neutral as "
                               "possible, rotors carry the trim moment; the usable flag says whether a trim "
                               "within the control margins exists"),
    }
    if hover["max_total_thrust_n"] < hover["weight_n"]:
        with (OUTPUT / "summary.json").open("w", encoding="utf-8") as stream:
            json.dump(context | {"status": "hover_thrust_insufficient"}, stream, indent=2, default=float)
            stream.write("\n")
        print(f"Corridor blocked: hover thrust {hover['max_total_thrust_n']:.1f} N < weight {hover['weight_n']:.1f} N.")
        return

    grid_speeds, grid_tilts = list(grid_speeds), list(grid_tilts)
    pool_size = worker_count(workers, max(len(grid_tilts), 4 * len(boundary_elevations)))
    pool = ProcessPoolExecutor(max_workers=pool_size) if pool_size > 1 else None  # one pool for both phases
    try:
        corridor = static_corridor(aircraft, grid_speeds, grid_tilts, margins=margins, workers=pool_size,
                                   progress=progress, flight_path_deg=flight_path_deg, pool=pool)
        write_csv(OUTPUT / "static_corridor.csv", corridor)
        trimmed = sum(row["static_trim_found"] for row in corridor)
        usable = sum(row["usable_with_margins"] for row in corridor)
        print(f"Trim grid saved: {trimmed} of {len(corridor)} points trim, {usable} keep the control margins.",
              flush=True)
        boundaries = corridor_boundaries(aircraft, corridor, boundary_elevations, margins=margins, workers=pool_size,
                                         progress=progress, flight_path_deg=flight_path_deg, pool=pool)
    finally:
        if pool is not None:
            pool.shutdown()
    for kind, name in BOUNDARY_FILES.items():
        write_csv(OUTPUT / name, boundaries[kind])
    write_csv(OUTPUT / "trim_schedule.csv", trim_schedule_rows(corridor))

    summary = context | {
        "status": "static_corridor",
        "static_points": len(corridor),
        "static_trim_found": trimmed,
        "usable_points": usable,
        "static_grid_resolution": {
            "airspeed_mps": float(np.diff(list(grid_speeds))[0]) if len(grid_speeds) > 1 else None,
            "tilt_deg": float(np.diff(list(grid_tilts))[0]) if len(grid_tilts) > 1 else None,
        },
        "boundary_resolution_mps": UPPER_RESOLUTION,
        "upper_search_max_speed_mps": UPPER_SEARCH_MAX_SPEED,
        "boundaries": boundaries,
    }
    with (OUTPUT / "summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, default=float)
        stream.write("\n")

    from scripts.corridor_plots import plot_static_corridor, plot_trim_maps

    needed = required_pitch_moment(aircraft, margins)
    plot_static_corridor(OUTPUT / "static_corridor.png", corridor, boundaries, margins=margins,
                         stall_speed=stall_speed, required_moment_nm=needed, flight_path_deg=flight_path_deg)
    plot_trim_maps(OUTPUT / "trim_maps.png", corridor, boundaries, margins=margins, required_moment_nm=needed,
                   flight_path_deg=flight_path_deg)
    print(f"Static corridor saved in {OUTPUT}", flush=True)


if __name__ == "__main__":
    from scripts.static_corridor import main as static_main

    static_main()
