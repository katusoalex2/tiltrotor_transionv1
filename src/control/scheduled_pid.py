"""Scheduled PID + allocation: the baseline longitudinal controller for the dynamic-corridor cases.

Structure (all demands are increments about the scheduled trim):

    speed loop   a_x = a_ref + Kv e_V + Kvi int(e_V)                   (m/s^2, along the path)
    height loop  a_z = h''_ref + Kh e_h + Khd e_h' + Khi int(e_h)        (m/s^2, up)
    steady allocation   [a_x, a_z, 0] -> [d pitch, d front, d rear, d tail]
        (the pitch attitude is used as a force effector: it tilts the thrust in hover and
         sets the wing angle of attack in wing-borne flight; the pitch moment stays balanced)
    attitude protection limits pitch and reallocates the remaining steady demand to the actuators
    pitch loop   q'_dem = Kp (theta_cmd - theta) - Kq q + Ki int(theta_cmd - theta)
    moment allocation   [0, 0, q'_dem] -> [d front, d rear, d tail]   (forces unchanged)
    command = scheduled trim + steady increment + moment increment, clipped to the actuator limits

The schedule (``ScheduleTables``) holds, on the static-corridor grid of airspeed and
front-rotor elevation, the scheduled trim from item 4 (trim_schedule.csv) and the
local control-effectiveness matrix
    B = d[a_x, a_z, q'] / d[pitch, front speed, rear speed, V-tail]
computed exactly from the CasADi model at that trim. Both are interpolated
bilinearly at the measured airspeed and elevation; cells without a trim take the
nearest trimmed cell. Allocation is a scaled minimum-norm (damped) inverse, so an
ineffective actuator (V-tail in hover, a stopped rear rotor) is simply not used.

The front-rotor elevation is not a feedback actuator here: it comes from the
reference (the transition schedule or a fixed cell).

Any other controller can replace this one through the same interface:
    controller.initial_integrators() -> array
    controller.law(measurement, reference, integrators) -> (command[4], integrator_rate, info)
with ``measurement`` from src.simulation.longitudinal.air_data and ``reference`` a dict
(speed_mps, acceleration_mps2, height_m, climb_rate_mps, vertical_acceleration_mps2, tilt_rad).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import casadi as ca
import numpy as np
from scipy.interpolate import NearestNDInterpolator

from src.control.trim_schedule import DEFAULT_SCHEDULE
from src.dynamics.transition_trajectory import longitudinal_loads

RPM_PER_RAD_S = 60.0 / (2.0 * np.pi)
TRIM_FIELDS = ("pitch_rad", "front_omega", "rear_omega", "vtail_rad")


@dataclass(frozen=True)
class PIDGains:
    """Loop gains in acceleration units, so the same numbers apply across the envelope."""

    speed_p: float = 0.5          # 1/s
    speed_i: float = 0.15         # 1/s^2
    height_p: float = 1.6         # 1/s^2   (about 1.3 rad/s, damping 0.95 with height_d)
    height_d: float = 2.4         # 1/s
    height_i: float = 0.6         # 1/s^3   (firm enough to absorb +/-10 % mass and CG errors in a few seconds)
    pitch_p: float = 25.0         # 1/s^2   (5 rad/s, damping 0.8 with pitch_d)
    pitch_d: float = 8.0          # 1/s
    pitch_i: float = 5.0          # 1/s^3
    pitch_limit_deg: float = 20.0           # pitch command limit (attitude limit minus reserve)
    # Reserve three degrees of incidence margin at the commanded attitude. Rotor and tail
    # allocation must compensate when the pitch command is constrained.
    alpha_limit_deg: float | None = 12.0
    alpha_blend_start_mps: float = 4.0
    alpha_protection_speed_mps: float = 8.0
    # |int e_V| (m), |int e_h| (m s), |int e_theta| (rad s). Sized so the integrators can cancel the
    # steady trim error of an aircraft off the nominal model: over the Monte Carlo error ranges (mass
    # and thrust +/-10 %, CG +/-3 cm, aerodynamic errors), an aircraft flying the nominal schedule is
    # left with up to 0.64 m/s^2 along the path, 2.6 m/s^2 vertically and 6.9 rad/s^2 in pitch
    # (tests/test_dynamic_corridor_cases.py checks this). The authorities below are 0.75 m/s^2,
    # 3 m/s^2 and 7.5 rad/s^2.
    integrator_limits: tuple = (5.0, 5.0, 1.5)


class ScheduleTables:
    """Scheduled trim and control effectiveness on the (elevation, airspeed) grid."""

    def __init__(self, aircraft, path: str | Path = DEFAULT_SCHEDULE, *, low_speed_full_load_mps: float = 2.5):
        path = Path(path)
        with path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        self.speeds = np.array(sorted({float(row["airspeed_mps"]) for row in rows}))
        self.elevations = np.array(sorted({float(row["front_tilt_deg"]) for row in rows}))
        load = longitudinal_loads(aircraft, low_speed_full_load_mps, exact_kinematics=True)
        state, control = ca.SX.sym("s", 5), ca.SX.sym("c", 4)
        out = load(state, control)[:3]
        jac = ca.Function("effectiveness", [state, control], [ca.jacobian(out, state), ca.jacobian(out, control)])
        inertia = float(aircraft.inertia_yy)
        # values per grid point: 4 trim values, 12 effectiveness entries, trimmable flag, usable flag
        table = np.full((len(self.elevations), len(self.speeds), 18), np.nan)
        known = []
        for row in rows:
            i = int(np.searchsorted(self.elevations, float(row["front_tilt_deg"])))
            j = int(np.searchsorted(self.speeds, float(row["airspeed_mps"])))
            table[i, j, 16] = 1.0 if row["trimmable"] == "True" else 0.0
            table[i, j, 17] = 1.0 if row["usable"] == "True" else 0.0
            if row["trimmable"] != "True":
                continue
            trim = np.array([np.deg2rad(float(row["pitch_deg"])), float(row["front_rpm"]) / RPM_PER_RAD_S,
                             float(row["rear_rpm"]) / RPM_PER_RAD_S, np.deg2rad(float(row["vtail_deg"]))])
            speed, tilt = float(row["airspeed_mps"]), np.deg2rad(90.0 - float(row["front_tilt_deg"]))
            d_state, d_control = (np.asarray(m) for m in jac([speed, 0.0, 0.0, trim[0], 0.0],
                                                             [tilt, trim[1], trim[2], trim[3]]))
            effectiveness = np.column_stack((d_state[:, 3], d_control[:, 1:]))   # [pitch, front, rear, tail]
            effectiveness[2] /= inertia                                          # moment -> pitch acceleration
            table[i, j, :4] = trim
            table[i, j, 4:16] = effectiveness.ravel()
            known.append((i, j))
        if not known:
            raise ValueError(f"{path} has no trimmed points")
        # Fill cells without a trim from the nearest trimmed cell (normalised speed/elevation distance).
        points = np.array([(self.elevations[i] / 10.0, self.speeds[j] / 2.0) for i, j in known])
        nearest = NearestNDInterpolator(points, np.array([table[i, j, :16] for i, j in known]))
        for i, elevation in enumerate(self.elevations):
            for j, speed in enumerate(self.speeds):
                if np.isnan(table[i, j, 0]):
                    table[i, j, :16] = nearest(elevation / 10.0, speed / 2.0)
        self.table = np.nan_to_num(table, nan=0.0)

    def lookup(self, airspeed_mps: float, elevation_deg: float):
        """(trim[4], B[3x4], trimmable weight, usable weight) by bilinear interpolation (clamped to the grid)."""
        v = float(np.clip(airspeed_mps, self.speeds[0], self.speeds[-1]))
        e = float(np.clip(elevation_deg, self.elevations[0], self.elevations[-1]))
        j = min(int(np.searchsorted(self.speeds, v, side="right")) - 1, len(self.speeds) - 2)
        i = min(int(np.searchsorted(self.elevations, e, side="right")) - 1, len(self.elevations) - 2)
        fv = (v - self.speeds[j]) / (self.speeds[j + 1] - self.speeds[j])
        fe = (e - self.elevations[i]) / (self.elevations[i + 1] - self.elevations[i])
        values = ((1 - fe) * ((1 - fv) * self.table[i, j] + fv * self.table[i, j + 1])
                  + fe * ((1 - fv) * self.table[i + 1, j] + fv * self.table[i + 1, j + 1]))
        return values[:4], values[4:16].reshape(3, 4), values[16], values[17]


def scaled_min_norm(effectiveness: np.ndarray, demand: np.ndarray, scale: np.ndarray, damping: float = 1e-4):
    """Smallest scaled increment du (du / scale minimal) with effectiveness @ du = demand (damped)."""
    scaled = effectiveness * scale
    gram = scaled @ scaled.T
    regulariser = damping * max(float(np.trace(gram)) / len(gram), 1e-12)
    return scale * (scaled.T @ np.linalg.solve(gram + regulariser * np.eye(len(gram)), demand))


class ScheduledPIDController:
    """Scheduled PID + allocation (see the module docstring)."""

    def __init__(self, tables: ScheduleTables, lower: np.ndarray, upper: np.ndarray, gains: PIDGains = PIDGains()):
        self.tables, self.gains = tables, gains
        self.lower, self.upper = np.asarray(lower, float)[:3], np.asarray(upper, float)[:3]
        # Allocation scales: what counts as a "unit" move of each effector.
        self.steady_scale = np.array([np.deg2rad(10.0), 100.0, 100.0, np.deg2rad(10.0)])
        self.moment_scale = self.steady_scale[1:]

    @staticmethod
    def initial_integrators() -> np.ndarray:
        return np.zeros(3)

    def law(self, m: dict, r: dict, z: np.ndarray):
        g = self.gains
        trim, effectiveness, trimmable, usable = self.tables.lookup(m["airspeed_mps"], m["elevation_deg"])
        # Signed forward airspeed: near hover the aircraft can drift backwards, and the
        # airspeed magnitude would then read as forward speed.
        e_speed = r["speed_mps"] - m["forward_airspeed_mps"]
        e_height = r["height_m"] - m["height_m"]
        e_climb = r.get("climb_rate_mps", 0.0) - m["climb_rate_mps"]
        a_x = r.get("acceleration_mps2", 0.0) + g.speed_p * e_speed + g.speed_i * z[0]
        a_z = (r.get("vertical_acceleration_mps2", 0.0) + g.height_p * e_height + g.height_d * e_climb
               + g.height_i * z[1])
        demand = np.array([a_x, a_z, 0.0])
        steady = scaled_min_norm(effectiveness, demand, self.steady_scale)
        pitch_cmd = trim[0] + steady[0]
        attitude_limit = np.deg2rad(g.pitch_limit_deg)
        low, high = -attitude_limit, attitude_limit
        if g.alpha_limit_deg is not None and m["forward_airspeed_mps"] > 0:
            blend = float(np.clip((m["airspeed_mps"] - g.alpha_blend_start_mps)
                                  / max(g.alpha_protection_speed_mps - g.alpha_blend_start_mps, 1e-6), 0, 1))
            blend = blend * blend * (3 - 2 * blend)
            alpha_limit = np.deg2rad(g.alpha_limit_deg)
            protected_low = np.clip(m["air_path_rad"] - alpha_limit, low, high)
            protected_high = np.clip(m["air_path_rad"] + alpha_limit, low, high)
            low = (1 - blend) * low + blend * protected_low
            high = (1 - blend) * high + blend * protected_high
        pitch_limited = not low <= pitch_cmd <= high
        pitch_cmd = float(np.clip(pitch_cmd, low, high))
        if pitch_limited:
            # Reallocate the forces and steady pitch moment with the achievable attitude.
            # Keeping the original rotor increments would assume the discarded wing lift.
            steady[0] = pitch_cmd - trim[0]
            residual = demand - effectiveness[:, 0] * steady[0]
            steady[1:] = scaled_min_norm(effectiveness[:, 1:], residual, self.moment_scale)
        e_pitch = pitch_cmd - m["pitch_rad"]
        pitch_accel = g.pitch_p * e_pitch - g.pitch_d * m["pitch_rate_rad_s"] + g.pitch_i * z[2]
        moment = scaled_min_norm(effectiveness[:, 1:], np.array([0.0, 0.0, pitch_accel]), self.moment_scale)
        raw = trim[1:] + steady[1:] + moment
        command = np.clip(raw, self.lower, self.upper)
        # Clipping counts as saturation only for an effector that does something here (a stopped
        # rear rotor held at zero speed in cruise is not a saturation).
        reach = np.linalg.norm(effectiveness[:, 1:] * self.moment_scale, axis=0)
        effective = reach >= 0.05 * max(float(reach.max()), 1e-12)
        saturated = bool(np.any((np.abs(command - raw) > 1e-9) & effective))
        # Conditional integration (anti-windup): hold the outer integrators while the pitch command or an
        # actuator is limited, the pitch integrator while an actuator is.
        rate = np.array([e_speed, e_height, e_pitch])
        if saturated or pitch_limited:
            rate[:2] = 0.0
        if saturated:
            rate[2] = 0.0
        limits = np.asarray(g.integrator_limits)
        rate = np.where((np.abs(z) >= limits) & (np.sign(rate) == np.sign(z)), 0.0, rate)
        info = {"pitch_cmd_rad": pitch_cmd, "accel_x_cmd": a_x, "accel_z_cmd": a_z, "pitch_accel_cmd": pitch_accel,
                "saturated": saturated, "pitch_limited": pitch_limited, "schedule_trimmable": trimmable,
                "schedule_usable": usable}
        return np.append(command, r["tilt_rad"]), rate, info
