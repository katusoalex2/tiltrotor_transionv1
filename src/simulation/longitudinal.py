"""Longitudinal (symmetric) flight of the configured tiltrotor with actuator dynamics.

The loads are the CasADi longitudinal model (src.dynamics.transition_trajectory.
longitudinal_loads with exact kinematics), which matches the rigid-body model to
round-off for symmetric flight, including the rotor in-plane force, the V-tail
in the wing wake and the tail pitch damping. Here it gets first-order actuators
with saturation and rate limits, and one fixed RK4 step is compiled into a
single CasADi function, so a simulation step costs one call.

State   x = [north (m), height (m), vx (m/s), vz (m/s, up), pitch (rad), pitch rate (rad/s),
             front pair rotor speed (rad/s), rear pair rotor speed (rad/s),
             symmetric V-tail (rad), front-rotor deflection from vertical (rad)]
Command u = [front rotor speed, rear rotor speed, V-tail, front-rotor deflection]
Wind    w = [horizontal (m/s, + along north = tailwind), vertical (m/s, + up)]

Not modelled: rotor inflow change from pitch rate (rotor pitch damping, about
-1 N m per rad/s in hover), ground effect, sensor noise and delays.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import casadi as ca
import numpy as np

from src.dynamics.transition_trajectory import longitudinal_loads

STATE_NAMES = ("north_m", "height_m", "vx_mps", "vz_mps", "pitch_rad", "pitch_rate_rad_s",
               "front_omega", "rear_omega", "vtail_rad", "tilt_rad")
N_STATE = len(STATE_NAMES)
LOAD_OUTPUTS = ("ax", "az", "moment", "alpha", "alpha_eff", "front_pair_thrust_n", "rear_pair_thrust_n",
                "arm", "wing_lift_n", "wing_lift_up_n", "wing_drag_up_n", "tail_up_n", "wing_moment",
                "front_moment", "rear_moment", "tail_moment")


@dataclass(frozen=True)
class ActuatorDynamics:
    """First-order actuators (assumed values; replace with bench measurements)."""

    motor_time_constant_s: float = 0.05            # 15-inch propeller with its ESC
    servo_time_constant_s: float = 0.03            # V-tail servos
    servo_rate_limit_rad_s: float = float(np.deg2rad(400.0))
    tilt_time_constant_s: float = 0.10             # tilt servo
    tilt_rate_limit_rad_s: float | None = None     # None: the aircraft's max_tilt_rate


@dataclass(frozen=True)
class ActuatorLimits:
    """Physical actuator ranges: rotor speeds (rad/s) and V-tail deflection (rad)."""

    front_omega_max: float
    rear_omega_max: float
    tail_max_rad: float
    tilt_min_rad: float = 0.0
    tilt_max_rad: float = float(np.pi / 2)

    def lower(self) -> np.ndarray:
        return np.array([0.0, 0.0, -self.tail_max_rad, self.tilt_min_rad])

    def upper(self) -> np.ndarray:
        return np.array([self.front_omega_max, self.rear_omega_max, self.tail_max_rad, self.tilt_max_rad])


@dataclass
class LongitudinalPlant:
    aircraft: object
    limits: ActuatorLimits
    actuators: ActuatorDynamics = field(default_factory=ActuatorDynamics)
    dt: float = 0.01
    low_speed_full_load_mps: float = 2.5

    def __post_init__(self):
        aircraft, act = self.aircraft, self.actuators
        self.load = longitudinal_loads(aircraft, self.low_speed_full_load_mps, exact_kinematics=True)
        tilt_rate = aircraft.max_tilt_rate if act.tilt_rate_limit_rad_s is None else act.tilt_rate_limit_rad_s
        self.tilt_rate_limit = float(tilt_rate)
        self.inertia = float(aircraft.inertia_yy)
        x, u, w = ca.SX.sym("x", N_STATE), ca.SX.sym("u", 4), ca.SX.sym("w", 2)
        rhs = self._rhs(x, u, w)
        self.rhs = ca.Function("rhs", [x, u, w], [rhs])
        h = self.dt
        k1 = self.rhs(x, u, w)
        k2 = self.rhs(x + 0.5 * h * k1, u, w)
        k3 = self.rhs(x + 0.5 * h * k2, u, w)
        k4 = self.rhs(x + h * k3, u, w)
        self.step_function = ca.Function("rk4", [x, u, w], [x + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)])
        loads = self.load(self._load_state(x, w), self._load_control(x))
        self.output_function = ca.Function("outputs", [x, w], [loads])
        self.jacobians = ca.Function("jacobians", [x, u, w], [ca.jacobian(rhs, x), ca.jacobian(rhs, u),
                                                             ca.jacobian(rhs, w)])

    # -- model ---------------------------------------------------------------
    @staticmethod
    def _load_state(x, w):
        return ca.vertcat(x[2] - w[0], x[3] - w[1], x[1], x[4], x[5])

    @staticmethod
    def _load_control(x):
        return ca.vertcat(x[9], x[6], x[7], x[8])

    def _rhs(self, x, u, w):
        act, lim = self.actuators, self.limits
        loads = self.load(self._load_state(x, w), self._load_control(x))
        front_cmd = ca.fmin(ca.fmax(u[0], 0.0), lim.front_omega_max)
        rear_cmd = ca.fmin(ca.fmax(u[1], 0.0), lim.rear_omega_max)
        tail_cmd = ca.fmin(ca.fmax(u[2], -lim.tail_max_rad), lim.tail_max_rad)
        tilt_cmd = ca.fmin(ca.fmax(u[3], lim.tilt_min_rad), lim.tilt_max_rad)
        tail_rate = ca.fmin(ca.fmax((tail_cmd - x[8]) / act.servo_time_constant_s, -act.servo_rate_limit_rad_s),
                            act.servo_rate_limit_rad_s)
        tilt_rate = ca.fmin(ca.fmax((tilt_cmd - x[9]) / act.tilt_time_constant_s, -self.tilt_rate_limit),
                            self.tilt_rate_limit)
        return ca.vertcat(
            x[2], x[3], loads[0], loads[1], x[5], loads[2] / self.inertia,
            (front_cmd - x[6]) / act.motor_time_constant_s, (rear_cmd - x[7]) / act.motor_time_constant_s,
            tail_rate, tilt_rate,
        )

    # -- use -------------------------------------------------------------------
    def step(self, x: np.ndarray, command: np.ndarray, wind: np.ndarray) -> np.ndarray:
        return np.asarray(self.step_function(x, command, wind)).ravel()

    def outputs(self, x: np.ndarray, wind: np.ndarray) -> dict[str, float]:
        values = np.asarray(self.output_function(x, wind)).ravel()
        return dict(zip(LOAD_OUTPUTS, map(float, values)))

    def linearize(self, x: np.ndarray, command: np.ndarray, wind=np.zeros(2)):
        """(A, B, E): d(rhs)/dx, d(rhs)/du, d(rhs)/dw at a point (inside the saturations)."""
        a, b, e = self.jacobians(x, command, wind)
        return np.asarray(a), np.asarray(b), np.asarray(e)


def air_data(x: np.ndarray, wind: np.ndarray) -> dict[str, float]:
    """Measured quantities (perfect sensors) from the plant state and the wind."""
    vx, vz = x[2] - wind[0], x[3] - wind[1]
    speed = float(np.hypot(vx, vz))
    return {
        "airspeed_mps": speed,
        "forward_airspeed_mps": float(vx),   # signed: negative when the air comes from behind
        "air_path_rad": float(np.arctan2(vz, vx)) if speed > 1e-6 else 0.0,
        "ground_speed_mps": float(x[2]),
        "height_m": float(x[1]),
        "climb_rate_mps": float(x[3]),
        "pitch_rad": float(x[4]),
        "pitch_rate_rad_s": float(x[5]),
        "front_omega": float(x[6]),
        "rear_omega": float(x[7]),
        "vtail_rad": float(x[8]),
        "tilt_rad": float(x[9]),
        "elevation_deg": float(90.0 - np.rad2deg(x[9])),
    }


def hover_like_state(height_m: float, trim: dict, *, speed_mps: float = 0.0, tilt_rad: float = 0.0) -> np.ndarray:
    """Plant state at a scheduled trim (pitch, rotor speeds, V-tail) flying level at ``speed_mps``."""
    return np.array([0.0, height_m, speed_mps, 0.0, trim["pitch_rad"], 0.0, trim["front_omega"],
                     trim["rear_omega"], trim["vtail_rad"], tilt_rad])
