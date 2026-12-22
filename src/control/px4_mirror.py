"""PX4-inspired VTOL transition, parallel rate control, and allocation mirror.

This is a research mirror for this project's simulated V-tail tiltrotor. It
does not emulate PX4 messaging, scheduling, arming checks, or flight software.
Rotor elevation is reported in the project convention: 90 degrees is up and
0 degrees is forward. Internal deflection from vertical uses the opposite
angle, matching ``AircraftState.tilt`` and ``DynamicControlAllocator``.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np
from scipy.optimize import lsq_linear

from src.allocation.allocator import ControlAllocator
from src.dynamics.state import AircraftState


class VtolFlightMode(str, Enum):
    MC = "MC"
    TRANSITION_TO_FW = "TRANSITION_TO_FW"
    FW = "FW"
    TRANSITION_TO_MC = "TRANSITION_TO_MC"


@dataclass(frozen=True)
class QuadchuteLimits:
    minimum_airspeed_mps: float = 8.0
    maximum_pitch_rad: float = np.deg2rad(45.0)
    maximum_body_rate_rad_s: float = np.deg2rad(120.0)
    maximum_altitude_loss_m: float = 5.0
    transition_timeout_s: float = 20.0


@dataclass(frozen=True)
class TiltrotorStateOutput:
    mode: VtolFlightMode
    tilt_elevation_deg: float
    tilt_deflection_rad: float
    mc_roll_weight: float
    mc_pitch_weight: float
    mc_yaw_weight: float
    mc_thrust_weight: float
    quadchute_active: bool
    quadchute_reason: str
    transition_time_s: float


class TiltrotorStateMachine:
    """Two-phase tiltrotor transition and configurable simulated quad-chute."""

    def __init__(
        self,
        *,
        transition_airspeed_mps: float = 15.0,
        return_airspeed_mps: float = 12.0,
        phase_one_duration_s: float = 5.0,
        phase_two_duration_s: float = 3.0,
        backtransition_duration_s: float = 4.0,
        hover_elevation_deg: float = 90.0,
        transition_elevation_deg: float = 45.0,
        cruise_elevation_deg: float = 0.0,
        quadchute: QuadchuteLimits | None = None,
    ):
        speeds = (transition_airspeed_mps, return_airspeed_mps)
        durations = (phase_one_duration_s, phase_two_duration_s, backtransition_duration_s)
        elevations = (hover_elevation_deg, transition_elevation_deg, cruise_elevation_deg)
        if not all(np.isfinite(value) for value in speeds + durations + elevations):
            raise ValueError("transition settings must be finite")
        if return_airspeed_mps < 0 or transition_airspeed_mps <= return_airspeed_mps:
            raise ValueError("transition airspeed must exceed a non-negative return airspeed")
        if any(value <= 0 for value in durations):
            raise ValueError("transition durations must be positive")
        if not (0 <= cruise_elevation_deg < transition_elevation_deg < hover_elevation_deg <= 90):
            raise ValueError("rotor elevations must satisfy cruise < transition < hover")
        self.transition_airspeed_mps = float(transition_airspeed_mps)
        self.return_airspeed_mps = float(return_airspeed_mps)
        self.phase_one_duration_s = float(phase_one_duration_s)
        self.phase_two_duration_s = float(phase_two_duration_s)
        self.backtransition_duration_s = float(backtransition_duration_s)
        self.hover_elevation_deg = float(hover_elevation_deg)
        self.transition_elevation_deg = float(transition_elevation_deg)
        self.cruise_elevation_deg = float(cruise_elevation_deg)
        self.quadchute_limits = quadchute or QuadchuteLimits()
        self.mode = VtolFlightMode.MC
        self.transition_time_s = 0.0
        self.phase_two = False
        self.phase_two_start_time_s: float | None = None
        self.quadchute_active = False
        self.quadchute_reason = ""
        self._last_tilt_elevation_deg = self.hover_elevation_deg
        self._transition_reference_altitude_m: float | None = None
        self._transition_altitude_loss_m = 0.0

    def request(self, mode: VtolFlightMode | str) -> None:
        requested = VtolFlightMode(mode)
        if self.quadchute_active:
            return
        if requested is VtolFlightMode.FW:
            if self.mode is VtolFlightMode.MC:
                requested = VtolFlightMode.TRANSITION_TO_FW
            elif self.mode is VtolFlightMode.TRANSITION_TO_FW:
                return
        elif requested is VtolFlightMode.MC:
            if self.mode is VtolFlightMode.FW:
                requested = VtolFlightMode.TRANSITION_TO_MC
            elif self.mode is VtolFlightMode.TRANSITION_TO_MC:
                return
        if requested is self.mode:
            return
        legal = {
            VtolFlightMode.MC: {VtolFlightMode.TRANSITION_TO_FW},
            VtolFlightMode.TRANSITION_TO_FW: {VtolFlightMode.TRANSITION_TO_MC, VtolFlightMode.FW},
            VtolFlightMode.FW: {VtolFlightMode.TRANSITION_TO_MC},
            VtolFlightMode.TRANSITION_TO_MC: {VtolFlightMode.TRANSITION_TO_FW, VtolFlightMode.MC},
        }
        if requested not in legal[self.mode]:
            raise ValueError(f"illegal VTOL mode change {self.mode.value} -> {requested.value}")
        self.mode = requested
        self.transition_time_s = 0.0
        self.phase_two = False
        self.phase_two_start_time_s = None
        if requested is VtolFlightMode.TRANSITION_TO_FW:
            self._transition_reference_altitude_m = None
            self._transition_altitude_loss_m = 0.0

    def _trigger_quadchute(self, reason: str) -> None:
        self.quadchute_active = True
        self.quadchute_reason = reason
        self.mode = VtolFlightMode.TRANSITION_TO_MC
        self.transition_time_s = 0.0
        self.phase_two = False
        self.phase_two_start_time_s = None
        self._transition_reference_altitude_m = None
        self._transition_altitude_loss_m = 0.0

    def update(
        self,
        state: AircraftState,
        airspeed_mps: float,
        dt: float,
        *,
        quadchute_command: bool = False,
        pusher_failed: bool = False,
    ) -> TiltrotorStateOutput:
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be positive and finite")
        airspeed = float(airspeed_mps)
        if not np.isfinite(airspeed) or airspeed < 0:
            raise ValueError("airspeed must be finite and non-negative")

        altitude = -float(state.pos[2])
        if (self.mode in (VtolFlightMode.TRANSITION_TO_FW, VtolFlightMode.TRANSITION_TO_MC)
                and self._transition_reference_altitude_m is None):
            self._transition_reference_altitude_m = altitude
        altitude_loss = (0.0 if self._transition_reference_altitude_m is None else
                         self._transition_reference_altitude_m - altitude)
        self._transition_altitude_loss_m = altitude_loss
        limits = self.quadchute_limits
        pitch = abs(float(state.att[1]))
        body_rate = float(np.max(np.abs(state.omega)))
        reason = ""
        if quadchute_command:
            reason = "external_command"
        elif pusher_failed and self.mode is VtolFlightMode.TRANSITION_TO_FW:
            reason = "pusher_failure"
        elif self.mode in (VtolFlightMode.TRANSITION_TO_FW, VtolFlightMode.FW):
            if airspeed < limits.minimum_airspeed_mps and self.mode is VtolFlightMode.FW:
                reason = "airspeed_below_minimum"
            elif pitch > limits.maximum_pitch_rad:
                reason = "pitch_limit"
            elif body_rate > limits.maximum_body_rate_rad_s:
                reason = "body_rate_limit"
            elif altitude_loss > limits.maximum_altitude_loss_m:
                reason = "altitude_loss_limit"
            elif (self.mode is VtolFlightMode.TRANSITION_TO_FW
                  and self.transition_time_s + dt > limits.transition_timeout_s):
                reason = "transition_timeout"
        if reason:
            self._trigger_quadchute(reason)

        if self.mode in (VtolFlightMode.TRANSITION_TO_FW, VtolFlightMode.TRANSITION_TO_MC):
            self.transition_time_s += dt

        if self.mode is VtolFlightMode.MC:
            tilt = self.hover_elevation_deg
            weights = (1.0, 1.0, 1.0, 1.0)
        elif self.mode is VtolFlightMode.FW:
            tilt = self.cruise_elevation_deg
            weights = (0.0, 0.0, 0.0, 0.0)
        elif self.mode is VtolFlightMode.TRANSITION_TO_FW:
            first_done = self.transition_time_s >= self.phase_one_duration_s
            airspeed_ready = airspeed >= self.transition_airspeed_mps
            if not self.phase_two and first_done and airspeed_ready:
                self.phase_two = True
                self.phase_two_start_time_s = self.transition_time_s
            if not self.phase_two:
                progress = np.clip(self.transition_time_s / self.phase_one_duration_s, 0.0, 1.0)
                tilt = self.hover_elevation_deg + progress * (
                    self.transition_elevation_deg - self.hover_elevation_deg
                )
                weights = (max(0.25, 1.0 - progress), 1.0, 1.0, 1.0)
            else:
                phase_time = self.transition_time_s - float(self.phase_two_start_time_s)
                progress = np.clip(phase_time / self.phase_two_duration_s, 0.0, 1.0)
                tilt = self.transition_elevation_deg + progress * (
                    self.cruise_elevation_deg - self.transition_elevation_deg
                )
                weights = (0.0, max(0.0, 1.0 - progress), 0.0, 0.0)
                if progress >= 1.0:
                    self.mode = VtolFlightMode.FW
                    self._transition_reference_altitude_m = None
                    tilt = self.cruise_elevation_deg
                    weights = (0.0, 0.0, 0.0, 0.0)
        else:
            progress = np.clip(self.transition_time_s / self.backtransition_duration_s, 0.0, 1.0)
            tilt = self.cruise_elevation_deg + progress * (
                self.hover_elevation_deg - self.cruise_elevation_deg
            )
            mc = progress
            weights = (mc, mc, 1.0, mc)
            if airspeed <= self.return_airspeed_mps and progress >= 1.0:
                self.mode = VtolFlightMode.MC
                self.quadchute_active = False
                self.quadchute_reason = ""
                self._transition_reference_altitude_m = None
                tilt = self.hover_elevation_deg
                weights = (1.0, 1.0, 1.0, 1.0)

        elevation = float(np.clip(tilt, 0.0, 90.0))
        self._last_tilt_elevation_deg = elevation
        return TiltrotorStateOutput(
            mode=self.mode,
            tilt_elevation_deg=elevation,
            tilt_deflection_rad=float(np.deg2rad(90.0 - elevation)),
            mc_roll_weight=float(weights[0]),
            mc_pitch_weight=float(weights[1]),
            mc_yaw_weight=float(weights[2]),
            mc_thrust_weight=float(weights[3]),
            quadchute_active=self.quadchute_active,
            quadchute_reason=self.quadchute_reason,
            transition_time_s=self.transition_time_s,
        )


@dataclass(frozen=True)
class RateControllerOutput:
    torque_mc_nm: np.ndarray
    torque_fw_nm: np.ndarray
    thrust_mc_n: float
    thrust_fw_n: float
    blended_torque_nm: np.ndarray
    blended_thrust_n: float
    mc_weight: np.ndarray


class _RatePid:
    """Vector PID with derivative-on-measurement and bounded integral state."""

    def __init__(self, kp, ki, kd, limit):
        self.kp = np.asarray(kp, dtype=float)
        self.ki = np.asarray(ki, dtype=float)
        self.kd = np.asarray(kd, dtype=float)
        self.limit = np.asarray(limit, dtype=float)
        if not (self.kp.shape == self.ki.shape == self.kd.shape == self.limit.shape):
            raise ValueError("rate PID gains and limits must have matching shapes")
        if not all(np.all(np.isfinite(v)) for v in (self.kp, self.ki, self.kd, self.limit)):
            raise ValueError("rate PID settings must be finite")
        self.integral = np.zeros_like(self.kp)
        self._previous_measurement: np.ndarray | None = None

    def update(self, setpoint, measurement, dt, feedforward=None):
        target = np.asarray(setpoint, dtype=float)
        measured = np.asarray(measurement, dtype=float)
        ff = np.zeros_like(target) if feedforward is None else np.asarray(feedforward, dtype=float)
        if target.shape != self.kp.shape or measured.shape != target.shape or ff.shape != target.shape:
            raise ValueError("rate setpoints, measurements, and feedforward have the wrong shape")
        if not all(np.all(np.isfinite(v)) for v in (target, measured, ff)):
            raise ValueError("rate-control inputs must be finite")
        if self._previous_measurement is None:
            derivative = np.zeros_like(measured)
            self._previous_measurement = measured.copy()
        else:
            derivative = (measured - self._previous_measurement) / dt
            self._previous_measurement = measured.copy()
        error = target - measured
        base = self.kp * error - self.kd * derivative + ff
        output = base + self.ki * self.integral
        unsaturated = np.abs(output) <= self.limit
        integrating = unsaturated | (np.sign(error) != np.sign(output))
        self.integral[integrating] += error[integrating] * dt
        return np.clip(base + self.ki * self.integral, -self.limit, self.limit)

    def reset(self):
        self.integral.fill(0.0)
        self._previous_measurement = None


class AttitudeRateController:
    """Parallel MC and airspeed-scaled FW rate PID/feedforward loops."""

    def __init__(
        self,
        *,
        mc_kp=(0.16, 0.16, 0.12), mc_ki=(0.025, 0.025, 0.015),
        mc_kd=(0.003, 0.003, 0.002), mc_torque_limit_nm=(3.0, 3.0, 1.5),
        fw_kp=(0.10, 0.12, 0.09), fw_ki=(0.012, 0.015, 0.008),
        fw_kd=(0.002, 0.0025, 0.0015), fw_torque_limit_nm=(2.5, 3.0, 1.0),
        fw_reference_airspeed_mps=18.0,
        mc_max_torque_slew_nm_s=(20.0, 20.0, 10.0),
        fw_max_torque_slew_nm_s=(12.0, 12.0, 8.0),
    ):
        self.mc = _RatePid(mc_kp, mc_ki, mc_kd, mc_torque_limit_nm)
        self.fw = _RatePid(fw_kp, fw_ki, fw_kd, fw_torque_limit_nm)
        self.fw_reference_airspeed_mps = float(fw_reference_airspeed_mps)
        if not np.isfinite(self.fw_reference_airspeed_mps) or self.fw_reference_airspeed_mps <= 0:
            raise ValueError("FW reference airspeed must be positive and finite")
        self.mc_slew = np.asarray(mc_max_torque_slew_nm_s, dtype=float)
        self.fw_slew = np.asarray(fw_max_torque_slew_nm_s, dtype=float)
        if self.mc_slew.shape != (3,) or self.fw_slew.shape != (3,) or np.any(self.mc_slew <= 0) or np.any(self.fw_slew <= 0):
            raise ValueError("torque slew limits must be positive three-vectors")
        self._last_mc = np.zeros(3)
        self._last_fw = np.zeros(3)

    @staticmethod
    def _slew(command, previous, limit, dt):
        return previous + np.clip(command - previous, -limit * dt, limit * dt)

    def update(
        self, rate_setpoint_rad_s, body_rates_rad_s, dt: float, airspeed_mps: float,
        *, mc_thrust_n: float, fw_thrust_n: float,
        mc_feedforward_nm=None, fw_feedforward_nm=None,
        mc_weights=(1.0, 1.0, 1.0),
    ) -> RateControllerOutput:
        if not np.isfinite(dt) or dt <= 0 or not np.isfinite(airspeed_mps) or airspeed_mps < 0:
            raise ValueError("rate loop requires positive dt and non-negative finite airspeed")
        rate = np.asarray(rate_setpoint_rad_s, dtype=float)
        measured = np.asarray(body_rates_rad_s, dtype=float)
        weights = np.asarray(mc_weights, dtype=float)
        if rate.shape != (3,) or measured.shape != (3,) or weights.shape != (3,):
            raise ValueError("rate commands, measurements, and blend weights must be 3-vectors")
        if not np.all(np.isfinite(weights)) or np.any((weights < 0) | (weights > 1)):
            raise ValueError("MC blend weights must be finite and in [0, 1]")
        mc = self.mc.update(rate, measured, dt, mc_feedforward_nm)
        fw_ff = np.zeros(3) if fw_feedforward_nm is None else np.asarray(fw_feedforward_nm, dtype=float)
        airspeed_scale = np.clip(
            (self.fw_reference_airspeed_mps / max(airspeed_mps, 2.0)) ** 2, 0.55, 3.0
        )
        fw = self.fw.update(rate, measured, dt, fw_ff)
        fw = np.clip(fw * airspeed_scale, -self.fw.limit, self.fw.limit)
        mc = np.clip(self._slew(mc, self._last_mc, self.mc_slew, dt), -self.mc.limit, self.mc.limit)
        fw = np.clip(self._slew(fw, self._last_fw, self.fw_slew, dt), -self.fw.limit, self.fw.limit)
        self._last_mc, self._last_fw = mc.copy(), fw.copy()
        torque = weights * mc + (1.0 - weights) * fw
        thrust = float(weights[1] * mc_thrust_n + (1.0 - weights[1]) * fw_thrust_n)
        return RateControllerOutput(mc, fw, float(mc_thrust_n), float(fw_thrust_n), torque,
                                    thrust, weights.copy())

    def update_parallel(
        self, mc_rate_setpoint_rad_s, fw_rate_setpoint_rad_s, body_rates_rad_s,
        dt: float, airspeed_mps: float, *, mc_thrust_n: float, fw_thrust_n: float,
        mc_feedforward_nm=None, fw_feedforward_nm=None, mc_weights=(1.0, 1.0, 1.0),
    ) -> RateControllerOutput:
        """Update both controllers independently, then blend their outputs."""
        if not np.isfinite(dt) or dt <= 0 or not np.isfinite(airspeed_mps) or airspeed_mps < 0:
            raise ValueError("rate loop requires positive dt and non-negative finite airspeed")
        mc_rate = np.asarray(mc_rate_setpoint_rad_s, dtype=float)
        fw_rate = np.asarray(fw_rate_setpoint_rad_s, dtype=float)
        measured = np.asarray(body_rates_rad_s, dtype=float)
        weights = np.asarray(mc_weights, dtype=float)
        if any(value.shape != (3,) for value in (mc_rate, fw_rate, measured, weights)):
            raise ValueError("rate inputs and blend weights must be three-vectors")
        if not np.all(np.isfinite(weights)) or np.any((weights < 0) | (weights > 1)):
            raise ValueError("MC blend weights must lie in [0, 1]")
        fw_ff = np.zeros(3) if fw_feedforward_nm is None else np.asarray(fw_feedforward_nm, dtype=float)
        airspeed_scale = np.clip(
            (self.fw_reference_airspeed_mps / max(airspeed_mps, 2.0)) ** 2, 0.55, 3.0
        )
        mc = self.mc.update(mc_rate, measured, dt, mc_feedforward_nm)
        fw = self.fw.update(fw_rate, measured, dt, fw_ff)
        fw = np.clip(fw * airspeed_scale, -self.fw.limit, self.fw.limit)
        mc = np.clip(self._slew(mc, self._last_mc, self.mc_slew, dt), -self.mc.limit, self.mc.limit)
        fw = np.clip(self._slew(fw, self._last_fw, self.fw_slew, dt), -self.fw.limit, self.fw.limit)
        self._last_mc, self._last_fw = mc.copy(), fw.copy()
        torque = weights * mc + (1 - weights) * fw
        thrust = float(weights[1] * mc_thrust_n + (1 - weights[1]) * fw_thrust_n)
        return RateControllerOutput(mc, fw, float(mc_thrust_n), float(fw_thrust_n),
                                    torque, thrust, weights.copy())

    def reset(self):
        self.mc.reset()
        self.fw.reset()
        self._last_mc.fill(0.0)
        self._last_fw.fill(0.0)


@dataclass(frozen=True)
class MirrorControlOutput:
    transition: TiltrotorStateOutput
    rates: RateControllerOutput
    allocation: dict
    rotor_thrusts_n: np.ndarray
    control_residual: np.ndarray
    priority_order: tuple[str, ...]
    quadchute_transition_requested: bool


class DynamicControlAllocator:
    """Tilt-updated rotor matrix with bounded priority-aware actuation."""

    output_names = ("thrust", "roll", "pitch", "yaw")
    default_priority_order = ("roll", "pitch", "thrust", "yaw")

    def __init__(
        self, control_allocator: ControlAllocator, *,
        priority_weights=(2.0, 2.5, 0.6, 1.0),
        rotor_max_thrust_n=None,
        tail_limit_rad: float = 0.2,
    ):
        self.allocator = control_allocator
        self.priority_weights = np.asarray(priority_weights, dtype=float)
        if self.priority_weights.shape != (4,) or not np.all(np.isfinite(self.priority_weights)) or np.any(self.priority_weights <= 0):
            raise ValueError("allocation weights must be positive finite values for [thrust, roll, pitch, yaw]")
        self.last_matrix: np.ndarray | None = None
        self.last_residual = np.zeros(4)
        self.priority_order = self.default_priority_order
        default_rotor_limit = self.allocator.k_thrust * self.allocator.max_omega**2
        self.rotor_max_thrust_n = np.full(4, default_rotor_limit) if rotor_max_thrust_n is None else np.asarray(
            rotor_max_thrust_n, dtype=float
        )
        self.tail_limit_rad = float(tail_limit_rad)
        if (self.rotor_max_thrust_n.shape != (4,) or not np.all(np.isfinite(self.rotor_max_thrust_n))
                or np.any(self.rotor_max_thrust_n <= 0)):
            raise ValueError("rotor_max_thrust_n must contain four positive finite limits")
        if not np.isfinite(self.tail_limit_rad) or self.tail_limit_rad <= 0:
            raise ValueError("tail_limit_rad must be positive and finite")

    def update_effectiveness(self, tilt_deflection_rad: float, tail_effectiveness=None) -> np.ndarray:
        self.last_matrix = self.allocator.allocation_matrix(tilt_deflection_rad, tail_effectiveness)
        return self.last_matrix.copy()

    def allocate(self, desired_control, tilt_deflection_rad, *, tail_effectiveness=None, tail_limit_rad=None):
        target = np.asarray(desired_control, dtype=float)
        if target.shape != (4,) or not np.all(np.isfinite(target)):
            raise ValueError("desired control must be finite [thrust, roll, pitch, yaw]")
        matrix = self.update_effectiveness(tilt_deflection_rad, tail_effectiveness)
        tail_limit = self.tail_limit_rad if tail_limit_rad is None else float(tail_limit_rad)
        if not np.isfinite(tail_limit) or tail_limit <= 0:
            raise ValueError("tail_limit_rad must be positive and finite")
        scale = np.array([max(abs(target[0]), 1.0), *[max(abs(target[0]) * self.allocator.arm_length, 1.0)] * 3])
        actuator_scale = np.r_[self.rotor_max_thrust_n, [tail_limit, tail_limit]]
        normalized_matrix = matrix * actuator_scale[None, :] / scale[:, None]
        normalized_target = target / scale
        bounds_lower = np.array([0.0] * 4 + [-1.0, -1.0])
        bounds_upper = np.ones(6)
        command_scaled = np.zeros(6)
        # Weighted bounded least squares gives roll/pitch higher priority,
        # followed by total thrust and yaw, per the declared ordering.
        row_weights = self.priority_weights.copy()
        row_weights[[1, 2]] *= 5.0
        row_weights[3] *= 0.5
        result = lsq_linear(
            normalized_matrix * row_weights[:, None], normalized_target * row_weights,
            bounds=(bounds_lower, bounds_upper), tol=1e-9, max_iter=200,
        )
        command_scaled = result.x
        commands = command_scaled * actuator_scale
        achieved = matrix @ commands
        self.last_residual = target - achieved
        omega = np.sqrt(np.maximum(commands[:4], 0.0) / self.allocator.k_thrust)
        saturated = bool(not result.success or np.any(result.active_mask != 0)
                         or np.max(np.abs(self.last_residual / scale)) > 0.02)
        allocation = {
            "omega_fl": float(omega[0]), "omega_fr": float(omega[1]),
            "omega_rl": float(omega[2]), "omega_rr": float(omega[3]),
            "delta_left": float(commands[4]), "delta_right": float(commands[5]),
            "tilt": float(tilt_deflection_rad), "allocation_matrix": matrix.copy(),
            "allocation_achieved": achieved.copy(), "allocation_residual": self.last_residual.copy(),
            "allocation_saturated": saturated,
        }
        return allocation, commands[:4].copy(), self.last_residual.copy()


class PX4ControlMirror:
    """High-level three-stage PX4-inspired pipeline for simulator experiments."""

    def __init__(
        self, allocator: ControlAllocator, *, rotor_max_thrust_n=None,
        tail_limit_rad: float = 0.2, allocation_priority_weights=(2.0, 2.5, 0.6, 1.0),
        rate_controller: AttitudeRateController | None = None,
        **state_machine_options,
    ):
        self.state_machine = TiltrotorStateMachine(**state_machine_options)
        self.rate_controller = rate_controller or AttitudeRateController()
        self.allocator = DynamicControlAllocator(
            allocator, priority_weights=allocation_priority_weights,
            rotor_max_thrust_n=rotor_max_thrust_n, tail_limit_rad=tail_limit_rad,
        )

    def update(
        self,
        state: AircraftState,
        reference: dict,
        dt: float,
        *,
        airspeed_mps: float,
        mc_rate_setpoint_rad_s,
        fw_rate_setpoint_rad_s,
        mc_thrust_n: float,
        fw_thrust_n: float,
        tail_effectiveness=None,
        mc_feedforward_nm=None,
        fw_feedforward_nm=None,
        quadchute_command: bool = False,
        pusher_failed: bool = False,
    ) -> MirrorControlOutput:
        if "mode" in reference:
            self.state_machine.request(reference["mode"])
        transition = self.state_machine.update(
            state, airspeed_mps, dt,
            quadchute_command=quadchute_command, pusher_failed=pusher_failed,
        )
        mode_weights = np.array((transition.mc_roll_weight, transition.mc_pitch_weight,
                                 transition.mc_yaw_weight), dtype=float)
        rates = self.rate_controller.update_parallel(
            mc_rate_setpoint_rad_s, fw_rate_setpoint_rad_s, state.omega, dt, airspeed_mps,
            mc_thrust_n=mc_thrust_n, fw_thrust_n=fw_thrust_n, mc_weights=mode_weights,
            mc_feedforward_nm=mc_feedforward_nm, fw_feedforward_nm=fw_feedforward_nm,
        )
        desired = np.r_[rates.blended_thrust_n, rates.blended_torque_nm]
        allocation, rotor_thrusts, residual = self.allocator.allocate(
            desired, transition.tilt_deflection_rad, tail_effectiveness=tail_effectiveness,
        )
        return MirrorControlOutput(transition, rates, allocation, rotor_thrusts,
                                   residual, self.allocator.default_priority_order,
                                   transition.quadchute_active
                                   and transition.mode is VtolFlightMode.TRANSITION_TO_MC)
