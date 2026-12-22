"""Step and log the PX4-inspired research controller with the local 6-DOF plant."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from src.control.px4_mirror import PX4ControlMirror
from src.dynamics.frames import rotation_earth_to_body


class PX4MirrorSimulation:
    def __init__(self, aircraft_dynamics, controller: PX4ControlMirror):
        self.dynamics = aircraft_dynamics
        self.controller = controller
        self.rows: list[dict] = []

    def step(
        self, state, reference: dict, dt: float, time_s: float,
        wind_earth: np.ndarray | None = None, *,
        mc_rate_setpoint_rad_s=(0.0, 0.0, 0.0),
        fw_rate_setpoint_rad_s=(0.0, 0.0, 0.0),
        mc_thrust_n: float | None = None,
        fw_thrust_n: float = 0.0,
        tail_effectiveness=None,
        mc_feedforward_nm=None,
        fw_feedforward_nm=None,
        quadchute_command: bool = False,
        pusher_failed: bool = False,
    ):
        """Run one controller/plant tick. ``wind_earth`` is east/north/down m/s."""
        wind = np.zeros(3) if wind_earth is None else np.asarray(wind_earth, dtype=float)
        if wind.shape != (3,) or not np.all(np.isfinite(wind)):
            raise ValueError("wind_earth must be a finite NED 3-vector")
        air_velocity = rotation_earth_to_body(*state.att) @ (state.vel - wind)
        airspeed = float(np.linalg.norm(air_velocity))
        mc_rates = np.asarray(mc_rate_setpoint_rad_s, dtype=float)
        fw_rates = np.asarray(fw_rate_setpoint_rad_s, dtype=float)
        if mc_thrust_n is None:
            mc_thrust_n = self.dynamics.mass * self.dynamics.gravity

        command = self.controller.update(
            state, reference, dt, airspeed_mps=airspeed,
            mc_rate_setpoint_rad_s=mc_rates,
            fw_rate_setpoint_rad_s=fw_rates,
            mc_thrust_n=float(mc_thrust_n), fw_thrust_n=float(fw_thrust_n),
            tail_effectiveness=tail_effectiveness,
            mc_feedforward_nm=mc_feedforward_nm, fw_feedforward_nm=fw_feedforward_nm,
            quadchute_command=quadchute_command, pusher_failed=pusher_failed,
        )
        allocation = command.allocation
        new_state = self.dynamics.step(
            state, wind,
            allocation["omega_fl"], allocation["omega_fr"],
            allocation["omega_rl"], allocation["omega_rr"],
            command.transition.tilt_deflection_rad,
            allocation["delta_left"], allocation["delta_right"], dt,
        )
        front_pair, rear_pair = getattr(self.dynamics, "last_pair_thrust", (0.0, 0.0))
        wing_lift = (float(self.dynamics.aero.last_wing.get("lift", 0.0))
                     if self.dynamics.aero is not None else 0.0)
        plant_moment = self.dynamics.last_diagnostics.get("moment_body", np.zeros(3))
        plant_angular_accel = self.dynamics.last_diagnostics.get("angular_acceleration_body", np.zeros(3))
        self.rows.append({
            "time_s": float(time_s), "mode": command.transition.mode.value,
            "airspeed_mps": airspeed,
            "tilt_elevation_deg": command.transition.tilt_elevation_deg,
            "mc_roll_weight": command.transition.mc_roll_weight,
            "mc_pitch_weight": command.transition.mc_pitch_weight,
            "mc_yaw_weight": command.transition.mc_yaw_weight,
            "quadchute_active": command.transition.quadchute_active,
            "quadchute_reason": command.transition.quadchute_reason,
            "altitude_m": -float(new_state.pos[2]),
            "altitude_error_m": -float(new_state.pos[2]) - float(reference.get("altitude_m", 100.0)),
            "altitude_change_m": -float(new_state.pos[2] - state.pos[2]),
            "transition_altitude_loss_m": self.controller.state_machine._transition_altitude_loss_m,
            "roll_deg": float(np.rad2deg(new_state.att[0])),
            "pitch_deg": float(np.rad2deg(new_state.att[1])),
            "yaw_deg": float(np.rad2deg(new_state.att[2])),
            "roll_rate_rad_s": float(new_state.omega[0]),
            "pitch_rate_rad_s": float(new_state.omega[1]),
            "yaw_rate_rad_s": float(new_state.omega[2]),
            "plant_roll_moment_nm": float(plant_moment[0]),
            "plant_pitch_moment_nm": float(plant_moment[1]),
            "plant_yaw_moment_nm": float(plant_moment[2]),
            "plant_pitch_accel_rad_s2": float(plant_angular_accel[1]),
            "omega_fl_rad_s": allocation["omega_fl"],
            "omega_fr_rad_s": allocation["omega_fr"],
            "omega_rl_rad_s": allocation["omega_rl"],
            "omega_rr_rad_s": allocation["omega_rr"],
            "front_pair_thrust_n": float(front_pair),
            "rear_pair_thrust_n": float(rear_pair),
            "wing_lift_n": wing_lift,
            "tail_left_rad": allocation["delta_left"],
            "tail_right_rad": allocation["delta_right"],
            "allocation_saturated": allocation["allocation_saturated"],
            "thrust_residual_n": float(command.control_residual[0]),
            "roll_moment_residual_nm": float(command.control_residual[1]),
            "pitch_moment_residual_nm": float(command.control_residual[2]),
            "yaw_moment_residual_nm": float(command.control_residual[3]),
            "wind_ned_north_mps": float(wind[0]),
            "wind_ned_east_mps": float(wind[1]),
            "wind_ned_down_mps": float(wind[2]),
        })
        return new_state, command

    def save_csv(self, path: str | Path) -> Path:
        if not self.rows:
            raise ValueError("no simulation steps have been recorded")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)
        return path
