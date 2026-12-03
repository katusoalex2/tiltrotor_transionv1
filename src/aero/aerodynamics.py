"""Aerodynamic forces and moments with Wind Triangle and Rotor Wash."""
import numpy as np
from src.aero.vtail import VtailModel, wing_downwash_rad
from src.aero.slipstream import wing_loads_with_slipstream
from src.aero.wing_polar import low_speed_aerodynamic_factor, wing_lift_drag_coefficients
from src.dynamics.frames import rotation_body_to_wind, rotation_earth_to_body

class AeroModel:
    def __init__(self, wing_area: float, vtail: VtailModel, rho: float = 1.225, num_rotors: int = 4, prop_diameter_m: float = 0.3,
                 *, low_speed_full_load_mps: float = 0.5):
        self.wing_area = wing_area
        self.vtail = vtail
        self.rho = rho
        if not np.isfinite(low_speed_full_load_mps) or low_speed_full_load_mps < 0.5:
            raise ValueError("full-load onset speed must be finite and at least 0.5 m/s")
        self.low_speed_full_load_mps = low_speed_full_load_mps
        
        self.CL_alpha = 4.0
        self.CL_0 = 0.1
        self.CD_0 = 0.02
        self.AR = 6.0
        self.oswald_efficiency = 0.8
        self.stall_angle = np.deg2rad(15.0)
        self.CD_90 = None               # post-stall flat-plate drag; None keeps the attached polar
        self.fuselage_drag_area = 0.0   # CD * S of fuselage and other parasite items, m^2
        self.front_wash_fraction = 0.0  # wing area fractions in the front/rear rotor slipstream
        self.rear_wash_fraction = 0.0
        self.wingspan = None            # m; with downwash_factor > 0 sets the wing downwash at the tail
        self.downwash_factor = 0.0      # x 2 CL / (pi AR); 0 = tail sees the freestream direction
        self.last_wing = {"lift": 0.0}
        
        # Pitch Moment Coefficients
        self.Cm_0 = -0.05       # Zero-lift pitch moment
        self.Cm_alpha = -0.5    # Pitch moment slope (negative = stable)
        self.chord = 0.35       # Mean Aerodynamic Chord (m)
        self.x_ac = -0.15       # AC offset from CG
        
        self.num_rotors = num_rotors
        self.R_rotor = prop_diameter_m / 2.0
        self.A_rotor = np.pi * (self.R_rotor ** 2)

    def compute_forces_and_moments(self, vel_earth: np.ndarray, wind_earth: np.ndarray, att: np.ndarray,
                                   total_thrust: float, tilt_angle: float, *,
                                   front_pair_thrust: float | None = None, rear_pair_thrust: float | None = None):
        """Wing force and moment in body axes with partial-span rotor slipstream.

        See src.aero.slipstream: the clean wing and the parts washed by the
        front and rear rotors each see their own local flow. The wing model is
        longitudinal (x-z plane); sideslip only enters through ``beta``.
        """
        vel_air_earth = vel_earth - wind_earth
        R_e2b = rotation_earth_to_body(att[0], att[1], att[2])
        u, v, w = R_e2b @ vel_air_earth
        V_T = float(np.sqrt(u**2 + v**2 + w**2))
        alpha = float(np.arctan2(w, u)) if V_T >= 0.5 else 0.0
        beta = float(np.arcsin(np.clip(v / V_T, -1.0, 1.0))) if V_T >= 0.5 else 0.0
        if front_pair_thrust is None or rear_pair_thrust is None:
            front_pair_thrust = rear_pair_thrust = total_thrust / 2.0
        loads = wing_loads_with_slipstream(
            float(u), float(w), float(tilt_angle), float(front_pair_thrust), float(rear_pair_thrust),
            wing_area=self.wing_area, rho=self.rho, disk_area=self.A_rotor,
            front_fraction=self.front_wash_fraction, rear_fraction=self.rear_wash_fraction,
            polar=self.polar(), mean_chord=self.chord, cm_zero=self.Cm_0, cm_slope=self.Cm_alpha,
            low_speed_full_load_mps=self.low_speed_full_load_mps,
        )
        force_body = np.array([float(loads["force_x"]), 0.0, float(loads["force_z"])])
        moment_body = np.array([0.0, float(loads["moment_coefficient_term"]) - self.x_ac * force_body[2], 0.0])
        if self.fuselage_drag_area > 0.0 and V_T >= 0.5:
            # Parasite drag along the relative wind, acting through the CG (no moment).
            activation = low_speed_aerodynamic_factor(V_T, self.low_speed_full_load_mps)
            drag = activation * 0.5 * self.rho * V_T**2 * self.fuselage_drag_area
            force_body += -drag * np.array([u, v, w]) / V_T
        self.last_wing = loads
        return force_body, moment_body, V_T, alpha, beta

    def polar(self) -> dict:
        return dict(
            cl_zero=self.CL_0, lift_slope_per_rad=self.CL_alpha, stall_angle_rad=self.stall_angle,
            cd_zero=self.CD_0, aspect_ratio=self.AR, oswald_efficiency=self.oswald_efficiency, cd_90=self.CD_90,
        )

    def compute_tail_forces(self, vel_earth: np.ndarray, wind_earth: np.ndarray, att: np.ndarray, delta_left: float,
                            delta_right: float, *, wing_lift_n: float | None = None, pitch_rate: float = 0.0):
        """V-tail force and moment; with ``wing_lift_n`` the tail sits in the wing downwash, and
        ``pitch_rate`` (rad/s) adds the tail's own motion to its angle of attack (pitch damping)."""
        vel_air_earth = vel_earth - wind_earth
        downwash = 0.0
        if wing_lift_n is not None and self.downwash_factor > 0.0 and self.wingspan:
            downwash = float(wing_downwash_rad(
                wing_lift_n, float(vel_air_earth @ vel_air_earth), rho=self.rho, wingspan=self.wingspan,
                factor=self.downwash_factor,
            ))
        force, moment = self.vtail.compute_forces_and_moments(
            vel_air_earth, att, delta_left, delta_right, downwash_rad=downwash, pitch_rate=float(pitch_rate),
        )
        if self.low_speed_full_load_mps > 0.5:
            activation = low_speed_aerodynamic_factor(np.linalg.norm(vel_air_earth), self.low_speed_full_load_mps)
            force = activation * force
            moment = activation * moment
        return force, moment
