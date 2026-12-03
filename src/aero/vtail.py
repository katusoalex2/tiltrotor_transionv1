"""V-tail aerodynamic model (Roskam and Etkin) with the wing wake at the tail."""
import casadi as ca
import numpy as np

DOWNWASH_LIMIT_RAD = np.deg2rad(20.0)


def wing_downwash_rad(wing_lift_n, speed_squared, *, rho, wingspan, factor, symbolic=False):
    """Wing downwash angle at the tail, factor * 2 CL / (pi AR) = factor * 4 L / (rho V^2 pi b^2).

    CL is taken from the total wing lift, slipstream lift included. The angle
    is soft-limited near 20 deg so it stays finite at very low speed, where
    slipstream lift is large against the freestream dynamic pressure and the
    tail load is small anyway. Shared by the rigid-body and CasADi models.
    """
    fmax = ca.fmax if symbolic else np.maximum
    raw = factor * 4.0 * wing_lift_n / (rho * fmax(speed_squared, 0.25) * np.pi * wingspan**2)
    ratio = raw / DOWNWASH_LIMIT_RAD
    return raw / (1.0 + ratio**4) ** 0.25


class VtailModel:
    def __init__(self, area: float, arm_length: float, dihedral_deg: float = 35.0, rho: float = 1.225):
        self.area = area
        self.arm_length = arm_length
        self.dihedral = np.deg2rad(dihedral_deg)
        self.rho = rho

        # Aerodynamic coefficients (typical for a V-tail airfoil)
        self.CL_alpha_tail = 3.5    # Lift slope per radian
        self.CD_0_tail = 0.015      # Parasitic drag
        self.AR_tail = 4.0          # Aspect ratio of the tail
        self.oswald_efficiency = 0.8
        self.max_lift_coefficient = 1.5
        self.dynamic_pressure_ratio = 1.0  # tail / freestream dynamic pressure (wing and fuselage wake)

    def compute_forces_and_moments(self, vel_air_earth: np.ndarray, att: np.ndarray, delta_left: float,
                                   delta_right: float, *, downwash_rad: float = 0.0, pitch_rate: float = 0.0):
        """V-tail forces and moments in the body frame.

        ``downwash_rad`` turns the flow at the tail down by the wing downwash:
        it lowers the tail angle of attack, and lift and drag act normal to and
        along that local flow (not along the body axes). ``pitch_rate`` (rad/s,
        nose up positive) moves the tail down through the air at q x arm, which
        raises its angle of attack: the classical tail pitch damping.
        """

        # 1. Convert Earth Airspeed to Body Airspeed
        from src.dynamics.frames import rotation_earth_to_body
        R_e2b = rotation_earth_to_body(att[0], att[1], att[2])
        vel_body = R_e2b @ vel_air_earth

        u = vel_body[0]
        v = vel_body[1]
        w = vel_body[2]

        # 2. Calculate Airspeed and angles
        V_T = np.sqrt(u**2 + v**2 + w**2)
        if V_T < 0.5:
            return np.zeros(3), np.zeros(3)

        beta = np.arcsin(np.clip(v / V_T, -1.0, 1.0))
        # Local flow at the tail in the body x-z plane: pitch rate and wing downwash.
        flow_angle = np.arctan2(w + pitch_rate * self.arm_length, u) - downwash_rad

        # 3. Dynamic Pressure at the tail
        q_bar = self.dynamic_pressure_ratio * 0.5 * self.rho * (V_T ** 2)

        # 4. Effective Angle of Attack for each V-tail surface
        # Left surface (moves symmetrically for pitch, antisymmetrically for yaw)
        alpha_left = flow_angle + delta_left * np.cos(self.dihedral) + beta * np.sin(self.dihedral)
        # Right surface
        alpha_right = flow_angle + delta_right * np.cos(self.dihedral) - beta * np.sin(self.dihedral)

        # 5. Lift and Drag per surface
        # Lift
        CL_left = self.CL_alpha_tail * alpha_left
        CL_right = self.CL_alpha_tail * alpha_right

        # Clamp for stall
        CL_left = np.clip(CL_left, -self.max_lift_coefficient, self.max_lift_coefficient)
        CL_right = np.clip(CL_right, -self.max_lift_coefficient, self.max_lift_coefficient)

        L_left = q_bar * (self.area / 2.0) * CL_left
        L_right = q_bar * (self.area / 2.0) * CL_right

        # Drag
        CD_left = self.CD_0_tail + (CL_left ** 2) / (np.pi * self.oswald_efficiency * self.AR_tail)
        CD_right = self.CD_0_tail + (CL_right ** 2) / (np.pi * self.oswald_efficiency * self.AR_tail)

        D_left = q_bar * (self.area / 2.0) * CD_left
        D_right = q_bar * (self.area / 2.0) * CD_right

        # Lift normal to and drag along the local flow in the x-z plane; side force from the dihedral.
        vertical_lift = (L_left + L_right) * np.cos(self.dihedral)
        drag = D_left + D_right
        force_body = np.array([
            -drag * np.cos(flow_angle) + vertical_lift * np.sin(flow_angle),
            (L_right - L_left) * np.sin(self.dihedral),
            -drag * np.sin(flow_angle) - vertical_lift * np.cos(flow_angle),
        ])
        # Individual panel moment arms are unknown; use the shared tail arm.
        moment_body = np.cross(np.array([-self.arm_length, 0.0, 0.0]), force_body)

        return force_body, moment_body
