"""Rotor model with a stable ground-effect correction."""
import numpy as np


def thrust_at_inflow(wind_tunnel_samples, inflow_mps, *, minimum=np.minimum, maximum=np.maximum):
    """Maximum thrust per motor at the reference RPM for a given axial inflow.

    Linear interpolation of the wind-tunnel samples. Below the first sample the
    first value is held. Beyond the last sample the slope of the last segment is
    continued (a fixed-pitch propeller keeps losing thrust as inflow rises) and
    the result is clipped at zero thrust instead of being held constant.
    """
    if not wind_tunnel_samples or len(wind_tunnel_samples) == 0:
        raise ValueError("Wind tunnel data is required")

    current_thrust = wind_tunnel_samples[0][1]
    for (low_speed, low_thrust), (high_speed, high_thrust) in zip(wind_tunnel_samples, wind_tunnel_samples[1:]):
        fraction = minimum(maximum((inflow_mps - low_speed) / (high_speed - low_speed), 0.0), 1.0)
        current_thrust += (high_thrust - low_thrust) * fraction
    if len(wind_tunnel_samples) >= 2:
        (low_speed, low_thrust), (high_speed, high_thrust) = wind_tunnel_samples[-2:]
        slope = min((high_thrust - low_thrust) / (high_speed - low_speed), 0.0)
        current_thrust += slope * maximum(inflow_mps - high_speed, 0.0)
    return maximum(current_thrust, 0.0)


def thrust_at_speed_and_inflow(wind_tunnel_samples, omega, reference_omega, inflow_mps, *,
                               minimum=np.minimum, maximum=np.maximum):
    """Thrust per motor from wind-tunnel data using advance-ratio similarity.

    Propeller thrust follows T = rho n^2 D^4 C_T(J) with J = V / (n D). The
    wind-tunnel samples give C_T(J) at the reference speed, so at speed omega
    the same J occurs at inflow V * omega_ref / omega:
        T(omega, V) = (omega / omega_ref)^2 * T_wt(V * omega_ref / omega).
    """
    omega_safe = maximum(omega, 1e-6 * reference_omega)
    equivalent_inflow = inflow_mps * reference_omega / omega_safe
    return (omega / reference_omega) ** 2 * thrust_at_inflow(
        wind_tunnel_samples, equivalent_inflow, minimum=minimum, maximum=maximum,
    )


def tilted_rotor_position(position, tilt_rad, pivot_xz=(0.1, 0.0)):
    """Rotate the hub about the body-frame pivot with its thrust axis.

    In forward-right-down axes, positive nacelle tilt rotates up toward forward.
    """
    x, y, z = position[:3]
    pivot_x, pivot_z = pivot_xz
    relative_x, relative_z = x - pivot_x, z - pivot_z
    return np.array([
        pivot_x + relative_x * np.cos(tilt_rad) - relative_z * np.sin(tilt_rad),
        y,
        pivot_z + relative_x * np.sin(tilt_rad) + relative_z * np.cos(tilt_rad),
    ])


class RotorModel:
    def __init__(self, k_thrust: float = None, max_omega: float = None, prop_mass_kg: float = 0.010, 
                 prop_radius_m: float = 0.15, wind_tunnel_thrust=None, reference_omega: float = None):
        """
        Initialize rotor model with either wind tunnel data or k_thrust formula.
        
        Args:
            k_thrust: Coefficient for k*omega^2 thrust formula (legacy, used if wind_tunnel_thrust is None)
            max_omega: Maximum motor speed in rad/s
            prop_mass_kg: Propeller mass
            prop_radius_m: Propeller radius
            wind_tunnel_thrust: List of [inflow_mps, thrust_per_motor_N] pairs from wind tunnel tests
        """
        self.k_thrust = k_thrust
        self.max_omega = max_omega
        self.prop_mass = prop_mass_kg
        self.prop_radius = prop_radius_m
        self.I_prop = (1 / 12) * self.prop_mass * (2 * self.prop_radius) ** 2
        self.wind_tunnel_thrust = wind_tunnel_thrust or []
        self.reference_omega = reference_omega or max_omega
        # In-plane (H) force in edgewise flow (src.aero.rotor_inplane); disabled while solidity is zero.
        self.solidity = 0.0
        self.blade_drag_coeff = 0.0
        self.mean_blade_pitch_rad = 0.0
        self.air_density = 1.225

    def inplane_force(self, omega: float, thrust: float, air_velocity_body: np.ndarray,
                      direction: np.ndarray) -> np.ndarray:
        """Body-axis in-plane force of this rotor; zero unless the H-force model is configured."""
        if self.solidity <= 0.0:
            return np.zeros(3)
        from src.aero.rotor_inplane import inplane_force

        omega = float(np.clip(omega, 0.0, self.max_omega)) if self.max_omega else float(omega)
        return inplane_force(
            omega, thrust, np.asarray(air_velocity_body, dtype=float), direction,
            rho=self.air_density, radius=self.prop_radius, solidity=self.solidity,
            blade_drag_coeff=self.blade_drag_coeff, mean_pitch_rad=self.mean_blade_pitch_rad,
        )

    def compute_thrust(self, omega: float, height_above_ground: float = 100.0, *, axial_inflow_mps: float = 0.0) -> float:
        """Return thrust from wind-tunnel data scaled by advance-ratio similarity."""
        omega = np.clip(omega, 0.0, self.max_omega) if self.max_omega else omega
        if self.wind_tunnel_thrust:
            if not self.reference_omega or self.reference_omega <= 0:
                raise ValueError("A positive reference motor speed is required for wind tunnel thrust")
            thrust_oge = float(thrust_at_speed_and_inflow(
                self.wind_tunnel_thrust, omega, self.reference_omega, axial_inflow_mps,
            ))
        elif self.k_thrust:
            thrust_oge = self.k_thrust * (omega ** 2)
        else:
            return 0.0

        R = self.prop_radius
        z = max(height_above_ground, R * 0.1)
        if z > 2.0 * R:
            return thrust_oge

        ratio = 1.0 - (R / (4.0 * z)) ** 2
        if ratio <= 0.0 or not np.isfinite(ratio):
            return thrust_oge
        return thrust_oge / ratio

    def get_angular_momentum(self, omega: float) -> float:
        return self.I_prop * omega

    def get_ground_effect_ratio(self, height_above_ground: float) -> float:
        """Return the T_IGE / T_OGE ratio for display purposes."""
        R = self.prop_radius
        z = max(height_above_ground, R * 0.1)
        if z > 2.0 * R:
            return 1.0
        ratio = 1.0 - (R / (4.0 * z)) ** 2
        if ratio <= 0.0 or not np.isfinite(ratio):
            return 1.0
        return 1.0 / ratio
