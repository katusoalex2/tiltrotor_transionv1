"""Rotor model with a stable ground-effect correction."""
import numpy as np


def thrust_at_inflow(wind_tunnel_samples, inflow_mps, *, minimum=np.minimum, maximum=np.maximum):
    """
    Interpolate thrust from wind tunnel data with constant endpoint values.
    Uses ONLY empirical wind tunnel measurements, no formula-based calculations.
    
    Args:
        wind_tunnel_samples: List of [inflow_speed_mps, thrust_per_motor_n] pairs
        inflow_mps: Current axial inflow speed in m/s
    
    Returns:
        Maximum thrust per motor at the given inflow speed (in Newtons)
    """
    if not wind_tunnel_samples or len(wind_tunnel_samples) == 0:
        raise ValueError("Wind tunnel data is required")
    
    # Start with the static (zero inflow) value
    current_thrust = wind_tunnel_samples[0][1]
    
    # Interpolate linearly between adjacent data points
    for (low_speed, low_thrust), (high_speed, high_thrust) in zip(wind_tunnel_samples, wind_tunnel_samples[1:]):
        # Clamp inflow to this segment
        fraction = minimum(maximum((inflow_mps - low_speed) / (high_speed - low_speed), 0.0), 1.0)
        current_thrust = low_thrust + (high_thrust - low_thrust) * fraction
        
        # If inflow is within this segment, return the interpolated value
        if inflow_mps <= high_speed:
            return current_thrust
    
    # Beyond the last data point, hold the last value
    return wind_tunnel_samples[-1][1]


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
                 prop_radius_m: float = 0.15, wind_tunnel_thrust=None):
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

    def compute_thrust(self, omega: float, height_above_ground: float = 100.0, *, axial_inflow_mps: float = 0.0) -> float:
        """Compute thrust using either wind tunnel data or k_thrust formula."""
        omega = np.clip(omega, 0.0, self.max_omega) if self.max_omega else omega
        
        # If wind_tunnel_thrust is available, use it with inflow interpolation
        if self.wind_tunnel_thrust and len(self.wind_tunnel_thrust) > 0:
            # Use thrust_at_inflow to interpolate wind tunnel data
            thrust_oge = thrust_at_inflow(self.wind_tunnel_thrust, axial_inflow_mps)
        elif self.k_thrust:
            # Fall back to k_thrust formula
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
