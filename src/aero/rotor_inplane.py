"""In-plane (H) force of a propeller in edgewise flow, shared by both aircraft models.

Blade-element theory for a rigid rotor without flapping and with uniform
inflow (as in Johnson, Helicopter Theory, ch. 5): averaged over one
revolution, the in-plane blade forces leave a net force that opposes the
rotor's edgewise motion through the air,

    H = 1/4 rho sigma A V_edge [a theta_bar U_P + c_d0 (1 - r0^2) Omega R]

The first term is blade lift tilted back by the inflow, the second blade
profile drag; both are larger on the advancing blade. U_P is the flow through
the disk (axial inflow plus induced velocity, not below zero), theta_bar the
radial mean of the blade pitch angle and r0 the root cut-out. A propeller at
incidence in forward flight gets the same force: the propeller normal force.

The theory assumes the blade speed dominates (advance ratio below about one),
so the edgewise speed is capped at the tip speed. The force therefore fades as
the rotor slows and is zero when it stops; a stopped propeller is assumed
parked edge-on to the flow (otherwise add its drag to extra_drag_area_m2).
"""

from __future__ import annotations

import casadi as ca
import numpy as np

BLADE_LIFT_SLOPE_PER_RAD = 5.7  # 2 pi less ~10 % for three-dimensional and low-Reynolds-number losses
ROOT_CUTOUT = 0.2               # fraction of the radius without blade (hub)


def mean_blade_pitch_rad(diameter_m, pitch_m, root_cutout=ROOT_CUTOUT, samples=401):
    """Radial mean of theta(r) = atan(pitch / (2 pi r)) over r/R from the root cut-out to the tip."""
    radius = diameter_m / 2.0
    stations = np.linspace(root_cutout, 1.0, samples)
    angles = np.arctan(pitch_m / (2.0 * np.pi * radius * stations))
    return float(np.trapezoid(angles, stations))


def inplane_force_gain(omega, axial_inflow, induced_velocity, *, rho, radius, solidity, blade_drag_coeff,
                       mean_pitch_rad, symbolic=False):
    """Gain k in N per m/s of the in-plane force H = -k * v_edge of one rotor.

    ``axial_inflow`` is the airspeed component along the thrust axis (positive
    into the disk), ``induced_velocity`` the momentum-theory value at the disk.
    """
    fmax = ca.fmax if symbolic else np.maximum
    through_flow = fmax(axial_inflow + induced_velocity, 0.0)
    tip_speed = fmax(omega, 0.0) * radius
    return 0.25 * rho * solidity * np.pi * radius**2 * (
        BLADE_LIFT_SLOPE_PER_RAD * mean_pitch_rad * through_flow
        + blade_drag_coeff * (1.0 - ROOT_CUTOUT**2) * tip_speed
    )


def edge_speed_scale(edge_speed, tip_speed, *, symbolic=False):
    """Factor that caps the edgewise speed used for H at the blade tip speed (advance ratio 1)."""
    fmin, fmax = (ca.fmin, ca.fmax) if symbolic else (np.minimum, np.maximum)
    return fmin(1.0, fmax(tip_speed, 0.0) / (edge_speed + 1e-9))


def inplane_force(omega, thrust, air_velocity_body, direction, *, rho, radius, solidity, blade_drag_coeff,
                  mean_pitch_rad):
    """Body-axis in-plane force of one rotor (numeric model).

    ``air_velocity_body`` is the aircraft velocity relative to the air and
    ``direction`` the unit thrust axis, both in body axes.
    """
    from src.aero.slipstream import glauert_induced_velocity

    axial = float(air_velocity_body @ direction)
    edge_vector = air_velocity_body - axial * direction
    edge = float(np.linalg.norm(edge_vector))
    if edge < 1e-9 or omega <= 0.0:
        return np.zeros(3)
    induced = float(glauert_induced_velocity(thrust, axial, edge, rho, np.pi * radius**2))
    gain = inplane_force_gain(omega, axial, induced, rho=rho, radius=radius, solidity=solidity,
                              blade_drag_coeff=blade_drag_coeff, mean_pitch_rad=mean_pitch_rad)
    return -gain * edge_speed_scale(edge, omega * radius) * edge_vector
