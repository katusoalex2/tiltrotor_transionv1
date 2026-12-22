"""Rotor slipstream over the wing, shared by the rigid-body and CasADi models.

The wing is split into three parts:

* a part washed by the front (tilting) rotors,
* a part washed by the rear (fixed, vertical) rotors,
* the remaining clean wing, which sees only the freestream.

Each part gets its own local flow (freestream plus that rotor group's induced
velocity), its own angle of attack, and lift/drag resolved along its own local
flow, so a slipstream blowing down on the wing produces a download.

The induced velocity follows Glauert momentum theory, which reduces to the
hover value sqrt(T / (2 rho A)) at zero airspeed and falls as the rotor moves
through the air edgewise or axially. The induced velocity at the disk is used
because the rotors sit in the plane of the wing.

Area fractions come from the planform and hover rotor positions: each rotor
washes a spanwise strip one diameter wide, and within that strip the chord is
shared between front and rear rotors by their chordwise disk overlap. The
movement of the front disk as the nacelle tilts is neglected.
"""

from __future__ import annotations

import casadi as ca
import numpy as np

from src.aero.wing_polar import low_speed_aerodynamic_factor, wing_lift_drag_coefficients


def _ops(symbolic):
    if symbolic:
        return ca.sqrt, ca.fmax, ca.atan2, ca.sin, ca.cos
    return np.sqrt, np.maximum, np.arctan2, np.sin, np.cos


def glauert_induced_velocity(thrust_per_rotor, axial_inflow_mps, edgewise_mps, rho, disk_area, *,
                             symbolic=False, iterations=8):
    """Induced velocity at the disk from momentum theory in forward flight.

    Solves v * sqrt(V_edge^2 + (V_axial + v)^2) = T / (2 rho A) with Newton
    iterations started from the hover value, which is never below the root,
    so the iteration converges monotonically. Axial inflow is the airspeed
    component along the thrust axis (positive = climbing into the disk);
    negative values (descent-like flow) are clipped to zero, outside the
    vortex-ring state that momentum theory cannot represent.
    """
    sqrt, fmax, *_ = _ops(symbolic)
    hover_squared = fmax(thrust_per_rotor, 0.0) / (2.0 * rho * disk_area)
    axial = fmax(axial_inflow_mps, 0.0)
    velocity = sqrt(hover_squared + 1e-12)
    for _ in range(iterations):
        flow = sqrt(edgewise_mps**2 + (axial + velocity) ** 2 + 1e-12)
        residual = velocity * flow - hover_squared
        slope = flow + velocity * (axial + velocity) / flow
        velocity = fmax(velocity - residual / (slope + 1e-9), 0.0)
    return velocity


def _chord_at(aircraft, y):
    half_span = aircraft.wingspan / 2.0
    return aircraft.root_chord + (aircraft.tip_chord - aircraft.root_chord) * min(abs(y), half_span) / half_span


def _leading_edge_x(aircraft, y):
    half_span = aircraft.wingspan / 2.0
    return aircraft.wing_root_le_x_m + (aircraft.wing_tip_le_x_m - aircraft.wing_root_le_x_m) * min(abs(y), half_span) / half_span


def _overlap(a, b):
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


def wing_slipstream_fractions(aircraft):
    """Fractions of wing area washed by the front and by the rear rotors.

    Rotors on the same side are assumed to share one spanwise station (true
    for the configured layout). Chord covered by both disks is split evenly.
    """
    radius = aircraft.prop_diameter_m / 2.0
    half_span = aircraft.wingspan / 2.0
    sides = {}
    for x, y, _z, tilts in aircraft.motor_positions:
        sides.setdefault(np.sign(y), {"y": abs(y), "front": None, "rear": None})
        sides[np.sign(y)]["front" if tilts else "rear"] = x
    front_area = rear_area = 0.0
    for side in sides.values():
        y0 = side["y"]
        low, high = max(0.0, y0 - radius), min(half_span, y0 + radius)
        if high <= low:
            continue
        chord_low, chord_high = _chord_at(aircraft, low), _chord_at(aircraft, high)
        strip_area = (high - low) * (chord_low + chord_high) / 2.0
        chord = _chord_at(aircraft, y0)
        leading = _leading_edge_x(aircraft, y0)
        wing_x = (leading - chord, leading)
        disks = {key: (side[key] - radius, side[key] + radius) for key in ("front", "rear") if side[key] is not None}
        front_cover = _overlap(wing_x, disks["front"]) if "front" in disks else 0.0
        rear_cover = _overlap(wing_x, disks["rear"]) if "rear" in disks else 0.0
        shared = _overlap(wing_x, (max(disks.get("front", (0, -1))[0], disks.get("rear", (0, -1))[0]),
                                   min(disks.get("front", (0, -1))[1], disks.get("rear", (0, -1))[1])))
        front_area += strip_area * (front_cover - shared / 2.0) / chord
        rear_area += strip_area * (rear_cover - shared / 2.0) / chord
    return front_area / aircraft.wing_area, rear_area / aircraft.wing_area


def wing_loads_with_slipstream(
    u, w, tilt, front_pair_thrust, rear_pair_thrust, *,
    wing_area, rho, disk_area, front_fraction, rear_fraction,
    polar, mean_chord, cm_zero, cm_slope, low_speed_full_load_mps, symbolic=False,
):
    """Body-axis wing force (x, z), pitch moment about the wing AC, and diagnostics.

    ``u``/``w`` are the body-axis aircraft velocity relative to the air.
    ``polar`` holds the keyword arguments of ``wing_lift_drag_coefficients``.
    Thrusts are per rotor pair (two rotors each).
    """
    sqrt, fmax, atan2, sin, cos = _ops(symbolic)
    speed = sqrt(u**2 + w**2 + 1e-12)
    front_axial = u * sin(tilt) - w * cos(tilt)
    front_edge = sqrt(fmax(speed**2 - front_axial**2, 0.0) + 1e-12)
    rear_axial = -w
    rear_edge = sqrt(fmax(speed**2 - rear_axial**2, 0.0) + 1e-12)
    front_induced = glauert_induced_velocity(front_pair_thrust / 2.0, front_axial, front_edge, rho, disk_area,
                                             symbolic=symbolic)
    rear_induced = glauert_induced_velocity(rear_pair_thrust / 2.0, rear_axial, rear_edge, rho, disk_area,
                                            symbolic=symbolic)

    # The slipstream moves air opposite to thrust, (sin t, 0, -cos t) in body
    # axes; relative to the wing that adds forward speed and a downwash.
    parts = (
        (1.0 - front_fraction - rear_fraction, u, w),
        (front_fraction, u + front_induced * sin(tilt), w - front_induced * cos(tilt)),
        (rear_fraction, u, w - rear_induced),
    )
    force_x = force_z = moment = lift_up = drag_up = 0.0
    lift_total = drag_total = 0.0
    alphas = []
    for fraction, local_u, local_w in parts:
        local_speed_squared = local_u**2 + local_w**2
        local_speed = sqrt(local_speed_squared + 1e-12)
        if symbolic:
            local_alpha = atan2(local_w, ca.if_else(local_speed_squared > 1e-12, local_u, 1e-6))
        else:
            local_alpha = atan2(local_w, local_u if local_speed_squared > 1e-12 else 1e-6)
        cl, cd = wing_lift_drag_coefficients(local_alpha, **polar)
        q_area = (low_speed_aerodynamic_factor(local_speed, low_speed_full_load_mps)
                  * 0.5 * rho * local_speed_squared * wing_area * fraction)
        lift, drag = q_area * cl, q_area * cd
        lift_x, lift_z = lift * sin(local_alpha), -lift * cos(local_alpha)
        drag_x, drag_z = -drag * cos(local_alpha), -drag * sin(local_alpha)
        force_x = force_x + lift_x + drag_x
        force_z = force_z + lift_z + drag_z
        moment = moment + q_area * mean_chord * (cm_zero + cm_slope * local_alpha)
        lift_total = lift_total + lift
        drag_total = drag_total + drag
        alphas.append(local_alpha)
        lift_up = lift_up + _vector(lift_x, lift_z)
        drag_up = drag_up + _vector(drag_x, drag_z)
    washed = front_fraction + rear_fraction
    washed_alpha = (front_fraction * alphas[1] + rear_fraction * alphas[2]) / washed if washed > 0 else alphas[0]
    return {
        "force_x": force_x, "force_z": force_z, "moment_coefficient_term": moment,
        "lift": lift_total, "drag": drag_total, "freestream_alpha": alphas[0], "slipstream_alpha": washed_alpha,
        "front_induced": front_induced, "rear_induced": rear_induced,
        "lift_body": lift_up, "drag_body": drag_up,
    }


class _BodyVector(tuple):
    """Body x/z vector pair that supports addition (numeric and CasADi)."""

    def __add__(self, other):
        if isinstance(other, (int, float)) and other == 0:
            return self
        return _BodyVector((self[0] + other[0], self[1] + other[1]))

    __radd__ = __add__


def _vector(x, z):
    return _BodyVector((x, z))
