"""Longitudinal transition collocation with the configured aircraft loads."""

import sys
from pathlib import Path

# Add project root to path for imports when run directly
_project_root = Path(__file__).resolve().parents[2]
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from dataclasses import dataclass

import casadi as ca
import numpy as np

from src.aero.rotor_inplane import edge_speed_scale, inplane_force_gain
from src.aero.slipstream import wing_loads_with_slipstream, wing_slipstream_fractions
from src.aero.vtail import wing_downwash_rad
from src.aero.wing_polar import low_speed_aerodynamic_factor, wing_lift_drag_coefficients
from src.configuration.aircraft_parameters import AircraftParameters
from src.dynamics.rotor import thrust_at_inflow, thrust_at_speed_and_inflow


RPM_PER_RAD_S = 30.0 / np.pi


@dataclass(frozen=True)
class TransitionLimits:
    front_omega: float
    rear_omega: float
    tail_rad: float
    motor_slew_rpm_s: float = 6000.0
    tail_rate_deg_s: float = 60.0
    pitch_rate_deg_s: float = 25.0
    pitch_limit_deg: float = 25.0
    longitudinal_accel_mps2: float = 3.0
    vertical_accel_mps2: float = 2.0
    climb_rate_mps: float = 3.0
    altitude_loss_m: float = 3.0
    pitch_reserve_nm: float = 0.6
    min_pair_thrust_n: float = 4.0
    stall_reserve_deg: float = 3.0
    wingborne_speed_mps: float = 12.0
    alpha_limit_deg: float | None = None  # clean-wing angle-of-attack bound for static trims (None = none)


def rotor_thrust_coefficients(aircraft, vx, climb, pitch, tilt, *, symbolic=False,
                              front_omega=None, rear_omega=None):
    """Return per-rotor squared-speed coefficients based on wind-tunnel maxima.

    With rotor speeds given, the coefficient follows advance-ratio similarity
    (thrust = coefficient * omega^2 matches thrust_at_speed_and_inflow). Without
    them, the coefficient is evaluated at the wind-tunnel reference speed.
    """
    if not aircraft.wind_tunnel_thrust or len(aircraft.wind_tunnel_thrust) == 0:
        raise ValueError("Wind tunnel thrust data is required")
    
    sin, cos = (ca.sin, ca.cos) if symbolic else (np.sin, np.cos)
    
    front_inflow = vx * sin(tilt - pitch) + climb * cos(tilt - pitch)
    rear_inflow = -vx * sin(pitch) + climb * cos(pitch)
    
    minimum, maximum = (ca.fmin, ca.fmax) if symbolic else (np.minimum, np.maximum)
    reference = aircraft.thrust_reference_omega
    coefficients = []
    for inflow, omega in ((front_inflow, front_omega), (rear_inflow, rear_omega)):
        if omega is None:
            coefficients.append(
                thrust_at_inflow(aircraft.wind_tunnel_thrust, inflow, minimum=minimum, maximum=maximum)
                / reference**2
            )
        else:
            omega_safe = maximum(omega, 1e-6 * reference)
            coefficients.append(
                thrust_at_inflow(
                    aircraft.wind_tunnel_thrust, inflow * reference / omega_safe,
                    minimum=minimum, maximum=maximum,
                ) / reference**2
            )
    return tuple(coefficients)


def longitudinal_loads(
    aircraft: AircraftParameters, low_speed_full_load_mps=0.5, *, exact_kinematics=False, diagnostics=False,
) -> ca.Function:
    """Return acceleration, pitch moment, and flow angles for symmetric flight.

    The state is [forward speed, climb rate, altitude change, pitch, pitch
    rate]. Actuators are [tilt, front rad/s, rear rad/s, symmetric tail angle].
    This is the longitudinal slice of the rigid-body model, outside ground effect.
    """
    state = ca.SX.sym("state", 5)
    control = ca.SX.sym("control", 4)
    vx, climb, _height, pitch, pitch_rate = ca.vertsplit(state)
    tilt, front_omega, rear_omega, tail = ca.vertsplit(control)
    front_omega = ca.fmin(ca.fmax(front_omega, 0), aircraft.rotor_omega_limit)
    rear_omega = ca.fmin(ca.fmax(rear_omega, 0), aircraft.rotor_omega_limit)
    front_xz = np.array([pos[:3:2] for pos in aircraft.motor_positions if pos[3]])
    rear_x = [pos[0] for pos in aircraft.motor_positions if not pos[3]]
    if len(front_xz) != 2 or len(rear_x) != 2:
        raise ValueError("transition trajectory requires two tilting and two fixed rotors")
    front_coefficient, rear_coefficient = rotor_thrust_coefficients(
        aircraft, vx, climb, pitch, tilt, symbolic=True, front_omega=front_omega, rear_omega=rear_omega,
    )
    front = 2 * front_coefficient * front_omega**2
    rear = 2 * rear_coefficient * rear_omega**2
    pivot_x, pivot_z = aircraft.tilt_pivot_xz_m
    front_arm = float(front_xz[:, 0].mean()) - pivot_x + pivot_x * ca.cos(tilt) + pivot_z * ca.sin(tilt)
    rear_arm = float(np.mean(rear_x))

    speed_squared = vx**2 + climb**2
    speed = ca.sqrt(speed_squared + 1e-12)
    if exact_kinematics:
        # Keep the aft-flow quadrant in disturbed replay. Only regularize the
        # zero-flow origin, where the rigid-body aerodynamics are inactive.
        moving = speed_squared > 1e-12
        path_angle = ca.atan2(climb, ca.if_else(moving, vx, 1e-6))
        u_body = vx * ca.cos(pitch) + climb * ca.sin(pitch)
        w_body = vx * ca.sin(pitch) - climb * ca.cos(pitch)
        alpha = ca.atan2(w_body, ca.if_else(moving, u_body, 1e-6))
    else:
        path_angle = ca.atan2(climb, ca.fmax(vx, 0.05))
        alpha = pitch - path_angle
        u_body = speed * ca.cos(alpha)
        w_body = speed * ca.sin(alpha)
    disk_area = np.pi * (aircraft.prop_diameter_m / 2.0)**2
    front_fraction, rear_fraction = wing_slipstream_fractions(aircraft)
    wing = wing_loads_with_slipstream(
        u_body, w_body, tilt, front, rear,
        wing_area=aircraft.wing_area, rho=aircraft.air_density, disk_area=disk_area,
        front_fraction=front_fraction, rear_fraction=rear_fraction,
        polar=dict(
            cl_zero=aircraft.wing_lift_coefficient_zero,
            lift_slope_per_rad=aircraft.wing_lift_slope,
            stall_angle_rad=np.deg2rad(aircraft.wing_stall_angle_deg),
            cd_zero=aircraft.wing_drag_coeff,
            aspect_ratio=aircraft.wing_aspect_ratio,
            oswald_efficiency=aircraft.oswald_efficiency,
            cd_90=aircraft.wing_drag_coeff_90,
        ),
        mean_chord=aircraft.wing_mean_chord_m, cm_zero=aircraft.wing_pitch_moment_zero,
        cm_slope=aircraft.wing_pitch_moment_slope, low_speed_full_load_mps=low_speed_full_load_mps,
        symbolic=True,
    )
    alpha_eff = wing["slipstream_alpha"]
    lift = wing["lift"]
    active = low_speed_aerodynamic_factor(speed, low_speed_full_load_mps)

    # Rotor in-plane (H) force per pair, body axes (src.aero.rotor_inplane). The front
    # disk plane holds (cos t, 0, sin t); the rear disks are horizontal.
    radius = aircraft.prop_diameter_m / 2.0
    inplane = dict(rho=aircraft.air_density, radius=radius, solidity=aircraft.prop_solidity,
                   blade_drag_coeff=aircraft.prop_blade_drag_coeff,
                   mean_pitch_rad=aircraft.prop_mean_blade_pitch_rad, symbolic=True)
    front_edge = u_body * ca.cos(tilt) + w_body * ca.sin(tilt)
    front_axial = u_body * ca.sin(tilt) - w_body * ca.cos(tilt)
    front_inplane = -2 * inplane_force_gain(front_omega, front_axial, wing["front_induced"], **inplane) \
        * edge_speed_scale(ca.fabs(front_edge), front_omega * radius, symbolic=True) * front_edge
    rear_inplane = -2 * inplane_force_gain(rear_omega, -w_body, wing["rear_induced"], **inplane) \
        * edge_speed_scale(ca.fabs(u_body), rear_omega * radius, symbolic=True) * u_body
    rotor_x = front_inplane * ca.cos(tilt) + rear_inplane
    rotor_z = front_inplane * ca.sin(tilt)
    front_hub_z = float(front_xz[:, 1].mean()) - pivot_z
    rear_hub_z = float(np.mean([pos[2] for pos in aircraft.motor_positions if not pos[3]]))
    front_inplane_moment = front_inplane * (pivot_z * ca.cos(tilt) - pivot_x * ca.sin(tilt) + front_hub_z)
    rear_inplane_moment = rear_inplane * rear_hub_z

    # V-tail in the wing wake: downwash turns the local flow down, the wake lowers the
    # dynamic pressure, and lift and drag act normal to and along that local flow.
    tail_cosine = np.cos(np.deg2rad(aircraft.vtail_dihedral_deg))
    downwash = wing_downwash_rad(lift, speed_squared, rho=aircraft.air_density, wingspan=aircraft.wingspan,
                                 factor=aircraft.vtail_downwash_factor, symbolic=True)
    # Pitch rate moves the tail through the air at q x arm (tail pitch damping); zero in trim.
    tail_u = ca.if_else(speed_squared > 1e-12, u_body, 1e-6) if exact_kinematics else u_body
    tail_flow = ca.atan2(w_body + pitch_rate * aircraft.vtail_arm_length, tail_u) - downwash
    cl_tail = ca.fmin(aircraft.vtail_max_lift_coefficient, ca.fmax(
        -aircraft.vtail_max_lift_coefficient, aircraft.vtail_lift_slope * (tail_flow + tail_cosine * tail),
    ))
    cd_tail = aircraft.vtail_drag_coeff + cl_tail**2 / (
        np.pi * aircraft.vtail_oswald_efficiency * aircraft.vtail_aspect_ratio
    )
    q_tail_area = (active * 0.5 * aircraft.air_density * speed_squared * aircraft.vtail_area
                   * aircraft.vtail_dynamic_pressure_ratio)
    tail_lift = q_tail_area * cl_tail * tail_cosine
    tail_drag = q_tail_area * cd_tail
    tail_x = -tail_drag * ca.cos(tail_flow) + tail_lift * ca.sin(tail_flow)
    tail_z = -tail_drag * ca.sin(tail_flow) - tail_lift * ca.cos(tail_flow)
    # Fuselage and other parasite drag along the relative wind, through the CG.
    fuselage_drag = active * 0.5 * aircraft.air_density * speed_squared * aircraft.fuselage_drag_area_m2
    fuselage_x = -fuselage_drag * u_body / speed
    fuselage_z = -fuselage_drag * w_body / speed
    wing_x_body, wing_z_body = wing["force_x"], wing["force_z"]
    wing_moment = wing["moment_coefficient_term"] - aircraft.wing_aerodynamic_center_x_m * wing_z_body
    tail_moment = aircraft.vtail_arm_length * tail_z

    def earth_up(x_body, z_body):
        return x_body * ca.sin(pitch) - z_body * ca.cos(pitch)

    front_moment = front_arm * front + front_inplane_moment
    rear_moment = rear_arm * rear + rear_inplane_moment
    moment = front_moment + rear_moment + wing_moment + tail_moment
    body_x = wing_x_body + fuselage_x + rotor_x + tail_x
    body_z = wing_z_body + fuselage_z + rotor_z + tail_z
    fx = front * ca.sin(tilt - pitch) - rear * ca.sin(pitch) + body_x * ca.cos(pitch) + body_z * ca.sin(pitch)
    f_up = front * ca.cos(tilt - pitch) + rear * ca.cos(pitch) + earth_up(body_x, body_z)
    wing_lift_up = earth_up(*wing["lift_body"])
    wing_drag_up = earth_up(*wing["drag_body"])
    output = ca.vertcat(
        fx / aircraft.mass, f_up / aircraft.mass - aircraft.gravity, moment,
        alpha, alpha_eff, front, rear, front_arm - rear_arm * ca.cos(tilt), lift,
        wing_lift_up, wing_drag_up,
        earth_up(tail_x, tail_z),
        wing_moment, front_moment, rear_moment, tail_moment,
    )
    if diagnostics:
        output = ca.vertcat(output, body_x + front * ca.sin(tilt),
                            body_z - front * ca.cos(tilt) - rear,
                            wing["drag"], tail_lift / tail_cosine, tail_drag,
                            earth_up(rotor_x, rotor_z), earth_up(fuselage_x, fuselage_z))
    return ca.Function("longitudinal_loads", [state, control], [output])


def optimize_trajectory(
    aircraft, limits, target_speed, guess, *, duration_s=32.0,
    low_speed_full_load_mps=0.5, tilt_schedule_exponent=None, flow_guard_extra_deg=0.0,
    waypoint=None, margin_objective=False, airborne_start=None, trim_tolerance=0.0,
):
    """Solve motion and actuator continuity at nodes and interval midpoints.

    ``trim_tolerance`` is a normalized residual (force/weight, moment/(weight*chord))
    allowed in the per-node steady-trim requirement; zero enforces exact trim.
    """
    load = longitudinal_loads(aircraft, low_speed_full_load_mps)
    steps = guess.shape[1] - 1
    dt = duration_s / steps
    opti = ca.Opti()
    motion_scale = ca.diag(ca.DM([30.0, 3.0, 3.0, 0.25, 0.35]))
    control_scale = ca.diag(ca.DM([np.pi / 2, 12000 / RPM_PER_RAD_S, 12000 / RPM_PER_RAD_S, 0.2]))
    x_scaled = opti.variable(5, steps + 1)
    u_scaled = opti.variable(4, steps + 1)
    trim_scaled = opti.variable(4, steps + 1)
    x = motion_scale @ x_scaled
    u = control_scale @ u_scaled
    trim_scale = ca.diag(ca.DM([0.25, 12000 / RPM_PER_RAD_S, 12000 / RPM_PER_RAD_S, 0.2]))
    trim = trim_scale @ trim_scaled
    if airborne_start is None:
        # Calculate hover omega from wind tunnel data at zero inflow
        if not aircraft.wind_tunnel_thrust or len(aircraft.wind_tunnel_thrust) == 0:
            raise ValueError("Wind tunnel thrust data is required")
        static_thrust_per_motor = aircraft.wind_tunnel_thrust[0][1]  # At 0 m/s inflow
        total_weight = aircraft.mass * aircraft.gravity
        # For hover: 4 motors × thrust_per_motor = weight
        # This is now a constraint check only; motor RPM is determined by wind tunnel calibration
        max_hover_thrust = 4 * static_thrust_per_motor
        if max_hover_thrust < total_weight:
            raise RuntimeError(
                f"Aircraft cannot hover: requires {total_weight:.1f} N, "
                f"but max thrust is {max_hover_thrust:.1f} N (from wind tunnel data)"
            )
        hover_omega = aircraft.thrust_reference_omega * np.sqrt(total_weight / max_hover_thrust)
        opti.subject_to(x[:, 0] == 0)
        opti.subject_to(u[:, 0] == ca.DM([0.0, hover_omega, hover_omega, 0.0]))
    else:
        start_speed, start_deflection = airborne_start
        opti.subject_to(x[[0, 1, 2, 4], 0] == ca.DM([start_speed, 0.0, 0.0, 0.0]))
        opti.subject_to(u[0, 0] == start_deflection)
        opti.subject_to(load(x[:, 0], u[:, 0])[:3] == 0)
    opti.subject_to(x[0, -1] == target_speed)
    opti.subject_to(x[1:3, -1] == 0)
    opti.subject_to(x[4, -1] == 0)
    opti.subject_to(u[0, -1] == np.pi / 2)
    opti.subject_to(load(x[:, -1], u[:, -1])[:3] == 0)
    if waypoint is not None:
        node, speed, deflection = waypoint
        if not 0 < node < steps:
            raise ValueError("waypoint node must be interior")
        opti.subject_to(x[0, node]**2 + x[1, node]**2 == speed**2)
        opti.subject_to(u[0, node] == deflection)
    rates = ca.diff(u, 1, 1) / dt
    opti.subject_to(opti.bounded(0, rates[0, :], aircraft.max_tilt_rate))
    opti.subject_to(opti.bounded(-limits.motor_slew_rpm_s / RPM_PER_RAD_S, rates[1:3, :], limits.motor_slew_rpm_s / RPM_PER_RAD_S))
    opti.subject_to(opti.bounded(-np.deg2rad(limits.tail_rate_deg_s), rates[3, :], np.deg2rad(limits.tail_rate_deg_s)))
    opti.subject_to(ca.diff(x[0, :], 1, 1) >= 0)
    opti.subject_to(opti.bounded(0, u[1, :], limits.front_omega))
    opti.subject_to(opti.bounded(0, u[2, :], limits.rear_omega))
    opti.subject_to(opti.bounded(-limits.tail_rad, u[3, :], limits.tail_rad))
    max_trim_pitch = np.deg2rad(aircraft.wing_stall_angle_deg)
    opti.subject_to(opti.bounded(-max_trim_pitch, trim[0, :], max_trim_pitch))
    opti.subject_to(opti.bounded(0, trim[1, :], limits.front_omega))
    opti.subject_to(opti.bounded(0, trim[2, :], limits.rear_omega))
    opti.subject_to(opti.bounded(-limits.tail_rad, trim[3, :], limits.tail_rad))

    stall = np.deg2rad(aircraft.wing_stall_angle_deg - limits.stall_reserve_deg)
    def constrain(state, control, forces):
        vx, climb, height, pitch, pitch_rate = ca.vertsplit(state)
        ax, az, _moment, alpha, alpha_eff, front, rear, arm = ca.vertsplit(forces[:8])
        opti.subject_to(opti.bounded(0, vx, target_speed + 0.02))
        opti.subject_to(opti.bounded(-limits.climb_rate_mps, climb, limits.climb_rate_mps))
        opti.subject_to(opti.bounded(-limits.altitude_loss_m, height, limits.altitude_loss_m))
        opti.subject_to(opti.bounded(-np.deg2rad(limits.pitch_limit_deg), pitch, np.deg2rad(limits.pitch_limit_deg)))
        opti.subject_to(opti.bounded(-np.deg2rad(limits.pitch_rate_deg_s), pitch_rate, np.deg2rad(limits.pitch_rate_deg_s)))
        opti.subject_to(opti.bounded(-limits.longitudinal_accel_mps2, ax, limits.longitudinal_accel_mps2))
        opti.subject_to(opti.bounded(-limits.vertical_accel_mps2, az, limits.vertical_accel_mps2))
        speed = ca.sqrt(vx**2 + climb**2 + 1e-12)
        free_alpha_limit = stall + (np.pi - stall) * ca.fmin(1, ca.fmax(0, (4.0 - speed) / 3.5))
        effective_alpha_limit = stall + (np.pi / 2 - stall) * ca.fmin(
            1, ca.fmax(0, (limits.wingborne_speed_mps - speed) / 8.0),
        )
        incidence_buffer = np.deg2rad(flow_guard_extra_deg) * ca.fmin(1, ca.fmax(0, speed - 0.5))
        opti.subject_to(opti.bounded(-free_alpha_limit + incidence_buffer, alpha, free_alpha_limit - incidence_buffer))
        opti.subject_to(opti.bounded(
            -effective_alpha_limit + incidence_buffer - 1e-6, alpha_eff,
            effective_alpha_limit - incidence_buffer + 1e-6,
        ))
        # Differential thrust can change pitch moment while holding the
        # body-vertical rotor force. Reserve authority in both directions.
        needed = limits.pitch_reserve_nm / arm
        rear_change = needed * ca.cos(control[0])
        front_coefficient, rear_coefficient = rotor_thrust_coefficients(
            aircraft, vx, climb, pitch, control[0], symbolic=True,
            front_omega=limits.front_omega, rear_omega=limits.rear_omega,
        )
        front_max = 2 * front_coefficient * limits.front_omega**2
        rear_max = 2 * rear_coefficient * limits.rear_omega**2
        opti.subject_to(opti.bounded(ca.fmax(needed, limits.min_pair_thrust_n), front, front_max - needed))
        opti.subject_to(opti.bounded(ca.fmax(rear_change, limits.min_pair_thrust_n), rear, rear_max - rear_change))

    def rhs(state, forces):
        return ca.vertcat(forces[0], forces[1], state[1], state[4], forces[2] / aircraft.inertia_yy)

    loads = load.map(steps + 1)(x, u)
    for node in range(steps + 1):
        constrain(x[:, node], u[:, node], loads[:, node])
        # Each speed–tilt node must also admit independent steady level trim.
        trim_speed = ca.sqrt(x[0, node]**2 + x[1, node]**2 + 1e-12)
        trim_load = load(
            ca.vertcat(trim_speed, 0, 0, trim[0, node], 0),
            ca.vertcat(u[0, node], trim[1:, node]),
        )
        if trim_tolerance > 0:
            trim_scale_loads = ca.DM([
                aircraft.gravity, aircraft.gravity,
                aircraft.mass * aircraft.gravity * max(aircraft.wing_mean_chord_m, 0.01),
            ])
            opti.subject_to(opti.bounded(-trim_tolerance, trim_load[:3] / trim_scale_loads, trim_tolerance))
        else:
            opti.subject_to(trim_load[:3] == 0)
    for step in range(steps):
        left, right = x[:, step], x[:, step + 1]
        left_rate, right_rate = rhs(left, loads[:, step]), rhs(right, loads[:, step + 1])
        middle = (left + right) / 2 + dt / 8 * (left_rate - right_rate)
        middle_control = (u[:, step] + u[:, step + 1]) / 2
        middle_load = load(middle, middle_control)
        constrain(middle, middle_control, middle_load)
        integral = dt / 6 * (left_rate + 4 * rhs(middle, middle_load) + right_rate)
        opti.subject_to(ca.solve(motion_scale, right - left - integral) == 0)

    speed_reference = guess[0, :].reshape(1, -1)
    tilt_reference = guess[5, :].reshape(1, -1)
    tilt_tracking_weight = 0.3
    if tilt_schedule_exponent is not None:
        # Smaller exponents favor tilting early. Larger ones leave more
        # acceleration to the low-tilt part of the transition.
        ratio = ca.fmax(x[0, :] / target_speed, 0.0)
        offset = 0.025
        start = offset**tilt_schedule_exponent
        scale = (1.0 + offset)**tilt_schedule_exponent - start
        tilt_reference = (np.pi / 2) * ((ratio + offset)**tilt_schedule_exponent - start) / scale
        tilt_tracking_weight = 24.0
    control_change = ca.diff(u_scaled, 1, 1) / dt
    extra_cost = 0
    if margin_objective:
        # Cubic normalized rotor speed is a control-effort proxy; no electrical data is required.
        effort = ca.sum2(ca.sum1((u[1:3, :] / aircraft.thrust_reference_omega)**3))
        peak_loss = opti.variable()
        opti.subject_to(peak_loss >= 0)
        opti.subject_to(peak_loss >= -x[2, :])
        extra_cost = 35 * peak_loss + 0.3 * effort + 4 * ca.sumsqr(x_scaled[4, :]) + ca.sumsqr(u_scaled[3, :])
    opti.minimize(
        8.0 * ca.sumsqr(x_scaled[2, :]) + 0.3 * ca.sumsqr(x_scaled[1, :])
        + 1.0 * ca.sumsqr(x_scaled[4, :]) + 2.0 * ca.sumsqr(control_change)
        + 5.0 * ca.sumsqr(ca.diff(control_change, 1, 1))
        + 2.0 * ca.sumsqr((x[0, :] - speed_reference) / target_speed)
        + tilt_tracking_weight * ca.sumsqr(u[0, :] - tilt_reference) + 0.05 * ca.sumsqr(u_scaled[1:3, :])
        + 0.02 * ca.sumsqr(ca.diff(trim_scaled, 1, 1))
        + extra_cost
    )
    opti.set_initial(x_scaled, np.linalg.solve(np.asarray(motion_scale), guess[:5]))
    opti.set_initial(u_scaled, np.linalg.solve(np.asarray(control_scale), guess[5:]))
    opti.set_initial(trim_scaled, np.linalg.solve(np.asarray(trim_scale), guess[[3, 6, 7, 8]]))
    opti.solver("ipopt", {"print_time": False, "expand": True}, {
        "print_level": 0, "sb": "yes", "max_iter": 3000, "tol": 1e-5,
        "acceptable_tol": 1e-6,
    })
    solution = opti.solve()
    return np.linspace(0, duration_s, steps + 1), solution.value(x), solution.value(u)
