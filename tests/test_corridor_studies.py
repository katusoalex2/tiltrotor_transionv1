import numpy as np
import pytest

from scripts import transition_study as study
from src.aero.rotor_inplane import inplane_force
from src.aero.vtail import DOWNWASH_LIMIT_RAD, wing_downwash_rad
from src.configuration.aircraft_models import build_aircraft_dynamics
from src.configuration.aircraft_parameters import load_aircraft_parameters
from src.dynamics.state import AircraftState
from src.dynamics.transition_trajectory import longitudinal_loads


@pytest.fixture(scope="module")
def aircraft():
    return load_aircraft_parameters()


def _inplane(aircraft, omega, velocity, direction=(0.0, 0.0, -1.0), thrust=40.0):
    return inplane_force(omega, thrust, np.asarray(velocity, dtype=float), np.asarray(direction),
                         rho=aircraft.air_density, radius=aircraft.prop_diameter_m / 2,
                         solidity=aircraft.prop_solidity, blade_drag_coeff=aircraft.prop_blade_drag_coeff,
                         mean_pitch_rad=aircraft.prop_mean_blade_pitch_rad)


def test_rotor_inplane_force_opposes_edgewise_motion_and_vanishes_without_it(aircraft):
    assert np.allclose(_inplane(aircraft, 450.0, [0.0, 0.0, 0.0]), 0.0)         # hover
    assert np.allclose(_inplane(aircraft, 450.0, [0.0, 0.0, -5.0]), 0.0)        # pure axial climb
    assert np.allclose(_inplane(aircraft, 0.0, [20.0, 0.0, 0.0]), 0.0)          # stopped rotor
    slow, fast = _inplane(aircraft, 450.0, [10.0, 0.0, 0.0]), _inplane(aircraft, 450.0, [20.0, 0.0, 0.0])
    assert slow[0] < 0.0 and fast[0] < slow[0]                                  # drag, growing with speed
    assert np.allclose(slow[1:], 0.0)
    # A forward-facing propeller at incidence gets a normal force along the crossflow (body -z for w > 0).
    tilted = _inplane(aircraft, 450.0, [20.0, 0.0, 2.0], direction=(1.0, 0.0, 0.0))
    assert tilted[2] < 0.0 and abs(tilted[0]) < 1e-12


def test_wing_downwash_follows_lift_and_stays_bounded(aircraft):
    def downwash(lift, speed, factor=1.0):
        return float(wing_downwash_rad(lift, speed**2, rho=aircraft.air_density, wingspan=aircraft.wingspan,
                                       factor=factor))

    cl = 0.8
    lift = 0.5 * aircraft.air_density * 20.0**2 * aircraft.wing_area * cl
    textbook = 2 * cl / (np.pi * aircraft.wing_aspect_ratio)
    assert downwash(lift, 20.0) == pytest.approx(textbook, rel=0.02)
    assert downwash(-lift, 20.0) == pytest.approx(-downwash(lift, 20.0))
    assert downwash(lift, 20.0, factor=0.0) == 0.0
    assert abs(downwash(100.0, 0.6)) < 1.2 * DOWNWASH_LIMIT_RAD  # finite at very low speed


def test_models_agree_with_rotor_inplane_force_tail_wake_and_flight_path(aircraft):
    dynamics = build_aircraft_dynamics(aircraft, low_speed_full_load_mps=study.LOW_SPEED_FULL_LOAD)
    load = longitudinal_loads(aircraft, study.LOW_SPEED_FULL_LOAD, exact_kinematics=True)
    rng = np.random.default_rng(7)
    for index in range(40):
        speed, path, pitch = rng.uniform(1, 45), rng.uniform(-0.12, 0.12), rng.uniform(-0.2, 0.35)
        tilt, front, rear, tail = rng.uniform(0, np.pi / 2), *rng.uniform(0, 600, 2), rng.uniform(-0.3, 0.3)
        rate = 0.0 if index < 10 else rng.uniform(-1.0, 1.0)  # pitch rate: tail pitch damping
        state = AircraftState(pos=np.array([0.0, 0.0, -100.0]),
                              vel=speed * np.array([np.cos(path), 0.0, -np.sin(path)]),
                              att=np.array([0.0, pitch, 0.0]), omega=np.array([0.0, rate, 0.0]), tilt=tilt)
        dynamics.step(state, np.zeros(3), front, front, rear, rear, tilt, tail, tail, 0.01)
        diagnostic = dynamics.last_diagnostics
        symbolic = np.asarray(load([speed * np.cos(path), speed * np.sin(path), 0, pitch, rate],
                                   [tilt, front, rear, tail])).ravel()
        np.testing.assert_allclose(
            symbolic[:3],
            [diagnostic["acceleration_ned"][0], -diagnostic["acceleration_ned"][2], diagnostic["moment_body"][1]],
            atol=1e-8,
        )
        assert symbolic[12] + symbolic[13] + symbolic[14] + symbolic[15] == pytest.approx(symbolic[2], abs=1e-9)


def test_tail_pitch_damping_opposes_pitch_rate(aircraft):
    load = longitudinal_loads(aircraft, study.LOW_SPEED_FULL_LOAD, exact_kinematics=True)
    controls = [0.0, 380.0, 0.0, -0.15]  # rotors forward, cruise-like
    moment = [float(load([25.0, 0.0, 0.0, 0.07, rate], controls)[2]) for rate in (-0.5, 0.0, 0.5)]
    assert moment[0] > moment[1] > moment[2]                    # nose-up rate -> nose-down moment
    damping = (moment[2] - moment[0]) / 1.0                     # N m per rad/s
    s_tail, arm, rho = aircraft.vtail_area, aircraft.vtail_arm_length, aircraft.air_density
    textbook = -0.5 * rho * 25.0 * s_tail * aircraft.vtail_dynamic_pressure_ratio * aircraft.vtail_lift_slope \
        * np.cos(np.deg2rad(aircraft.vtail_dihedral_deg)) * arm**2
    assert damping == pytest.approx(textbook, rel=0.1)


def test_climb_needs_more_thrust_than_level_and_descent_less(aircraft):
    dynamics = build_aircraft_dynamics(aircraft, low_speed_full_load_mps=study.LOW_SPEED_FULL_LOAD)
    limits = study.study_limits(aircraft)
    cruise = study.deflection_rad_from_tilt_deg(0.0)
    trims = {angle: study.trim_point(dynamics, limits, 28.0, cruise, flight_path=np.deg2rad(angle))
             for angle in (-5.0, 0.0, 5.0)}
    assert all(trim["feasible"] for trim in trims.values())
    rpm = {angle: trim["front_motor_rpm"] for angle, trim in trims.items()}
    assert rpm[-5.0] < rpm[0.0] < rpm[5.0]
    for angle, trim in trims.items():
        assert trim["angle_of_attack_deg"] == pytest.approx(trim["pitch_deg"] - angle)


def test_required_pitch_moment_uses_the_pitch_inertia(aircraft):
    margins = study.ControlMargins(pitch_accel_rad_s2=1.5)
    assert study.required_pitch_moment(aircraft, margins) == pytest.approx(1.5 * aircraft.inertia_yy)


def test_cg_shift_moves_every_station_and_thrust_scaling_scales_the_table(aircraft):
    from scripts.corridor_sensitivity import scale_thrust, shift_cg

    forward = shift_cg(aircraft, 0.03)
    assert forward.wing_aerodynamic_center_x_m == pytest.approx(aircraft.wing_aerodynamic_center_x_m - 0.03)
    assert forward.vtail_arm_length == pytest.approx(aircraft.vtail_arm_length + 0.03)
    assert forward.motor_positions[0][0] == pytest.approx(aircraft.motor_positions[0][0] - 0.03)
    assert forward.tilt_pivot_xz_m[0] == pytest.approx(aircraft.tilt_pivot_xz_m[0] - 0.03)
    stronger = scale_thrust(aircraft, 1.1)
    assert stronger.wind_tunnel_thrust[2][1] == pytest.approx(1.1 * aircraft.wind_tunnel_thrust[2][1])


def test_boundary_march_keeps_a_narrow_gap_the_grid_shows(monkeypatch):
    # Passing speeds: below 9 m/s and above 11 m/s. A 2 m/s march from 8 m/s would step over the notch.
    monkeypatch.setattr(study, "boundary_state", lambda trim: {})
    monkeypatch.setattr(study, "trim_guess", lambda trim: None)

    def check(speed, seeds):
        ok = speed < 9.0 or speed > 11.0
        return ok, {"max_normalized_residual": 0.0 if ok else 1.0}, {}

    def edge(barrier):
        return study.speed_edge_from(check, lambda trim, info: ["gap"], 8.0, None, direction=1, max_speed=20.0,
                                     coarse_step=2.0, resolution=0.1, lookahead=1, barrier=barrier)

    assert edge(None)["max_airspeed_mps"] == 20.0                  # steps over the notch
    kept = edge(10.0)                                              # the grid failed at 10 m/s
    assert kept["status"] == "boundary_found" and 8.9 <= kept["max_airspeed_mps"] < 9.0


def test_corridor_outline_goes_around_the_low_speed_pocket():
    from scripts.corridor_plots import corridor_outline

    edge = {0: 20.0, 10: 19.0, 20: 18.0, 30: 17.0, 40: 16.0, 50: 15.5, 60: 15.0, 70: 12.7, 80: 0.0, 90: 0.0}
    top = {0: 41.0, 10: 42.0, 20: 43.0, 30: 44.0, 40: 45.0, 50: 45.0, 60: 45.0, 70: 43.0, 80: 38.0, 90: 27.0}
    boundaries = {
        "usable_lower": [{"front_tilt_deg": float(e), "min_airspeed_mps": v,
                          "status": "boundary_found" if v else "trims_at_zero_speed"} for e, v in edge.items()],
        "usable_upper": [{"front_tilt_deg": float(e), "max_airspeed_mps": v} for e, v in top.items()]
        + [{"front_tilt_deg": e, "max_airspeed_mps": 7.9} for e in (60.0, 70.0)],   # the pocket below the band
    }
    upper_lines, lower_lines, _ = corridor_outline(boundaries, "usable")
    # Without the point where the gap closes, the edge is not drawn straight across the pocket.
    assert len(upper_lines) == 2 and len(lower_lines) == 2
    assert lower_lines[0][-1] == (12.7, 70.0) and lower_lines[1][0] == (0.0, 80.0)
    boundaries["usable_gap_closure"] = [{"front_tilt_deg": 71.7, "airspeed_mps": 11.4}]
    upper_lines, lower_lines, polygon = corridor_outline(boundaries, "usable")
    assert len(upper_lines) == 1     # the pocket's top edge is now part of the lower edge
    assert lower_lines == [[(20.0, 0.0), (19.0, 10.0), (18.0, 20.0), (17.0, 30.0), (16.0, 40.0), (15.5, 50.0),
                            (15.0, 60.0), (12.7, 70.0), (11.4, 71.7), (7.9, 70.0), (7.9, 60.0), (0.0, 60.0),
                            (0.0, 80.0), (0.0, 90.0)]]
    assert polygon[:len(lower_lines[0])] == lower_lines[0] and polygon[len(lower_lines[0])] == (27.0, 90.0)
    assert polygon[-1] == (41.0, 0.0)
    from scripts.corridor_plots import inside_corridor
    # pocket, gap, hover corner, main band, beyond the upper edge
    inside = inside_corridor(boundaries, "usable", [5.0, 10.0, 0.0, 30.0, 45.0], [65.0, 65.0, 90.0, 30.0, 0.0])
    assert inside.tolist() == [True, False, True, True, False]


def test_corridor_metrics_and_connectivity_on_a_small_corridor():
    rows = []
    for angle in (0, 45, 90):
        for speed in (0, 10, 20, 30):
            trimmable = not (angle == 0 and speed < 20)
            rows.append({"front_tilt_deg": angle, "airspeed_mps": speed, "static_trim_found": trimmable,
                         "usable_with_margins": trimmable and speed < 30, "battery_current_a": 40.0,
                         "wing_vertical_share": -0.2})
    boundaries = {
        "physical_upper": [{"front_tilt_deg": a, "max_airspeed_mps": 35.0} for a in (0.0, 45.0, 90.0)],
        "physical_lower": [{"front_tilt_deg": 0.0, "min_airspeed_mps": 18.0},
                           {"front_tilt_deg": 45.0, "min_airspeed_mps": 0.0},
                           {"front_tilt_deg": 90.0, "min_airspeed_mps": 0.0}],
        "usable_upper": [{"front_tilt_deg": a, "max_airspeed_mps": 25.0} for a in (0.0, 45.0, 90.0)],
        "usable_lower": [{"front_tilt_deg": 0.0, "min_airspeed_mps": 20.0},
                         {"front_tilt_deg": 45.0, "min_airspeed_mps": 0.0},
                         {"front_tilt_deg": 90.0, "min_airspeed_mps": 0.0}],
    }
    metrics = study.corridor_metrics(rows, boundaries, [0.0, 45.0, 90.0])
    assert metrics["physical_min_speed_at_0deg_mps"] == 18.0
    assert metrics["usable_max_speed_at_90deg_mps"] == 25.0
    assert metrics["physical_mean_width_mps"] == pytest.approx((17 / 2 + 35 + 35 / 2) / 2)
    assert metrics["usable_min_width_mps"] == pytest.approx(5.0)
    assert metrics["physical_connected"] and metrics["usable_connected"]
    assert metrics["hover_battery_current_a"] == 40.0
