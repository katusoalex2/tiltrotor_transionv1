"""Tests for the dynamic-corridor pieces: accelerated trim, wind, plant, controller, schedules, margins."""

import numpy as np
import pytest

from scripts import transition_study as study
from src.control.linear_analysis import loop_margins
from src.control.scheduled_pid import ScheduledPIDController, ScheduleTables, scaled_min_norm
from src.control.transition_schedule import CorridorPath, TiltCommand, plan_speed_profile
from src.simulation.longitudinal import ActuatorDynamics, ActuatorLimits, LongitudinalPlant
from src.simulation.runner import simulate
from src.wind import CalmAir, DrydenTurbulence, OneMinusCosineGust


@pytest.fixture(scope="module")
def aircraft():
    return study.load_aircraft_parameters()


@pytest.fixture(scope="module")
def closed_loop(aircraft):
    limits_trim = study.study_limits(aircraft)
    limits = ActuatorLimits(limits_trim.front_omega, limits_trim.rear_omega, aircraft.vtail_max_deflection_rad)
    plant = LongitudinalPlant(aircraft, limits, low_speed_full_load_mps=study.LOW_SPEED_FULL_LOAD)
    tables = ScheduleTables(aircraft, low_speed_full_load_mps=study.LOW_SPEED_FULL_LOAD)
    return plant, tables, ScheduledPIDController(tables, limits.lower(), limits.upper()), limits


def test_accelerated_trim_tilts_the_thrust_in_hover(aircraft):
    ctx = study.use_setup(study.CorridorSetup(aircraft, study.ControlMargins(), 0.0))
    level = study.trim_point(ctx["dynamics"], ctx["limits"], 0.0, 0.0)
    ahead = study.trim_point(ctx["dynamics"], ctx["limits"], 0.0, 0.0, acceleration=1.0)
    assert level["feasible"] and ahead["feasible"]
    assert ahead["acceleration_ned"][0] == pytest.approx(1.0, abs=0.05)
    # Hover, rotors up: speeding up needs the thrust tilted forward by about atan(a / g).
    assert ahead["pitch_deg"] - level["pitch_deg"] == pytest.approx(-np.rad2deg(np.arctan(1.0 / 9.81)), abs=0.7)


def test_one_minus_cosine_gust_and_dryden_turbulence():
    gust = OneMinusCosineGust(1.0, 2.0, horizontal_mps=-4.0, vertical_mps=2.0)
    assert np.allclose(gust(0.5), 0.0) and np.allclose(gust(3.5), 0.0)
    assert np.allclose(gust(2.0), [-4.0, 2.0])               # peak halfway
    first = DrydenTurbulence(100.0, "light", seed=4)
    again = DrydenTurbulence(100.0, "light", seed=4)
    a = np.array([first(k * 0.01, 20.0) for k in range(4000)])
    b = np.array([again(k * 0.01, 20.0) for k in range(4000)])
    assert np.array_equal(a, b)                              # reproducible from the seed
    assert 0.3 < a[:, 1].std() / first.sigma_w < 2.0         # right order of magnitude over 40 s


def test_plant_holds_a_scheduled_trim_and_respects_actuator_limits(closed_loop):
    plant, tables, _, limits = closed_loop
    trim, _, _, _ = tables.lookup(25.0, 0.0)
    x = np.array([0, 100.0, 25.0, 0, trim[0], 0, trim[1], trim[2], trim[3], np.deg2rad(90.0)])
    rates = np.asarray(plant.rhs(x, np.array([trim[1], trim[2], trim[3], np.deg2rad(90.0)]), np.zeros(2))).ravel()
    assert np.max(np.abs(rates[2:6])) < 0.1                  # trim tolerance: 0.005 g and the moment
    # Commands beyond the limits are clipped; the V-tail and tilt move at their rate limits.
    far = np.array([1e5, -50.0, 2.0, -1.0])
    rates = np.asarray(plant.rhs(x, far, np.zeros(2))).ravel()
    act = ActuatorDynamics()
    assert rates[6] == pytest.approx((limits.front_omega_max - x[6]) / act.motor_time_constant_s)
    assert rates[8] == pytest.approx(act.servo_rate_limit_rad_s)
    assert rates[9] == pytest.approx(-plant.tilt_rate_limit)


def test_allocation_meets_a_reachable_demand_and_ignores_dead_effectors():
    effectiveness = np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.5, 0.0, 0.0]])
    du = scaled_min_norm(effectiveness, np.array([0.0, 1.0, 0.0]), np.ones(3))
    assert du == pytest.approx([0.0, 0.5, 0.0], abs=1e-3)
    assert du[2] == pytest.approx(0.0)                       # the column with no effect is not used


def test_pitch_protection_reallocates_the_lost_wing_lift():
    from types import SimpleNamespace

    trim = np.array([0.0, 200.0, 200.0, 0.0])
    effectiveness = np.array([[0, 0.01, 0, 0], [20, 0, 0.01, 0], [0, 0, 0, 10]])
    tables = SimpleNamespace(lookup=lambda speed, elevation: (trim, effectiveness, 1.0, 1.0))
    controller = ScheduledPIDController(tables, [0, 0, -1, 0], [600, 600, 1, np.pi / 2])
    pitch = np.deg2rad(controller.gains.alpha_limit_deg)
    measurement = {"airspeed_mps": 12.0, "forward_airspeed_mps": 12.0, "elevation_deg": 45.0,
                   "height_m": 100.0, "climb_rate_mps": 0.0, "air_path_rad": 0.0,
                   "pitch_rad": pitch, "pitch_rate_rad_s": 0.0}
    reference = {"speed_mps": 12.0, "height_m": 100.0, "vertical_acceleration_mps2": 6.0,
                 "tilt_rad": np.pi / 4}
    command, _, info = controller.law(measurement, reference, np.zeros(3))
    assert info["pitch_limited"]
    assert info["pitch_cmd_rad"] == pytest.approx(pitch)
    achieved = effectiveness @ np.r_[pitch - trim[0], command[:3] - trim[1:]]
    assert achieved == pytest.approx([0.0, 6.0, 0.0], abs=0.01)


def test_controller_holds_hover_and_cruise_and_rejects_a_gust(closed_loop):
    plant, tables, controller, _ = closed_loop
    for speed, elevation, wind in ((0.0, 90.0, OneMinusCosineGust(1.0, 2.0, horizontal_mps=-3.0)),
                                   (25.0, 0.0, OneMinusCosineGust(1.0, 2.0, vertical_mps=3.0))):
        trim, _, _, _ = tables.lookup(speed, elevation)
        tilt = np.deg2rad(90.0 - elevation)
        x0 = np.array([0, 100.0, speed, 0, trim[0], 0, trim[1], trim[2], trim[3], tilt])
        log = simulate(plant, controller, lambda t, m: {"speed_mps": speed, "height_m": 100.0, "tilt_rad": tilt},
                       wind, x0, duration_s=12.0)
        assert log["status"] == "completed"
        assert np.max(np.abs(log["height_m"] - 100.0)) < 1.5
        assert abs(log["height_m"][-1] - 100.0) < 0.3 and abs(log["forward_airspeed_mps"][-1] - speed) < 0.3


def test_transition_path_profile_and_tilt_command():
    boundaries = {
        "usable_lower": [{"front_tilt_deg": e, "min_airspeed_mps": v} for e, v in ((90, 0), (60, 10), (0, 20))],
        "usable_upper": [{"front_tilt_deg": e, "max_airspeed_mps": v} for e, v in ((90, 25), (60, 40), (0, 40))],
    }
    path = CorridorPath(boundaries, 0.5)
    assert path.elevation_deg(0.0) == 90.0 and path.elevation_deg(100.0) == 0.0
    assert path.cruise_entry_mps == pytest.approx(30.0)
    speeds = np.linspace(0, 40, 81)
    assert np.all(np.diff([path.elevation_deg(v) for v in speeds]) <= 1e-12)   # elevation falls with speed
    profile = plan_speed_profile(path, start_mps=0.0, end_mps=30.0, nominal_mps2=1.0, tilt_rate_deg_s=20.0,
                                 jerk_mps3=1.0)
    assert profile.speed_mps[-1] == pytest.approx(30.0, abs=0.01) and np.max(profile.acceleration_mps2) <= 1.0 + 1e-9
    assert np.max(np.abs(np.diff(profile.acceleration_mps2))) <= 0.01 + 1e-9         # jerk 1 m/s^3 at 0.01 s
    tilt = TiltCommand(path, "forward", 90.0, rate_deg_s=10.0)
    values = [tilt(0.1 * k, speed) for k, speed in enumerate([0, 15, 15, 30, 10, 10])]
    assert values[-1] <= values[-3]                         # slowing down again does not tilt back up
    assert np.all(np.abs(np.diff(values)) <= 1.0 + 1e-9)    # 10 deg/s at 0.1 s steps


def _band(lower_of, upper_of, step=2.5):
    elevations = np.arange(0.0, 90.0 + 1e-9, step)
    return {"usable_lower": [{"front_tilt_deg": e, "min_airspeed_mps": lower_of(e)} for e in elevations],
            "usable_upper": [{"front_tilt_deg": e, "max_airspeed_mps": upper_of(e)} for e in elevations]}


def test_corridor_path_smooths_the_corner_keeps_off_the_edges_and_obeys_cap_and_slope():
    # The lower edge drops from 13 m/s at 70 deg to hover at 72.5 deg, as above the low-speed pocket.
    def lower_of(e):
        return 19.0 - 6.0 * e / 70.0 if e <= 70.0 else 0.0

    boundaries = _band(lower_of, lambda e: 42.0)
    raw = CorridorPath(boundaries, 0.3, smoothing_deg=0.0, edge_margin=0.0, max_slope_deg_per_mps=1e9)
    path = CorridorPath(boundaries, 0.3)
    assert np.max(np.diff(path.speeds)) < 0.5 * np.max(np.diff(raw.speeds))   # the corner is spread out
    assert np.all(np.diff(path.speeds) > 0) and np.all(np.diff(path.elevations) < 0)
    band = 42.0 - np.array([lower_of(e) for e in path.elevations])
    low = np.array([lower_of(e) for e in path.elevations])
    assert np.all(path.speeds >= low + 0.1 * band - 1e-9) and np.all(path.speeds <= 42.0 - 0.1 * band + 1e-9)
    for candidate in (path, CorridorPath(boundaries, 0.5, speed_cap_mps=19.7)):
        slopes = -np.diff(candidate.elevations) / np.diff(candidate.speeds)
        assert np.max(slopes) <= 40.0 + 1e-9
    capped = CorridorPath(boundaries, 0.5, speed_cap_mps=19.7)
    assert capped.cruise_entry_mps <= 19.7 + 1e-9 and capped.elevation_deg(19.71) == 0.0
    loose = CorridorPath(boundaries, 0.5, speed_cap_mps=40.0)
    assert loose.cruise_entry_mps == pytest.approx(CorridorPath(boundaries, 0.5).cruise_entry_mps)


def test_stall_criterion_counts_a_lasting_stall_and_lost_control_stops_the_run(aircraft):
    from scripts import pass_criteria as criteria

    t = np.arange(0.0, 10.0, 0.01)
    stall = aircraft.wing_stall_angle_deg
    alpha = np.full_like(t, np.deg2rad(stall - 5.0))
    alpha[(t >= 2.0) & (t < 2.3)] = np.deg2rad(stall + 4.0)           # a 0.3 s excursion, as in a gust
    log = {"time_s": t, "airspeed_mps": np.full_like(t, 15.0), "alpha": alpha}
    brief = criteria.stall_summary(log, aircraft)
    assert brief["max_alpha_deg"] == pytest.approx(stall + 4.0) and brief["stall_margin_deg"] == pytest.approx(-4.0)
    assert brief["stall_time_s"] == pytest.approx(0.3, abs=0.011) and not brief["stalled"]
    alpha[(t >= 5.0) & (t < 5.8)] = np.deg2rad(stall + 1.0)           # 0.8 s above the stall angle
    assert criteria.stall_summary(log, aircraft)["stalled"]
    slow = dict(log, airspeed_mps=np.full_like(t, 0.5 * criteria.stall_check_speed(aircraft)))
    assert np.isnan(criteria.stall_summary(slow, aircraft)["max_alpha_deg"])
    assert not criteria.stall_summary(slow, aircraft)["stalled"]      # below the check speed it is benign
    stop = criteria.lost_control_stop(100.0)
    assert not stop(0.0, {"pitch_rad": np.deg2rad(40.0), "height_m": 110.0})
    assert stop(0.0, {"pitch_rad": np.deg2rad(61.0), "height_m": 100.0})
    assert stop(0.0, {"pitch_rad": 0.0, "height_m": 79.0})


def test_a_stopped_run_records_the_step_that_stopped_it(closed_loop):
    plant, tables, controller, _ = closed_loop
    trim, _, _, _ = tables.lookup(0.0, 90.0)
    x0 = np.array([0, 100.0, 0.0, 0, trim[0], 0, trim[1], trim[2], trim[3], 0.0])
    log = simulate(plant, controller, lambda t, m: {"speed_mps": 0.0, "height_m": 100.0, "tilt_rad": 0.0},
                   CalmAir(), x0, duration_s=1.0, record_every=2, stop=lambda t, m: t >= 0.05 - 1e-9)
    assert log["status"] == "stopped" and log["time_s"][-1] == pytest.approx(0.05)


def test_a_run_stopped_within_the_averaging_window_is_still_evaluated(closed_loop, aircraft):
    # A trial that loses control in its first second leaves a log shorter than the 1 s average.
    from types import SimpleNamespace

    from scripts.dynamic_transitions import evaluate

    plant, tables, controller, limits = closed_loop
    trim, _, _, _ = tables.lookup(0.0, 90.0)
    x0 = np.array([0, 100.0, 0.0, 0, trim[0], 0, trim[1], trim[2], trim[3], 0.0])
    log = simulate(plant, controller, lambda t, m: {"speed_mps": 0.0, "height_m": 100.0, "tilt_rad": 0.0},
                   CalmAir(), x0, duration_s=5.0, stop=lambda t, m: t >= 0.2 - 1e-9)
    assert log["status"] == "stopped" and 2 <= len(log["time_s"]) < 100
    band = _band(lambda e: 0.0, lambda e: 40.0)
    boundaries = band | {"physical_lower": band["usable_lower"], "physical_upper": band["usable_upper"]}
    run = {"name": "short", "direction": "forward", "cruise_mps": 25.0, "path_fraction": 0.5,
           "profile": SimpleNamespace(duration_s=20.0), "log": log}
    row = evaluate(run, {"limits": limits, "aircraft": aircraft}, boundaries)
    assert not row["completed"] and not row["passed"] and np.isnan(row["transition_time_s"])
    assert row["time_in_usable_fraction"] == 1.0


def test_integrators_can_cancel_the_trim_error_of_the_monte_carlo_aircraft(aircraft):
    # An aircraft off the nominal model, flying the nominal scheduled trim, is left with a steady
    # acceleration error [along the path, vertical, pitch]; the speed, height and pitch integrators
    # must be able to supply it, or the loops settle with a steady error (a hover drift, say).
    import csv

    from scripts import monte_carlo_corridor as mc
    from src.control.scheduled_pid import RPM_PER_RAD_S, PIDGains
    from src.control.trim_schedule import DEFAULT_SCHEDULE
    from src.dynamics.transition_trajectory import longitudinal_loads

    with open(DEFAULT_SCHEDULE, newline="", encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if row["usable"] == "True"]
    points = [([float(r["airspeed_mps"]), 0.0, 0.0, np.deg2rad(float(r["pitch_deg"])), 0.0],
               [np.deg2rad(90.0 - float(r["front_tilt_deg"])), float(r["front_rpm"]) / RPM_PER_RAD_S,
                float(r["rear_rpm"]) / RPM_PER_RAD_S, np.deg2rad(float(r["vtail_deg"]))]) for r in rows]

    def residuals(model):
        load = longitudinal_loads(model, study.LOW_SPEED_FULL_LOAD, exact_kinematics=True)
        return np.array([np.asarray(load(state, control)).ravel()[:3] for state, control in points])

    nominal = residuals(aircraft)
    rng = np.random.default_rng(1)
    worst = np.zeros(3)
    for _ in range(40):
        error = residuals(mc.perturbed_aircraft(aircraft, mc.sample(rng))) - nominal
        error[:, 2] /= aircraft.inertia_yy          # moment -> pitch acceleration, as the controller sees it
        worst = np.maximum(worst, np.abs(error).max(axis=0))
    gains = PIDGains()
    authority = np.array([gains.speed_i, gains.height_i, gains.pitch_i]) * np.asarray(gains.integrator_limits)
    assert np.all(worst < authority), (worst, authority)


def test_gust_bisection_finds_the_largest_tolerated_amplitude(monkeypatch):
    from scripts import gust_corridor as gusts

    limits = {"headwind": 9.0, "tailwind": 9.0, "up": 3.1, "down": 1.6}
    flown = []

    def fake_run(setup, speed, elevation, direction, amplitude, duration):
        flown.append((direction, duration, amplitude))
        passed = amplitude <= limits[direction]
        return {"airspeed_mps": speed, "front_tilt_deg": elevation, "direction": direction,
                "amplitude_mps": float(amplitude), "duration_s": duration, "passed": passed,
                "reasons": "" if passed else "stall"}

    monkeypatch.setattr(gusts, "gust_run", fake_run)
    monkeypatch.setattr(gusts, "_setup", lambda: None)
    tolerated, runs = gusts.tolerated_amplitude(None, 20.0, 0.0, "up", 1.0)
    assert tolerated == 3.0 and [run["amplitude_mps"] for run in runs][:2] == [5.0, 2.0] and len(runs) <= 6
    tolerated, runs = gusts.tolerated_amplitude(None, 20.0, 0.0, "headwind", 1.0)
    assert tolerated == 5.0 and len(runs) == 1                       # passing the largest gust ends the search
    row = gusts.cell_summary(gusts.cell_task(20.0, 0.0))
    assert row["tolerated_gust_mps"] == 1.5 and row["down_tolerated_mps"] == 1.5
    assert row["up_tolerated_mps"] == 3.0 and row["headwind_tolerated_mps"] == 5.0
    assert row["limiting_reason"] == "stall" and row["first_failure"].startswith("down 1.75 m/s 1 s")


def test_loop_margins_match_textbook_values():
    # L(s) = 1 / (s (s + 1)): phase margin 51.8 deg at 0.786 rad/s, no gain margin limit.
    ap, bp = np.array([[0, 1.0], [0, -1.0]]), np.array([[0.0], [1.0]])
    result = loop_margins(ap, bp, np.array([[-1.0, 0.0]]), np.zeros((1, 0)), np.zeros((0, 2)), np.zeros((0, 0)))[0]
    assert result["phase_margin_deg"] == pytest.approx(51.83, abs=0.05) and np.isinf(result["gain_margin_db"])
    # L(s) = 2 / (s + 1)^3: gain margin 20 log10(4) = 12.04 dB at sqrt(3) rad/s.
    ap = np.array([[-1, 1, 0], [0, -1, 1], [0, 0, -1.0]])
    result = loop_margins(ap, np.array([[0], [0], [1.0]]), np.array([[-2.0, 0, 0]]), np.zeros((1, 0)),
                          np.zeros((0, 3)), np.zeros((0, 0)))[0]
    assert result["gain_margin_db"] == pytest.approx(12.04, abs=0.02)
    assert result["gain_margin_freq"] == pytest.approx(np.sqrt(3.0), rel=1e-3)
