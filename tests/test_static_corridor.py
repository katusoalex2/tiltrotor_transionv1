import numpy as np
import pytest

from scripts import transition_study as study


@pytest.fixture(scope="module")
def context():
    study._init_context(study.load_aircraft_parameters(), study.ControlMargins())
    return study._CONTEXT


def test_tail_preference_keeps_vtail_closer_to_neutral_and_balances_exactly(context):
    dynamics, limits = context["dynamics"], context["limits"]
    tilt = study.deflection_rad_from_tilt_deg(45.0)
    plain = study.trim_point(dynamics, limits, 22.0, tilt)
    centred = study.trim_point(dynamics, limits, 22.0, tilt, tail_preference=study.TAIL_PREFERENCE)

    assert plain["feasible"] and centred["feasible"]
    assert centred["max_normalized_residual"] < 1e-4
    assert abs(centred["tail_deflection_deg"]) <= abs(plain["tail_deflection_deg"]) + 1e-6


def test_hover_has_pitch_authority_in_both_directions(context):
    aircraft, dynamics, limits = context["aircraft"], context["dynamics"], context["limits"]
    trim = study.trim_point(dynamics, limits, 0.0, 0.0)
    nose_up, nose_down = study.pitch_authority(aircraft, dynamics, limits, 0.0, 0.0, trim)

    assert trim["feasible"]
    assert nose_up > 5.0 and nose_down > 5.0


def test_usable_limits_tighten_actuators_and_apply_stall_margin_above_check_speed(context):
    aircraft, limits = context["aircraft"], context["limits"]
    margins = study.ControlMargins()
    check_speed = study.stall_check_speed(aircraft, margins)
    slow, slow_stall = study.usable_limits(aircraft, limits, margins, 0.5 * check_speed)
    fast, fast_stall = study.usable_limits(aircraft, limits, margins, 2.0 * check_speed)

    assert slow.front_omega == pytest.approx((1 - margins.rpm_headroom) * limits.front_omega)
    assert slow.rear_omega == pytest.approx((1 - margins.rpm_headroom) * limits.rear_omega)
    assert slow.tail_rad == pytest.approx(limits.tail_rad - np.deg2rad(margins.vtail_reserve_deg))
    assert not slow_stall and slow.alpha_limit_deg is None
    assert slow.pitch_limit_deg == pytest.approx(limits.pitch_limit_deg - margins.pitch_reserve_deg)
    assert fast_stall
    assert fast.pitch_limit_deg == pytest.approx(limits.pitch_limit_deg - margins.pitch_reserve_deg)
    assert fast.alpha_limit_deg == pytest.approx(aircraft.wing_stall_angle_deg - margins.stall_margin_deg)
    # The stall bound is on the angle of attack: climbing raises the allowed pitch by the path angle.
    assert study.pitch_bounds_deg(fast)[1] == pytest.approx(fast.alpha_limit_deg)
    assert study.pitch_bounds_deg(fast, np.deg2rad(5.0))[1] == pytest.approx(fast.alpha_limit_deg + 5.0)


def test_usable_cell_accepts_hover_and_rejects_slow_cruise(context):
    aircraft, dynamics, limits, margins = (context[name] for name in ("aircraft", "dynamics", "limits", "margins"))
    usable, _trim, info = study.usable_cell(aircraft, dynamics, limits, margins, 0.0, 0.0)
    assert usable and not info["violations"]

    usable, _trim, info = study.usable_cell(
        aircraft, dynamics, limits, margins, 12.0, study.deflection_rad_from_tilt_deg(0.0),
    )
    assert not usable and info["violations"]


def test_trim_schedule_interpolates_inside_and_refuses_to_blend_across_the_boundary(tmp_path):
    from src.control.trim_schedule import TrimSchedule

    rows = []
    for angle in (0, 10):
        for speed in (20, 22):
            rows.append({
                "airspeed_mps": speed, "front_tilt_deg": angle,
                "trimmable": True, "usable": not (angle == 10 and speed == 22),
                "pitch_deg": angle + speed, "front_rpm": 3000.0, "rear_rpm": 0.0, "vtail_deg": -5.0,
            })
    path = tmp_path / "trim_schedule.csv"
    study.write_csv(path, rows)
    schedule = TrimSchedule(path)

    assert schedule.trim(21.0, 5.0)["pitch_deg"] == pytest.approx(26.0)
    assert schedule.is_trimmable(21.0, 5.0)
    assert not schedule.is_usable(21.0, 5.0)  # one surrounding point is not usable
    assert schedule.is_usable(21.0, 0.0)
    assert np.isnan(schedule.trim(30.0, 5.0)["pitch_deg"])  # outside the grid
