"""Pass criteria shared by the closed-loop corridor cases (transitions, gusts, Monte Carlo).

A run is judged on the log of src.simulation.runner.simulate:

    pitch         pitch attitude within +/-PITCH_LIMIT_DEG (25 deg)
    height        height error within +/-HEIGHT_LIMIT_M (3 m)
    wing stall    the clean-wing angle of attack is above the stall angle for longer
                  than STALL_DWELL_S (0.5 s) in one go, while the airspeed is at or above
                  the stall-check speed of the usable corridor
                  (transition_study.stall_check_speed: where the whole wing at CL_max
                  could carry a quarter of the weight; below it the wing loads are small
                  and a stalled wing is benign). A shorter excursion, for example while a
                  gust passes, is a transient the controller recovers from; the strict
                  peak angle of attack and stall margin are still reported next to it.
    lost control  |pitch| above LOST_PITCH_DEG (60 deg), |height error| above
                  LOST_HEIGHT_M (20 m) or a diverged simulation. The run stops there
                  (lost_control_stop), and its peaks are not mixed into the statistics
                  of runs that stayed under control.

The limits are study choices, not certification values; change them here.
"""

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import transition_study as study

PITCH_LIMIT_DEG = 25.0
HEIGHT_LIMIT_M = 3.0
STALL_DWELL_S = 0.5
LOST_PITCH_DEG = 60.0
LOST_HEIGHT_M = 20.0


def stall_check_speed(aircraft):
    """Airspeed (m/s) from which the stall criterion applies (same rule as the usable corridor)."""
    return study.stall_check_speed(aircraft, study.ControlMargins())


def lost_control_stop(height_reference_m):
    """``stop`` callback for simulate: ends the run once control is lost."""
    def stop(t, m):
        return (abs(m["pitch_rad"]) > np.deg2rad(LOST_PITCH_DEG)
                or abs(m["height_m"] - height_reference_m) > LOST_HEIGHT_M)

    return stop


def lost_control(log, height_reference_m):
    """True when the run diverged or crossed a loss-of-control limit."""
    if log["status"] == "diverged":
        return True
    return bool(np.max(np.abs(log["pitch_rad"])) > np.deg2rad(LOST_PITCH_DEG)
                or np.max(np.abs(log["height_m"] - height_reference_m)) > LOST_HEIGHT_M)


def stall_summary(log, aircraft, *, stall_angle_deg=None):
    """Peak angle of attack, strict stall margin and stall dwell above the stall-check speed.

    Returns a dict with max_alpha_deg (NaN when the run never reaches the check speed),
    stall_margin_deg (stall angle minus that peak), stall_time_s (longest continuous
    time above the stall angle), stall_total_s and stalled (dwell beyond STALL_DWELL_S).
    """
    stall = aircraft.wing_stall_angle_deg if stall_angle_deg is None else float(stall_angle_deg)
    time = np.asarray(log["time_s"], dtype=float)
    fast = np.asarray(log["airspeed_mps"], dtype=float) >= stall_check_speed(aircraft)
    alpha = np.rad2deg(np.asarray(log["alpha"], dtype=float))
    peak = float(np.max(alpha[fast])) if fast.any() else np.nan
    above = fast & (alpha > stall)
    step = float(np.median(np.diff(time))) if len(time) > 1 else 0.0
    longest = total = 0.0
    if above.any():
        edges = np.flatnonzero(np.diff(np.concatenate(([0], above.astype(int), [0]))))
        lengths = edges[1::2] - edges[::2]
        longest, total = float(lengths.max() * step), float(above.sum() * step)
    return {"max_alpha_deg": peak, "stall_margin_deg": float(stall - peak) if fast.any() else np.nan,
            "stall_time_s": longest, "stall_total_s": total, "stalled": bool(longest > STALL_DWELL_S)}


def limit_reasons(log, aircraft, height_reference_m):
    """Names of the limits a run broke: diverged/lost_control, pitch, stall, height (empty = within limits)."""
    reasons = []
    if lost_control(log, height_reference_m):
        reasons.append("diverged" if log["status"] == "diverged" else "lost_control")
    if np.max(np.abs(np.rad2deg(log["pitch_rad"]))) > PITCH_LIMIT_DEG:
        reasons.append("pitch")
    if stall_summary(log, aircraft)["stalled"]:
        reasons.append("stall")
    if np.max(np.abs(log["height_m"] - height_reference_m)) > HEIGHT_LIMIT_M:
        reasons.append("height")
    return reasons


def describe():
    """The criteria as stored with the results."""
    return {"pitch_limit_deg": PITCH_LIMIT_DEG, "height_limit_m": HEIGHT_LIMIT_M,
            "stall": f"angle of attack above the stall angle for more than {STALL_DWELL_S:g} s at or above the "
                     "stall-check speed (transition_study.stall_check_speed)",
            "stall_dwell_s": STALL_DWELL_S, "lost_control_pitch_deg": LOST_PITCH_DEG,
            "lost_control_height_m": LOST_HEIGHT_M}


if __name__ == "__main__":
    import json

    print(json.dumps(describe(), indent=2))
