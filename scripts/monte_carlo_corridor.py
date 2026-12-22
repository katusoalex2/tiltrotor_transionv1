"""Dynamic corridor, case 4: Monte Carlo transitions with model errors and turbulence.

Usage (from the project folder):

    python scripts/monte_carlo_corridor.py               100 trials per transition and turbulence level
    python scripts/monte_carlo_corridor.py --trials 300  more trials
    python scripts/monte_carlo_corridor.py --show        only print the last saved results
    python scripts/monte_carlo_corridor.py --no-open     do not open the figures

Every trial flies the case 1 and case 2 transitions at 25 m/s (hover -> cruise,
cruise -> hover) with the nominal controller, schedule and speed profile, but
with a plant built from a randomly perturbed aircraft and in Dryden turbulence
(MIL-HDBK-1797 low altitude, at 100 m; light and moderate), and once in calm air
to separate the model errors from the turbulence. The aircraft first
holds its start point for 5 s, so each trial starts from its own equilibrium.

Sampled independently and uniformly per trial:
    mass x0.9-1.1, CG +/-3 cm, pitch inertia x0.8-1.5, propeller thrust x0.9-1.1,
    wing lift slope x0.9-1.1, wing stall angle +/-2 deg, wing drag coefficient x0.8-1.2,
    hover download coefficient (CD90) 0.8-1.6, tail downwash factor 0.5-1.3,
    tail dynamic pressure ratio 0.85-0.95, fuselage diameter x0.9-1.1, turbulence seed

A trial passes on the case 1/2 criteria (scripts/pass_criteria.py, with that
aircraft's stall angle and stall-check speed): it reaches the end state, pitch stays
within +/-25 deg, height within 3 m, and the wing is not stalled for more than 0.5 s.
A trial that loses control (pitch beyond 60 deg or height error beyond 20 m) is
stopped there and counted apart: it fails, but its peaks are not part of the
percentiles, the distributions or the statistical corridor, which describe the
flights that stayed under control. Some sampled aircraft cannot hover within the
usable margins at all (static trim, nominal motors); pass rates are given for all
trials and for the aircraft that can.

The statistical dynamic corridor is the band of airspeeds visited at each rotor
elevation (2.5 to 97.5 percent of the trials under control). Its airspeed is the 1 s
average: the corridor is a quasi-steady (trim) map, and in turbulence the instantaneous
airspeed swings with every gust while the rotor elevation hardly moves, which would
draw horizontal spikes. The gusts' effect is judged by the pass criteria instead.

Outputs in results/monte_carlo/:
    monte_carlo_corridor.png   trajectories (1 s average airspeed) and the 95 % band over the static corridor
    monte_carlo_metrics.png    distributions of peak angle of attack, stall time, height error, time, peak
                               body pitch rate and peak pitch acceleration (roll and yaw rates are zero by
                               construction in this longitudinal model)
    monte_carlo_trials.csv     one row per trial: sampled parameters and results
    monte_carlo.json           settings, pass rates, percentiles and the parameters that matter most
"""

import argparse
import csv
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from scripts import pass_criteria as criteria
from scripts import transition_study as study
from scripts.corridor_sensitivity import scale_thrust, shift_cg
from scripts.dynamic_transitions import (
    HEIGHT_M, TILT_COMMAND_FRACTION, capability_map, closed_loop_setup, evaluate, moving_average, static_boundaries,
    transition_plan, trim_state,
)
from src.control.transition_schedule import TiltCommand
from src.configuration.aircraft_models import build_aircraft_dynamics
from src.simulation.longitudinal import LongitudinalPlant
from src.simulation.runner import simulate
from src.wind import CalmAir, DrydenTurbulence, dryden_intensities

FOLDER = study.RESULTS / "monte_carlo"
CRUISE_MPS = 25.0
PRE_ROLL_S = 5.0
LEVELS = ("calm", "light", "moderate")   # calm: model errors only
DIRECTIONS = ("forward", "back")
SAMPLE_EVERY = 20   # trajectory samples for the statistical corridor (every 0.2 s)
AVERAGE_S = 1.0     # the trajectories' airspeed is averaged over this window (see the docstring)
RANGES = {
    "mass_factor": (0.9, 1.1), "cg_forward_m": (-0.03, 0.03), "inertia_factor": (0.8, 1.5),
    "thrust_factor": (0.9, 1.1), "lift_slope_factor": (0.9, 1.1), "stall_shift_deg": (-2.0, 2.0),
    "wing_drag_factor": (0.8, 1.2), "download_cd90": (0.8, 1.6), "downwash_factor": (0.5, 1.3),
    "tail_pressure_ratio": (0.85, 0.95), "fuselage_diameter_factor": (0.9, 1.1),
}

_STATE = {}


def sample(rng):
    return {name: float(rng.uniform(low, high)) for name, (low, high) in RANGES.items()}


def perturbed_aircraft(nominal, s):
    aircraft = replace(
        nominal, mass=nominal.mass * s["mass_factor"], inertia_yy=nominal.inertia_yy * s["inertia_factor"],
        wing_lift_slope=nominal.wing_lift_slope * s["lift_slope_factor"],
        wing_stall_angle_deg=nominal.wing_stall_angle_deg + s["stall_shift_deg"],
        wing_drag_coeff=nominal.wing_drag_coeff * s["wing_drag_factor"], wing_drag_coeff_90=s["download_cd90"],
        vtail_downwash_factor=s["downwash_factor"], vtail_dynamic_pressure_ratio=s["tail_pressure_ratio"],
        fuselage_max_diameter_m=nominal.fuselage_max_diameter_m * s["fuselage_diameter_factor"],
    )
    return scale_thrust(shift_cg(aircraft, s["cg_forward_m"]), s["thrust_factor"])


def _state():
    """Nominal controller, schedule and transition plans, built once per worker process."""
    if not _STATE:
        setup = closed_loop_setup()
        boundaries = static_boundaries()
        capability, _ = capability_map()
        tilt_rate = float(np.rad2deg(setup["aircraft"].max_tilt_rate))
        plans = {d: transition_plan(boundaries, capability, d, CRUISE_MPS, tilt_rate) for d in DIRECTIONS}
        _STATE.update(setup=setup, plans=plans, tilt_rate=tilt_rate, boundaries=boundaries)
    return _STATE


def trial_task(index, seed, level):
    """One trial: a perturbed aircraft flies both transitions in turbulence (runs in a worker process)."""
    state = _state()
    setup, rng = state["setup"], np.random.default_rng(seed)
    s = sample(rng)
    aircraft = perturbed_aircraft(setup["aircraft"], s)
    plant = LongitudinalPlant(aircraft, setup["limits"], low_speed_full_load_mps=study.LOW_SPEED_FULL_LOAD)
    # Can this aircraft hover within the usable margins at all (static trim with the nominal motors)?
    dynamics = build_aircraft_dynamics(aircraft, low_speed_full_load_mps=study.LOW_SPEED_FULL_LOAD)
    hover_usable, _, hover_info = study.usable_cell(aircraft, dynamics, setup["trim_limits"], study.ControlMargins(),
                                                    0.0, 0.0)
    results = []
    for k, direction in enumerate(DIRECTIONS):
        path, profile = state["plans"][direction]
        start, start_elevation = (0.0, 90.0) if direction == "forward" else (CRUISE_MPS, 0.0)
        tilt = TiltCommand(path, direction, start_elevation, TILT_COMMAND_FRACTION * state["tilt_rate"])
        hold_tilt = float(np.deg2rad(90.0 - start_elevation))

        def reference(t, m, profile=profile, tilt=tilt, start=start, hold_tilt=hold_tilt):
            if t < PRE_ROLL_S:
                return {"speed_mps": start, "acceleration_mps2": 0.0, "height_m": HEIGHT_M, "tilt_rad": hold_tilt}
            speed, accel = profile.at(t - PRE_ROLL_S)
            elevation = tilt(t - PRE_ROLL_S, m["forward_airspeed_mps"])
            return {"speed_mps": speed, "acceleration_mps2": accel, "height_m": HEIGHT_M,
                    "tilt_rad": float(np.deg2rad(90.0 - elevation))}

        turbulence = CalmAir() if level == "calm" else DrydenTurbulence(HEIGHT_M, level, seed=int(seed) * 2 + k)
        log = simulate(plant, setup["controller"], reference, turbulence, trim_state(setup["tables"], start,
                                                                                    start_elevation),
                       duration_s=PRE_ROLL_S + profile.duration_s + 10.0, stop=criteria.lost_control_stop(HEIGHT_M))
        first = int(round(PRE_ROLL_S / plant.dt))
        lost_in_pre_roll = len(log["time_s"]) <= first + 1
        if lost_in_pre_roll:   # control was lost while holding the start point: judge the whole run
            flown = dict(log)
        else:
            flown = {key: (value[first:] if isinstance(value, np.ndarray) and value.ndim == 1
                           and len(value) == len(log["time_s"]) else value) for key, value in log.items()}
        flown["time_s"] = flown["time_s"] - PRE_ROLL_S
        row = evaluate({"name": direction, "direction": direction, "cruise_mps": CRUISE_MPS,
                        "path_fraction": path.fraction, "profile": profile, "log": flown},
                       {"limits": setup["limits"], "aircraft": aircraft}, state["boundaries"])
        row |= {"trial": index, "seed": seed, "turbulence": level, "hover_usable": bool(hover_usable),
                "hover_limits": "+".join(hover_info["violations"]), "lost_in_pre_roll": lost_in_pre_roll} | s
        average_speed = moving_average(flown["airspeed_mps"], round(AVERAGE_S / plant.dt))
        row["samples_speed"] = average_speed[::SAMPLE_EVERY].round(2).tolist()
        row["samples_elevation"] = flown["elevation_deg"][::SAMPLE_EVERY].round(2).tolist()
        results.append(row)
    return results


def run(trials, workers):
    tasks = [(i, 1000 + i, level) for level in LEVELS for i in range(trials)]
    pool = study.worker_count(workers, len(tasks))
    print(f"Monte Carlo: {trials} trials x {len(LEVELS)} turbulence levels x {len(DIRECTIONS)} transitions "
          f"on {pool} worker(s)...", flush=True)
    started = time.perf_counter()
    results = study.run_tasks(trial_task, tasks, pool,
                              on_done=study._progress_printer(True, len(tasks), "trials", every=max(1, len(tasks) // 10)))
    print(f"Finished in {(time.perf_counter() - started) / 60:.1f} min.", flush=True)
    rows = [row for trial in results for row in trial]
    FOLDER.mkdir(parents=True, exist_ok=True)
    study.write_csv(FOLDER / "monte_carlo_trials.csv",
                    [{k: v for k, v in row.items() if not k.startswith("samples_")} for row in rows])
    summary = summarise(rows, trials)
    with (FOLDER / "monte_carlo.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=1, default=float)
    plot_corridor(rows)
    plot_metrics(rows)
    return summary


def summarise(rows, trials):
    from scipy.stats import spearmanr

    groups = {}
    for direction in DIRECTIONS:
        for level in LEVELS:
            group = [r for r in rows if r["direction"] == direction and r["turbulence"] == level]
            if not group:
                continue
            controlled = [r for r in group if not r["lost_control"]]
            hover_capable = [r for r in group if r["hover_usable"]]

            def pct(key, q):
                values = np.array([r[key] for r in controlled], dtype=float)
                values = values[np.isfinite(values)]
                return float(np.percentile(values, q)) if len(values) else np.nan

            drivers = {}
            for metric in ("max_alpha_deg", "max_height_error_m"):
                ranked = []
                pairs = [(r, r[metric]) for r in controlled if np.isfinite(r[metric])]
                values = np.array([value for _, value in pairs], dtype=float)
                for name in RANGES:
                    rho = (spearmanr([r[name] for r, _ in pairs], values).statistic
                           if len(values) > 2 and np.ptp(values) > 0 else np.nan)
                    ranked.append((name, float(rho)))
                ranked.sort(key=lambda item: -abs(item[1]) if np.isfinite(item[1]) else 0.0)
                drivers[metric] = ranked[:4]
            reasons = []
            for r in group:
                if r["passed"]:
                    continue
                if r["lost_control"]:
                    reasons.append("lost control")
                    continue
                if not r["completed"]:
                    reasons.append("not completed")
                if r["stalled"]:
                    reasons.append("stall")
                if max(r["max_pitch_deg"], -r["min_pitch_deg"]) > criteria.PITCH_LIMIT_DEG:
                    reasons.append("pitch")
                if r["max_height_error_m"] > criteria.HEIGHT_LIMIT_M:
                    reasons.append("height")
            groups[f"{direction}_{level}"] = {
                "trials": len(group), "passed": sum(r["passed"] for r in group),
                "pass_rate": sum(r["passed"] for r in group) / len(group),
                "hover_capable_trials": len(hover_capable),
                "hover_capable_passed": sum(r["passed"] for r in hover_capable),
                "hover_capable_pass_rate": (sum(r["passed"] for r in hover_capable) / len(hover_capable)
                                            if hover_capable else np.nan),
                "lost_control": sum(r["lost_control"] for r in group),
                "lost_control_without_usable_hover": sum(r["lost_control"] and not r["hover_usable"] for r in group),
                "failed_without_usable_hover": sum((not r["passed"]) and not r["hover_usable"] for r in group),
                "failure_reasons": {reason: reasons.count(reason) for reason in sorted(set(reasons))},
                "statistics_over": "trials under control (lost-control trials excluded)",
                "max_alpha_deg_p50_p95_max": [pct("max_alpha_deg", 50), pct("max_alpha_deg", 95),
                                              pct("max_alpha_deg", 100)],
                "stall_time_s_p50_p95_max": [pct("stall_time_s", 50), pct("stall_time_s", 95),
                                             pct("stall_time_s", 100)],
                "max_height_error_m_p50_p95_max": [pct("max_height_error_m", 50), pct("max_height_error_m", 95),
                                                   pct("max_height_error_m", 100)],
                "transition_time_s_p5_p50_p95": [pct("transition_time_s", 5), pct("transition_time_s", 50),
                                                 pct("transition_time_s", 95)],
                "max_pitch_rate_deg_s_p50_p95_max": [pct("max_pitch_rate_deg_s", 50), pct("max_pitch_rate_deg_s", 95),
                                                     pct("max_pitch_rate_deg_s", 100)],
                "max_pitch_accel_deg_s2_p50_p95_max": [pct("max_pitch_accel_deg_s2", 50),
                                                       pct("max_pitch_accel_deg_s2", 95),
                                                       pct("max_pitch_accel_deg_s2", 100)],
                "rank_correlation_drivers": drivers,
            }
    return {"trials_per_level": trials, "cruise_mps": CRUISE_MPS, "pre_roll_s": PRE_ROLL_S, "ranges": RANGES,
            "pass_criteria": criteria.describe(),
            "turbulence": {level: dict(zip(("sigma_u_mps", "sigma_w_mps", "length_u_m", "length_w_m"),
                                           dryden_intensities(HEIGHT_M, level))) for level in LEVELS if level != "calm"},
            "groups": groups}


def corridor_band(rows, bins):
    """2.5/50/97.5 percent of the airspeeds visited in each elevation bin (trials under control)."""
    rows = [r for r in rows if not r["lost_control"]]
    if not rows:
        return np.empty((0, 4))
    speeds = np.concatenate([np.asarray(r["samples_speed"]) for r in rows])
    elevations = np.concatenate([np.asarray(r["samples_elevation"]) for r in rows])
    band = []
    for low, high in zip(bins[:-1], bins[1:]):
        inside = speeds[(elevations >= low) & (elevations < high)]
        if len(inside) >= 20:
            band.append((0.5 * (low + high), *np.percentile(inside, (2.5, 50, 97.5))))
    return np.array(band)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def plot_corridor(rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    from scripts.corridor_plots import INK, INK_SECONDARY, _style
    from scripts.study_plots import BASE_FILL, _axes_style, draw_corridor, save_figure

    boundaries = static_boundaries()
    bins = np.arange(-1.25, 91.3, 2.5)
    band_color, fail_color = "#84b9f3", "#dc3c3d"
    with plt.rc_context(_style()):
        fig, axes = plt.subplots(2, len(LEVELS), figsize=(6.2 * len(LEVELS), 11), sharex=True, sharey=True,
                                 constrained_layout=True)
        for row_index, direction in enumerate(DIRECTIONS):
            for col_index, level in enumerate(LEVELS):
                axis = axes[row_index, col_index]
                _axes_style(axis)
                group = [r for r in rows if r["direction"] == direction and r["turbulence"] == level]
                draw_corridor(axis, boundaries, "usable", color=INK_SECONDARY, linewidth=1.0, fill=BASE_FILL, zorder=1)
                band = corridor_band(group, bins)
                if len(band):
                    axis.fill_betweenx(band[:, 0], band[:, 1], band[:, 3], color=band_color, alpha=0.55, linewidth=0,
                                       zorder=2)
                    axis.plot(band[:, 2], band[:, 0], color=INK, linewidth=1.4, zorder=4)
                for r in group:
                    if not r["passed"]:
                        axis.plot(r["samples_speed"], r["samples_elevation"], color=fail_color,
                                  linewidth=0.8 if r["lost_control"] else 0.9,
                                  linestyle=(0, (1, 1.5)) if r["lost_control"] else "-", zorder=5)
                passed = sum(r["passed"] for r in group)
                capable = [r for r in group if r["hover_usable"]]
                lost = sum(r["lost_control"] for r in group)
                name = "Case 1 · hover → cruise" if direction == "forward" else "Case 2 · cruise → hover"
                air = "calm air (model errors only)" if level == "calm" else f"{level} turbulence"
                axis.set_title(f"{name} · {air}\n{passed}/{len(group)} pass "
                               f"({sum(r['passed'] for r in capable)}/{len(capable)} of the aircraft that can hover); "
                               f"{lost} lost control", loc="left", fontsize=10)
                axis.set_xlim(-1, 45)
        for axis in axes[-1]:
            axis.set_xlabel("True airspeed (m/s)")
        for axis in axes[:, 0]:
            axis.set_ylabel("Front rotor elevation (deg)")
        handles = [Patch(facecolor=BASE_FILL, edgecolor=INK_SECONDARY),
                   Patch(facecolor=band_color, alpha=0.55, edgecolor="none"),
                   Line2D([], [], color=INK, linewidth=1.4), Line2D([], [], color=fail_color, linewidth=1.2),
                   Line2D([], [], color=fail_color, linewidth=1.0, linestyle=(0, (1, 1.5)))]
        labels = ["Static usable corridor",
                  "Statistical dynamic corridor: 95 % of the airspeeds visited at each elevation (trials under control)",
                  "Median of the trials", "Failed trial", "Lost control (stopped there)"]
        fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, fontsize=9)
        fig.suptitle(f"Dynamic corridor · case 4 · Monte Carlo transitions at {CRUISE_MPS:g} m/s "
                     "(mass, CG, inertia, thrust and aerodynamic errors + Dryden turbulence) · "
                     f"airspeed averaged over {AVERAGE_S:g} s",
                     x=0.01, ha="left", fontsize=12, color=INK)
        save_figure(fig, FOLDER / "monte_carlo_corridor.png")
        plt.close(fig)


def plot_metrics(rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    from scripts.corridor_plots import INK, INK_SECONDARY, _style
    from scripts.study_plots import DASHED, save_figure

    colors = {"forward": "#257de0", "back": "#f47230"}
    styles = {"calm": (0, (1, 1.5)), "light": "-", "moderate": DASHED}
    stall = float(np.nanmean([r["max_alpha_deg"] + r["stall_margin_deg"] for r in rows]))
    check_speed = criteria.stall_check_speed(study.load_aircraft_parameters())
    # (title, key, x-axis upper limit, reference line, its label)
    panels = [(f"Peak wing angle of attack at or above {check_speed:.1f} m/s (deg)", "max_alpha_deg", 40.0, stall,
               "nominal stall angle"),
              ("Longest time above the stall angle (s)", "stall_time_s", 3.0, criteria.STALL_DWELL_S, "pass limit"),
              ("Largest height error (m)", "max_height_error_m", criteria.LOST_HEIGHT_M, criteria.HEIGHT_LIMIT_M,
               "pass limit"),
              ("Transition time (s)", "transition_time_s", None, None, None),
              ("Peak body pitch rate |q| (deg/s)", "max_pitch_rate_deg_s", None, None, None),
              ("Peak pitch acceleration |dq/dt| (deg/s²)", "max_pitch_accel_deg_s2", None, None, None)]
    with plt.rc_context(_style()):
        fig, axes = plt.subplots(2, 3, figsize=(17, 9.6), constrained_layout=True)
        for axis, (title, key, upper, line, line_label) in zip(axes.ravel(), panels):
            finite = [r[key] for r in rows if not r["lost_control"] and np.isfinite(r[key])]
            lower = min(0.0, min(finite, default=0.0))
            if key == "transition_time_s" and finite:   # no zero to show: start near the fastest trial
                lower = 5.0 * np.floor(0.9 * min(finite) / 5.0)
            if upper is None:
                upper = 1.05 * max(finite) if finite else 1.0
            for direction in DIRECTIONS:
                for level in LEVELS:
                    group = [r for r in rows if r["direction"] == direction and r["turbulence"] == level]
                    # Every trial counts in the fraction; lost-control trials (and runs that never reach
                    # the value, such as an unfinished transition) lie beyond the axis, so a curve ends
                    # below 1 by their share and runs flat to the edge.
                    values = np.sort([r[key] for r in group if not r["lost_control"] and np.isfinite(r[key])])
                    if len(values):
                        fractions = np.arange(1, len(values) + 1) / len(group)
                        axis.step(np.append(values, max(upper, values[-1]) * 10.0),
                                  np.append(fractions, fractions[-1]), where="post", color=colors[direction],
                                  linestyle=styles[level], linewidth=1.6)
            if line is not None:
                axis.axvline(line, color=INK_SECONDARY, linewidth=0.9, linestyle=DASHED)
                axis.annotate(line_label, (line, 0.02), xytext=(3, 0), textcoords="offset points", fontsize=8,
                              color=INK_SECONDARY, rotation=90, va="bottom")
            axis.set_xlim(lower, upper)
            axis.set_title(title, loc="left", fontsize=10)
            axis.set_ylabel("Fraction of trials at or below")
            axis.grid(color="#e7e7e7", linewidth=0.6)
            axis.set_axisbelow(True)
            axis.set_ylim(0, 1.02)
        handles = [Line2D([], [], color=colors[d], linestyle=styles[l], linewidth=1.6) for d in DIRECTIONS
                   for l in LEVELS]
        labels = [f"{'Hover → cruise' if d == 'forward' else 'Cruise → hover'}, "
                  + ("calm air" if l == "calm" else f"{l} turbulence") for d in DIRECTIONS for l in LEVELS]
        fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, fontsize=9)
        fig.suptitle("Monte Carlo · cumulative distributions over all trials (a curve ends below 1 by the share of "
                     "trials that lost control or never reached the value).\nRoll and yaw rates are zero by "
                     "construction: the model is longitudinal (symmetric flight).", x=0.01, ha="left", fontsize=12,
                     color=INK)
        save_figure(fig, FOLDER / "monte_carlo_metrics.png")
        plt.close(fig)


# ---------------------------------------------------------------------------
# Console
# ---------------------------------------------------------------------------

def print_summary(summary):
    width = 118
    print()
    print("=" * width)
    print(f" DYNAMIC CORRIDOR CASE 4 · Monte Carlo transitions at {summary['cruise_mps']:g} m/s "
          f"({summary['trials_per_level']} trials per turbulence level)")
    print("=" * width)
    print(f" {'Transition / turbulence':<26}{'Pass':>10}{'Pass, can':>12}{'AoA p50/p95/max deg':>24}"
          f"{'Height p50/p95/max m':>24}{'Time p50 s':>12}")
    print(f" {'':<26}{'':>10}{'hover':>12}")
    print("-" * width)
    for name, g in summary["groups"].items():
        a, h, t = g["max_alpha_deg_p50_p95_max"], g["max_height_error_m_p50_p95_max"], g["transition_time_s_p5_p50_p95"]
        capable = f"{g.get('hover_capable_passed', 0)}/{g.get('hover_capable_trials', 0)}"
        print(f" {name.replace('_', ', '):<26}{g['passed']:>5}/{g['trials']:<4}{capable:>12}"
              f"{a[0]:>10.1f}{a[1]:>7.1f}{a[2]:>7.1f}{h[0]:>10.2f}{h[1]:>7.2f}{h[2]:>7.1f}{t[1]:>12.1f}")
        if g["failure_reasons"]:
            print(f" {'':<26}failures: " + ", ".join(f"{k} {v}" for k, v in g["failure_reasons"].items()))
        print(f" {'':<26}lost control (pitch > {criteria.LOST_PITCH_DEG:g} deg, height error > "
              f"{criteria.LOST_HEIGHT_M:g} m or diverged): {g['lost_control']}. Sampled aircraft that cannot "
              f"hover within the margins: {g['lost_control_without_usable_hover']} of the lost, "
              f"{g['failed_without_usable_hover']} of the {g['trials'] - g['passed']} failed")
    print(" Percentiles are over the trials under control (lost-control trials excluded).")
    print("-" * width)
    print(" Parameters that move the peak angle of attack most (Spearman rank correlation):")
    for name, g in summary["groups"].items():
        drivers = ", ".join(f"{p} {rho:+.2f}" for p, rho in g["rank_correlation_drivers"]["max_alpha_deg"][:3])
        print(f"   {name.replace('_', ', '):<26} {drivers}")
    print("=" * width)
    print(f" Files: {FOLDER}")


def main():
    from scripts.result_viewer import open_result

    parser = argparse.ArgumentParser(description="Monte Carlo transitions (dynamic corridor case 4).")
    parser.add_argument("--trials", type=int, default=100, help="trials per turbulence level (default 100)")
    parser.add_argument("--show", action="store_true", help="only print the last saved results")
    parser.add_argument("--no-open", action="store_true", help="do not open the figures")
    parser.add_argument("--workers", type=int, default=None, help="parallel processes (default: CPU cores - 1)")
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    if args.show:
        path = FOLDER / "monte_carlo.json"
        if not path.exists():
            print("No saved results. Run without --show first.")
            return
        summary = json.loads(path.read_text(encoding="utf-8"))
    else:
        study.ensure_static_study(workers=args.workers)
        summary = run(args.trials, args.workers)
    print_summary(summary)
    if not args.no_open:
        for name in ("monte_carlo_corridor.png", "monte_carlo_metrics.png"):
            figure = FOLDER / name
            if figure.exists():
                open_result(figure)


if __name__ == "__main__":
    main()
