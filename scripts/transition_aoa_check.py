"""Compare the saved point-mass trajectory with closed-loop 20 m/s transitions.

Run after the static corridor and acceleration studies. The closed-loop cases
include calm air and discrete vertical gusts during the conversion. The saved
optimizer CSV is used solely as a historical comparison.
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts import dynamic_transitions as dynamic
from scripts import transition_study as study
from scripts.result_viewer import open_result
from scripts.corridor_plots import save_figure
from src.wind import CalmAir, OneMinusCosineGust


OUTPUT = study.RESULTS / "gust_transition"
BASELINE = study.RESULTS / "trajectory" / "optimized_transition_curves.csv"
CHECK_SPEED_MPS = 4.0  # matching the original optimizer's reported AoA range


def incidence(speed, alpha):
    return np.where(speed >= CHECK_SPEED_MPS, np.rad2deg(alpha), np.nan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-open", action="store_true", help="save figures without opening them")
    args = parser.parse_args()
    study.ensure_static_study()
    setup = dynamic.closed_loop_setup()
    boundaries = dynamic.static_boundaries()
    capability, _ = dynamic.capability_map()
    aircraft = setup["aircraft"]
    cases = [("Calm air", CalmAir())]
    for start in (10.0, 18.0):
        for amplitude in (-1.0, 1.0, -2.0, 2.0):
            cases.append((f"Vertical gust {amplitude:+g} m/s at {start:g} s",
                          OneMinusCosineGust(start, 4.0, vertical_mps=amplitude)))

    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = []
    fig, axes = plt.subplots(3, 2, figsize=(13, 9), sharex=True, constrained_layout=True)
    axes = axes.ravel()
    if BASELINE.exists():
        baseline = np.genfromtxt(BASELINE, delimiter=",", names=True)
        time = baseline["time_s"]
        values = (incidence(baseline["airspeed"], baseline["alpha_rad"]), baseline["airspeed"],
                  baseline["nacelle_angle_deg"], baseline["rear_rotor_rpm"],
                  baseline["front_rotor_rpm"], baseline["altitude_m"] - dynamic.HEIGHT_M)
        for axis, value in zip(axes, values):
            axis.plot(time, value, color="#bd3e36", linestyle="--", linewidth=1.6,
                      label="Saved point-mass trajectory")

    for index, (name, wind) in enumerate(cases):
        print(f"Simulating {name}...", flush=True)
        run = dynamic.transition_run(setup, boundaries, capability, "forward", 20.0, wind)
        log = run["log"]
        row = dynamic.evaluate(run, setup, boundaries)
        alpha = incidence(log["airspeed_mps"], log["alpha"])
        row.update(case_name=name, max_abs_alpha_above_4_mps_deg=float(np.nanmax(np.abs(alpha))),
                   time_abs_alpha_ge_15_deg_s=float(np.sum(np.abs(alpha) >= aircraft.wing_stall_angle_deg)
                                                    * setup["plant"].dt),
                   pitch_limited_fraction=float(np.mean(log["pitch_limited"])))
        rows.append(row)
        dynamic.save_history(OUTPUT / f"case_{index:02d}.csv", log)
        values = (alpha, log["airspeed_mps"], log["elevation_deg"],
                  log["rear_omega"] * study.RPM_PER_RAD_S,
                  log["front_omega"] * study.RPM_PER_RAD_S, log["height_m"] - dynamic.HEIGHT_M)
        for axis, value in zip(axes, values):
            axis.plot(log["time_s"], value, color="#216cb5" if index == 0 else "#7896ab",
                      linewidth=2 if index == 0 else 0.8, alpha=1 if index == 0 else 0.55,
                      label="Closed loop, calm" if index == 0 else "Closed loop, gusts" if index == 1 else None)
        print(f"{name}: pass={row['passed']}, peak |AoA|={row['max_abs_alpha_above_4_mps_deg']:.2f} deg, "
              f"height error={row['max_height_error_m']:.2f} m")

    study.write_csv(OUTPUT / "summary.csv", rows)
    titles = ("Angle of attack (deg, airspeed ≥ 4 m/s)", "Airspeed (m/s)", "Front rotor elevation (deg)",
              "Rear rotor speed (RPM per motor)", "Front rotor speed (RPM per motor)", "Altitude error (m)")
    for axis, title in zip(axes, titles):
        axis.set_title(title, loc="left")
        axis.grid(alpha=0.25)
    for sign in (-1, 1):
        axes[0].axhline(sign * aircraft.wing_stall_angle_deg, color="#bd3e36", linewidth=1, alpha=0.7)
    for axis in axes[-2:]:
        axis.set_xlabel("Time (s)")
    axes[0].legend(loc="best", fontsize=8)
    fig.suptitle("Hover-to-cruise AoA and control allocation comparison", fontsize=15)
    save_figure(fig, OUTPUT / "transition_aoa_comparison.png", dpi=180)
    plt.close(fig)
    print(f"Saved results in {OUTPUT}")
    if not args.no_open:
        open_result(OUTPUT / "transition_aoa_comparison.png")


if __name__ == "__main__":
    main()
