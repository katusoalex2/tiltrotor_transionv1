"""Sensitivity of the static transition corridor to design and model inputs.

Usage (from the project folder):

    python scripts/corridor_sensitivity.py           run the study (about 15 minutes), then show results
    python scripts/corridor_sensitivity.py --quick   use a coarser 4 m/s x 30 deg grid
    python scripts/corridor_sensitivity.py --show    only print the last saved results
    python scripts/corridor_sensitivity.py --no-open run and print, but do not open the figures

One factor at a time: each factor is set to a lower and a higher value with
everything else as configured, and both corridors (trimmable and usable) are
recomputed on a 2 m/s x 10 deg grid with boundaries every 10 deg. Control
margins are the static_corridor.py defaults.

Design factors:  mass +/-10 %, CG 3 cm forward/aft (about 10 % of the mean
                 aerodynamic chord), propeller thrust +/-10 %, V-tail area +/-20 %
Model factors:   hover download (flat-plate drag coefficient CD90 0.8 / 1.6),
                 wing stall angle 13 / 17 deg, tail downwash 0.5 / 1.3 x baseline

Outputs in results/sensitivity/:
    sensitivity.csv                      headline numbers per case
    sensitivity.json                     the same plus every boundary
    sensitivity_usable.png               usable-corridor boundaries per factor
    sensitivity_trimmable.png            trimmable-corridor boundaries per factor
    sensitivity_tornado.png              change in mean corridor width per factor
"""

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from scripts import transition_study as study

OUTPUT = study.RESULTS / "sensitivity"
SPEEDS = range(0, 61, 2)
TILTS = range(0, 91, 10)  # nacelle deflection from vertical
ELEVATIONS = np.arange(0.0, 90.01, 10.0)
CG_SHIFT_M = 0.03


def shift_cg(aircraft, forward_m):
    """Move the CG forward by ``forward_m`` (negative = aft): every x position relative to it moves aft."""
    return replace(
        aircraft,
        motor_positions=tuple((x - forward_m, y, z, tilts) for x, y, z, tilts in aircraft.motor_positions),
        tilt_pivot_xz_m=(aircraft.tilt_pivot_xz_m[0] - forward_m, aircraft.tilt_pivot_xz_m[1]),
        wing_root_le_x_m=aircraft.wing_root_le_x_m - forward_m,
        wing_tip_le_x_m=aircraft.wing_tip_le_x_m - forward_m,
        vtail_root_le_x_m=aircraft.vtail_root_le_x_m - forward_m,
        vtail_tip_le_x_m=aircraft.vtail_tip_le_x_m - forward_m,
    )


def scale_thrust(aircraft, factor):
    return replace(aircraft, wind_tunnel_thrust=tuple((speed, thrust * factor)
                                                      for speed, thrust in aircraft.wind_tunnel_thrust))


def factor_table(aircraft):
    """(key, label, kind, low text, high text, low aircraft, high aircraft) for every factor."""
    mac = aircraft.wing_mean_chord_m
    return [
        ("mass", "Mass", "design", f"{0.9 * aircraft.mass:.1f} kg (-10%)", f"{1.1 * aircraft.mass:.1f} kg (+10%)",
         replace(aircraft, mass=0.9 * aircraft.mass), replace(aircraft, mass=1.1 * aircraft.mass)),
        ("cg", "CG position", "design",
         f"{100 * CG_SHIFT_M:.0f} cm aft ({CG_SHIFT_M / mac:.0%} MAC)",
         f"{100 * CG_SHIFT_M:.0f} cm forward",
         shift_cg(aircraft, -CG_SHIFT_M), shift_cg(aircraft, CG_SHIFT_M)),
        ("thrust", "Propeller thrust", "design", "-10% at every inflow", "+10%",
         scale_thrust(aircraft, 0.9), scale_thrust(aircraft, 1.1)),
        ("vtail", "V-tail area", "design",
         f"{0.8 * aircraft.vtail_area:.2f} m² (-20%)", f"{1.2 * aircraft.vtail_area:.2f} m² (+20%)",
         replace(aircraft, vtail_area=0.8 * aircraft.vtail_area),
         replace(aircraft, vtail_area=1.2 * aircraft.vtail_area)),
        ("download", "Hover download (model)", "model",
         "CD90 0.8 (less download)", "CD90 1.6 (more download)",
         replace(aircraft, wing_drag_coeff_90=0.8), replace(aircraft, wing_drag_coeff_90=1.6)),
        ("stall", "Wing stall angle (model)", "model",
         f"{aircraft.wing_stall_angle_deg - 2:g}°", f"{aircraft.wing_stall_angle_deg + 2:g}°",
         replace(aircraft, wing_stall_angle_deg=aircraft.wing_stall_angle_deg - 2.0),
         replace(aircraft, wing_stall_angle_deg=aircraft.wing_stall_angle_deg + 2.0)),
        # Downwash at the tail: 0.5 = tail partly above the wake; 1.3 = DATCOM estimate for a tail
        # this close behind a low-aspect-ratio wing (the baseline 1.0 is the far-field textbook value).
        ("downwash", "Tail downwash strength (model)", "model",
         f"{0.5 * aircraft.vtail_downwash_factor:g} x 2CL/(pi AR)",
         f"{1.3 * aircraft.vtail_downwash_factor:g} x 2CL/(pi AR)",
         replace(aircraft, vtail_downwash_factor=0.5 * aircraft.vtail_downwash_factor),
         replace(aircraft, vtail_downwash_factor=1.3 * aircraft.vtail_downwash_factor)),
    ]


def run(workers=None, *, quick=False):
    aircraft = study.load_aircraft_parameters()
    margins = study.ControlMargins()
    speeds = range(0, 61, 4) if quick else SPEEDS
    tilts = range(0, 91, 30) if quick else TILTS
    elevations = np.arange(0.0, 90.01, 30.0) if quick else ELEVATIONS
    folder = OUTPUT / "quick" if quick else OUTPUT
    table = factor_table(aircraft)
    setups = {"baseline": study.CorridorSetup(aircraft, margins)}
    factors = []
    for key, label, kind, low_text, high_text, low, high in table:
        setups[f"{key}_low"] = study.CorridorSetup(low, margins)
        setups[f"{key}_high"] = study.CorridorSetup(high, margins)
        factors.append({"key": key, "label": label, "kind": kind, "low_text": low_text, "high_text": high_text,
                        "low_case": f"{key}_low", "high_case": f"{key}_high"})
    print(f"Sensitivity study: {len(setups)} corridors (baseline + {len(table)} factors x 2) "
          f"on a {speeds.step} m/s x {tilts.step} deg grid...", flush=True)
    started = time.perf_counter()
    computed = study.corridor_cases(setups, speeds, tilts, elevations, workers=workers, progress=True)
    results = {name: {"metrics": study.corridor_metrics(corridor, boundaries, elevations), "boundaries": boundaries}
               for name, (corridor, boundaries) in computed.items()}
    print(f"Finished in {(time.perf_counter() - started) / 60:.1f} min.", flush=True)
    folder.mkdir(parents=True, exist_ok=True)
    summary = {
        "aircraft_signature": study.aircraft_signature(aircraft),
        "grid": {"speeds_mps": [speeds.start, speeds[-1], speeds.step],
                 "elevations_deg": list(map(float, elevations))},
        "control_margins": study.asdict(margins),
        "factors": factors,
        "results": results,
    }
    with (folder / "sensitivity.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=1, default=float)
    rows = []
    for name, result in results.items():
        factor = next((f for f in factors if name in (f["low_case"], f["high_case"])), None)
        setting = "baseline" if factor is None else (factor["low_text"] if name == factor["low_case"]
                                                     else factor["high_text"])
        rows.append({"case": name, "factor": factor["label"] if factor else "Baseline", "setting": setting}
                    | result["metrics"])
    study.write_csv(folder / "sensitivity.csv", rows)

    from scripts.study_plots import plot_sensitivity_boundaries, plot_tornado

    plot_sensitivity_boundaries(folder / "sensitivity_usable.png", factors, results, "usable",
                                title="Sensitivity of the usable corridor (with control margins) · one factor at a time")
    plot_sensitivity_boundaries(folder / "sensitivity_trimmable.png", factors, results, "physical",
                                title="Sensitivity of the trimmable corridor · one factor at a time")
    plot_tornado(folder / "sensitivity_tornado.png", factors, results,
                 title="Which inputs move the corridor most · change in corridor width averaged over 0–90°")
    return summary


def _value(number, digits=1):
    return "-" if number is None or not np.isfinite(number) else f"{number:.{digits}f}"


def print_results(summary, folder=OUTPUT):
    results, factors = summary["results"], summary["factors"]
    base = results["baseline"]["metrics"]
    width = 112
    print()
    print("=" * width)
    print(" CORRIDOR SENSITIVITY (one factor at a time; widths are averaged over 0-90 deg rotor elevation)")
    print("=" * width)
    print(f" {'Factor / setting':<38}{'Usable width':>15}{'Trim width':>13}{'Usable from':>13}"
          f"{'Usable max':>12}{'Usable':>11}")
    print(f" {'':<38}{'m/s (change)':>15}{'change':>13}{'at 0 deg':>13}{'at 90 deg':>12}"
          f"{'path':>11}")
    print("-" * width)

    def line(label, metrics):
        usable_change = 100 * (metrics["usable_mean_width_mps"] / base["usable_mean_width_mps"] - 1)
        trim_change = 100 * (metrics["physical_mean_width_mps"] / base["physical_mean_width_mps"] - 1)
        changes = f"{metrics['usable_mean_width_mps']:5.1f} ({usable_change:+5.1f}%)"
        if metrics["usable_connected"]:
            path = "connected"
        else:
            path = "no hover" if not metrics.get("usable_hover", True) else "broken"
        print(f" {label:<38}{changes:>15}{trim_change:>+12.1f}%{_value(metrics['usable_min_speed_at_0deg_mps']):>13}"
              f"{_value(metrics['usable_max_speed_at_90deg_mps']):>12}"
              f"{path:>11}")

    line("Baseline (configured aircraft)", base)
    for factor in factors:
        print(f" {factor['label']}")
        line(f"   lower: {factor['low_text']}", results[factor["low_case"]]["metrics"])
        line(f"   higher: {factor['high_text']}", results[factor["high_case"]]["metrics"])
    print("-" * width)
    ranked = sorted(factors, key=lambda f: -max(
        abs(results[f["low_case"]]["metrics"]["usable_mean_width_mps"] - base["usable_mean_width_mps"]),
        abs(results[f["high_case"]]["metrics"]["usable_mean_width_mps"] - base["usable_mean_width_mps"])))
    print(" Largest effect on the usable corridor: " + ", ".join(f["label"] for f in ranked[:3]))
    print("=" * width)
    print(f" Files: {folder}")


def main():
    from scripts.result_viewer import open_result

    parser = argparse.ArgumentParser(description="Corridor sensitivity to design and model inputs.")
    parser.add_argument("--quick", action="store_true", help="coarse 4 m/s x 30 deg grid")
    parser.add_argument("--show", action="store_true", help="only print the last saved results")
    parser.add_argument("--no-open", action="store_true", help="do not open the figures")
    parser.add_argument("--workers", type=int, default=None, help="parallel processes (default: CPU cores - 1)")
    args = parser.parse_args()
    folder = OUTPUT / "quick" if args.quick else OUTPUT
    if args.show:
        path = folder / "sensitivity.json"
        if not path.exists():
            print("No saved sensitivity results. Run without --show first.")
            return
        summary = json.loads(path.read_text(encoding="utf-8"))
    else:
        summary = run(args.workers, quick=args.quick)
    print_results(summary, folder)
    if not args.no_open:
        for name in ("sensitivity_tornado.png", "sensitivity_usable.png", "sensitivity_trimmable.png"):
            figure = folder / name
            if figure.exists():
                open_result(figure)


if __name__ == "__main__":
    main()
