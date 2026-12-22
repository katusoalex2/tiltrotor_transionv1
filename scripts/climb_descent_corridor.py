"""Static transition corridors while climbing and descending.

Usage (from the project folder):

    python scripts/climb_descent_corridor.py                  -5, 0 and +5 deg (about 6 minutes)
    python scripts/climb_descent_corridor.py --angles -8 0 8  other flight-path angles (deg, + = climb)
    python scripts/climb_descent_corridor.py --quick          coarser grid (about 2 minutes)
    python scripts/climb_descent_corridor.py --show           only print the last saved results
    python scripts/climb_descent_corridor.py --no-open        do not open the figure

Every point is a steady trim along a straight path inclined by the flight-path
angle, with the airspeed along the path. Climbing needs the weight component
along the path from the rotors; descending gets it for free. The angle of
attack is the pitch minus the path angle, so the wing stall margin moves with
it, and the rotor inflow changes too. Control margins are the
static_corridor.py defaults.

Vortex-ring check: momentum theory, which the rotor model uses, does not hold
in the vortex-ring state. A trim is flagged when a spinning rotor sees
descent-like axial flow above 0.25 x its hover induced velocity while its
edgewise speed is below 1.0 x that velocity (a conservative onset region).

Outputs in results/climb_descent/ (quick/ for --quick):
    climb_descent.png    both corridors for every flight-path angle
    climb_descent.csv    boundary speeds per angle and rotor elevation
    climb_descent.json   headline numbers, vortex-ring flags and boundaries
"""

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from scripts import transition_study as study

FOLDER = study.RESULTS / "climb_descent"
VRS_AXIAL_ONSET = 0.25   # descent-like axial flow / hover induced velocity
VRS_EDGEWISE_EXIT = 1.0  # edgewise speed / hover induced velocity above which the wake is blown clear


def vortex_ring_flags(aircraft, corridor, flight_path_deg):
    """Trimmed grid points where a spinning rotor is in the conservative vortex-ring onset region.

    Uses the scheduled trim (the one a controller would fly). Descent-like flow
    through a disk also appears in level flight when the aircraft pitches well
    nose-up at low speed: the air then comes up through the rear disks.
    """
    disk_area = aircraft.prop_disk_area_m2
    flagged, worst = [], 0.0
    for row in corridor:
        if not study._truthy(row["static_trim_found"]) or float(row["airspeed_mps"]) < 0.5:
            continue
        speed = float(row["airspeed_mps"])
        alpha = np.deg2rad(float(row["schedule_pitch_deg"]) - flight_path_deg)
        deflection = np.deg2rad(90.0 - float(row["front_tilt_deg"]))
        rotors = (
            ("front", float(row["schedule_front_pair_thrust_n"]) / 2, speed * np.sin(deflection - alpha),
             abs(speed * np.cos(deflection - alpha))),
            ("rear", float(row["schedule_rear_pair_thrust_n"]) / 2, -speed * np.sin(alpha),
             abs(speed * np.cos(alpha))),
        )
        for name, thrust, axial, edgewise in rotors:
            if thrust < 1.0:
                continue
            hover_induced = np.sqrt(thrust / (2 * aircraft.air_density * disk_area))
            descent_ratio = -axial / hover_induced
            if edgewise < VRS_EDGEWISE_EXIT * hover_induced:
                worst = max(worst, descent_ratio)
                if descent_ratio > VRS_AXIAL_ONSET:
                    flagged.append({"airspeed_mps": speed, "front_tilt_deg": float(row["front_tilt_deg"]),
                                    "rotor": name, "descent_flow_ratio": descent_ratio,
                                    "pitch_deg": float(row["schedule_pitch_deg"]),
                                    "usable": study._truthy(row["usable_with_margins"])})
    return flagged, worst


def run(angles, quick, workers):
    aircraft = study.load_aircraft_parameters()
    margins = study.ControlMargins()
    tilts = range(0, 91, 10 if quick else 5)
    elevations = np.arange(0.0, 90.01, 10.0 if quick else 5.0)
    speeds = range(0, 61, 2)
    setups = {f"{angle:+g}": study.CorridorSetup(aircraft, margins, float(angle)) for angle in angles}
    print(f"Climb/descent corridors at {', '.join(f'{a:+g}' for a in angles)} deg: "
          f"{len(speeds)} speeds x {len(tilts)} rotor angles each...", flush=True)
    started = time.perf_counter()
    computed = study.corridor_cases(setups, speeds, tilts, elevations, workers=workers, progress=True)
    print(f"Finished in {(time.perf_counter() - started) / 60:.1f} min.", flush=True)
    results, rows = {}, []
    for angle in angles:
        corridor, boundaries = computed[f"{angle:+g}"]
        flags, worst = vortex_ring_flags(aircraft, corridor, angle)
        results[f"{angle:+g}"] = {
            "flight_path_deg": float(angle),
            "metrics": study.corridor_metrics(corridor, boundaries, elevations),
            "vortex_ring_flags": flags,
            "max_descent_flow_ratio_low_edgewise": worst,
            "boundaries": boundaries,
        }
        for elevation in elevations:
            row = {"flight_path_deg": float(angle), "front_tilt_deg": float(elevation)}
            for kind in ("physical", "usable"):
                upper = [r for r in boundaries[f"{kind}_upper"] if r["front_tilt_deg"] == elevation]
                lower = [r for r in boundaries[f"{kind}_lower"] if r["front_tilt_deg"] == elevation]
                row[f"{kind}_min_mps"] = lower[0]["min_airspeed_mps"] if lower else np.nan
                row[f"{kind}_max_mps"] = max(r["max_airspeed_mps"] for r in upper) if upper else np.nan
            rows.append(row)
    folder = FOLDER / "quick" if quick else FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    study.write_csv(folder / "climb_descent.csv", rows)
    summary = {"aircraft_signature": study.aircraft_signature(aircraft), "control_margins": study.asdict(margins),
               "vortex_ring_criterion": {"axial_onset_ratio": VRS_AXIAL_ONSET,
                                         "edgewise_exit_ratio": VRS_EDGEWISE_EXIT},
               "elevations_deg": list(map(float, elevations)), "results": results}
    with (folder / "climb_descent.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=1, default=float)

    plot_results(summary, folder)
    return summary, folder


def plot_results(summary, folder):
    from scripts.study_plots import plot_flight_path_corridors

    cases = sorted((float(result["flight_path_deg"]), result["boundaries"])
                   for result in summary["results"].values())
    plot_flight_path_corridors(folder / "climb_descent.png", cases,
                               title="Static transition corridor while climbing and descending · "
                                     "airspeed along a straight flight path")


def _speed(value):
    return f"{value:5.1f}" if value is not None and np.isfinite(value) else "    -"


def case_label(angle):
    if angle == 0:
        return "level"
    return f"{'climb' if angle > 0 else 'descent'} {abs(angle):g} deg"


def print_results(summary, folder):
    results = summary["results"]
    names = sorted(results, key=lambda name: results[name]["flight_path_deg"])
    width = 16 + 27 * len(names)
    print()
    print("=" * width)
    print(" STATIC CORRIDOR WHILE CLIMBING AND DESCENDING (speed ranges in m/s: trimmable | usable)")
    print("=" * width)
    header = "".join(f"{case_label(results[name]['flight_path_deg']):^27}" for name in names)
    print(f" {'Rotor (deg)':<14}{header}")
    print("-" * width)
    for elevation in sorted({float(e) for e in summary["elevations_deg"]}, reverse=True):
        if elevation % 10:
            continue
        cells = []
        for name in names:
            bounds = results[name]["boundaries"]
            parts = []
            for kind in ("physical", "usable"):
                upper = [r["max_airspeed_mps"] for r in bounds[f"{kind}_upper"] if r["front_tilt_deg"] == elevation]
                lower = [r["min_airspeed_mps"] for r in bounds[f"{kind}_lower"] if r["front_tilt_deg"] == elevation]
                parts.append(f"{_speed(lower[0] if lower else None)}-{_speed(max(upper) if upper else None)}")
            cells.append(f"{parts[0]} | {parts[1]}")
        print(f" {elevation:>8.0f}      " + "".join(f"{cell:^27}" for cell in cells))
    print("-" * width)
    for name in names:
        result = results[name]
        metrics = result["metrics"]
        angle = result["flight_path_deg"]
        label = "Level flight" if angle == 0 else f"{'Climb' if angle > 0 else 'Descent'} at {abs(angle):g} deg"
        flags = result["vortex_ring_flags"]
        print(f" {label:<20} usable from {_speed(metrics['usable_min_speed_at_0deg_mps']).strip()} m/s at 0 deg, "
              f"up to {_speed(metrics['usable_max_speed_at_90deg_mps']).strip()} m/s at 90 deg, "
              f"mean usable width {metrics['usable_mean_width_mps']:.1f} m/s, path "
              + ("CONNECTED" if metrics["usable_connected"] else
                 "NOT CONNECTED (hover not usable)" if not metrics.get("usable_hover", True) else "NOT CONNECTED"))
        if flags:
            speeds = [f["airspeed_mps"] for f in flags]
            angles = [f["front_tilt_deg"] for f in flags]
            usable = sum(bool(f.get("usable")) for f in flags)
            rotors = sorted({f["rotor"] for f in flags})
            pitch = max(f.get("pitch_deg", np.nan) for f in flags)
            print(f" {'':<20} vortex-ring caution: {len(flags)} trimmed points ({usable} usable), {'/'.join(rotors)} "
                  f"rotors at {min(speeds):g}-{max(speeds):g} m/s, front rotors {min(angles):g}-{max(angles):g} deg"
                  + (f", pitch up to {pitch:.0f} deg" if np.isfinite(pitch) else ""))
        else:
            print(f" {'':<20} no vortex-ring risk (largest descent-like flow "
                  f"{result['max_descent_flow_ratio_low_edgewise']:.2f} x hover induced velocity)")
    print("=" * width)
    print(f" Files: {folder}")


def main():
    from scripts.result_viewer import open_result

    parser = argparse.ArgumentParser(description="Static corridors while climbing and descending.")
    parser.add_argument("--angles", type=float, nargs="+", default=[-5.0, 0.0, 5.0],
                        help="flight-path angles in deg (positive = climb)")
    parser.add_argument("--quick", action="store_true", help="10 deg rotor-angle steps")
    parser.add_argument("--show", action="store_true", help="print the last saved results and redraw the figure")
    parser.add_argument("--no-open", action="store_true", help="do not open the figure")
    parser.add_argument("--workers", type=int, default=None, help="parallel processes (default: CPU cores - 1)")
    args = parser.parse_args()
    folder = FOLDER / "quick" if args.quick else FOLDER
    if args.show:
        path = folder / "climb_descent.json"
        if not path.exists():
            print("No saved climb/descent results. Run without --show first.")
            return
        summary = json.loads(path.read_text(encoding="utf-8"))
        plot_results(summary, folder)
    else:
        summary, folder = run(sorted(set(args.angles)), args.quick, args.workers)
    print_results(summary, folder)
    figure = folder / "climb_descent.png"
    if not args.no_open and figure.exists():
        open_result(figure)


if __name__ == "__main__":
    main()
