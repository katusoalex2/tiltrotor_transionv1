"""Run the static transition corridor and show the results.

Usage (from the project folder):

    python scripts/static_corridor.py            full run (a few minutes), then show results
    python scripts/static_corridor.py --quick    coarser grid (about 1 minute), saved separately in quick/
    python scripts/static_corridor.py --show     only show the last saved results and redraw their figures
    python scripts/static_corridor.py --no-open  compute and print, but do not open the figures
    python scripts/static_corridor.py --flight-path-angle 5    corridor while climbing at 5 deg
                                                               (negative = descending)

Control margins of the usable corridor (defaults in brackets):
    --rpm-headroom 0.10      each motor at most 90 % of its RPM limit (about 19 % thrust reserve)
    --vtail-reserve 5        degrees of V-tail travel kept free
    --pitch-reserve 5        degrees below the pitch attitude limit
    --stall-margin 3         degrees below wing stall, where the wing matters (see --stall-weight-fraction)
    --stall-weight-fraction 0.25
    --pitch-accel 1.0        rad/s^2 of pitch acceleration still available nose-up and nose-down
                             (required moment = this x inertia_yy)
    --workers N              parallel processes (default: CPU cores - 1)

Every corridor point is a steady trim of the full aircraft model (rotors with
in-plane drag, wing with rotor slipstream, fuselage drag, V-tail in the wing
wake, and RPM limits). Aircraft inputs come from
"config/aircraft.yaml".

Results are written to results/static_trim/ (a climb or descent run to a
subfolder such as flight_path_+5deg/):
    static_corridor.png        trimmable and usable corridors with their boundaries
    trim_maps.png              trim schedule maps (pitch, RPM, V-tail, thrust, wing share, pitch authority)
    static_corridor.csv        every grid point: physical trim, scheduled trim, margins
    trim_schedule.csv          the scheduled (tail-centred) trim on the regular grid, for gain scheduling
    upper_boundary.csv         maximum trimmable speed per rotor angle and what limits it
    lower_boundary.csv         minimum trimmable speed per rotor angle and what limits it
    usable_upper_boundary.csv  the same for the usable corridor
    usable_lower_boundary.csv
    summary.json               inputs, limits, margins and headline numbers
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from scripts import transition_study as study
from scripts.corridor_plots import describe_limit

FULL_OUTPUT = study.OUTPUT
QUICK_OUTPUT = study.OUTPUT / "quick"
WIDTH = 104


def read_csv(path):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def by_angle(rows):
    grouped = {}
    for row in rows:
        grouped.setdefault(float(row["front_tilt_deg"]), []).append(row)
    return grouped


def typed_rows(rows):
    """CSV rows with booleans and numbers converted back from text."""
    typed = []
    for row in rows:
        converted = {}
        for key, value in row.items():
            if value in ("True", "False"):
                converted[key] = value == "True"
                continue
            try:
                converted[key] = float(value)
            except (TypeError, ValueError):
                converted[key] = value
        typed.append(converted)
    return typed


def redraw_figures(folder):
    """Draw static_corridor.png and trim_maps.png again from the saved results (no trims solved)."""
    from scripts.corridor_plots import plot_static_corridor, plot_trim_maps

    summary_path, grid_path = folder / "summary.json", folder / "static_corridor.csv"
    if not (summary_path.exists() and grid_path.exists()):
        return
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    corridor, boundaries = typed_rows(read_csv(grid_path)), summary["boundaries"]
    margins = study.ControlMargins(**summary["control_margins"]) if "control_margins" in summary else None
    common = dict(margins=margins, required_moment_nm=summary.get("required_pitch_moment_nm"),
                  flight_path_deg=summary.get("flight_path_angle_deg", 0.0))
    plot_static_corridor(folder / "static_corridor.png", corridor, boundaries,
                         stall_speed=summary.get("stall_margin_applies_above_mps"), **common)
    plot_trim_maps(folder / "trim_maps.png", corridor, boundaries, **common)


def speeds_where(grid, flag):
    grouped = {}
    for row in grid:
        if row.get(flag) == "True":
            grouped.setdefault(float(row["front_tilt_deg"]), []).append(float(row["airspeed_mps"]))
    return grouped


def print_results(folder):
    """Print a per-angle table of both corridors from the saved files."""
    paths = {name: folder / name for name in ("static_corridor.csv", "upper_boundary.csv", "summary.json")}
    missing = [name for name, path in paths.items() if not path.exists()]
    if missing:
        print(f"No saved results ({', '.join(missing)} missing). Run without --show first.")
        return False

    summary = json.loads(paths["summary.json"].read_text(encoding="utf-8"))
    if summary.get("status") == "hover_thrust_insufficient":
        hover = summary["hover_thrust_check"]
        print()
        print("STATIC CORRIDOR BLOCKED BY HOVER THRUST LIMIT")
        print(f"  Aircraft weight: {hover['weight_n']:.1f} N")
        print(f"  Available thrust at the configured RPM limits: {hover['max_total_thrust_n']:.1f} N")
        print("  No corridor grid was generated. Any pre-existing grid/figure files are from an earlier configuration.")
        return False
    grid = read_csv(paths["static_corridor.csv"])
    upper, lower = by_angle(read_csv(folder / "upper_boundary.csv")), by_angle(read_csv(folder / "lower_boundary.csv"))
    usable_upper = by_angle(read_csv(folder / "usable_upper_boundary.csv"))
    usable_lower = by_angle(read_csv(folder / "usable_lower_boundary.csv"))

    hover = summary["hover_thrust_check"]
    margins = summary.get("control_margins")
    path_angle = summary.get("flight_path_angle_deg", 0.0)
    print()
    print("=" * WIDTH)
    print(" STATIC TRANSITION CORRIDOR" + (f" - {'CLIMBING' if path_angle > 0 else 'DESCENDING'} AT "
                                         f"{abs(path_angle):g} DEG" if path_angle else " - LEVEL FLIGHT"))
    print("=" * WIDTH)
    print(f" Aircraft mass        {summary['aircraft_mass_kg']:.2f} kg  (weight {hover['weight_n']:.1f} N)"
          + (f",  pitch inertia {summary['inertia_yy_kg_m2']:g} kg m^2" if "inertia_yy_kg_m2" in summary else ""))
    print(f" Hover thrust limit   {hover['max_total_thrust_n']:.1f} N at the RPM limits")
    print(f" RPM limits           front {summary['front_rpm_limit']:.0f}, rear {summary['rear_rpm_limit']:.0f}")
    print(f" V-tail travel        +/-{summary['vtail_limit_deg']:.1f} deg,"
          f"  pitch bound +/-{summary['pitch_bound_deg']:.1f} deg")
    if margins:
        print(f" Control margins      {margins['rpm_headroom']:.0%} RPM headroom, "
              f"{margins['vtail_reserve_deg']:g} deg V-tail reserve, {margins['pitch_reserve_deg']:g} deg pitch reserve,")
        if "pitch_accel_rad_s2" in margins:
            authority = (f">= {margins['pitch_accel_rad_s2']:g} rad/s^2 "
                         f"({summary['required_pitch_moment_nm']:.2g} N m) pitch acceleration each way")
        else:
            authority = f">= {margins['pitch_authority_nm']:g} N m pitch authority each way"
        print(f"                      {margins['stall_margin_deg']:g} deg stall margin above "
              f"{summary['stall_margin_applies_above_mps']:.1f} m/s, {authority}")
    usable_count = summary.get("usable_points")
    print(f" Grid points          {summary['static_trim_found']} trimmable"
          + (f", {usable_count} usable" if usable_count is not None else "") + f" (of {summary['static_points']})")

    def top_of(rows):
        return max(rows, key=lambda row: float(row["max_airspeed_mps"])) if rows else None

    def speed(row, key):
        return f"{float(row[key]):7.1f}" if row else f"{'-':>7}"

    def limit(row):
        return describe_limit(row.get("limiting_constraints") or row["status"]) if row else "-"

    print("-" * WIDTH)
    print(f" {'Rotor':>6}  {'Trimmable (m/s)':^16}  {'Usable (m/s)':^16}  Usable range is limited by")
    print(f" {'(deg)':>6}  {'min':>7} {'max':>8}  {'min':>7} {'max':>8}  {'at min speed':<40}at max speed")
    print("-" * WIDTH)
    notes = []
    for angle in sorted(set(upper) | set(lower) | set(usable_upper) | set(usable_lower), reverse=True):
        trim_low = (lower.get(angle) or [None])[0]
        trim_top = top_of(upper.get(angle, []))
        use_low = (usable_lower.get(angle) or [None])[0]
        use_top = top_of(usable_upper.get(angle, []))
        print(f" {angle:6.1f}  {speed(trim_low, 'min_airspeed_mps')} {speed(trim_top, 'max_airspeed_mps')} "
              f"  {speed(use_low, 'min_airspeed_mps')} {speed(use_top, 'max_airspeed_mps')}  "
              f"{limit(use_low):<40}{limit(use_top)}")
        for row in usable_upper.get(angle, []):
            if row is not use_top and float(row["max_airspeed_mps"]) < float(use_top["max_airspeed_mps"]):
                notes.append(f"{angle:.1f} deg also usable up to {float(row['max_airspeed_mps']):.1f} m/s "
                             f"(separate low-speed region, ends at: {limit(row)})")
    print("-" * WIDTH)
    for note in notes:
        print(" Note: " + note)
    for kind, name in (("usable", "usable"), ("physical", "trimmable")):
        for closure in summary.get("boundaries", {}).get(f"{kind}_gap_closure", []):
            print(f" Note: the gap between the low-speed region and the main {name} band closes at "
                  f"{closure['front_tilt_deg']:.1f} deg, {closure['airspeed_mps']:.1f} m/s (gap "
                  f"{closure['gap_bottom_mps']:.1f}-{closure['gap_top_mps']:.1f} m/s just below)")

    all_speeds = sorted({float(row["airspeed_mps"]) for row in grid})
    step = float(min(np.diff(all_speeds))) if len(all_speeds) > 1 else 1.0
    for label, flag in (("Trimmable", "static_trim_found"), ("Usable", "usable_with_margins")):
        cells = speeds_where(grid, flag)
        if not any(cells.values()):
            continue
        connected = corridor_connected(cells, step)
        hover_speeds, cruise = sorted(cells.get(90.0, [])), sorted(cells.get(0.0, []))
        print(f" {label + ':':<11} hover (90 deg) from {hover_speeds[0]:.0f} m/s, " if hover_speeds else
              f" {label + ':':<11} hover (90 deg) not reached, ", end="")
        print(f"cruise (0 deg) from {cruise[0]:.0f} m/s, " if cruise else "cruise (0 deg) not reached, ", end="")
        print("hover-to-cruise path " + ("CONNECTED" if connected else "NOT CONNECTED"))
    print("=" * WIDTH)
    print(f" Files: {folder}")
    return True


corridor_connected = study.corridor_connected


def output_folder(quick, flight_path_deg):
    folder = QUICK_OUTPUT if quick else FULL_OUTPUT
    if flight_path_deg:
        folder = FULL_OUTPUT / f"flight_path_{flight_path_deg:+g}deg" / ("quick" if quick else "")
    return folder


def open_figures(folder):
    from scripts.result_viewer import open_result

    for name in ("static_corridor.png", "trim_maps.png"):
        figure = folder / name
        if not figure.exists():
            print(f" Figure not found: {figure}")
            continue
        print(f" Opening {figure} ...")
        open_result(figure)


def main():
    defaults = study.ControlMargins()
    parser = argparse.ArgumentParser(description="Run the static transition corridor and show the results.")
    parser.add_argument("--quick", action="store_true", help="coarser grid: 2 m/s and 10 deg steps")
    parser.add_argument("--show", action="store_true",
                        help="only show the last saved results and redraw their figures, no trims solved "
                             "(add --quick for the last quick run)")
    parser.add_argument("--no-open", action="store_true", help="do not open the figures")
    parser.add_argument("--workers", type=int, default=None, help="parallel processes (default: CPU cores - 1)")
    parser.add_argument("--rpm-headroom", type=float, default=defaults.rpm_headroom)
    parser.add_argument("--vtail-reserve", type=float, default=defaults.vtail_reserve_deg)
    parser.add_argument("--pitch-reserve", type=float, default=defaults.pitch_reserve_deg)
    parser.add_argument("--stall-margin", type=float, default=defaults.stall_margin_deg)
    parser.add_argument("--stall-weight-fraction", type=float, default=defaults.stall_check_weight_fraction)
    parser.add_argument("--pitch-accel", type=float, default=defaults.pitch_accel_rad_s2,
                        help="required pitch acceleration each way, rad/s^2 (moment = this x inertia_yy)")
    parser.add_argument("--flight-path-angle", type=float, default=0.0,
                        help="flight-path angle in deg (positive = climb, negative = descent)")
    args = parser.parse_args()

    folder = output_folder(args.quick, args.flight_path_angle)
    if not args.show:
        margins = study.ControlMargins(
            rpm_headroom=args.rpm_headroom, vtail_reserve_deg=args.vtail_reserve,
            pitch_reserve_deg=args.pitch_reserve, stall_margin_deg=args.stall_margin,
            stall_check_weight_fraction=args.stall_weight_fraction, pitch_accel_rad_s2=args.pitch_accel,
        )
        study.OUTPUT = folder
        if args.quick:
            grid = dict(grid_speeds=range(0, 61, 2), grid_tilts=range(0, 91, 10),
                        boundary_elevations=np.arange(0.0, 90.01, 10.0))
            print("Quick run: 2 m/s x 10 deg grid, boundaries every 10 deg...")
        else:
            grid = {}
            print("Full run: 1 m/s x 5 deg grid, boundaries every 2.5 deg...")
        if args.flight_path_angle:
            print(f"Flight-path angle {args.flight_path_angle:+g} deg "
                  f"({'climb' if args.flight_path_angle > 0 else 'descent'}).")
        started = time.perf_counter()
        study.main(**grid, margins=margins, workers=args.workers, progress=True,
                   flight_path_deg=args.flight_path_angle)
        print(f"Finished in {(time.perf_counter() - started) / 60:.1f} min.")
    else:
        redraw_figures(folder)

    if print_results(folder) and not args.no_open:
        open_figures(folder)


if __name__ == "__main__":
    main()
