"""Figures for the static transition corridor: the corridor plot and the trim maps.

Colours follow the reference data-visualisation palette: categorical slot 1
(blue) for the trim (physical) limit, slot 2 (orange) for the usable limit,
neutral inks for chrome and grid samples, a one-hue blue ramp for magnitudes
and blue <-> red with a grey midpoint for signed quantities.
"""

import os
from pathlib import Path

import numpy as np

INK = "#191919"
INK_SECONDARY = "#666666"
GRIDLINE = "#e7e7e7"
AXIS_LINE = "#c2c2c2"
OUTSIDE = "#f3f3f3"
TRIM_LIMIT = "#257de0"     # categorical slot 1
USABLE_LIMIT = "#f47230"   # categorical slot 2 (below 3:1 on white: lines carry direct labels)
DOT_USABLE = "#666666"
DOT_TRIMMABLE = "#c2c2c2"
DOT_NONE = "#ebebeb"
SEQUENTIAL = ("#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e")
DIVERGING = ("#0e3d7e", "#2370cd", "#6aabf1", "#cce3fd", "#efefef",
             "#f7d0d0", "#f18e8f", "#ec4647", "#a82526")
FONT = ["Segoe UI", "DejaVu Sans"]

CATEGORY_MARKERS = {
    "motor RPM limit": "o",
    "pitch attitude limit": "D",
    "wing stall margin": "v",
    "nose-up limit (rear off, V-tail full)": "s",
    "V-tail travel": "P",
    "pitch authority": "^",
    "electrical limit": "X",
    "reaches hover (0 m/s)": "<",
    "no limit in search range": ">",
}


def save_figure(fig, path, dpi=150):
    """Save through a temporary file and a rename: an image viewer that holds the old file
    open (Windows Photos) can block overwriting it, but not replacing it."""
    path = Path(path)
    temporary = path.with_name(path.stem + ".saving" + path.suffix)
    fig.savefig(temporary, dpi=dpi)
    try:
        os.replace(temporary, path)
    except OSError:
        print(f"Could not replace {path.name} (open in another program?); the new figure is {temporary.name}")


def describe_limit(cause):
    """Short readable name for a boundary cause string (shared by plots and tables)."""
    if not cause or cause == "search_limit_reached":
        return "no limit in search range"
    if cause == "trims_at_zero_speed":
        return "reaches hover (0 m/s)"
    parts = set(cause.split("+"))
    if parts & {"nose_up_authority", "nose_down_authority"}:
        return "pitch authority"
    if parts & {"stall_margin", "stall_alpha_bound"}:
        return "wing stall margin"
    if parts & {"pitch_attitude_bound", "pitch_reserve"}:
        return "pitch attitude limit"
    if "rear_rotor_off" in parts and parts & {"vtail_travel", "vtail_reserve"}:
        return "nose-up limit (rear off, V-tail full)"
    if parts & {"vtail_travel", "vtail_reserve"}:
        return "V-tail travel"
    if any("rpm" in part for part in parts):
        return "motor RPM limit"
    if "electrical_limit" in parts:
        return "electrical limit"
    return cause.replace("_", " ").replace("+", " + ")


def _style():
    return {
        "font.family": "sans-serif",
        "font.sans-serif": FONT,
        "font.size": 9,
        "axes.edgecolor": AXIS_LINE,
        "axes.labelcolor": INK_SECONDARY,
        "axes.titlecolor": INK,
        "axes.titlesize": 10,
        "xtick.color": INK_SECONDARY,
        "ytick.color": INK_SECONDARY,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.labelcolor": INK_SECONDARY,
        "figure.facecolor": "#ffffff",
    }


def _finite(rows, key):
    return [row for row in rows if row.get(key) is not None and np.isfinite(float(row[key]))]


def boundary_branches(edge, key="max_airspeed_mps", max_gap_mps=8.0):
    """Group boundary points into curves.

    Working from 90 deg down, each point joins the curve whose last point is at
    the neighbouring angle and nearest in speed (closest pairs first, one point
    per curve and angle). Points with no curve within the gap start a new one,
    so separate regions (for example a low-speed pocket) stay separate lines.
    """
    if not edge:
        return []
    angles = sorted({row["front_tilt_deg"] for row in edge}, reverse=True)
    angle_step = min(-np.diff(angles)) if len(angles) > 1 else 2.5
    gap = max(max_gap_mps, 3.5 * angle_step)
    branches = []
    for angle in angles:
        rows = [row for row in edge if row["front_tilt_deg"] == angle]
        open_branches = [branch for branch in branches
                         if 0 < branch[-1]["front_tilt_deg"] - angle <= 1.05 * angle_step]
        pairs = sorted((abs(branch[-1][key] - row[key]), b, r)
                       for b, branch in enumerate(open_branches) for r, row in enumerate(rows))
        used_branches, used_rows = set(), set()
        for distance, b, r in pairs:
            if distance > gap or b in used_branches or r in used_rows:
                continue
            open_branches[b].append(rows[r])
            used_branches.add(b)
            used_rows.add(r)
        branches.extend([row] for r, row in enumerate(rows) if r not in used_rows)
    return branches


def _corridor_lines(boundaries, kind):
    upper = _finite(boundaries.get(f"{kind}_upper", []), "max_airspeed_mps")
    lower = sorted(_finite(boundaries.get(f"{kind}_lower", []), "min_airspeed_mps"),
                   key=lambda row: row["front_tilt_deg"])
    return upper, lower


def corridor_outline(boundaries, kind):
    """Edges and outline of one corridor, drawn around the low-speed pocket.

    Returns (upper_lines, lower_lines, polygon): polylines of (speed, elevation) for
    the upper edge (one per region, see boundary_branches) and for the lower edge,
    and the closed outline for a fill (None without both edges).

    The lower edge is the main band's lower edge from 0 deg upwards, then the
    zero-speed axis up to 90 deg. Where a low-speed pocket sits below the main band
    and joins it higher up (``<kind>_gap_closure``, see transition_study.gap_closure),
    the edge goes around the pocket: up to the point where the gap closes, down the
    pocket's top edge (which then belongs to the lower edge), across the pocket's
    bottom to zero speed and up the axis. Without that point the main edge and the
    zero-speed axis stay separate lines, never joined straight across the pocket.
    """
    upper, lower = _corridor_lines(boundaries, kind)
    branches = sorted(boundary_branches(upper), key=len, reverse=True)

    def as_line(branch):
        return [(row["max_airspeed_mps"], row["front_tilt_deg"])
                for row in sorted(branch, key=lambda row: -row["front_tilt_deg"])]   # 90 -> 0 deg

    upper_lines = [as_line(branch) for branch in branches]
    if not lower:
        return upper_lines, [], None
    main_edge = [(row["min_airspeed_mps"], row["front_tilt_deg"]) for row in lower if row["min_airspeed_mps"] > 1e-9]
    axis_rows = [row["front_tilt_deg"] for row in lower if row["min_airspeed_mps"] <= 1e-9]
    if not main_edge or not axis_rows or min(axis_rows) < main_edge[-1][1]:
        points = [(row["min_airspeed_mps"], row["front_tilt_deg"]) for row in lower]
        lines = [points]
    else:
        top_speed, top_angle = main_edge[-1]
        closures = [row for row in _finite(boundaries.get(f"{kind}_gap_closure", []), "airspeed_mps")
                    if top_angle <= row["front_tilt_deg"] <= min(axis_rows)]
        pockets = [branch for branch in branches[1:]
                   if max(row["front_tilt_deg"] for row in branch) == top_angle
                   and max(row["max_airspeed_mps"] for row in branch) < top_speed]
        axis_line = [(0.0, angle) for angle in sorted(axis_rows)]
        if closures and pockets:
            closure, pocket = closures[0], as_line(pockets[0])
            points = (main_edge + [(closure["airspeed_mps"], closure["front_tilt_deg"])] + pocket
                      + [(0.0, pocket[-1][1])] + axis_line)
            lines = [points]
            upper_lines = [as_line(branch) for branch in branches if branch is not pockets[0]]
        elif pockets:
            # A pocket without its closure point: keep the two lines apart.
            points = main_edge + axis_line
            lines = [main_edge, axis_line]
        else:
            # The edge turns to zero speed with no pocket below it: one line.
            points = main_edge + axis_line
            lines = [points]
    polygon = points + as_line(branches[0]) if branches else None
    return upper_lines, lines, polygon


def inside_corridor(boundaries, kind, speeds, elevations, tolerance=0.05):
    """Whether each (speed, elevation) point lies inside the corridor outline (corridor_outline).

    The outline has the boundary resolution (0.1 m/s along each searched elevation), finer
    than the trim grid. Points within ``tolerance`` (m/s or deg) of it count as inside, so a
    run holding a speed on an edge, or hovering at 0 m/s and 90 deg, is not counted out.
    """
    from matplotlib.path import Path as Polygon

    points = np.column_stack([np.asarray(speeds, dtype=float), np.asarray(elevations, dtype=float)])
    _, _, outline = corridor_outline(boundaries, kind)
    if outline is None or not len(points):
        return np.zeros(len(points), dtype=bool)
    polygon = Polygon(np.asarray(outline, dtype=float))   # treated as closed
    inside = polygon.contains_points(points)
    for shift in ((tolerance, 0.0), (-tolerance, 0.0), (0.0, tolerance), (0.0, -tolerance)):
        inside |= polygon.contains_points(points + np.array(shift))
    return inside


def margins_text(margins, stall_speed, required_moment_nm=None):
    if margins is None:
        return ""
    stall = (f"{margins.stall_margin_deg:g}° stall margin above {stall_speed:.1f} m/s"
             if stall_speed is not None else f"{margins.stall_margin_deg:g}° stall margin")
    moment = f" ({required_moment_nm:.2g} N·m)" if required_moment_nm is not None else ""
    return (f"Usable = trim keeps {margins.rpm_headroom:.0%} RPM headroom, {margins.vtail_reserve_deg:g}° V-tail "
            f"and {margins.pitch_reserve_deg:g}° pitch reserve, {stall}, and ≥{margins.pitch_accel_rad_s2:g} rad/s²"
            f"{moment} pitch acceleration each way")


def flight_path_text(flight_path_deg):
    if not flight_path_deg:
        return "level flight"
    return f"{'climbing' if flight_path_deg > 0 else 'descending'} at {abs(flight_path_deg):g}°"


def plot_static_corridor(path, corridor, boundaries, *, margins=None, stall_speed=None, required_moment_nm=None,
                         flight_path_deg=0.0):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    with plt.rc_context(_style()):
        fig, axis = plt.subplots(figsize=(12, 7.2), constrained_layout=True)
        axis.grid(color=GRIDLINE, linewidth=0.6)
        axis.set_axisbelow(True)

        groups = (
            ("Not trimmable", DOT_NONE, lambda row: not row["static_trim_found"]),
            ("Trimmable, control margins not met", DOT_TRIMMABLE,
             lambda row: row["static_trim_found"] and not row["usable_with_margins"]),
            ("Usable: trim keeps the control margins", DOT_USABLE, lambda row: row["usable_with_margins"]),
        )
        handles, labels = [], []
        any_stalled = False
        for label, color, test in groups:
            rows = [row for row in corridor if test(row)]
            solid = [row for row in rows if not row.get("clean_wing_stalled")]
            stalled = [row for row in rows if row.get("clean_wing_stalled")]
            axis.scatter([row["airspeed_mps"] for row in solid], [row["front_tilt_deg"] for row in solid],
                         s=9, color=color, linewidths=0, zorder=1)
            if stalled:
                any_stalled = True
                axis.scatter([row["airspeed_mps"] for row in stalled], [row["front_tilt_deg"] for row in stalled],
                             s=12, facecolors="none", edgecolors=color, linewidths=0.9, zorder=1)
            handles.append(Line2D([], [], marker="o", linestyle="", color=color, markersize=5))
            labels.append(label)
        if any_stalled:
            handles.append(Line2D([], [], marker="o", linestyle="", markerfacecolor="none",
                                  markeredgecolor=DOT_TRIMMABLE, markersize=5))
            labels.append("Hollow: clean wing stalled at the scheduled trim")

        _, _, usable_outline = corridor_outline(boundaries, "usable")
        if usable_outline:
            axis.fill(*zip(*usable_outline), color=USABLE_LIMIT, alpha=0.07, linewidth=0, zorder=0)

        categories = {}
        for kind, color, name in (("physical", TRIM_LIMIT, "Trim limit (physical)"),
                                  ("usable", USABLE_LIMIT, "Usable limit (with control margins)")):
            upper, lower = _corridor_lines(boundaries, kind)
            upper_lines, lower_lines, _ = corridor_outline(boundaries, kind)
            for line in upper_lines + lower_lines:
                axis.plot(*zip(*line), color=color, linewidth=2, zorder=2, solid_capstyle="round")
            for rows, key in ((upper, "max_airspeed_mps"), (lower, "min_airspeed_mps")):
                for row in rows:
                    category = describe_limit(row.get("limiting_constraints") or row.get("status"))
                    marker = CATEGORY_MARKERS.get(category, "o")
                    categories[category] = marker
                    axis.scatter(row[key], row["front_tilt_deg"], marker=marker, s=24, facecolor="white",
                                 edgecolor=color, linewidths=1.1, zorder=3)
            handles.append(Line2D([], [], color=color, linewidth=2))
            labels.append(name)
            # Direct label (text in ink, placed beside its line) at the 30 deg sample of the upper edge.
            if upper:
                anchor = min(upper, key=lambda row: abs(row["front_tilt_deg"] - 30.0) + 100 * row.get("region", 0))
                left = kind == "usable"
                axis.annotate("Usable limit" if left else "Trim limit",
                              (anchor["max_airspeed_mps"], anchor["front_tilt_deg"]),
                              xytext=(-8 if left else 8, 0), textcoords="offset points",
                              ha="right" if left else "left", va="center", color=INK, fontsize=9,
                              bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "none",
                                    "alpha": 0.85}, zorder=4)
        for category, marker in categories.items():
            handles.append(Line2D([], [], marker=marker, linestyle="", markerfacecolor="white",
                                  markeredgecolor=INK_SECONDARY, markersize=6))
            labels.append(f"limit: {category}")

        axis.legend(handles, labels, loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8, frameon=False)
        axis.set(xlabel="True airspeed (m/s)", ylabel="Front rotor elevation (deg)", ylim=(-3, 93))
        axis.set_xlim(left=-1.5)
        axis.set_title(f"Static transition corridor · 90° hover to 0° cruise · {flight_path_text(flight_path_deg)}",
                       loc="left", fontsize=12, pad=18)
        subtitle = margins_text(margins, stall_speed, required_moment_nm)
        if subtitle:
            axis.text(0.0, 1.012, subtitle, transform=axis.transAxes, fontsize=8, color=INK_SECONDARY, va="bottom")
        save_figure(fig, path, dpi=170)
        plt.close(fig)


MAP_PANELS = (
    ("schedule_pitch_deg", "Trim pitch attitude", "deg", "signed"),
    ("schedule_front_rpm", "Front motor speed", "RPM", "magnitude"),
    ("schedule_rear_rpm", "Rear motor speed", "RPM", "magnitude"),
    ("schedule_vtail_deg", "V-tail deflection", "deg", "signed"),
    ("battery_current_a", "Battery current", "A", "magnitude"),
    ("wing_vertical_share", "Wing vertical force", "% of weight", "signed"),
    ("nose_up_authority_nm", "Nose-up pitch authority", "N·m", "magnitude"),
    ("nose_down_authority_nm", "Nose-down pitch authority", "N·m", "magnitude"),
)


def _cell_edges(centres):
    centres = np.asarray(centres, dtype=float)
    if len(centres) == 1:
        return np.array([centres[0] - 0.5, centres[0] + 0.5])
    middle = (centres[1:] + centres[:-1]) / 2
    return np.concatenate(([centres[0] - (middle[0] - centres[0])], middle,
                           [centres[-1] + (centres[-1] - middle[-1])]))


def plot_trim_maps(path, corridor, boundaries, *, margins=None, required_moment_nm=None, flight_path_deg=0.0):
    """Small multiples of the scheduled trim over the corridor, for gain scheduling."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    sequential = LinearSegmentedColormap.from_list("corridor_sequential", SEQUENTIAL)
    diverging = LinearSegmentedColormap.from_list("corridor_diverging", DIVERGING)
    speeds = np.array(sorted({row["airspeed_mps"] for row in corridor}), dtype=float)
    angles = np.array(sorted({row["front_tilt_deg"] for row in corridor}), dtype=float)
    cells = {(float(row["front_tilt_deg"]), float(row["airspeed_mps"])): row for row in corridor}
    x_edges, y_edges = _cell_edges(speeds), _cell_edges(angles)
    usable_upper, usable_lower, _ = corridor_outline(boundaries, "usable")
    trim_upper, trim_lower, _ = corridor_outline(boundaries, "physical")

    with plt.rc_context(_style()):
        fig, axes = plt.subplots(2, 4, figsize=(18, 8.8), sharex=True, sharey=True, constrained_layout=True)
        for axis, (field, title, unit, kind) in zip(axes.ravel(), MAP_PANELS):
            values = np.full((len(angles), len(speeds)), np.nan)
            for i, angle in enumerate(angles):
                for j, speed in enumerate(speeds):
                    row = cells.get((angle, speed))
                    if row is not None and row["static_trim_found"]:
                        values[i, j] = float(row[field])
            if field == "wing_vertical_share":
                values = 100.0 * values
            finite = values[np.isfinite(values)]
            if kind == "signed":
                extent = max(1e-6, float(np.max(np.abs(finite)))) if finite.size else 1.0
                cmap, norm = diverging, Normalize(-extent, extent)
            else:
                low = float(np.min(finite)) if finite.size else 0.0
                high = float(np.max(finite)) if finite.size else 1.0
                cmap, norm = sequential, Normalize(min(low, 0.0) if "authority" in field else low,
                                                   high if high > low else low + 1.0)
            axis.set_facecolor(OUTSIDE)
            mesh = axis.pcolormesh(x_edges, y_edges, np.ma.masked_invalid(values), cmap=cmap, norm=norm,
                                   shading="flat", rasterized=True)
            for line in trim_upper + trim_lower:
                axis.plot(*zip(*line), color=INK_SECONDARY, linewidth=0.8)
            for line in usable_upper + usable_lower:
                axis.plot(*zip(*line), color=INK, linewidth=1.3, linestyle=(0, (4, 2)))
            colorbar = fig.colorbar(mesh, ax=axis, fraction=0.05, pad=0.02)
            colorbar.set_label(unit, color=INK_SECONDARY)
            colorbar.outline.set_edgecolor(AXIS_LINE)
            if "authority" in field and required_moment_nm is not None:
                colorbar.ax.axhline(required_moment_nm, color=INK, linewidth=1.2)
            axis.set_title(title, loc="left")
            axis.set_xlim(x_edges[0], x_edges[-1])
            axis.set_ylim(y_edges[0], y_edges[-1])
        for axis in axes[1]:
            axis.set_xlabel("True airspeed (m/s)")
        for axis in axes[:, 0]:
            axis.set_ylabel("Front rotor elevation (deg)")
        legend = [
            Line2D([], [], color=INK, linewidth=1.3, linestyle=(0, (4, 2))),
            Line2D([], [], color=INK_SECONDARY, linewidth=0.8),
            Patch(facecolor=OUTSIDE, edgecolor=AXIS_LINE),
        ]
        names = ["Usable corridor boundary (with control margins)", "Trim (physical) boundary", "No trim"]
        if margins is not None and required_moment_nm is not None:
            legend.append(Line2D([], [], color=INK, linewidth=1.2))
            names.append(f"Required pitch authority ({required_moment_nm:.2g} N·m = "
                         f"{margins.pitch_accel_rad_s2:g} rad/s² × Iyy), on the colour bar")
        fig.legend(legend, names, loc="outside lower center", ncol=len(names), frameon=False, fontsize=8)
        fig.suptitle(f"Trim schedule across the static corridor ({flight_path_text(flight_path_deg)}) · tail-centred "
                     "trim (V-tail kept as close to neutral as possible, rotors carry the trim moment)",
                     x=0.01, ha="left", fontsize=12, color=INK)
        save_figure(fig, path, dpi=150)
        plt.close(fig)
