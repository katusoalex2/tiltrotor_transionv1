"""Figures for the corridor studies: sensitivity (one factor at a time) and climb/descent.

Same palette as corridor_plots: neutral ink for the baseline (level flight), and
the two poles of the blue <-> red diverging scale for the lower and higher
setting of a factor (or descent and climb). Lower/descent lines are also
dashed, so the cases never differ by colour alone.
"""

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.corridor_plots import (
    AXIS_LINE, GRIDLINE, INK, INK_SECONDARY, _style, corridor_outline, describe_limit, save_figure,
)

LOW = "#2370cd"       # diverging blue pole: lower setting / descent
HIGH = "#ec4647"      # diverging red pole: higher setting / climb
BASE = INK            # baseline / level flight
BASE_FILL = "#efefef"
DASHED = (0, (5, 2.5))


def _numeric(rows):
    """Boundary rows read from JSON keep their numbers; make sure the keys are floats."""
    return [{**row, "front_tilt_deg": float(row["front_tilt_deg"]),
             **({"max_airspeed_mps": float(row["max_airspeed_mps"])} if "max_airspeed_mps" in row else {}),
             **({"min_airspeed_mps": float(row["min_airspeed_mps"])} if "min_airspeed_mps" in row else {})}
            for row in rows]


def draw_corridor(axis, boundaries, kind, *, color, linestyle="-", linewidth=1.8, fill=None, zorder=2):
    """Edges of one corridor (every region) and an optional fill.

    The lower edge goes around the low-speed pocket (corridor_plots.corridor_outline),
    so neither the line nor the fill crosses the gap between the pocket and the main band.
    """
    upper_lines, lower_lines, polygon = corridor_outline(
        {key: _numeric(rows) for key, rows in boundaries.items()}, kind)
    if fill and polygon:
        axis.fill(*zip(*polygon), color=fill, linewidth=0, zorder=0)
    for line in upper_lines + lower_lines:
        axis.plot(*zip(*line), color=color, linestyle=linestyle, linewidth=linewidth, zorder=zorder,
                  solid_capstyle="round")


def label_pocket(axis, boundaries, kind):
    """Name the low-speed pocket (a second, slower usable region at one elevation), if there is one."""
    speeds_at = {}
    for row in _numeric(boundaries.get(f"{kind}_upper", [])):
        if np.isfinite(row["max_airspeed_mps"]):
            speeds_at.setdefault(row["front_tilt_deg"], []).append(row["max_airspeed_mps"])
    pockets = [(min(speeds), angle) for angle, speeds in speeds_at.items() if len(speeds) > 1]
    if not pockets:
        return
    speed, angle = min(pockets, key=lambda pocket: pocket[1])  # lowest elevation of the pocket
    axis.annotate("low-speed pocket\n(nose-up hover)", xy=(speed, angle), xytext=(0.8, angle - 12),
                  fontsize=7.5, color=INK_SECONDARY, ha="left", va="top",
                  arrowprops=dict(arrowstyle="-", color=INK_SECONDARY, linewidth=0.7, shrinkA=1, shrinkB=2))


def _axes_style(axis):
    axis.grid(color=GRIDLINE, linewidth=0.6)
    axis.set_axisbelow(True)
    axis.set_ylim(-3, 93)
    axis.set_yticks(range(0, 91, 15))


def plot_sensitivity_boundaries(path, factors, results, kind, *, title):
    """Small multiples: per factor, the baseline corridor and the corridor at its lower and higher setting."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    base = results["baseline"]["boundaries"]
    columns = 3
    rows = int(np.ceil(len(factors) / columns))
    with plt.rc_context(_style()):
        fig, axes = plt.subplots(rows, columns, figsize=(15, 4.6 * rows), sharex=True, sharey=True,
                                 constrained_layout=True, squeeze=False)
        for axis, factor in zip(axes.ravel(), factors):
            _axes_style(axis)
            draw_corridor(axis, base, kind, color=BASE, linewidth=1.1, fill=BASE_FILL, zorder=2)
            draw_corridor(axis, results[factor["low_case"]]["boundaries"], kind, color=LOW, linestyle=DASHED,
                          zorder=3)
            draw_corridor(axis, results[factor["high_case"]]["boundaries"], kind, color=HIGH, zorder=3)
            axis.set_title(f"{factor['label']}\n", loc="left", fontsize=10)
            axis.text(0.0, 1.02, f"lower: {factor['low_text']}   ·   higher: {factor['high_text']}",
                      transform=axis.transAxes, fontsize=8, color=INK_SECONDARY, va="bottom")
        label_pocket(axes[0, 0], base, kind)
        for axis in axes.ravel()[len(factors):]:
            axis.set_visible(False)
        for column in range(columns):  # the lowest visible panel of each column carries the speed axis
            visible = [axis for axis in axes[:, column] if axis.get_visible()]
            if visible:
                visible[-1].xaxis.set_tick_params(labelbottom=True)
                visible[-1].set_xlabel("True airspeed (m/s)")
        for axis in axes[:, 0]:
            axis.set_ylabel("Front rotor elevation (deg)")
        legend = [Patch(facecolor=BASE_FILL, edgecolor=BASE, linewidth=1.1),
                  Line2D([], [], color=LOW, linestyle=DASHED, linewidth=1.8),
                  Line2D([], [], color=HIGH, linewidth=1.8)]
        fig.legend(legend, ["Baseline corridor (configured aircraft)", "Lower setting (dashed)", "Higher setting"],
                   loc="outside lower center", ncol=3, frameon=False, fontsize=9)
        fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=INK)
        save_figure(fig, path, dpi=150)
        plt.close(fig)


def plot_tornado(path, factors, results, *, title):
    """Change of the mean corridor width (trimmable and usable) for each factor's lower and higher setting."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    base = results["baseline"]["metrics"]

    def change(case, kind):
        reference = base[f"{kind}_mean_width_mps"]
        value = results[case]["metrics"][f"{kind}_mean_width_mps"]
        return 100.0 * (value - reference) / reference if reference else np.nan

    order = sorted(factors, key=lambda f: max(abs(change(f["low_case"], "usable")),
                                              abs(change(f["high_case"], "usable"))))
    with plt.rc_context(_style()):
        fig, axes = plt.subplots(1, 2, figsize=(13, 0.62 * len(order) + 1.9), sharey=True, constrained_layout=True)
        positions = np.arange(len(order))
        for axis, kind, name in ((axes[0], "usable", "Usable corridor (with control margins)"),
                                 (axes[1], "physical", "Trimmable corridor")):
            low = [change(f["low_case"], kind) for f in order]
            high = [change(f["high_case"], kind) for f in order]
            axis.barh(positions + 0.19, low, height=0.36, color=LOW, edgecolor="white", linewidth=1)
            axis.barh(positions - 0.19, high, height=0.36, color=HIGH, edgecolor="white", linewidth=1)
            extent = max(5.0, np.nanmax(np.abs(low + high)) * 1.3)
            for y, value in [*zip(positions + 0.19, low), *zip(positions - 0.19, high)]:
                text = f"{value:+.1f}%"
                axis.text(value + (0.6 if value >= 0 else -0.6), y, "0.0%" if text[1:] == "0.0%" else text,
                          va="center", ha="left" if value >= 0 else "right", fontsize=8, color=INK)
            axis.axvline(0.0, color=AXIS_LINE, linewidth=1)
            axis.set_xlim(-extent, extent)
            axis.grid(axis="x", color=GRIDLINE, linewidth=0.6)
            axis.set_axisbelow(True)
            axis.set_title(name, loc="left")
            axis.set_xlabel("Change in mean corridor width vs baseline (%)")
        axes[0].set_yticks(positions, [f"{f['label']}\n{f['low_text']} / {f['high_text']}" for f in order],
                           fontsize=8)
        fig.legend([Patch(facecolor=LOW), Patch(facecolor=HIGH)], ["Lower setting", "Higher setting"],
                   loc="outside lower center", ncol=2, frameon=False, fontsize=9)
        fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=INK)
        save_figure(fig, path, dpi=150)
        plt.close(fig)


def plot_flight_path_corridors(path, cases, *, title):
    """Trimmable and usable corridors side by side for descent, level flight and climb.

    ``cases`` is a list of (flight-path angle in deg, boundaries) sorted by angle.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    def style_for(angle):
        if angle < 0:
            return dict(color=LOW, linestyle=DASHED)
        if angle > 0:
            return dict(color=HIGH, linestyle="-")
        return dict(color=BASE, linestyle="-")

    with plt.rc_context(_style()):
        fig, axes = plt.subplots(1, 2, figsize=(15, 6.4), sharey=True, constrained_layout=True)
        for axis, kind, name in ((axes[0], "physical", "Trimmable corridor"),
                                 (axes[1], "usable", "Usable corridor (with control margins)")):
            _axes_style(axis)
            for angle, boundaries in cases:
                draw_corridor(axis, boundaries, kind, linewidth=1.8, zorder=3 if angle else 2,
                              fill=BASE_FILL if angle == 0 else None, **style_for(angle))
            level = [boundaries for angle, boundaries in cases if angle == 0]
            if level:
                label_pocket(axis, level[0], kind)
            axis.set_title(name, loc="left")
            axis.set_xlabel("True airspeed (m/s)")
        axes[0].set_ylabel("Front rotor elevation (deg)")
        handles = [Line2D([], [], linewidth=1.8, **style_for(angle)) for angle, _ in cases]
        labels = [("Level flight" if angle == 0 else f"{'Climb' if angle > 0 else 'Descent'} at {abs(angle):g}°")
                  + (" (shaded)" if angle == 0 else "") for angle, _ in cases]
        fig.legend(handles, labels, loc="outside lower center", ncol=len(cases), frameon=False, fontsize=9)
        fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=INK)
        save_figure(fig, path, dpi=150)
        plt.close(fig)


__all__ = ["draw_corridor", "label_pocket", "save_figure", "plot_sensitivity_boundaries", "plot_tornado",
           "plot_flight_path_corridors", "describe_limit"]


if __name__ == "__main__":
    print("Run corridor_sensitivity.py or climb_descent_corridor.py to generate the study figures.")
