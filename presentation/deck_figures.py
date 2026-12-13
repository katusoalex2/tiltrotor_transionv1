"""Schematic figures for the presentation (matplotlib): aircraft configurations and the force diagram.

Geometry follows UAM Configurations/aircraft.yaml (fuselage 1.6 m, wing root chord 0.6 m from x = +0.1 m,
front tilt pivot, rear rotors fixed, V-tail at the tail). Rotor masts are drawn taller than they are so the
rotors stay visible in side view: the drawings are schematic, not to scale.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Arc, Ellipse, FancyArrowPatch, Polygon  # noqa: E402

INK = "#1A1A1A"
GREEN = "#539E39"
BLUE = "#257DE0"
ORANGE = "#F47230"
TEAL = "#00B894"
RED = "#D64545"
GREY = "#8A939C"
BODY = "#DCE3EA"
plt.rcParams.update({"font.family": "Arial", "mathtext.fontset": "cm", "font.size": 13})


def _rot(points, theta):
    c, s = np.cos(theta), np.sin(theta)
    p = np.asarray(points, dtype=float)
    return np.column_stack([c * p[:, 0] - s * p[:, 1], s * p[:, 0] + c * p[:, 1]])


def _airfoil(x_le, chord, z, thickness=0.09, n=40):
    t = np.linspace(0, 1, n)
    yt = 5 * thickness * chord * (0.2969 * np.sqrt(t) - 0.126 * t - 0.3516 * t**2 + 0.2843 * t**3 - 0.1015 * t**4)
    camber = 0.03 * chord * np.sin(np.pi * t)
    x = x_le - t * chord
    upper = np.column_stack([x, z + camber + yt])
    lower = np.column_stack([x[::-1], (z + camber - yt)[::-1]])
    return np.vstack([upper, lower])


def draw_aircraft(ax, delta_deg, theta_deg=0.0, rear_stopped=False, origin=(0.0, 0.0), alpha_body=1.0):
    """Side view, nose to the right. Returns key points (world coordinates) for annotation."""
    th = np.deg2rad(theta_deg)
    d = np.deg2rad(delta_deg)
    ox, oy = origin

    def place(points):
        return _rot(points, th) + np.array([ox, oy])

    # fuselage
    ang = np.linspace(0, 2 * np.pi, 160)
    # slightly fuller nose than tail
    half_h = (0.1075 + 0.0075 * np.cos(ang)) * np.abs(np.sin(ang)) ** 0.85 * np.sign(np.sin(ang))
    verts = np.column_stack([-0.1 + 0.8 * np.cos(ang), half_h])
    ax.add_patch(Polygon(place(verts), closed=True, fc=BODY, ec=INK, lw=1.4, alpha=alpha_body, zorder=2))
    # canopy line
    ax.plot(*place([[0.35, 0.07], [0.55, 0.05]]).T, color=INK, lw=1.0, alpha=alpha_body, zorder=3)
    # V-tail (side view)
    tail = [[-0.62, 0.06], [-0.84, 0.06], [-0.70, 0.26], [-0.58, 0.26]]
    ax.add_patch(Polygon(place(tail), closed=True, fc="#C9D6E3", ec=INK, lw=1.2, alpha=alpha_body, zorder=1))
    # wing
    ax.add_patch(Polygon(place(_airfoil(0.10, 0.60, 0.075)), closed=True, fc="#B7C7D6", ec=INK, lw=1.2,
                         alpha=alpha_body, zorder=4))
    # front rotor: mast from the pivot, nacelle tilts by delta (0 = thrust up, 90 = thrust forward)
    pivot = np.array([0.12, 0.16])
    ax.plot(*place([[0.12, 0.09], pivot]).T, color=INK, lw=2.2, zorder=5)
    thrust_dir_body = np.array([np.sin(d), np.cos(d)])
    hub = pivot + 0.16 * thrust_dir_body
    ax.plot(*place([pivot, hub]).T, color=INK, lw=4.5, solid_capstyle="round", zorder=5)
    disk_dir = np.array([np.cos(d), -np.sin(d)])
    disk = np.array([hub - 0.19 * disk_dir, hub + 0.19 * disk_dir])
    ax.plot(*place(disk).T, color=BLUE, lw=3.2, solid_capstyle="round", zorder=6)
    ax.add_patch(Ellipse(place([hub])[0], 0.035, 0.035, fc=INK, zorder=7))
    # rear rotor: fixed, thrust along body z
    rear_hub = np.array([-0.16, 0.30])
    ax.plot(*place([[-0.16, 0.09], rear_hub]).T, color=INK, lw=2.2, zorder=5)
    if rear_stopped:
        ax.plot(*place([rear_hub - [0.07, 0], rear_hub + [0.07, 0]]).T, color=GREY, lw=3.0, zorder=6)
    else:
        ax.plot(*place([rear_hub - [0.19, 0], rear_hub + [0.19, 0]]).T, color=ORANGE, lw=3.2,
                solid_capstyle="round", zorder=6)
    ax.add_patch(Ellipse(place([rear_hub])[0], 0.035, 0.035, fc=INK, zorder=7))
    # CG marker
    cg = place([[0.0, 0.0]])[0]
    ax.add_patch(Ellipse(cg, 0.05, 0.05, fc="white", ec=INK, lw=1.2, zorder=8))
    ax.add_patch(Polygon([cg, cg + [0.025, 0], cg + [0, 0.025]], fc=INK, zorder=9))
    ax.add_patch(Polygon([cg, cg - [0.025, 0], cg - [0, 0.025]], fc=INK, zorder=9))
    return {"cg": cg, "front_hub": place([hub])[0], "rear_hub": place([rear_hub])[0],
            "thrust_dir": _rot([thrust_dir_body], th)[0], "body_z": _rot([[0, 1]], th)[0],
            "body_x": _rot([[1, 0]], th)[0], "wing_ac": place([[-0.03, 0.085]])[0], "tail": place([[-0.72, 0.16]])[0],
            "pivot": place([pivot])[0]}


def _arrow(ax, start, vec, color, label=None, label_offset=(0, 0), lw=2.6, fs=17, ha="center"):
    start = np.asarray(start)
    end = start + np.asarray(vec)
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=18, color=color, lw=lw, zorder=10))
    if label:
        ax.text(*(end + np.asarray(label_offset)), label, color=color, fontsize=fs, ha=ha, va="center", zorder=11)


def configuration_strip(out: Path):
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 3.3))
    cases = [(0, False, "Hover", "e = 90°  (δ = 0)", "four rotors lift; pitch from\nfront/rear thrust difference"),
             (45, False, "Conversion", "e = 45°  (δ = 45°)", "rotors + wing share the weight;\nrotors and V-tail control pitch"),
             (90, True, "Cruise", "e = 0  (δ = 90°)", "wing lifts, front rotors push,\nrear rotors stopped; V-tail pitches")]
    for ax, (delta, stopped, name, sub, note) in zip(axes, cases):
        draw_aircraft(ax, delta, 0.0, rear_stopped=stopped)
        ax.set_xlim(-1.0, 0.85)
        ax.set_ylim(-0.45, 0.62)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.text(-0.075, 0.6, name, ha="center", va="top", fontsize=16, fontweight="bold", color=INK)
        ax.text(-0.075, -0.17, sub, ha="center", va="top", fontsize=14, color=INK)
        ax.text(-0.075, -0.30, note, ha="center", va="top", fontsize=11.5, color="#555555", linespacing=1.3)
    for i in range(2):
        fig.patches.append(FancyArrowPatch((0.315 + 0.333 * i, 0.62), (0.352 + 0.333 * i, 0.62), transform=fig.transFigure,
                                           arrowstyle="-|>", mutation_scale=22, color=GREEN, lw=2.5))
    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0, wspace=0.08)
    fig.savefig(out, dpi=220, transparent=False, facecolor="white")
    plt.close(fig)


def force_diagram(out: Path):
    fig, ax = plt.subplots(figsize=(7.4, 5.6))
    delta, theta = 40.0, 8.0
    k = draw_aircraft(ax, delta, theta)
    cg = k["cg"]
    # horizon and body axis
    ax.plot([cg[0] - 0.25, cg[0] + 1.05], [cg[1], cg[1]], color=GREY, lw=1.0, ls="--", zorder=0)
    ax.plot(*np.array([cg - 0.25 * k["body_x"], cg + 1.05 * k["body_x"]]).T, color=INK, lw=1.0, ls="-.", zorder=0)
    ax.text(*(cg + 1.07 * k["body_x"] + [0.0, 0.03]), r"$x_b$", fontsize=16, color=INK)
    ax.text(cg[0] + 1.07, cg[1] - 0.02, "horizon", fontsize=14, color=GREY, va="center")
    ax.add_patch(Arc(cg, 1.5, 1.5, theta1=0, theta2=theta, color=INK, lw=1.2))
    ax.text(cg[0] + 0.8, cg[1] + 0.045, r"$\theta$", fontsize=17)
    # relative wind (air-relative velocity), flight path slightly below the body axis -> alpha
    gamma = np.deg2rad(-1.0)
    v_dir = np.array([np.cos(gamma), np.sin(gamma)])
    _arrow(ax, cg + np.array([-0.95, -0.42]), 0.45 * v_dir, INK, r"$\mathbf{V}$", (0.06, 0.0), lw=2.0)
    ax.text(-0.93, -0.53, "air-relative velocity\n" r"$(u, w)$ in body axes", fontsize=10.5, color="#555555", va="top")
    # forces
    _arrow(ax, k["front_hub"], 0.42 * k["thrust_dir"], BLUE, r"$T_f$", (0.03, 0.05))
    ax.add_patch(Arc(k["pivot"], 0.42, 0.42, theta1=90 + theta - delta, theta2=90 + theta, color=BLUE, lw=1.2))
    ax.text(k["pivot"][0] + 0.02, k["pivot"][1] + 0.27, r"$\delta$", fontsize=16, color=BLUE)
    _arrow(ax, k["rear_hub"], 0.36 * k["body_z"], ORANGE, r"$T_r$", (0.0, 0.05))
    lift_dir = np.array([-v_dir[1], v_dir[0]])
    _arrow(ax, k["wing_ac"] + [0.0, 0.0], 0.0 * lift_dir, GREEN)
    _arrow(ax, k["wing_ac"] - [0.03, 0], 0.46 * lift_dir, GREEN, r"$L$", (-0.07, 0.02))
    _arrow(ax, k["wing_ac"] - [0.03, 0], -0.32 * v_dir, RED, r"$D$", (-0.06, 0.03))
    _arrow(ax, k["tail"], 0.26 * k["body_z"], TEAL, r"$Z_t$", (-0.08, 0.0))
    _arrow(ax, cg, np.array([0, -0.42]), INK, r"$mg$", (0.0, -0.06))
    # pitch moment
    ax.add_patch(FancyArrowPatch(cg + [0.11, -0.16], cg + [-0.11, -0.16], connectionstyle="arc3,rad=-0.55",
                                 arrowstyle="-|>", mutation_scale=15, color=INK, lw=1.6))
    ax.text(cg[0] + 0.15, cg[1] - 0.22, r"$M,\ q$", fontsize=16)
    ax.text(-0.93, 0.95, "Longitudinal model: $x$ forward, $h$ up, pitch $\\theta$ nose-up", fontsize=14, color="#555555")
    ax.set_xlim(-0.98, 1.25)
    ax.set_ylim(-0.75, 1.0)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    fig.savefig(out, dpi=220, facecolor="white")
    plt.close(fig)


def planform(out: Path):
    """Top view, nose up the page: wing planform, rotors, V-tail and the slipstream-washed wing strips."""
    fig, ax = plt.subplots(figsize=(6.2, 4.9))
    # body coordinates: x forward (plotted up), y right (plotted right)
    def P(x, y):
        return (y, x)
    # wing (tapered): root LE 0.1, chord 0.6; tip LE 0.05, chord 0.2 at y = +/-1.0
    for sgn in (-1, 1):
        wing = [P(0.10, 0), P(0.05, sgn * 1.0), P(-0.15, sgn * 1.0), P(-0.50, 0)]
        ax.add_patch(Polygon(wing, closed=True, fc="#B7C7D6", ec=INK, lw=1.3, zorder=2))
        # slipstream strips behind each rotor (disk diameter 0.381 centred at |y| = 0.4997)
        y0, y1 = 0.4997 - 0.1905, 0.4997 + 0.1905
        def le(y):
            return 0.10 - 0.05 * y
        def te(y):
            return -0.50 + 0.35 * y
        strip = [P(le(y0), sgn * y0), P(le(y1), sgn * y1), P(te(y1), sgn * y1), P(te(y0), sgn * y0)]
        ax.add_patch(Polygon(strip, closed=True, fc=ORANGE, alpha=0.18, ec="none", zorder=3))
        # V-tail surface (projected): root -0.6..-0.8 at y = 0, tip LE -0.5, chord 0.1 at y = 0.3
        tail = [P(-0.6, 0), P(-0.5, sgn * 0.3), P(-0.6, sgn * 0.3), P(-0.8, 0)]
        ax.add_patch(Polygon(tail, closed=True, fc="#C9D6E3", ec=INK, lw=1.2, zorder=2))
        # booms and rotors
        ax.plot([sgn * 0.4997, sgn * 0.4997], [0.1512, -0.1512], color=INK, lw=3.0, zorder=4)
        for x, col in ((0.1512, BLUE), (-0.1512, ORANGE)):
            ax.add_patch(Ellipse((sgn * 0.4997, x), 0.381, 0.381, fc=col, alpha=0.16, ec=col, lw=2.0, zorder=5))
            ax.add_patch(Ellipse((sgn * 0.4997, x), 0.04, 0.04, fc=INK, zorder=6))
    # fuselage
    ang = np.linspace(0, 2 * np.pi, 160)
    ax.add_patch(Polygon(np.column_stack([0.10 * np.sin(ang), -0.1 + 0.8 * np.cos(ang)]), closed=True, fc=BODY, ec=INK,
                         lw=1.3, zorder=3))
    # CG
    ax.add_patch(Ellipse((0, 0), 0.06, 0.06, fc="white", ec=INK, lw=1.2, zorder=8))
    ax.add_patch(Polygon([(0, 0), (0.03, 0), (0, 0.03)], fc=INK, zorder=9))
    ax.add_patch(Polygon([(0, 0), (-0.03, 0), (0, -0.03)], fc=INK, zorder=9))
    # labels
    kw = dict(fontsize=15, color=INK)
    ax.annotate("front rotors (tilt)", xy=(0.62, 0.30), xytext=(0.55, 0.72), arrowprops=dict(arrowstyle="-", color=GREY), **kw)
    ax.annotate("rear rotors (fixed,\nstop in cruise)", xy=(0.66, -0.28), xytext=(0.62, -0.75), arrowprops=dict(arrowstyle="-", color=GREY), **kw)
    ax.annotate("V-tail", xy=(-0.22, -0.66), xytext=(-0.85, -0.85), arrowprops=dict(arrowstyle="-", color=GREY), **kw)
    ax.annotate("CG", xy=(0.03, 0.02), xytext=(0.14, 0.6), arrowprops=dict(arrowstyle="-", color=GREY), **kw)
    ax.text(-0.96, 0.62, "nose", fontsize=13, color=GREY)
    ax.annotate("", xy=(-1.0, 0.75), xytext=(-1.0, 0.55), arrowprops=dict(arrowstyle="-|>", color=GREY))
    ax.annotate("", xy=(-1.0, -0.98), xytext=(1.0, -0.98), arrowprops=dict(arrowstyle="<->", color=INK, lw=1.0))
    ax.text(0.0, -1.06, "span b = 2.0 m   ·   S = 0.8 m²   ·   AR = 5", ha="center", va="top", fontsize=15)
    ax.text(1.02, 0.02, "slipstream-\nwashed\nwing", fontsize=14, color="#B5541C", va="center")
    ax.set_xlim(-1.12, 1.32)
    ax.set_ylim(-1.2, 0.85)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    fig.savefig(out, dpi=220, facecolor="white")
    plt.close(fig)


def make_all(out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {"strip": out_dir / "configuration_strip.png", "forces": out_dir / "force_diagram.png",
             "planform": out_dir / "planform.png"}
    configuration_strip(paths["strip"])
    force_diagram(paths["forces"])
    planform(paths["planform"])
    return paths


if __name__ == "__main__":
    print(make_all(Path(__file__).parent / "build" / "figures"))
