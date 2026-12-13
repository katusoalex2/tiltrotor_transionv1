"""Build the transition-control presentation on the KADA slide template.

Run (from anywhere) with an environment that has python-pptx, matplotlib, pillow and lxml:
    python presentation/build_presentation.py
Inputs: presentation/template/slide_template.pptx, presentation/data.json (from gather_data.py, run with the
project's .venv), and the study figures in figures/transition_study/. Output:
presentation/Tiltrotor_UAM_Transition_Control.pptx
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from pptx.enum.shapes import MSO_SHAPE

import deck_figures
from deck_tools import (BLUE, BOTTOM, CONTENT_W, DARK_GREEN, GREEN, GREY, LEFT, LIGHT_GREEN, LIGHT_GREY, NAVY,
                        RIGHT, S_BLUE, S_ORANGE, S_RED, S_TEAL, TEXT, TOP, WARNINGS, WHITE, Deck)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FIG = ROOT / "figures" / "transition_study"
BUILD = HERE / "build"
OUT = HERE / "Tiltrotor_UAM_Transition_Control.pptx"
DATA = json.loads((HERE / "data.json").read_text(encoding="utf-8"))
AC = DATA["aircraft"]


def fig(rel: str) -> Path:
    """Newest version of a study figure (a figure open in a viewer is saved next to it as *.saving.png)."""
    p = FIG / rel
    saving = p.with_name(p.stem + ".saving.png")
    if saving.exists() and saving.stat().st_mtime > p.stat().st_mtime:
        return saving
    return p


def build():
    sch = deck_figures.make_all(BUILD / "figures")
    d = Deck(HERE / "template" / "slide_template.pptx", BUILD / "equations")

    # ======================================================================= 1 title
    s = d.slide("Transition Control of a Tilt-Rotor UAM Aircraft", """
Opening. This study asks one question: can a simple, scheduled controller fly a tilt-rotor UAM aircraft safely
through the transition between hover and wing-borne cruise, and where exactly is it safe to fly?
The picture shows the three flight states. In hover the four rotors carry the weight and pitch comes from the
thrust difference between the front and rear rotors. In conversion the front rotors tilt forward, the wing starts
to carry weight, and pitch control is shared between the rotors and the V-tail. In cruise the wing carries the
weight, the front rotors push, the rear rotors are stopped and only the V-tail controls pitch.
The talk goes from the model and trim analysis (methodology), through the controller design, to six verification
cases (results).""", title_size=30)
    d.text(s, LEFT, 1.05, CONTENT_W, 1.1, [
        {"text": "Flight-envelope (corridor) analysis, scheduled PID control with control allocation, and closed-loop "
                 "verification from hover to cruise and back", "size": 20, "color": TEXT},
    ])
    d.image(s, sch["strip"], LEFT, 2.15, CONTENT_W, 3.3, alt="Hover, conversion and cruise configurations")
    d.rect(s, LEFT, 5.62, CONTENT_W, 0.02, GREEN)
    d.text(s, LEFT, 5.75, 8.2, 1.1, [
        "**Focus:** control of the aircraft during the transition phase, where the lifting and control effectors hand over",
        {"text": "Longitudinal (symmetric-flight) study · 14.3 kg tilt-rotor demonstrator · December 2026", "color": GREY, "size": 13},
    ], size=15)
    d.text(s, 8.9, 5.75, 3.95, 1.1, [
        {"text": "6 verification cases", "bold": True, "color": GREEN, "size": 16, "align": "r"},
        {"text": "transitions · gusts · Monte Carlo · stability margins · acceleration capability", "size": 12,
         "color": GREY, "align": "r"},
    ])

    # ======================================================================= 2 outline
    s = d.slide("Study Roadmap: From Model to Verified Control", """
This slide is the map of the talk. The work is a chain: each step feeds the next.
1. A physics model of the aircraft in the vertical plane: rotors from wind-tunnel data, wing with slipstream,
V-tail with downwash, fuselage drag, actuators.
2. Trim: for every airspeed and rotor angle, solve for the pitch, rotor speeds and tail deflection that hold steady
flight, and keep only points that leave control margins. That is the static transition corridor.
3. The controller: a gain-scheduled PID with control allocation, built directly from the trim tables and the
local control-effectiveness matrix.
4. Verification: six cases test whether the controlled aircraft can actually fly the corridor: transitions in calm
air, gusts, Monte Carlo with model errors and turbulence, linear stability margins, and acceleration capability.
5. Findings and next steps.
The research question at the bottom is the thread through all of it.""")
    steps = [("1", "Aircraft model", "3-DOF longitudinal physics,\nrotors, wing, V-tail", "slides 4–11"),
             ("2", "Trim & margins", "steady flight + control\nmargins at every (V, e)", "slides 12–13"),
             ("3", "Static corridor", "where steady, controllable\nflight exists", "slides 14–16"),
             ("4", "Controller", "scheduled PID +\ncontrol allocation", "slides 17–21"),
             ("5", "Verification", "6 closed-loop cases,\ncalm, gusts, Monte Carlo", "slides 22–34"),
             ("6", "Findings", "limits, open issues,\nnext steps", "slides 35–37")]
    bw, gap = 1.88, 0.214
    for i, (num, head, body, ref) in enumerate(steps):
        x = LEFT + i * (bw + gap)
        fill = GREEN if i == 3 else WHITE
        col = WHITE if i == 3 else TEXT
        d.box(s, x, 1.45, bw, 1.75, [{"text": num, "size": 24, "bold": True, "color": col if i == 3 else GREEN},
                                     {"text": head, "size": 15, "bold": True, "color": col},
                                     *({"text": t, "size": 11.5, "color": col} for t in body.split("\n"))],
              fill=fill, line=GREEN)
        d.text(s, x, 3.27, bw, 0.3, [{"text": ref, "align": "c"}], size=11, color=GREY)
        if i < len(steps) - 1:
            d.arrow(s, x + bw + 0.02, 2.32, x + bw + gap - 0.02, 2.32, color=GREEN, width=2)
    d.polyline_arrow(s, [(LEFT + 5 * (bw + gap) + bw / 2, 3.6), (LEFT + 5 * (bw + gap) + bw / 2, 3.78),
                         (LEFT + 2 * (bw + gap) + bw / 2, 3.78), (LEFT + 2 * (bw + gap) + bw / 2, 3.6)],
                     color=GREY, width=1.25, dash=True)
    d.text(s, LEFT + 2 * (bw + gap) + bw / 2 + 0.1, 3.8, 6.0, 0.3,
           "verification results feed back into the corridor and controller limits", size=11, color=GREY)
    d.text(s, LEFT, 4.3, CONTENT_W, 0.4, "!!Research question!!", size=16)
    d.callout(s, LEFT, 4.72, CONTENT_W, 0.85,
              "Can a gain-scheduled PID controller with control allocation keep the tilt-rotor aircraft within its "
              "trimmed, controllable corridor through the whole transition, in calm air, in gusts and with model errors?",
              size=15, label="")
    d.text(s, LEFT, 5.75, CONTENT_W, 1.1, [
        "**Control emphasis:** the controller uses the same physics as the corridor; there is no trajectory optimiser. "
        "Every number in the results comes from trim, linearisation or closed-loop simulation of this model.",
    ], size=14)

    # ======================================================================= 3 problem
    path = [r for r in DATA["paths"]["forward"] if r["V"] <= 22.5]
    V = [r["V"] for r in path]
    s = d.slide("Why Transition Is a Control Problem", """
The core difficulty is that the effectors that control pitch change during transition.
The chart shows, along the forward transition path at 25 m/s cruise, how much pitch acceleration each effector
produces for a fixed command step: 100 rad/s of rotor speed or 10 degrees of V-tail. These come from the scheduled
control-effectiveness matrix B used by the controller.
In hover the front and rear rotors give about +5.5 and -5.4 rad/s^2 and the V-tail gives nothing. As speed builds,
the rear rotors spin down and stop (their effectiveness goes to zero near 17-20 m/s), while the V-tail grows
with dynamic pressure, reaching about -10 rad/s^2 per 10 degrees in cruise.
At the same time the wing goes from a download of 24 percent of the weight in hover (rotor slipstream pushing on
it) to carrying 111 percent in cruise (the tail carries a down-load).
So the controller must hand authority from rotors to tail smoothly, while the aircraft is open-loop unstable over
much of the envelope (168 of 283 usable cells), and it must avoid stall near the low-speed edge.""")
    d.xy_chart(s, LEFT, 1.0, 7.2, 4.55, [
        {"name": "Front rotors (+100 rad/s)", "x": V, "y": [r["qdot_front"] for r in path], "color": S_BLUE},
        {"name": "Rear rotors (+100 rad/s)", "x": V, "y": [r["qdot_rear"] for r in path], "color": S_ORANGE},
        {"name": "V-tail (+10°)", "x": V, "y": [r["qdot_tail"] for r in path], "color": S_TEAL},
    ], title="Pitch acceleration per command step along the forward path (rad/s²)", x_title="True airspeed (m/s)",
        y_title="Pitch acceleration (rad/s²)", x_range=(0, 22.5), y_range=(-10, 8), x_major=2.5, y_major=2)
    d.caption(s, LEFT, 5.58, 7.2, "From the scheduled effectiveness matrix B(V, e) along the 25 m/s forward path "
                                  "(rotor elevation from 90° at 0 m/s to 64° at 22.5 m/s).", h=0.45)
    d.text(s, 8.0, 1.05, 4.85, 4.6, [
        "!!Three handovers happen at once!!",
        {"text": "**Pitch authority:** front/rear thrust difference in hover → V-tail in cruise; the rear rotors stop",
         "bullet": True},
        {"text": "**Lift:** rotors → wing. Wing share of weight goes from **−24 %** (slipstream download) to **111 %**",
         "bullet": True},
        {"text": "**Thrust direction:** front rotors tilt 90° at ≤ 20°/s, rotating the thrust vector",
         "bullet": True},
        {"text": "!!And the aircraft is hard to fly open loop!!", "space_before": 6},
        {"text": "**168 of 283** usable corridor cells are open-loop unstable", "bullet": True},
        {"text": "stall sits close to the low-speed edge of wing-borne flight", "bullet": True},
        {"text": "control margins (RPM, tail travel, pitch) shrink at the corridor edges", "bullet": True},
    ], size=14)
    d.callout(s, LEFT, 6.12, CONTENT_W, 0.72,
              "the controller must hand pitch control from the rotors to the V-tail while keeping the wing unstalled "
              "and every effector within its limits.")

    # ======================================================================= 4 aircraft
    s = d.slide("Aircraft Configuration and Data", """
The aircraft is a 14.3 kg tilt-rotor demonstrator: four rotors, of which the front pair tilts from vertical
(hover) to horizontal (cruise) about a pivot, and the rear pair is fixed vertical and stops in cruise.
The wing is a tapered 2 m span wing, 0.8 m^2, aspect ratio 5. Pitch control in cruise is a V-tail with
ruddervators.
Propulsion data come from the wind-tunnel thrust table at 5695 rpm. Note the caveat: this table implies a
figure of merit of about 3.4, which is physically impossible, so thrust-limited results are provisional.
Inertia: Iyy was changed from a 0.1 placeholder to 1.0 kg m^2 from a component build-up (0.9 to 1.1) and a
radius-of-gyration estimate (0.8 to 1.5). Ixx and Izz are still placeholders and violate the inertia triangle
inequality, which matters for any future lateral model.
Values marked 'assumed' in the configuration file are design assumptions to be replaced by measured data.""")
    rows = [["Item", "Value", "Note"],
            ["Mass, weight", f"{AC['mass']:.2f} kg, {AC['weight']:.1f} N", "configured"],
            ["Pitch inertia I_yy", f"{AC['Iyy']:.1f} kg·m²", "estimate (0.8–1.5)"],
            ["Wing: span, area, AR", f"{AC['span']:.1f} m, {AC['wing_area']:.1f} m², {AC['AR']:.0f}", "tapered 0.6 → 0.2 m"],
            ["Mean aero. chord, x_ac", f"{AC['mac']:.3f} m, {AC['x_ac']*100:+.1f} cm", "derived from planform"],
            ["Wing C_L0, a, α_stall", f"{AC['CL0']:.1f}, {AC['CLa']:.1f} /rad, {AC['stall_deg']:.0f}°", "assumed"],
            ["Rotors", f"4 × {AC['prop_D']:.3f} m; front pair tilts", "KDE5215XF-435, 6S"],
            ["Wind-tunnel thrust", "67.3 N @ 5695 rpm, 0 m/s", "48.8 N at 20 m/s inflow"],
            ["RPM limits front / rear", f"{AC['front_rpm_limit']:.0f} / {AC['rear_rpm_limit']:.0f} rpm", "10 % thrust reserve rear"],
            ["Tilt rate, pivot", f"{AC['max_tilt_rate_deg_s']:.0f}°/s, (0.10, 0) m", "front nacelles"],
            ["V-tail: area, arm, dihedral", f"{AC['tail_area']:.1f} m², {AC['tail_arm']:.3f} m, {AC['tail_dihedral_deg']:.1f}°", "±23° travel (±22° used)"],
            ["Static margin (cruise)", "12 % MAC", "with wake & rotor drag"]]
    d.table(s, LEFT, 1.05, 7.3, rows, col_w=[2.5, 2.6, 2.2], size=12, row_h=0.36)
    d.image(s, sch["planform"], 8.05, 1.0, 4.8, 3.75, alt="Top-view planform")
    d.caption(s, 8.05, 4.78, 4.8, "Top view from the configuration file: front rotors tilt, rear rotors fixed; "
                                  "shaded: wing area in the rotor slipstream.", h=0.5)
    d.callout(s, LEFT, 5.62, 7.3, 1.2, "the rotors sit only ±0.15 m ahead of and behind the CG, so hover "
                                       "pitch needs large front/rear thrust differences; the V-tail arm is 0.59 m, "
                                       "four times longer.", size=13, label="Control-relevant geometry: ")
    d.callout(s, 8.05, 5.4, 4.8, 1.4, "the thrust table implies a figure of merit ≈ 3.4 (impossible), so all "
                                       "thrust-limited edges are provisional until the propeller data is confirmed.",
              size=12.5, label="Data caveat: ")

    # ======================================================================= 5 EoM
    s = d.slide("Equations of Motion: Longitudinal 3-DOF Model", """
The model is longitudinal: the aircraft moves in the vertical plane only, with forward position, height and pitch
as the three degrees of freedom. This is the right model for transition because transition is a symmetric
manoeuvre; roll and yaw stay zero by symmetry, which is also why the later body-rate plots show pitch rate only.
The state has ten entries: position, height, the two velocity components, pitch angle and pitch rate, plus the
actuator states: front and rear rotor speeds, the V-tail deflection and the rotor tilt, because these have
first-order dynamics.
Newton's law gives the translational equations in earth axes; Euler's gives the pitch equation with the pitch
inertia Iyy.
F_x and F_up are the forward and upward resultant forces. The front thrust acts along the tilted rotor axis
(angle delta minus theta from vertical), the rear thrust along the body z-axis, and X, Z are the body-axis
aerodynamic forces (wing, tail, fuselage, rotor in-plane forces), with Z positive down.
The aerodynamic forces depend on the air-relative velocity: velocity minus wind, resolved into body axes u and w,
which give the angle of attack alpha.""")
    d.flow(s, LEFT, 1.0, 7.4, 5.9, [
        ("h", "State (10 states: rigid body + actuator states)"),
        ("eq", r"\mathbf{x} = [\,x_N,\ h,\ V_x,\ V_z,\ \theta,\ q,\ \omega_f,\ \omega_r,\ \delta_t,\ \delta\,]^{\mathsf{T}}", 17),
        ("h", "Rigid-body dynamics (earth axes, h up)"),
        ("eq", [r"\dot x_N = V_x,\qquad \dot h = V_z,\qquad \dot\theta = q",
                r"m\,\dot V_x = F_x,\qquad m\,\dot V_z = F_{up} - m g,\qquad I_{yy}\,\dot q = M"], 17),
        ("h", "Resultant forces (front thrust along the tilted axis)"),
        ("eq", [r"F_x = T_f \sin(\delta-\theta) - T_r\sin\theta + X\cos\theta + Z\sin\theta",
                r"F_{up} = T_f \cos(\delta-\theta) + T_r\cos\theta + X\sin\theta - Z\cos\theta"], 17),
        ("h", "Air-relative velocity and angle of attack"),
        ("eq", [r"(V_x, V_z) \leftarrow (V_x, V_z) - (V_{x,w}, V_{z,w})",
                r"u = V_x\cos\theta + V_z\sin\theta,\quad w = V_x\sin\theta - V_z\cos\theta,\quad \alpha = \mathrm{atan2}(w, u)"], 16),
    ])
    d.image(s, sch["forces"], 8.1, 1.0, 4.75, 3.6, alt="Force diagram")
    d.text(s, 8.1, 4.7, 4.75, 2.2, [
        {"text": "δ: front-rotor tilt from vertical (0 hover, 90° cruise); elevation e = 90° − δ", "bullet": True},
        {"text": "X, Z: body-axis aerodynamic forces (Z down): wing, tail, fuselage, rotor H-forces", "bullet": True},
        {"text": "M: sum of rotor, wing and tail moments about the CG", "bullet": True},
        {"text": "Integration: RK4, Δt = 0.01 s", "bullet": True},
    ], size=12.5, space_after=3)

    # ======================================================================= 6 propulsion
    tm = DATA["thrust_map"]
    wt = AC["wind_tunnel"]
    s = d.slide("Propulsion Model: Thrust from Wind-Tunnel Data", """
Rotor thrust comes from the wind-tunnel table measured at the reference speed of 5695 rpm: 67.3 N at zero inflow
falling to 48.8 N at 20 m/s inflow.
To use it at other rotor speeds, the model applies advance-ratio similarity: at the same ratio of inflow to blade
speed, thrust scales with rotor speed squared. So the thrust at speed omega and inflow V is the table value read at
the equivalent inflow V times omega_ref over omega, scaled by (omega/omega_ref)^2.
The inflow is the air velocity component along each rotor axis. For the front rotors it depends on the tilt
minus pitch; for the rear rotors on pitch only.
When the front rotors tilt, their moment arm about the CG changes, because they rotate about a pivot; x_f(delta)
gives the arm.
The chart shows the resulting thrust at 100, 85 and 70 percent of reference speed against axial inflow. Beyond
20 m/s the table is extrapolated with its last slope; 27 of the 37 upper-boundary points of the corridor rely on that
extrapolation, which is another reason to confirm the propeller data.""")
    d.flow(s, LEFT, 1.0, 6.4, 5.2, [
        ("h", "Advance-ratio similarity (table measured at ω_ref = 5695 rpm)"),
        ("eq", [r"T(\omega, V_{ax}) = \left(\frac{\omega}{\omega_{ref}}\right)^{2} T_{wt}\!\left(V_{ax}\,\frac{\omega_{ref}}{\omega}\right),\qquad T_{pair} = 2\,T"], 16),
        ("h", "Axial inflow (air-relative, along each rotor axis)"),
        ("eq", [r"V_{ax,f} = V_x \sin(\delta-\theta) + V_z\cos(\delta-\theta)",
                r"V_{ax,r} = -V_x\sin\theta + V_z\cos\theta"], 16),
        ("h", "Front-rotor moment arm (rotation about the pivot)"),
        ("eq", r"x_f(\delta) = \bar x_f - x_p + x_p\cos\delta + z_p\sin\delta,\qquad (x_p, z_p) = (0.10,\ 0)\ \mathrm{m}", 16),
        ("b", [
            {"text": "Thrust is **quadratic in rotor speed** at fixed advance ratio: rotors are fast, strong actuators (τ = 0.05 s)", "bullet": True},
            {"text": "Forward speed **erodes thrust**: −27 % at 20 m/s inflow at reference speed", "bullet": True},
            {"text": "Hover check: max thrust 255.7 N vs weight 140.1 N (T/W = 1.83)", "bullet": True},
        ], 13.5),
    ])
    d.xy_chart(s, 7.2, 1.0, 5.65, 4.95, [
        {"name": "100 % ω_ref", "x": tm["inflow"], "y": tm["1"], "color": S_BLUE},
        {"name": "85 %", "x": tm["inflow"], "y": tm["0.85"], "color": S_ORANGE},
        {"name": "70 %", "x": tm["inflow"], "y": tm["0.7"], "color": S_TEAL},
        {"name": "Wind-tunnel data", "x": [p[0] for p in wt], "y": [p[1] for p in wt], "color": TEXT, "markers_only": True},
    ], title="Thrust per rotor vs axial inflow", x_title="Axial inflow (m/s)", y_title="Thrust per rotor (N)",
        x_range=(0, 25), y_range=(0, 70), x_major=5, y_major=10)
    d.caption(s, 7.2, 5.98, 5.65, "Above 20 m/s inflow the table is extrapolated with its last slope.")
    d.callout(s, LEFT, 6.3, CONTENT_W, 0.55, "rotor speed is the fast control input in hover, but its authority "
                                             "falls as inflow rises through the transition.", size=13.5)

    # ======================================================================= 7 rotor in-plane & induced velocity
    s = d.slide("Rotor In-Plane Force and Induced Velocity", """
Two rotor effects matter once the aircraft moves: the in-plane H-force and the induced velocity.
H-force: a rotor moving edgewise through the air produces a force in the disk plane opposing that motion. From
blade-element theory (Johnson, Helicopter Theory, chapter 5), averaged over a revolution: the first term is blade
lift tilted back by the inflow, the second is blade profile drag. U_P is the flow through the disk, theta-bar the
radial mean blade pitch from the propeller geometric pitch, r0 the root cut-out. The edgewise speed is capped at the
tip speed (advance ratio one) because the theory assumes the blade speed dominates. In the front rotors at partial
tilt this is the propeller normal force; it also makes a pitch moment.
Induced velocity: Glauert's momentum relation, valid for combined axial and edgewise flow. It drives the slipstream
that washes over the wing and gives the hover download.
Adding the rotor edgewise drag and the tail in the wing wake to the model lowered the usable top speed at 90 degrees
from 30.0 to 26.9 m/s and the static margin from 18 to 12 percent MAC: these effects are not small.""")
    d.flow(s, LEFT, 1.0, 7.6, 5.2, [
        ("h", "In-plane (H) force, blade-element theory, uniform inflow"),
        ("eq", [r"H = \frac{1}{4}\,\rho\,\sigma A\, V_{edge}\left[\,a\,\bar\theta\, U_P + c_{d0}\,(1 - r_0^{2})\,\Omega R\,\right],\qquad V_{edge} \leq \Omega R",
                r"U_P = \max(V_{ax} + v_i,\ 0),\qquad \bar\theta = \mathrm{mean}_{\,r_0 \leq r \leq 1}\ \arctan\frac{p}{2\pi r R}"], 16),
        ("h", "Induced velocity (Glauert, axial + edgewise flow)"),
        ("eq", r"v_i\,\sqrt{V_{edge}^{2} + (V_{ax} + v_i)^{2}} = \frac{T}{2\rho A}", 17),
        ("b", [
            {"text": "H opposes edgewise motion; capped at **advance ratio 1** and zero for a stopped rotor", "bullet": True},
            {"text": "On tilted front rotors H is the **propeller normal force**: it adds drag and a pitch moment", "bullet": True},
            {"text": "v_i sets the **slipstream** over the wing (next slide) and the hover download (−24 % of weight)", "bullet": True},
        ], 13.5),
    ])
    d.table(s, 8.4, 1.05, 4.45, [["Rotor parameter", "Value"],
                                 ["Diameter D", f"{AC['prop_D']:.3f} m"],
                                 ["Solidity σ", f"{AC['prop_solidity']:.2f} (assumed)"],
                                 ["Blade lift slope a", "5.7 /rad"],
                                 ["Profile drag c_d0", f"{AC['prop_cd0']:.3f} (assumed)"],
                                 ["Root cut-out r_0", "0.2 R"],
                                 ["Geometric pitch p", "0.1778 m (7 in)"],
                                 ["Mean blade pitch θ̄", f"{AC['prop_mean_pitch_deg']:.2f}°"]],
            col_w=[2.4, 2.0], size=12.5, row_h=0.37)
    d.callout(s, 8.4, 4.25, 4.45, 1.75, "adding rotor edgewise drag and the wing wake on the tail cut the usable "
                                         "top speed at 90° from 30.0 to 26.9 m/s and the static margin from 18 % to "
                                         "12 % MAC.", size=13, label="Effect on the corridor: ")
    d.callout(s, LEFT, 6.3, CONTENT_W, 0.55, "rotor aerodynamics in edgewise flow shape both the corridor edge and "
                                             "the pitch moments the controller must balance.", size=13.5)

    # ======================================================================= 8 wing + slipstream
    pol = DATA["polar"]
    s = d.slide("Wing Aerodynamics: Post-Stall Polar and Slipstream", """
The wing must be modelled from hover to cruise, so the angle of attack covers the full range up to 90 degrees.
Below stall (15 degrees) lift is linear; above stall it decays as cos-squared, and drag rises towards the flat-plate
value C_D90 = 1.2 at 90 degrees. At very low speed a smooth blend factor fades the wing loads in between 0.5 and
2.5 m/s so the model has no singularity in hover.
The slipstream model splits the wing into three parts: clean (61.9 percent of the area), washed by the front rotors
(7.15 percent) and washed by the rear rotors (30.97 percent). Each washed part sees the local flow: the free stream
plus the induced velocity along the rotor axis. Lift and drag act along that local flow, so in hover the rear
slipstream pushes down on the wing: the hover download.
The chart shows CL and CD versus angle of attack. The key control point: past 15 degrees the lift stops growing,
so pitching up no longer adds lift. This is why the controller limits the angle of attack and why the corridor
keeps a 3-degree stall margin.""")
    d.flow(s, LEFT, 1.0, 6.9, 5.2, [
        ("h", "Lift and drag: linear below stall, post-stall decay"),
        ("eq", [r"C_L = C_{L0} + a\,\alpha\ \ (|\alpha| < \alpha_s),\qquad C_L = C_{L,s}\cos^{2}(\alpha - \alpha_s)\ \ (|\alpha| \geq \alpha_s)",
                r"C_D = C_{D0} + \frac{C_L^{2}}{\pi e A\!R} + C_{D90}\left(\sin^{2}\alpha - \sin^{2}\alpha_s\right)_{|\alpha| \geq \alpha_s}",
                r"k_{low} = b^{2}(3 - 2b),\qquad b = \mathrm{clip}\left(\frac{V - 0.5}{2.5 - 0.5},\ 0,\ 1\right)"], 15),
        ("h", "Slipstream: three wing parts see different local flow"),
        ("eq", [r"S = S_{clean} + S_f + S_r,\qquad S_f/S = 7.15\,\%,\quad S_r/S = 30.97\,\%",
                r"(u_f, w_f) = (u + v_{i,f}\sin\delta,\ w - v_{i,f}\cos\delta),\qquad (u_r, w_r) = (u,\ w - v_{i,r})"], 15),
        ("b", [
            {"text": "Each part: q̄ = ½ρ(u² + w²) and α = atan2(w, u) of its **local** flow; L and D along that flow", "bullet": True},
            {"text": "Hover: rear slipstream on 31 % of the wing gives a **download of 24 % of the weight**", "bullet": True},
            {"text": "C_L0 = 0.1, a = 4.0 /rad, α_s = 15°, C_D0 = 0.02, e = 0.8, AR = 5, C_D90 = 1.2 (assumed)", "bullet": True},
        ], 13),
    ])
    d.xy_chart(s, 7.6, 1.0, 5.25, 5.0, [
        {"name": "C_L", "x": pol["alpha_deg"], "y": pol["CL"], "color": S_BLUE},
        {"name": "C_D", "x": pol["alpha_deg"], "y": pol["CD"], "color": S_ORANGE},
    ], title="Wing polar, −20° to 90°", x_title="Angle of attack α (deg)", y_title="Coefficient",
        x_range=(-20, 90), y_range=(-1.25, 1.5), x_major=10, y_major=0.25)
    d.caption(s, 7.6, 6.02, 5.25, "Stall at 15°: C_L peaks at 1.15, then decays; C_D → 1.2 at 90°.")
    d.callout(s, LEFT, 6.3, 7.0, 0.55, "above 15° pitching up no longer adds lift: the controller must limit α.", size=13.5)

    # ======================================================================= 9 tail, fuselage, moment
    s = d.slide("V-Tail, Downwash, Fuselage and Pitch Moment", """
The V-tail is the only pitch effector in cruise, so its model matters most for control.
The wing turns the flow down at the tail: the downwash angle epsilon, from lifting-line theory, using the total
wing lift including slipstream lift. At very low speed this ratio would blow up, so it is soft-limited near
20 degrees.
The tail angle of attack is the local flow angle including the pitch-rate term (q times the tail arm, which gives
pitch damping) minus the downwash. The ruddervators deflect symmetrically for pitch; for a V-tail the effective
deflection is delta_t cos Gamma. The lift coefficient is limited to plus/minus 1.5 to represent tail stall.
The tail sits in the wing and fuselage wake, so it sees 90 percent of the free-stream dynamic pressure.
Fuselage drag is a small streamlined-body drag area of 0.003 m^2.
The total pitch moment is the sum of the rotor, wing and tail moments. The wing contributes its zero-lift moment
and the moment of its normal force about the CG.
The tail pitch damping is about -1.5 N m per rad/s at 25 m/s; this damping, and its absence in hover, is a large
part of why the hover end is open-loop unstable.""")
    d.flow(s, LEFT, 1.0, 7.4, 5.2, [
        ("h", "Downwash and tail angle of attack"),
        ("eq", [r"\varepsilon_{raw} = k_\varepsilon\,\frac{4L}{\rho V^{2}\pi b^{2}},\qquad "
                r"\varepsilon = \frac{\varepsilon_{raw}}{\left[1 + (\varepsilon_{raw}/20^\circ)^{4}\right]^{1/4}}",
                r"\alpha_t = \mathrm{atan2}(w + q\,l_t,\ u) - \varepsilon"], 15.5),
        ("h", "Tail loads (symmetric ruddervator deflection δ_t, dihedral Γ)"),
        ("eq", [r"C_{Lt} = \mathrm{clip}\left(a_t(\alpha_t + \delta_t\cos\Gamma),\ \pm 1.5\right),\qquad "
                r"C_{Dt} = C_{D0t} + \frac{C_{Lt}^{2}}{\pi e_t A\!R_t}",
                r"\bar q_t = \eta\,\frac{1}{2}\rho V^{2},\qquad L_t = \bar q_t S_t C_{Lt}\cos\Gamma,\qquad M_t = l_t Z_t"], 15.5),
        ("h", "Fuselage drag, wing moment and total pitch moment"),
        ("eq", [r"D_{fus} = \frac{1}{2}\rho V^{2}\,(C_D A)_{fus},\qquad M_w = \bar q S \bar c\, C_{m0} - x_{ac} Z_w",
                r"M = M_{front} + M_{rear} + M_w + M_t"], 15.5),
    ])
    d.table(s, 8.3, 1.05, 4.55, [["V-tail / fuselage", "Value"],
                                 ["Area S_t, AR_t", "0.1 m², 4"],
                                 ["Arm l_t", f"{AC['tail_arm']:.3f} m"],
                                 ["Dihedral Γ", f"{AC['tail_dihedral_deg']:.1f}°"],
                                 ["Lift slope a_t", "3.5 /rad"],
                                 ["Pressure ratio η", "0.9"],
                                 ["Downwash factor k_ε", "1.0"],
                                 ["Travel (usable)", "±23° (±22°)"],
                                 ["Fuselage (C_D A)", "0.003 m²"],
                                 ["Wing C_m0", "−0.05"]],
            col_w=[2.5, 2.0], size=12.5, row_h=0.36)
    d.callout(s, 8.3, 4.85, 4.55, 1.3, "the q·l_t term gives tail pitch damping (≈ −1.5 N·m per rad/s at 25 m/s); "
                                        "in hover there is none.", size=13, label="Control link: ")
    d.callout(s, LEFT, 6.3, CONTENT_W, 0.55, "the V-tail is the only pitch effector in cruise; downwash and tail "
                                             "stall set how much nose-up authority it has.", size=13.5)

    # ======================================================================= 10 electrical
    s = d.slide("Electrical Limits Set the Rotor Speed Ceiling", """
Rotor speed limits are not just a motor rating: they come from the electrical chain. For a requested rotor speed,
the propeller torque gives the motor current through the torque constant; the motor voltage follows from back-EMF
plus resistive drop. The battery power is the sum of the motor powers divided by ESC efficiency, and the battery
current follows from the battery's internal resistance: the quadratic solution shown.
The highest equal rotor speed that the battery can supply sets the electrical ceiling. The study keeps 10 percent
headroom below it on the front rotors, which leaves about 19 percent thrust reserve for control (thrust goes with
speed squared). The rear limit keeps a further 10 percent thrust reserve.
Result: front limit 5695 rpm, rear 5402 rpm, total hover thrust capability 255.7 N against a weight of 140.1 N.
Caveat: with the inconsistent propeller torque data, these currents are not yet reliable; the limits will move
when the propeller is confirmed.""")
    d.flow(s, LEFT, 1.0, 7.0, 5.2, [
        ("h", "Motor and battery model (per rotor, then summed)"),
        ("eq", [r"Q = k_Q\,\omega^{2},\qquad I = \frac{Q}{K_t} + I_0,\qquad K_t = \frac{60}{2\pi K_v}",
                r"V_m = \frac{\mathrm{rpm}}{K_v} + I R_m,\qquad P_b = \frac{\sum V_m I}{\eta_{ESC}}",
                r"I_b = \frac{V_b - \sqrt{V_b^{2} - 4 R_b P_b}}{2 R_b}"], 16),
        ("h", "Limits used by trim and control"),
        ("eq", [r"\omega_{f,max} = 0.9\,\omega_{elec},\qquad \omega_{r,max} = \omega_{f,max}\sqrt{1 - 0.1}",
                r"\left(\omega_{f,max}/\omega_{elec}\right)^{2} = 0.81\ \Rightarrow\ \approx 19\,\%\ \mathrm{thrust\ reserve}"], 16),
    ])
    d.table(s, 7.9, 1.05, 4.95, [["Quantity", "Value"],
                                 ["Motor K_v", "435 rpm/V"],
                                 ["Prop torque k_Q", "1.43×10⁻⁶ N·m·s²"],
                                 ["R_m, I_0", "0.031 Ω, 1.4 A"],
                                 ["Battery", "6S, R_b = 0.042 Ω"],
                                 ["ESC efficiency", "0.90"],
                                 ["!!Front RPM limit!!", "!!5695 rpm!!"],
                                 ["!!Rear RPM limit!!", "!!5402 rpm!!"],
                                 ["Hover thrust / weight", "255.7 / 140.1 N"]],
            col_w=[2.6, 2.3], size=12.5, row_h=0.37)
    d.callout(s, 7.9, 4.6, 4.95, 1.4, "torque data are inconsistent with the thrust table, so currents and RPM "
                                       "limits are provisional.", size=13, label="Caveat: ")
    d.callout(s, LEFT, 6.3, CONTENT_W, 0.55, "every rotor command is clipped to these limits; the 10 % headroom is "
                                             "the control reserve the controller lives on.", size=13.5)

    # ======================================================================= 11 actuators & simulation loop
    s = d.slide("Actuators and the Closed-Loop Simulation", """
Each actuator is a first-order lag: motors 50 ms, V-tail servo 30 ms with a 400 deg/s rate limit, tilt 100 ms with
a 20 deg/s rate limit. These values are assumptions to be replaced by bench data; the tilt rate limit is the one
that shapes the transition, because the guidance must never ask for faster tilting.
The simulation loop: guidance produces the reference speed, height and tilt; the controller computes rotor speed and
tail commands; the actuators lag them; the aircraft model integrates with RK4 at 10 ms; wind (gusts or Dryden
turbulence) enters as air-relative velocity. Sensors are ideal and without delay in this study, which is a
limitation noted at the end.
A monitor scores each run against the pass criteria: pitch within 25 degrees, height error within 3 m, no stall
longer than 0.5 s above 7.9 m/s, and declares lost control at 60 degrees pitch or 20 m height error, at which point
the run is stopped.""")
    d.table(s, LEFT, 1.05, 5.1, [["Actuator", "Model", "Limit"],
                                 ["Rotor speed ω_f, ω_r", "lag τ = 0.05 s", "RPM limits"],
                                 ["V-tail δ_t", "lag τ = 0.03 s", "±400°/s, ±22°"],
                                 ["Rotor tilt δ", "lag τ = 0.10 s", "±20°/s (0.35 rad/s)"]],
            col_w=[1.9, 1.6, 1.6], size=12.5, row_h=0.4)
    d.eq(s, r"\dot u_i = \mathrm{sat}_{\dot u}\!\left(\frac{u_{i,cmd} - u_i}{\tau_i}\right)", LEFT + 0.2, 2.85, size=17)
    d.text(s, LEFT, 3.7, 5.1, 2.4, [
        {"text": "Integration: **RK4, Δt = 0.01 s**", "bullet": True},
        {"text": "Sensors: ideal, no delay (limitation)", "bullet": True},
        {"text": "Wind enters as air-relative velocity: **1−cos gusts** or **Dryden turbulence**", "bullet": True},
        {"text": "Run stopped and counted as **lost control** at |θ| > 60° or height error > 20 m", "bullet": True},
    ], size=13.5)
    # loop diagram
    x0, y0 = 6.0, 1.15
    d.box(s, x0, y0, 2.0, 0.9, "Guidance\nV_ref, h_ref, δ_ref", size=12.5)
    d.box(s, x0 + 2.45, y0, 2.0, 0.9, "Controller\nscheduled PID\n+ allocation", fill=LIGHT_GREEN, size=12.5, bold=False)
    d.box(s, x0 + 4.9, y0, 1.95, 0.9, "Actuators\nlags + rate limits", size=12.5)
    d.box(s, x0 + 4.9, y0 + 1.75, 1.95, 1.05, "Aircraft model\n3-DOF, RK4\nΔt = 0.01 s", fill="E8F0FA", line=BLUE, size=12.5)
    d.box(s, x0 + 2.45, y0 + 1.8, 2.0, 0.95, "Measurements\nV, h, ḣ, θ, q, α, e\n(ideal)", size=12)
    d.box(s, x0 + 4.9, y0 + 3.4, 1.95, 0.75, "Wind: gusts /\nDryden", fill=LIGHT_GREY, line=GREY, size=12)
    d.box(s, x0, y0 + 3.4, 2.0, 0.75, "Pass-criteria\nmonitor", fill=LIGHT_GREY, line=GREY, size=12)
    d.arrow(s, x0 + 2.0, y0 + 0.45, x0 + 2.45, y0 + 0.45, color=GREEN, width=2)
    d.arrow(s, x0 + 4.45, y0 + 0.45, x0 + 4.9, y0 + 0.45, color=GREEN, width=2)
    d.text(s, x0 + 4.42, y0 + 0.1, 0.55, 0.3, [{"text": "u_cmd", "align": "c"}], size=10, color=GREY)
    d.arrow(s, x0 + 5.875, y0 + 0.9, x0 + 5.875, y0 + 1.75, color=GREEN, width=2)
    d.arrow(s, x0 + 4.9, y0 + 2.275, x0 + 4.45, y0 + 2.275, color=GREEN, width=2)
    d.arrow(s, x0 + 3.45, y0 + 1.8, x0 + 3.45, y0 + 0.9, color=GREEN, width=2)
    d.arrow(s, x0 + 5.875, y0 + 3.4, x0 + 5.875, y0 + 2.8, color=GREY, width=1.5)
    d.polyline_arrow(s, [(x0 + 3.0, y0 + 2.75), (x0 + 3.0, y0 + 3.05), (x0 + 1.0, y0 + 3.05), (x0 + 1.0, y0 + 3.4)],
                     color=GREY, width=1.5)
    d.arrow(s, x0 + 1.0, y0 + 1.8, x0 + 1.0, y0 + 0.9, color=GREY, width=1.5, dash=True)
    d.text(s, x0 - 0.05, y0 + 1.2, 1.0, 0.55, [{"text": "airspeed,\nelevation", "align": "r"}], size=10, color=GREY)
    d.polyline_arrow(s, [(x0 + 2.45, y0 + 2.275), (x0 + 1.0, y0 + 2.275), (x0 + 1.0, y0 + 1.85)], color=GREY, width=1.5, dash=True)
    d.callout(s, LEFT, 6.3, CONTENT_W, 0.55, "the 20°/s tilt-rate limit is the slowest actuator: the guidance "
                                             "must never ask the controller for faster tilting.", size=13.5)

    # ======================================================================= 12 trim
    s = d.slide("Trim: Steady Flight at Every Speed and Tilt", """
Trim is the foundation of the whole study: both the corridor and the controller's feedforward are built from it.
At each grid point (airspeed V, rotor elevation e), the trim solver finds pitch, front and rear rotor speeds, and
tail deflection such that the aircraft is in steady level flight: zero forward and vertical acceleration and zero
pitch acceleration. The residuals are normalised: accelerations by g, moment by weight times mean chord.
There are three equations and four unknowns, so steady flight is a one-parameter family of solutions: for example,
more tail down-load can be traded against more rear rotor thrust. To pick a single, smooth branch, a small extra
residual pulls the tail deflection towards neutral, so that the rotors carry the trim moment and the tail keeps its
travel for control. A second polish step removes that extra term so the final trim is exact.
A trim is accepted when all residuals are below 0.005, with pitch within 25 degrees and tail within 22 degrees.
Out of 1159 grid points, 752 can be trimmed.""")
    d.flow(s, LEFT, 1.0, 6.8, 5.2, [
        ("h", "Unknowns and residuals (level flight)"),
        ("eq", [r"\mathbf{z} = [\,\theta,\ \omega_f,\ \omega_r,\ \delta_t\,]^{\mathsf{T}}",
                r"\mathbf{r}(\mathbf{z}; V, e) = \left[\ \frac{a_x}{g},\ \ \frac{a_z}{g},\ \ \frac{M}{m g \bar c}\ \right]^{\mathsf{T}},"
                r"\qquad \Vert \mathbf{r} \Vert_\infty \leq 0.005"], 16),
        ("h", "Tail-centred selection of the one-parameter family"),
        ("eq", [r"\min_{\mathbf{z}}\ \Vert \mathbf{r}\Vert^{2} + \left(0.02\,\frac{\delta_t}{\delta_{t,max}}\right)^{2}"
                r"\quad \mathrm{then\ polish:}\ \ \min_{\mathbf{z}}\ \Vert \mathbf{r}\Vert^{2}",
                r"|\theta| \leq 25^\circ,\qquad |\delta_t| \leq 22^\circ,\qquad 0 \leq \omega \leq \omega_{max}"], 16),
        ("b", [
            {"text": "3 equations, 4 unknowns → **one-parameter family** of steady states", "bullet": True},
            {"text": "Choice: **rotors carry the trim moment, V-tail stays near neutral** and keeps its travel for control", "bullet": True},
            {"text": "Result: **752 of 1159** grid points trimmable (1 m/s × 5° grid)", "bullet": True},
            {"text": "Trim outputs become the controller's **feedforward u_trim(V, e)**", "bullet": True},
        ], 13.5),
    ])
    # flowchart
    fx, fw = 7.75, 4.9
    steps = [("Grid point (V, e)", WHITE, GREEN), ("Initial guess from neighbouring trim", WHITE, GREEN),
             ("Least squares with tail-centring term", LIGHT_GREEN, GREEN), ("Polish without the extra term", LIGHT_GREEN, GREEN),
             ("Residual ≤ 0.005 and within bounds?", "FFF6E5", "D9A441")]
    y = 1.05
    for i, (t, fill, line) in enumerate(steps):
        d.box(s, fx, y, fw, 0.6, t, fill=fill, line=line, size=13)
        if i < len(steps) - 1:
            d.arrow(s, fx + fw / 2, y + 0.6, fx + fw / 2, y + 0.82, color=GREEN, width=1.75)
        y += 0.82
    d.arrow(s, fx + 1.2, y - 0.22, fx + 1.2, y + 0.15, color=GREEN, width=1.75)
    d.arrow(s, fx + fw - 1.2, y - 0.22, fx + fw - 1.2, y + 0.15, color=S_RED, width=1.75)
    d.text(s, fx + 1.25, y - 0.2, 0.6, 0.3, "yes", size=11, color=GREEN)
    d.text(s, fx + fw - 1.15, y - 0.2, 0.6, 0.3, "no", size=11, color=S_RED)
    d.box(s, fx, y + 0.15, 2.35, 0.75, "Trimmable → check control margins (next slide)", fill=GREEN, line=GREEN,
          size=12, color=WHITE, bold=True)
    d.box(s, fx + 2.55, y + 0.15, 2.35, 0.75, "Not trimmable: outside the physical corridor", fill="FBE9E9",
          line=S_RED, size=12)
    d.callout(s, LEFT, 6.3, CONTENT_W, 0.55, "trim gives the feedforward the controller starts from; feedback only "
                                             "has to correct the difference.", size=13.5)

    # ======================================================================= 13 margins
    s = d.slide("Control Margins Define the Usable Corridor", """
A trimmable point is not enough for control: the aircraft also needs reserve on every effector to correct
disturbances. A trimmed point is called usable when it keeps all of these margins.
RPM: 10 percent headroom below the rotor-speed limit, about 19 percent thrust reserve.
V-tail: 5 degrees of travel kept in reserve. Pitch: 5 degrees below the 25-degree attitude limit.
Stall: a 3-degree margin below the 15-degree stall, but only above the speed at which the wing could carry a quarter
of the weight at maximum lift, 7.89 m/s; below that, the wing is not needed for lift and its stall is harmless.
Pitch authority: at the trim, the controller must be able to produce 1 N m of pitch moment each way (1 rad/s^2
with Iyy = 1), while changing the vertical force by no more than 10 percent of the weight. This is computed as a
small linear program over the effector increments, using the local effectiveness.
Out of 752 trimmable points, 566 are usable. Usable is the corridor the controller is asked to fly.""")
    d.table(s, LEFT, 1.05, 6.7, [["Margin", "Requirement", "Why it matters for control"],
                                 ["Rotor speed", "10 % below limit (≈ 19 % thrust)", "room for thrust corrections"],
                                 ["V-tail travel", "5° reserve of ±22°", "room for pitch corrections"],
                                 ["Pitch attitude", "5° below 25°", "room for force-by-pitch"],
                                 ["Wing stall", "α ≤ 12° (3° margin) for V ≥ 7.89 m/s", "lift must keep rising"],
                                 ["Pitch authority", "±1 N·m with |ΔF_z| ≤ 0.1 W", "≥ 1 rad/s² each way"]],
            col_w=[1.4, 3.0, 2.3], size=12.5, row_h=0.42)
    d.text(s, LEFT, 3.75, 6.7, 0.35, "!!Stall-check speed and pitch-authority test!!", size=14)
    d.eq(s, [r"V_{sc} = \sqrt{\frac{2\cdot 0.25\,W}{\rho S C_{L,max}}} = 7.89\ \mathrm{m/s}",
             r"\max_{\Delta u}\ \pm\Delta M\quad \mathrm{s.t.}\quad |\Delta F_z| \leq 0.1\,W,\ \ u_{trim} + \Delta u \in \mathcal{U}",
             r"\mathrm{usable} \Leftrightarrow \Delta M_{\pm} \geq I_{yy}\cdot 1\ \mathrm{rad/s^{2}} = 1\ \mathrm{N\,m}"],
         LEFT + 0.1, 4.15, size=15.5, max_w=6.7)
    d.stat(s, 7.6, 1.15, 2.5, "1159", "grid points\n(0–60 m/s × 0–90°)")
    d.stat(s, 10.25, 1.15, 2.5, "752", "trimmable\n(physical corridor)", color=BLUE)
    d.stat(s, 7.6, 2.75, 2.5, "566", "usable\n(all margins kept)", color=DARK_GREEN)
    d.stat(s, 10.25, 2.75, 2.5, "71.7°", "rotor elevation where the\nusable gap closes (11.4 m/s)", color=S_ORANGE)
    d.text(s, 7.6, 4.3, 5.25, 1.8, [
        {"text": "Usable = **trimmable and every margin kept**: the corridor the controller is asked to fly",
         "bullet": True},
        {"text": "The binding margin at the gap closure is the **stall margin**", "bullet": True},
    ], size=13.5)
    d.callout(s, LEFT, 6.3, CONTENT_W, 0.55, "the corridor is defined by controllability, not only by force "
                                             "balance: margins are the controller's working room.", size=13.5)

    # ======================================================================= 14 static corridor
    s = d.slide("Result: The Static Transition Corridor", """
This is the main result of the static analysis: the static transition corridor in airspeed versus front-rotor
elevation (90 degrees is hover, 0 is cruise).
The blue line is the physical trim limit; the orange line is the usable limit with control margins. Markers on the
edges show which limit is active: motor RPM, V-tail travel, nose-up authority, pitch attitude, or wing stall margin.
Reading it: at 90 degrees the aircraft can hover and fly up to 26.9 m/s with margins. With the rotors forward
(0 degrees) the wing must fly, so the usable band starts at 19.3 m/s and goes to 41.3 m/s.
There is a low-speed pocket at 60-70 degrees: rotors partly tilted at very low speed can still be usable, nose-up.
The gap between the hover region and the wing-borne region closes at 71.7 degrees and 11.4 m/s, limited by stall
margin. Any transition must pass through the connected region above that point, which is why the transition path
keeps the rotors high (around 70-75 degrees) until the wing has enough speed.""")
    d.image(s, fig("static_corridor.png"), LEFT, 1.0, 7.75, 4.95, align="l", alt="Static transition corridor")
    d.table(s, 8.45, 1.05, 4.4, [["Elevation e", "Usable (m/s)", "Trimmable (m/s)"],
                                 ["90° (hover)", "0 – 26.9", "0 – 33.3"],
                                 ["75°", "0 – 41.2", "0 – 46.9"],
                                 ["60°", "0 – 7.9, 15.2 – 45.1", "0 – 50.3"],
                                 ["45°", "16.5 – 44.6", "11.1 – 49.8"],
                                 ["30°", "17.1 – 43.2", "12.9 – 48.1"],
                                 ["0° (cruise)", "19.3 – 41.3", "16.0 – 46.1"]],
            col_w=[1.3, 1.65, 1.45], size=12, row_h=0.38)
    d.text(s, 8.45, 3.85, 4.4, 2.2, [
        {"text": "Usable gap closes at **71.7°, 11.4 m/s** (stall margin)", "bullet": True},
        {"text": "Low-speed pocket at 60–70°: nose-up, rotor-borne", "bullet": True},
        {"text": "Wing-borne flight usable from **19.3 m/s**", "bullet": True},
        {"text": "Upper edge set by **thrust** (provisional data)", "bullet": True},
    ], size=13.5)
    d.callout(s, LEFT, 6.12, CONTENT_W, 0.72, "a safe transition must keep the rotors high (≈ 70–75°) until the "
                                              "wing has ~15 m/s, then tilt down inside the band.", size=14)

    # ======================================================================= 15 trim maps
    s = d.slide("Trim Schedule: What the Controller Is Fed", """
These maps are the trim schedule over the corridor, the feedforward tables the controller looks up in flight.
Top row: trim pitch attitude, front rotor speed, rear rotor speed and V-tail deflection. Bottom row: battery current,
wing vertical force as a share of weight, and nose-up and nose-down pitch authority.
Key trends for control: the rear rotors spin down and stop as the wing takes over; the front rotor speed falls as
the wing unloads them; the V-tail stays near neutral through most of the corridor by design (tail-centred trim) and
only goes to about -13 degrees in cruise, where it carries the trim moment because the rear rotors are stopped.
The wing share goes from negative in hover (download) to more than 100 percent in cruise.
The pitch-authority maps show where control is weakest: the dashed line is the 1 N m requirement.
After the cross-check the schedule follows a single smooth trim branch; earlier spikes in 5 rear-RPM and 6 tail
cells were removed.""")
    d.image(s, fig("trim_maps.png"), LEFT, 1.0, CONTENT_W, 4.4, alt="Trim schedule maps")
    d.text(s, LEFT, 5.45, 6.1, 0.85, [
        {"text": "**Rear rotors** spin down and stop as the wing takes over; **front RPM** falls as the wing unloads them",
         "bullet": True}], size=13)
    d.text(s, 6.75, 5.45, 6.1, 0.85, [
        {"text": "**V-tail** near neutral by design; only in cruise (≈ −13°) does it carry the trim moment",
         "bullet": True}], size=13)
    d.callout(s, LEFT, 6.3, CONTENT_W, 0.55, "one smooth trim branch: earlier spikes in 5 rear-RPM and 6 V-tail "
                                             "cells were removed in the cross-check.", size=13.5)

    # ======================================================================= 16 acceleration capability
    s = d.slide("Acceleration Capability: Corridor While Speeding Up", """
The static corridor holds constant speed, but a transition accelerates or decelerates. Case 6 asks: at each cell,
how hard can the aircraft speed up or slow down while keeping all margins?
Method: quasi-steady trim with a prescribed along-path acceleration in the force residual, then march and bisect
in acceleration to find the largest and smallest usable values a_max and a_min per cell.
The map shows three kinds of cells. Grey: constant speed is possible (283 cells, exactly the static usable corridor
on this grid). Red: cells usable only while speeding up (62), below the lower edge at 35-70 degrees: forward thrust
helps there. Blue: cells usable only while slowing down (183), past the upper edge.
The largest usable acceleration is 6.0 m/s^2 at 0 m/s and 55 degrees, the largest deceleration -4.6 m/s^2.
For control this has two consequences: the guidance acceleration must stay within half of a_max (we use that
factor of 0.5) and the back transition must stay away from the lower edge, where there is almost no deceleration
capability.""")
    d.image(s, fig("acceleration/dynamic_corridor.png"), LEFT, 1.0, 6.9, 4.65, align="l", alt="Dynamic corridor by acceleration")
    d.text(s, 7.55, 1.0, 5.3, 0.35, "!!Quasi-steady trim with prescribed acceleration!!", size=14)
    d.eq(s, [r"\mathbf{r}_a = \left[\ \frac{a_x - a}{g},\ \ \frac{a_z}{g},\ \ \frac{M}{m g\bar c}\ \right]^{\mathsf{T}} = 0",
             r"a_{max}(V,e),\ a_{min}(V,e):\ \mathrm{march\ +\ bisect\ on}\ a"], 7.65, 1.42, size=15.5, max_w=5.2)
    d.stat(s, 7.55, 2.75, 1.7, "283", "constant speed\n(= static)", value_size=28, color=GREY)
    d.stat(s, 9.3, 2.75, 1.75, "62", "only while\nspeeding up", value_size=28, color=S_RED)
    d.stat(s, 11.1, 2.75, 1.75, "183", "only while\nslowing down", value_size=28, color=S_BLUE)
    d.text(s, 7.55, 4.05, 5.3, 1.6, [
        {"text": "Largest usable acceleration **+6.0 m/s²** (0 m/s, 55°)", "bullet": True},
        {"text": "Largest deceleration **−4.6 m/s²**", "bullet": True},
        {"text": "Slowing at ≥ 1 m/s² with rotors forward needs ≥ ~21 m/s", "bullet": True},
    ], size=13.5)
    d.callout(s, LEFT, 6.0, CONTENT_W, 0.85, "guidance acceleration is limited to ½ a_max(V, e), and the back "
                                             "transition runs mid-band, away from the lower edge where the aircraft "
                                             "cannot decelerate.", size=14)

    # ======================================================================= 17 controller architecture
    s = d.slide("Controller Architecture: Scheduled PID + Allocation", """
This is the controller. It has two layers.
Outer loops (top row): a speed PI loop and a height PID loop compute the forward and vertical accelerations needed,
a_x and a_z, plus the reference accelerations from guidance as feedforward.
Steady allocation: those acceleration demands are mapped onto all four effectors (pitch, front rotors, rear rotors,
V-tail) through the local control-effectiveness matrix B, with a zero pitch-acceleration demand. The pitch part
becomes an increment on the trim pitch: pitch is used as a force effector, because tilting the aircraft tilts the
thrust in hover and changes the wing angle of attack in forward flight.
Inner pitch loop (bottom row): the pitch command is limited for attitude and angle of attack, then a PID pitch loop
computes the pitch acceleration demand, which a second allocation maps onto the three physical effectors.
The final command is trim plus both increments, clipped to the actuator limits.
Everything that depends on the flight condition, the trim feedforward and B, is scheduled on airspeed and rotor
elevation. The tilt itself is commanded directly by guidance.""")
    y1, y2, bh = 1.15, 3.0, 0.95
    d.box(s, 0.5, y1, 1.75, bh, "Guidance\nV_ref, a_ref,\nh_ref, δ_ref", size=12)
    d.box(s, 2.75, y1, 2.2, bh, "Outer loops\nspeed PI, height PID\n→ a_x, a_z", fill=LIGHT_GREEN, size=12)
    d.box(s, 5.45, y1, 2.35, bh, "Steady allocation\nB⁺·[a_x, a_z, 0]\n→ Δθ, Δω_f, Δω_r, Δδ_t", fill=LIGHT_GREEN, size=12)
    d.box(s, 8.3, y1, 2.35, bh, "Pitch command\nθ_trim + Δθ\nlimits: ±20°, α ≤ 13.5°", fill="FFF6E5", line="D9A441", size=12)
    d.box(s, 8.3, y2, 2.35, bh, "Pitch loop PID\n→ q̇_dem", fill=LIGHT_GREEN, size=12)
    d.box(s, 5.45, y2, 2.35, bh, "Moment allocation\nB⁺·[0, 0, q̇_dem]\n→ Δω_f, Δω_r, Δδ_t", fill=LIGHT_GREEN, size=12)
    d.box(s, 2.75, y2, 2.2, bh, "Sum + clip\nu = u_trim + Δu_s + Δu_m", fill=WHITE, size=12)
    d.box(s, 0.5, y2, 1.75, bh, "Actuators →\naircraft", fill="E8F0FA", line=BLUE, size=12)
    d.box(s, 11.05, 1.9, 1.8, 1.4, "Schedule\nu_trim(V, e)\nB(V, e)\nbilinear in V, e", fill=LIGHT_GREY, line=GREY, size=11.5)
    for xa, xb, yy in ((2.25, 2.75, y1), (4.95, 5.45, y1), (7.8, 8.3, y1)):
        d.arrow(s, xa, yy + bh / 2, xb, yy + bh / 2, color=GREEN, width=2)
    d.arrow(s, 9.475, y1 + bh, 9.475, y2, color=GREEN, width=2)
    for xa, xb in ((8.3, 7.8), (5.45, 4.95), (2.75, 2.25)):
        d.arrow(s, xa, y2 + bh / 2, xb, y2 + bh / 2, color=GREEN, width=2)
    d.polyline_arrow(s, [(6.6, y1 + bh), (6.6, y1 + bh + 0.35), (3.85, y1 + bh + 0.35), (3.85, y2)], color=GREEN, width=1.5)
    d.text(s, 3.9, y1 + bh + 0.08, 2.6, 0.3, "Δω_f, Δω_r, Δδ_t (steady)", size=10.5, color=GREY)
    d.arrow(s, 11.05, 2.6, 10.65, 2.6, color=GREY, width=1.25, dash=True)
    d.text(s, 10.7, 3.36, 1.75, 0.5, "feeds trim + B\nto every block", size=10.5, color=GREY)
    d.polyline_arrow(s, [(1.375, y2 + bh), (1.375, y2 + bh + 0.3), (12.6, y2 + bh + 0.3), (12.6, 3.3)],
                     color=GREY, width=1.25, dash=True)
    d.text(s, 4.2, y2 + bh + 0.32, 6.0, 0.3, [{"text": "measured V, h, ḣ, θ, q, α, e → loops and schedule", "align": "c"}],
           size=10.5, color=GREY)
    d.text(s, LEFT, 4.75, 6.1, 1.5, [
        {"text": "**Two-layer design:** outer loops ask for accelerations; allocation decides which effector delivers them",
         "bullet": True},
        {"text": "**Pitch is a force effector**: tilts thrust in hover, sets α on the wing in forward flight", "bullet": True},
    ], size=13.5)
    d.text(s, 6.75, 4.75, 6.1, 1.5, [
        {"text": "**Gain scheduling** through B(V, e) and u_trim(V, e) only; PID gains are constant", "bullet": True},
        {"text": "Tilt δ is commanded **directly by guidance**; the controller adapts to it", "bullet": True},
    ], size=13.5)
    d.callout(s, LEFT, 6.3, CONTENT_W, 0.55, "the same physics that defines the corridor also tells the controller "
                                             "which effector to use at each flight condition.", size=13.5)

    # ======================================================================= 18 control laws + gains
    g = DATA["gains"]
    s = d.slide("Control Laws and Gains", """
The control laws in full. Outer loops: the forward acceleration demand is the guidance acceleration plus a PI on
speed error; the vertical acceleration demand is the guidance vertical acceleration plus a PID on height.
Pitch command: trim pitch plus the steady-allocation increment, limited to plus/minus 20 degrees (the 25-degree
attitude limit minus the 5-degree reserve), and above 8 m/s also limited so the angle of attack cannot exceed 13.5
degrees: the air-path angle plus 13.5.
Pitch loop: a PID whose output is a pitch acceleration demand, with derivative on the measured pitch rate to avoid
derivative kick.
Gains are constant across the envelope; scheduling happens through the allocation. The pitch loop is designed as a
second-order loop with natural frequency 5 rad/s and damping 0.8 (K_theta = omega^2 = 25, K_q = 2 zeta omega = 8);
the height loop has about 1.3 rad/s and damping 0.95; the speed loop is slow and gentle, consistent with the tilt
rate limit. This frequency separation (pitch about four times faster than height) is what makes the cascade work.""")
    d.flow(s, LEFT, 1.0, 7.3, 5.2, [
        ("h", "Outer loops (acceleration demands)"),
        ("eq", [r"a_x = a_{ref} + K_V e_V + K_{Vi}\int\, e_V\,dt,\qquad e_V = V_{ref} - V",
                r"a_z = \ddot h_{ref} + K_h e_h + K_{hd}\,\dot e_h + K_{hi}\int\, e_h\,dt"], 16),
        ("h", "Pitch command with attitude and angle-of-attack limits"),
        ("eq", [r"\theta_{cmd} = \mathrm{clip}\left(\theta_{trim} + \Delta\theta,\ -20^\circ,\ \theta_{hi}\right)",
                r"\theta_{hi} = \min(20^\circ,\ \gamma_{air} + 13.5^\circ)\ \ \mathrm{for}\ V \geq 8\ \mathrm{m/s}"], 16),
        ("h", "Pitch loop (output: pitch-acceleration demand)"),
        ("eq", [r"\dot q_{dem} = K_\theta(\theta_{cmd} - \theta) - K_q\,q + K_{\theta i}\int\,(\theta_{cmd} - \theta)\,dt",
                r"K_\theta = \omega_n^{2},\quad K_q = 2\zeta\omega_n:\quad \omega_n = 5\ \mathrm{rad/s},\ \ \zeta = 0.8"], 16),
    ])
    d.table(s, 8.05, 1.05, 4.8, [["Loop", "Gain", "Value"],
                                 ["Speed", "K_V, K_Vi", f"{g['speed_p']}, {g['speed_i']}"],
                                 ["Height", "K_h, K_hd, K_hi", f"{g['height_p']}, {g['height_d']}, {g['height_i']}"],
                                 ["Pitch", "K_θ, K_q, K_θi", f"{g['pitch_p']:.0f}, {g['pitch_d']:.0f}, {g['pitch_i']:.0f}"],
                                 ["Pitch limit", "|θ_cmd|", f"{g['pitch_limit_deg']:.0f}°"],
                                 ["AoA protection", "α_max (V ≥ 8 m/s)", f"{g['alpha_limit_deg']}°"]],
            col_w=[1.4, 1.8, 1.6], size=12.5, row_h=0.4)
    d.table(s, 8.05, 3.65, 4.8, [["Loop", "Bandwidth", "Damping"],
                                 ["Pitch (inner)", "5 rad/s", "0.8"],
                                 ["Height", "≈ 1.3 rad/s", "0.95"],
                                 ["Speed", "slow PI", "—"]],
            col_w=[1.6, 1.6, 1.6], size=12.5, row_h=0.38)
    d.callout(s, 8.05, 5.3, 4.8, 0.85, "pitch ≈ 4× faster than height: the cascade's time-scale separation.",
              size=12.5, label="Design rule: ")
    d.callout(s, LEFT, 6.3, CONTENT_W, 0.55, "constant PID gains; all adaptation to the flight condition comes "
                                             "from trim feedforward and the scheduled allocation.", size=13.5)

    # ======================================================================= 19 allocation
    hov, con, cru = (DATA["cells"][k]["B_scaled"] for k in ("hover", "conversion", "cruise"))

    def f2(x):
        return "0" if abs(x) < 0.005 else f"{x:+.2f}".replace("-", "−")
    s = d.slide("Gain Scheduling and Control Allocation", """
The allocation is the heart of the transition controller.
B is the control-effectiveness matrix: how much forward acceleration, vertical acceleration and pitch acceleration
each effector produces per unit change, at the trim. It is computed exactly from the CasADi model Jacobian at every
corridor cell and interpolated bilinearly in airspeed and elevation in flight.
The allocation is a scaled, damped minimum-norm inverse: W scales the effectors to comparable units (10 degrees of
pitch or tail, 100 rad/s of rotor speed), so the inverse spreads the demand over all effectors in proportion to their
effectiveness; the small damping lambda keeps the inverse well behaved when an effector loses authority, such as
the stopped rear rotors in cruise.
The table shows the pitch-acceleration row and the vertical row at three cells. In hover pitch comes from the
front/rear difference (+5.47 and -5.40); the tail does nothing. At conversion all three contribute. In cruise the
rear rotors are zero and the tail gives -9.96. Also: pitching the aircraft by 10 degrees in cruise changes the vertical
acceleration by 15.9 m/s^2 via wing lift. The allocation discovers all of this automatically from B.""")
    d.flow(s, LEFT, 1.0, 6.4, 5.2, [
        ("h", "Local control effectiveness (from the CasADi Jacobian)"),
        ("eq", [r"\mathbf{B}(V, e) = \frac{\partial\,[\,a_x,\ a_z,\ \dot q\,]}{\partial\,[\,\theta,\ \omega_f,\ \omega_r,\ \delta_t\,]}\ \ \mathrm{at\ trim,\ bilinear\ in}\ (V, e)"], 16),
        ("h", "Scaled, damped minimum-norm allocation"),
        ("eq", [r"\Delta\mathbf{u} = \mathbf{W}\,\mathbf{B}_W^{\mathsf{T}}\left(\mathbf{B}_W\mathbf{B}_W^{\mathsf{T}} + \lambda\mathbf{I}\right)^{-1}\mathbf{d},"
                r"\qquad \mathbf{B}_W = \mathbf{B}\mathbf{W}",
                r"\mathbf{W} = \mathrm{diag}(10^\circ,\ 100,\ 100\ \mathrm{rad/s},\ 10^\circ),\qquad \lambda = 10^{-4}\,\mathrm{tr}(\mathbf{G})/n",
                r"\mathbf{d}_{steady} = [\,a_x,\ a_z,\ 0\,],\qquad \mathbf{d}_{moment} = [\,0,\ 0,\ \dot q_{dem}\,]"], 15),
        ("b", [
            {"text": "W puts effectors in **comparable units**, so demand spreads by effectiveness", "bullet": True},
            {"text": "λ keeps the inverse bounded when an effector **loses authority** (stopped rear rotors)", "bullet": True},
        ], 13.5),
    ])
    d.table(s, 7.15, 1.05, 5.7, [["Effect of a step in →", "Pitch 10°", "ω_f 100", "ω_r 100", "δ_t 10°"],
                                 ["!!Hover (0 m/s, 90°)!!", "", "", "", ""],
                                 ["  q̇ (rad/s²)", f2(hov[2][0]), f2(hov[2][1]), f2(hov[2][2]), f2(hov[2][3])],
                                 ["  a_z (m/s²)", f2(hov[1][0]), f2(hov[1][1]), f2(hov[1][2]), f2(hov[1][3])],
                                 ["!!Conversion (12 m/s, 60°)!!", "", "", "", ""],
                                 ["  q̇ (rad/s²)", f2(con[2][0]), f2(con[2][1]), f2(con[2][2]), f2(con[2][3])],
                                 ["  a_z (m/s²)", f2(con[1][0]), f2(con[1][1]), f2(con[1][2]), f2(con[1][3])],
                                 ["!!Cruise (25 m/s, 0°)!!", "", "", "", ""],
                                 ["  q̇ (rad/s²)", f2(cru[2][0]), f2(cru[2][1]), f2(cru[2][2]), f2(cru[2][3])],
                                 ["  a_z (m/s²)", f2(cru[1][0]), f2(cru[1][1]), f2(cru[1][2]), f2(cru[1][3])]],
            col_w=[2.2, 0.9, 0.85, 0.85, 0.9], size=12, row_h=0.37, highlight_rows=(1, 4, 7))
    d.caption(s, 7.15, 4.85, 5.7, "Entries of B scaled by W (ω in rad/s). Wing vertical share: −24 % hover, "
                                  "35 % conversion, 111 % cruise.", h=0.5)
    d.callout(s, 7.15, 5.4, 5.7, 0.8, "pitch authority hands over from rotor differential (hover) to V-tail "
                                       "(cruise); B captures it at every cell.", size=12.5, label="Read-out: ")
    d.callout(s, LEFT, 6.3, CONTENT_W, 0.55, "allocation, not gain tuning, is what lets one set of PID gains fly "
                                             "hover, conversion and cruise.", size=13.5)

    # ======================================================================= 20 protections & anti-windup
    s = d.slide("Protections and Anti-Windup", """
Two protections keep the controller inside the corridor when it is pushed.
Angle-of-attack ladder: the corridor's trim limit is 12 degrees (15 stall minus the 3-degree margin). The pitch
command protection sits at 13.5 degrees, between the trim limit and the stall. It was raised from 12 in the
cross-check: at 12 it coincided with the trim limit, so trims on the corridor edge (which reach 12.9 degrees at
8 m/s and 70 degrees) saturated the protection and froze the integrators. 13.5 leaves room to regulate and still
1.5 degrees to stall. The pass criterion allows short excursions above 15 degrees up to 0.5 s.
Anti-windup is by conditional integration: the outer integrators stop while the pitch command or an actuator is
limited; the pitch integrator stops while an actuator is limited. A saturated stopped rear rotor in cruise does not
count, because it has no authority there.
Integrator clamps were sized from the model errors in the Monte Carlo: an aircraft off the nominal model flying the
nominal schedule has steady errors up to 0.64 m/s^2 along the path, 2.6 vertically and 6.9 rad/s^2 in pitch. The
clamps give 0.75, 3 and 7.5, so the integrators can always cancel them. Before, the pitch integrator could absorb
only about 1 cm of CG error against the ±3 cm sampled.""")
    d.text(s, LEFT, 1.0, 7.3, 0.35, "!!Angle-of-attack ladder (V ≥ 8 m/s)!!", size=14)
    ax0, ax1, ay = 0.8, 7.6, 1.95
    scale = (ax1 - ax0) / 18.0

    def xa(a):
        return ax0 + a * scale
    d.rect(s, xa(0), ay, xa(12) - xa(0), 0.45, "CFE5C6")
    d.rect(s, xa(12), ay, xa(13.5) - xa(12), 0.45, "FFE7B3")
    d.rect(s, xa(13.5), ay, xa(15) - xa(13.5), 0.45, "FFD0B0")
    d.rect(s, xa(15), ay, xa(18) - xa(15), 0.45, "F6B8B8")
    for a in range(0, 19, 3):
        d.text(s, xa(a) - 0.3, ay + 0.48, 0.6, 0.28, [{"text": f"{a}°", "align": "c"}], size=10.5, color=GREY)
    for a, label, col in ((12, "12°: corridor trim limit\n(stall − 3° margin)", DARK_GREEN),
                          (13.5, "13.5°: pitch-command\nprotection", "B07A00"),
                          (15, "15°: stall (pass: ≤ 0.5 s above)", S_RED)):
        d.arrow(s, xa(a), ay - 0.38, xa(a), ay, color=col, width=1.75)
    d.text(s, xa(12) - 2.3, ay - 0.62, 2.25, 0.5, [{"text": "12°: trim limit", "align": "r", "color": DARK_GREEN, "bold": True}], size=11.5)
    d.text(s, xa(13.5) - 0.9, ay - 0.95, 1.8, 0.35, [{"text": "13.5°: protection", "align": "c", "color": "B07A00", "bold": True}], size=11.5)
    d.text(s, xa(15) + 0.05, ay - 0.62, 2.3, 0.5, [{"text": "15°: stall", "align": "l", "color": S_RED, "bold": True}], size=11.5)
    d.text(s, LEFT, 2.85, 7.3, 0.35, "!!Conditional integration and clamps!!", size=14)
    d.eq(s, [r"\dot z_{V,h} = 0\ \ \mathrm{if\ saturated\ or\ pitch\ limited};\qquad \dot z_\theta = 0\ \ \mathrm{if\ saturated}",
             r"|z| \leq (5\ \mathrm{m},\ 5\ \mathrm{m\,s},\ 1.5\ \mathrm{rad\,s})"], LEFT + 0.1, 3.3, size=15.5, max_w=7.2)
    d.text(s, LEFT, 4.35, 7.3, 1.8, [
        {"text": "Protection raised **12° → 13.5°**: at 12° edge trims (12.9° at 8 m/s, 70°) froze the integrators",
         "bullet": True},
        {"text": "A stopped rear rotor in cruise **is not** counted as saturated (no authority there)", "bullet": True},
        {"text": "Pass rule tolerates α > 15° for **≤ 0.5 s** (brief gust excursions)", "bullet": True},
    ], size=13.5)
    d.table(s, 8.15, 1.05, 4.7, [["Integrator", "Clamp", "Authority", "Worst MC need"],
                                 ["Speed", "5 m", "0.75 m/s²", "0.64 m/s²"],
                                 ["Height", "5 m·s", "3 m/s²", "2.6 m/s²"],
                                 ["Pitch", "1.5 rad·s", "7.5 rad/s²", "6.9 rad/s²"]],
            col_w=[1.15, 1.05, 1.25, 1.25], size=12, row_h=0.42)
    d.callout(s, 8.15, 2.95, 4.7, 1.6, "clamps sized from the steady trim errors of the Monte Carlo aircraft "
                                        "(mass/thrust ±10 %, CG ±3 cm). Old pitch clamp absorbed ~1 cm of CG error.",
              size=12.5, label="Sizing: ")
    d.callout(s, LEFT, 6.3, CONTENT_W, 0.55, "protection and anti-windup were tuned against the corridor itself: "
                                             "the controller can always reach the trims it is asked to hold.", size=13.5)

    # ======================================================================= 21 guidance
    fwd = DATA["paths"]["forward"]
    back = DATA["paths"]["back"]
    s = d.slide("Guidance: Transition Path and Speed Profile", """
Guidance decides where in the corridor to fly and how fast to change speed.
The path is a rotor elevation for each airspeed. It is placed a fraction f of the way across the usable band at each
elevation: 0.3 for the forward transition (closer to the low-speed edge, so the wing picks up load early), 0.5 for
the back transition (mid-band, because case 6 showed almost no deceleration capability near the lower edge).
The path is smoothed with a 5-degree Gaussian, kept 10 percent away from the edges, limited in slope, and capped
0.3 m/s below cruise speed.
The speed profile sets the acceleration as the smallest of: the nominal 1 m/s^2, half of the acceleration
capability from case 6, and the acceleration that keeps the required tilt rate at half the tilt actuator's limit.
Jerk is limited to 1 m/s^3. The tilt command is monotonic.
The chart shows the forward and back paths in the corridor: rotors stay near 90 degrees until about 8 m/s, pass
the gap-closure region at about 70-75 degrees, then tilt down as the wing takes over, finishing the tilt at cruise
speed.""")
    d.flow(s, LEFT, 1.0, 6.6, 5.2, [
        ("h", "Path through the usable band"),
        ("eq", [r"V_{path}(e) = V_{low}(e) + f\,\left[V_{high}(e) - V_{low}(e)\right],\qquad f = 0.3\ \mathrm{fwd},\ 0.5\ \mathrm{back}",
                r"\mathrm{Gaussian\ smoothing}\ 5^\circ,\ \ 10\,\%\ \mathrm{edge\ margin},\ \ |de/dV| \leq 40^\circ/(\mathrm{m/s})"], 15),
        ("h", "Speed profile (acceleration and jerk limited)"),
        ("eq", [r"a = \min\left(a_{nom},\ \frac{1}{2}\,a_{max}(V, e),\ \frac{1}{2}\,\frac{\dot e_{max}}{|de/dV|}\right),\qquad a_{nom} = 1\ \mathrm{m/s^{2}}",
                r"|\dot a| \leq 1\ \mathrm{m/s^{3}},\qquad \dot e_{max} = 20^\circ/\mathrm{s},\qquad e_{cmd}\ \mathrm{monotonic}"], 15),
        ("b", [
            {"text": "**Forward (f = 0.3):** nearer the low-speed edge so the wing picks up load early", "bullet": True},
            {"text": "**Back (f = 0.5):** mid-band; near the lower edge the aircraft **cannot decelerate** (case 6)", "bullet": True},
            {"text": "Half the tilt-rate limit is left to the controller's margin", "bullet": True},
        ], 13.5),
    ])
    d.xy_chart(s, 7.35, 1.0, 5.5, 5.15, [
        {"name": "Forward path (f = 0.3)", "x": [r["V"] for r in fwd if r["V"] <= 24.5], "y": [r["e"] for r in fwd if r["V"] <= 24.5], "color": S_BLUE},
        {"name": "Back path (f = 0.5)", "x": [r["V"] for r in back if r["V"] <= 24.5], "y": [r["e"] for r in back if r["V"] <= 24.5], "color": S_ORANGE},
        {"name": "Usable gap closure", "x": [11.4], "y": [71.7], "color": S_RED, "markers_only": True},
    ], title="Path: rotor elevation vs airspeed (25 m/s cruise)", x_title="True airspeed (m/s)",
        y_title="Front-rotor elevation e (deg)", x_range=(0, 25), y_range=(40, 92), x_major=5, y_major=10)
    d.caption(s, 7.35, 6.15, 5.5, "Final tilt to 0° completes at cruise speed (rate-limited).")
    d.callout(s, LEFT, 6.3, 6.6, 0.55, "guidance is shaped by control capability, not by a cost function.", size=13.5)

    # ======================================================================= 22 disturbances
    dry = DATA["dryden"]
    t = np.linspace(0, 6, 361)
    gusts = []
    for T, col in ((1.0, S_BLUE), (2.0, S_ORANGE), (4.0, S_TEAL)):
        w = [(5 / 2) * (1 - math.cos(2 * math.pi * (ti - 1.0) / T)) if 1.0 <= ti <= 1.0 + T else 0.0 for ti in t]
        gusts.append({"name": f"T = {T:g} s", "x": t.tolist(), "y": w, "color": col})
    s = d.slide("Disturbance Models: Discrete Gusts and Turbulence", """
Two disturbance models test the controller.
Discrete 1-cos gusts: the standard certification-style shape. The gust rises smoothly to amplitude A and back over
duration T. We use four directions (headwind, tailwind, up and down) and three durations, 1, 2 and 4 s, which span
the aircraft's pitch and height loop time scales. At each corridor cell the amplitude is found by bisection from 0 to
5 m/s to 0.25 m/s resolution. The aircraft must stay within the pass criteria and recover within 6 s to within 1 m
and 1 m/s.
Continuous turbulence: the Dryden model (MIL-F-8785C / MIL-HDBK-1797 low-altitude form) with the transfer functions
shown, longitudinal u and vertical w components. Intensity follows the 20-ft wind speed: light 15 kt, moderate
30 kt. At 100 m altitude this gives sigma_u = 1.06 and sigma_w = 0.77 m/s for light, and twice that for moderate.
Moderate turbulence is a severe test for a 14 kg aircraft at 10-20 m/s: gust velocities of 1.5-2 m/s are a large
fraction of its speed.""")
    cy = d.flow(s, LEFT, 1.0, 6.7, 3.75, [
        ("h", "1 − cos discrete gust (head, tail, up, down)"),
        ("eq", r"w_g(t) = \frac{A}{2}\left[1 - \cos\frac{2\pi(t - t_0)}{T}\right],\quad t_0 \leq t \leq t_0 + T", 16),
        ("h", "Dryden turbulence (low altitude)"),
        ("eq", [r"H_u(s) = \sigma_u\sqrt{\frac{2L_u}{\pi V}}\ \frac{1}{1 + (L_u/V)\,s},\qquad "
                r"H_w(s) = \sigma_w\sqrt{\frac{L_w}{\pi V}}\ \frac{1 + \sqrt{3}\,(L_w/V)\,s}{\left(1 + (L_w/V)\,s\right)^{2}}",
                r"\sigma_w = 0.1\,W_{20},\quad \frac{\sigma_u}{\sigma_w} = \frac{1}{(0.177 + 0.000823h)^{0.4}},"
                r"\quad L_w = h,\quad L_u = \frac{h}{(0.177 + 0.000823h)^{1.2}}"], 14.5),
    ])
    d.table(s, LEFT, 4.95, 6.7, [["Level (h = 100 m)", "W_20", "σ_u (m/s)", "σ_w (m/s)", "L_u, L_w (m)"],
                                ["Light", "15 kt", f"{dry['light']['sigma_u']:.2f}", f"{dry['light']['sigma_w']:.2f}", "263, 100"],
                                ["Moderate", "30 kt", f"{dry['moderate']['sigma_u']:.2f}", f"{dry['moderate']['sigma_w']:.2f}", "263, 100"]],
            col_w=[1.75, 0.9, 1.2, 1.2, 1.65], size=12.5, row_h=0.38)
    d.xy_chart(s, 7.45, 1.0, 5.4, 4.6, gusts, title="1 − cos gust, A = 5 m/s", x_title="Time (s)",
               y_title="Gust velocity (m/s)", x_range=(0, 6), y_range=(0, 5.5), x_major=1, y_major=1)
    d.caption(s, 7.45, 5.62, 5.4, "Durations 1, 2, 4 s span the pitch- and height-loop time scales. Amplitude found by bisection 0–5 m/s (0.25 m/s); recovery within 6 s to 1 m, 1 m/s.", h=0.6)
    d.callout(s, LEFT, 6.3, CONTENT_W, 0.55, "moderate turbulence (σ_w ≈ 1.5 m/s) is a large fraction of the "
                                             "aircraft's 10–20 m/s transition speed.", size=13.5)

    # ======================================================================= 23 MC ranges & criteria
    s = d.slide("Monte Carlo Uncertainty and Pass Criteria", """
Case 4 tests robustness: the controller is designed on the nominal model, but the real aircraft will differ.
Each Monte Carlo trial samples the physical parameters uniformly in the ranges in the table: mass and CG,
inertia, rotor thrust, wing lift slope and stall angle, wing drag, the post-stall drag, the downwash strength, the tail
dynamic pressure and the fuselage size. The controller still uses the nominal schedule: it does not know the errors.
Each level, calm, light and moderate turbulence, has 100 trials for each direction, with transitions to and from
25 m/s cruise after a 5 s pre-roll.
About 20 of each 100 sampled aircraft cannot hover within their rotor limits (heavy and aft-CG combinations), so
results are also reported for the hover-capable aircraft only.
The pass criteria are on the right. They were my choices and should be checked by the team: pitch within 25 degrees,
height error within 3 m, no stall longer than 0.5 s above 7.9 m/s. A run is declared lost control and stopped at
60 degrees pitch or 20 m height error.""")
    d.table(s, LEFT, 1.05, 6.6, [["Parameter (uniform)", "Range", "Parameter", "Range"],
                                 ["Mass", "×0.9 – 1.1", "Wing drag", "×0.8 – 1.2"],
                                 ["CG position", "±3 cm", "Post-stall C_D90", "×0.8 – 1.6"],
                                 ["Inertia I_yy", "×0.8 – 1.5", "Downwash k_ε", "×0.5 – 1.3"],
                                 ["Rotor thrust", "×0.9 – 1.1", "Tail pressure η", "0.85 – 0.95"],
                                 ["Lift slope", "×0.9 – 1.1", "Fuselage diameter", "×0.9 – 1.1"],
                                 ["Stall angle", "±2°", "", ""]],
            col_w=[2.0, 1.2, 1.9, 1.5], size=12.5, row_h=0.4)
    d.text(s, LEFT, 4.05, 6.6, 2.1, [
        {"text": "**100 trials** per direction × level (calm, light, moderate); 25 m/s cruise, 5 s pre-roll", "bullet": True},
        {"text": "Controller uses the **nominal** schedule: errors are unknown to it", "bullet": True},
        {"text": "~20 % of sampled aircraft **cannot hover** within rotor limits → also report hover-capable subset",
         "bullet": True},
    ], size=13.5)
    d.table(s, 7.5, 1.05, 5.35, [["Pass criterion", "Limit"],
                                 ["Pitch attitude", "|θ| ≤ 25°"],
                                 ["Height error", "≤ 3 m"],
                                 ["Wing stall (V ≥ 7.9 m/s)", "α > 15° for ≤ 0.5 s"],
                                 ["Gust recovery", "within 6 s to 1 m, 1 m/s"],
                                 ["!!Lost control (run stopped)!!", "|θ| > 60° or |Δh| > 20 m"]],
            col_w=[2.85, 2.5], size=12.5, row_h=0.42)
    d.callout(s, 7.5, 3.8, 5.35, 1.3, "pass criteria and controller settings are the author's choices "
                                      "(scripts/pass_criteria.py); they should be confirmed by the team.",
              size=12.5, label="Note: ")
    d.callout(s, LEFT, 6.3, CONTENT_W, 0.55, "robustness is tested against errors the controller does not know "
                                             "about, not just against disturbances.", size=13.5)

    # ======================================================================= 24 stability method
    s = d.slide("Linear Stability Analysis Method", """
Case 5 checks stability margins at every usable corridor cell, the classical way: linearise and break loops.
At each cell the plant is linearised about the trim (A_p, B_p) and the controller, being nonlinear because of the
allocation and limits, is linearised by finite differences around the same point, giving its own state-space
matrices. Together they form the closed-loop matrix A_cl. Its eigenvalues give stability and the damping ratio.
Margins are computed at the actuator inputs, loop at a time: break one actuator loop, keep the others closed, and
compute that loop's transfer function m_i from the return-ratio matrix M = KG using the formula shown (a Schur
complement). Then the gain, phase and vector margins follow from l_i = -m_i.
Requirement: at least 6 dB gain margin and 45 degrees phase margin in every actuator loop, the usual flight control
requirement (MIL-F-9490 style).
This is the test that tells us whether the controller design, which was done with simple pole placement on one
loop at a time, really holds across the whole corridor with all loops interacting.""")
    d.flow(s, LEFT, 1.0, 7.0, 5.2, [
        ("h", "Closed loop at each trim (plant + linearised controller)"),
        ("eq", [r"\dot{\mathbf{x}}_p = \mathbf{A}_p\mathbf{x}_p + \mathbf{B}_p\mathbf{u},\qquad "
                r"\dot{\mathbf{x}}_c = \mathbf{A}\mathbf{x}_c + \mathbf{B}\mathbf{y},\quad \mathbf{u} = \mathbf{C}\mathbf{x}_c + \mathbf{D}\mathbf{y}",
                r"\mathbf{A}_{cl} = \left[\ \genfrac{}{}{0}{}{\mathbf{A}_p + \mathbf{B}_p\mathbf{D}}{\mathbf{B}}\ \ \genfrac{}{}{0}{}{\mathbf{B}_p\mathbf{C}}{\mathbf{A}}\ \right],"
                r"\qquad \mathrm{stable} \Leftrightarrow \max\,\mathrm{Re}\,\lambda(\mathbf{A}_{cl}) < 0"], 15.5),
        ("h", "Loop-at-a-time margins at the actuator inputs"),
        ("eq", [r"\mathbf{M}(s) = \mathbf{K}(s)\mathbf{G}(s),\qquad "
                r"m_i = M_{ii} + M_{io}\left(\mathbf{I} - M_{oo}\right)^{-1}M_{oi},\qquad l_i = -m_i",
                r"\mathrm{GM},\ \mathrm{PM},\ \mathrm{VM}\ \mathrm{of}\ l_i(j\omega):\qquad \mathrm{GM} \geq 6\ \mathrm{dB},\ \ \mathrm{PM} \geq 45^\circ"], 15.5),
        ("b", [
            {"text": "Controller linearised by **finite differences** (allocation and limits make it nonlinear)", "bullet": True},
            {"text": "Loop broken at **each actuator** (ω_f, ω_r, δ_t) with the others closed", "bullet": True},
            {"text": "Plant from the CasADi model, at **every one of 283** usable cells", "bullet": True},
        ], 13.5),
    ])
    fx = 7.95
    for i, (t, fill) in enumerate((("Trim at cell (V, e)", WHITE), ("Linearise plant A_p, B_p", LIGHT_GREEN),
                                   ("Linearise controller (finite diff.)", LIGHT_GREEN), ("Closed loop A_cl → eigenvalues, ζ", LIGHT_GREEN),
                                   ("Break each actuator loop → GM, PM", LIGHT_GREEN), ("Pass: stable, ≥ 6 dB, ≥ 45°", "FFF6E5"))):
        y = 1.05 + i * 0.85
        d.box(s, fx, y, 4.9, 0.6, t, fill=fill, line="D9A441" if i == 5 else GREEN, size=13)
        if i < 5:
            d.arrow(s, fx + 2.45, y + 0.6, fx + 2.45, y + 0.85, color=GREEN, width=1.75)
    d.callout(s, LEFT, 6.3, CONTENT_W, 0.55, "this is the check that the loop-by-loop design holds with all loops "
                                             "interacting, at every point of the corridor.", size=13.5)

    # ======================================================================= 25 stability results
    s = d.slide("Result: Stable with Margins Across the Corridor", """
Result of case 5. The four maps show, for every usable cell: the smallest closed-loop damping ratio, the worst phase
margin, the worst gain margin over the three actuator loops, and the pass map.
All 283 usable cells are closed-loop stable and all meet the 6 dB / 45 degree requirement. The worst cell has 47.8
degrees phase margin, 6.8 dB gain margin and a minimum damping ratio of 0.395.
To put this in context: without the controller, 168 of those 283 cells are unstable, essentially the whole
rotor-borne half of the corridor, with times to double as short as about half a second. So the controller is doing
real stabilising work, not just tracking.
Before the cross-check, 2 cells were unstable and the worst margins were 38 degrees and 4.3 dB. Those were cells on
the low-speed edge where the old 12-degree angle-of-attack protection coincided with the trim limit and froze the
integrators. Raising the protection to 13.5 degrees fixed them.""")
    d.image(s, fig("dynamic/stability/stability_margins.png"), LEFT, 1.0, 6.75, 5.2, align="l", alt="Stability margins maps")
    d.stat(s, 7.45, 1.05, 2.65, "283/283", "cells stable and meet\n6 dB / 45°", value_size=30)
    d.stat(s, 10.2, 1.05, 2.65, "168", "cells open-loop unstable\n(controller stabilises)", value_size=30, color=S_RED)
    d.table(s, 7.45, 2.5, 5.4, [["Worst case over 283 cells", "Before", "Now"],
                                ["Phase margin", "38.0°", "!!47.8°!!"],
                                ["Gain margin", "4.3 dB", "!!6.8 dB!!"],
                                ["Min. damping ratio", "0.33", "!!0.395!!"],
                                ["Stable / meet requirement", "281 / 280", "!!283 / 283!!"]],
            col_w=[2.6, 1.35, 1.45], size=12.5, row_h=0.4)
    d.text(s, 7.45, 4.65, 5.4, 1.5, [
        {"text": "Open-loop time to double down to **≈ 0.5 s** in the rotor-borne half", "bullet": True},
        {"text": "Fix: AoA protection 12° → 13.5° (edge trims no longer freeze integrators)", "bullet": True},
    ], size=13)
    d.callout(s, LEFT, 6.3, CONTENT_W, 0.55, "one set of constant PID gains + scheduled allocation stabilises an "
                                             "open-loop unstable aircraft over the whole corridor with margin.", size=13.5)

    # ======================================================================= 26 transitions corridor
    s = d.slide("Result: Closed-Loop Transitions in Calm Air", """
Cases 1 and 2: full nonlinear closed-loop transitions at constant altitude, hover to cruise and cruise to hover, for
three cruise speeds: 20, 25 and 35 m/s.
The figure shows the flown paths over the static corridor: solid lines forward, dashed back. All runs stay inside the
usable corridor 100 percent of the time (measured against the real corridor outline).
The table gives the numbers: all six pass. Height error stays below 0.42 m. Peak angle of attack is at most 10.1
degrees, below the 12-degree corridor limit. Peak pitch rate is 7.5 degrees per second, and it occurs in hover, at
the start of the forward transition and at the end of the back transition, where pitch is controlled by rotor thrust
differences.
Transition times are 25 to 48 s; they are set by the acceleration limits from guidance, not by the controller.
After the cross-check the path was smoothed and the old overshoot to 26.9 m/s on the 20 and 25 m/s runs is gone.""")
    d.image(s, fig("dynamic/transitions/transitions_corridor.png"), LEFT, 1.0, 6.55, 4.3, align="l", alt="Transition paths over the corridor")
    d.table(s, 7.25, 1.05, 5.6, [["Run", "Time (s)", "Max |Δh| (m)", "Peak α (°)", "Peak |q| (°/s)"],
                                 ["Hover → 20 m/s", "25.5", "0.33", "9.6", "7.5"],
                                 ["Hover → 25 m/s", "29.8", "0.42", "6.0", "7.5"],
                                 ["Hover → 35 m/s", "38.1", "0.40", "6.0", "7.5"],
                                 ["20 m/s → hover", "28.8", "0.10", "10.1", "7.4"],
                                 ["25 m/s → hover", "34.9", "0.39", "8.7", "7.4"],
                                 ["35 m/s → hover", "48.0", "0.41", "8.4", "7.4"]],
            col_w=[1.55, 0.95, 1.15, 0.95, 1.1], size=12, row_h=0.4)
    d.stat(s, 7.25, 4.05, 1.8, "6 / 6", "runs pass", value_size=28)
    d.stat(s, 9.15, 4.05, 1.8, "≤ 0.42 m", "height error", value_size=28)
    d.stat(s, 11.05, 4.05, 1.8, "100 %", "time inside the\nusable corridor", value_size=28)
    d.callout(s, LEFT, 5.45, 6.55, 0.75, "peak α ≤ 10.1° stays below the 12° corridor limit; no speed overshoot.",
              size=13, label="Margin: ")
    d.callout(s, LEFT, 6.3, CONTENT_W, 0.55, "the controller flies hover ↔ cruise at three speeds with sub-half-metre "
                                             "height error and stays inside the corridor throughout.", size=13.5)

    # ======================================================================= 27 forward histories
    s = d.slide("Forward Transition: Time Histories", """
The forward transitions in detail, hover to 20, 25 and 35 m/s.
Airspeed rises smoothly under the jerk-limited profile. The front rotor elevation holds at 90 degrees while the
aircraft builds speed, then follows the path down through 70 degrees and tilts to cruise once the wing carries the
load.
Pitch attitude: first nose down by about 7 degrees in hover: that is the controller using pitch as a force effector,
tilting the rotor thrust forward to accelerate. Then nose up to 6-10 degrees as the wing takes over and needs
angle of attack.
The angle of attack stays well below the 15-degree stall line: at most 9.6 degrees.
Height error stays within plus/minus 0.4 m.
Rotor speeds: the rear rotors spin down from about 85 percent of their limit and stop at about 20 s; the front rotors
dip as the wing unloads them.
The V-tail moves from neutral to about -40 to -60 percent of travel: it takes over the trim moment as the rear rotors
stop, exactly the authority handover seen in the effectiveness chart.""")
    d.image(s, fig("dynamic/transitions/transitions_forward.png"), LEFT, 1.0, 6.4, 5.4, align="l", alt="Forward transition histories")
    d.text(s, 7.1, 1.05, 5.75, 4.4, [
        {"text": "**Pitch −7° in hover:** pitch used as a force effector; thrust tilted forward to accelerate", "bullet": True},
        {"text": "**Pitch +6–10° later:** the wing needs angle of attack as it takes the weight", "bullet": True},
        {"text": "**α ≤ 9.6°**, well below the 15° stall line", "bullet": True},
        {"text": "**Height error within ±0.4 m** through the whole transition", "bullet": True},
        {"text": "**Rear rotors stop** at ≈ 20 s; front rotors dip as the wing unloads them", "bullet": True},
        {"text": "**V-tail** swings briefly to ≈ +55 % of travel at ≈ 18 s as the rear rotors stop, then settles at −40 … −60 %: it takes over the trim moment", "bullet": True},
    ], size=14, space_after=7)
    d.callout(s, 7.1, 5.5, 5.75, 0.72, "the handover costs one V-tail excursion; height stays within ±0.4 m.",
              size=13, label="Observation: ")
    d.callout(s, LEFT, 6.45, CONTENT_W, 0.45, "the allocation moves pitch control from rotors to V-tail as the rear rotors stop.",
              size=13)

    # ======================================================================= 28 back histories
    s = d.slide("Back Transition: Time Histories", """
The back transitions, cruise at 20, 25 and 35 m/s to hover.
The order reverses: first the front rotors tilt up to about 70 degrees in cruise flight, then the aircraft decelerates
along the mid-band path, then the rear rotors spin up from zero as the wing unloads, and finally the aircraft
arrives in hover.
The critical part is the deceleration through 15-10 m/s: the wing loses lift, the rotors must take it back, and the
deceleration capability is small (case 6). The mid-band path (f = 0.5) keeps the aircraft away from the low-speed
edge where it could not slow down without stalling.
Angle of attack peaks at 10.1 degrees on the 20 m/s run, height error stays within 0.41 m.
The rear rotor spin-up is the most demanding control event of the back transition: the effector that was idle and
unavailable in cruise has to come back into the allocation. Because the scheduled B includes it smoothly as the
rear-rotor effectiveness grows, there is no switching event.""")
    d.image(s, fig("dynamic/transitions/transitions_back.png"), LEFT, 1.0, 6.4, 5.4, align="l", alt="Back transition histories")
    d.text(s, 7.1, 1.05, 5.75, 4.4, [
        {"text": "**Order reverses:** tilt up to ≈ 70°, decelerate along the mid-band path, rear rotors spin up, arrive in hover",
         "bullet": True},
        {"text": "**Critical phase 15 → 10 m/s:** wing loses lift, rotors take it back, little deceleration capability",
         "bullet": True},
        {"text": "**α ≤ 10.1°** (20 m/s run); **height error ≤ 0.41 m**", "bullet": True},
        {"text": "**Rear-rotor spin-up** with no switching: B brings the effector back smoothly", "bullet": True},
    ], size=14, space_after=7)
    d.callout(s, 7.1, 5.5, 5.75, 0.72, "mid-band path (f = 0.5) avoids the edge where deceleration is impossible.",
              size=13, label="Observation: ")
    d.callout(s, LEFT, 6.45, CONTENT_W, 0.45, "the back transition is the harder direction: deceleration capability is limited.",
              size=13)

    # ======================================================================= 29 body rates
    s = d.slide("Body Rates During Transition: Pitch Rate q", """
Body rates during the closed-loop transitions. Left column forward, right column back; rows: pitch rate q against
time, pitch acceleration dq/dt against time, and pitch rate against airspeed.
The peak pitch rates are small: 7.5 degrees per second, in hover, at the start of the forward transition (the nose-
down pitch to accelerate) and on arrival of the back transition. Pitch acceleration peaks at about 16-17 degrees per
second squared. Against airspeed you can see the rate spikes line up with the tilt events: the nacelle tilt-down
around 20-35 m/s and the tilt-up at the start of the back transition.
Roll and yaw rates: in this study they are zero by construction, because the model is longitudinal (symmetric
flight). To show them we would need a lateral-directional or full 6-DOF model; that needs consistent roll and yaw
inertias (the current Ixx = 0.1 and Izz = 0.2 violate the inertia triangle inequality with Iyy = 1.0) and a lateral
controller structure. That is a natural next step.""")
    d.image(s, fig("dynamic/transitions/transitions_rates.png"), LEFT, 1.0, 6.45, 5.25, align="l", alt="Pitch rate histories")
    d.stat(s, 7.15, 1.05, 2.8, "7.5°/s", "peak pitch rate |q|\n(all six runs)", value_size=30)
    d.stat(s, 10.05, 1.05, 2.8, "≈ 17°/s²", "peak pitch\nacceleration", value_size=30, color=BLUE)
    d.text(s, 7.15, 2.45, 5.7, 1.9, [
        {"text": "Peaks occur **in hover**: nose-down to accelerate (forward), arrival in hover (back)", "bullet": True},
        {"text": "Smaller spikes line up with the **nacelle tilt events**", "bullet": True},
        {"text": "Gusts and turbulence raise q: see slides 31 and 33", "bullet": True},
    ], size=13.5)
    d.callout(s, 7.15, 4.45, 5.7, 1.75, "zero by construction: the model is longitudinal (symmetric flight). "
                                         "Showing them needs a lateral / 6-DOF model with consistent I_xx, I_zz "
                                         "(current 0.1 / 0.2 violate I_xx + I_zz ≥ I_yy) and a lateral controller.",
              size=12.5, label="Roll rate p and yaw rate r: ")
    d.callout(s, LEFT, 6.35, CONTENT_W, 0.5, "transitions are gentle in pitch: |q| ≤ 7.5°/s, well inside what the "
                                             "rotors and V-tail can produce.", size=13.5)

    # ======================================================================= 30 gusts
    s = d.slide("Result: Gust Tolerance Across the Corridor", """
Case 3: at every usable cell, the controller holds the trim while 1-cos gusts hit it from four directions with
durations of 1, 2 and 4 s. The colour is the largest amplitude tolerated in every direction and duration, up to the
5 m/s ceiling of the search.
The large map shows the worst over all directions; the four small ones show each direction separately.
Most of the corridor, 234 of 283 cells, tolerates every 5 m/s gust. 279 tolerate every 2 m/s gust and 266 every
3.5 m/s gust. The median tolerated amplitude is the 5 m/s ceiling.
Weak spots: the corner of the corridor at 75-85 degrees and 7-15 m/s, where the aircraft is slow, rotor-borne and
the wing is near the stall margin, and the lower edge of wing-borne flight, where an up-gust raises the angle of
attack into stall. Up and tailwind gusts are the worst; headwinds are benign.
Of 4006 runs, 345 failed. Among limiting reasons: height 20 cells, not recovered in time 12, pitch 4, stall 13.""")
    d.image(s, fig("dynamic/gusts/gust_corridor.png"), LEFT, 1.0, 6.9, 5.2, align="l", alt="Gust tolerance map")
    d.table(s, 7.6, 1.05, 5.25, [["Gust amplitude", "Cells tolerating every gust"],
                                 ["2 m/s", "!!279!! / 283"],
                                 ["3.5 m/s", "!!266!! / 283"],
                                 ["5 m/s", "!!234!! / 283"]],
            col_w=[2.2, 3.05], size=13, row_h=0.42)
    d.text(s, 7.6, 2.95, 5.25, 2.5, [
        {"text": "**Weak corner:** 75–85° at 7–15 m/s (slow, rotor-borne, near stall margin)", "bullet": True},
        {"text": "**Lower wing-borne edge:** up-gusts push α into stall", "bullet": True},
        {"text": "Up and tailwind gusts are worst; headwinds benign", "bullet": True},
        {"text": "4006 runs, 345 failed; limits: height 20, not recovered 12, stall 13, pitch 4", "bullet": True},
    ], size=13.5)
    d.callout(s, 7.6, 5.5, 5.25, 0.7, "median tolerated gust = 5 m/s (search ceiling).", size=13, label="")
    d.callout(s, LEFT, 6.3, CONTENT_W, 0.55, "83 % of the corridor rides out every 5 m/s gust; the weak spots are "
                                             "where the wing is slow and close to stall.", size=13.5)

    # ======================================================================= 31 gust pitch rate
    s = d.slide("Pitch Rate in Gusts", """
New output for this presentation: the peak body pitch rate in the 5 m/s gusts at each cell.
Colour shows the largest pitch rate over all directions and durations; black cells exceed the colour scale; red rings
mark cells that fail at 5 m/s.
Over the 234 cells that pass, the median peak pitch rate is 25.5 degrees per second, the 95th percentile 49.2, the
maximum 62.6.
Where it is high: the rotor-borne, low-speed upper-left region. There the aircraft has no tail damping (dynamic
pressure is low), so the only pitch damping comes from the controller via rotor thrust differences, and a gust that
changes the rotor inflow differently front and rear produces a pitching moment directly. In wing-borne flight the
tail provides aerodynamic damping and the pitch rates are much lower.
For the controller this identifies where pitch-rate authority matters: the hover and conversion region. It also
tells a designer where a faster rotor actuator or rate feedback would pay off.""")
    d.image(s, fig("dynamic/gusts/gust_pitch_rate.png"), LEFT, 1.0, 6.9, 5.2, align="l", alt="Pitch rate in gusts")
    d.stat(s, 7.6, 1.05, 1.7, "25.5", "median |q| (°/s)", value_size=30)
    d.stat(s, 9.35, 1.05, 1.7, "49.2", "95th pct (°/s)", value_size=30, color=BLUE)
    d.stat(s, 11.1, 1.05, 1.75, "62.6", "max (°/s)", value_size=30, color=S_RED)
    d.text(s, 7.6, 2.35, 5.25, 3.0, [
        {"text": "Statistics over the **234 cells** that pass every 5 m/s gust", "bullet": True},
        {"text": "**High q** in the rotor-borne low-speed region: no tail damping, gusts change front/rear inflow "
                 "differently → direct pitch moment", "bullet": True},
        {"text": "**Low q** in wing-borne flight: the V-tail adds aerodynamic pitch damping", "bullet": True},
    ], size=13.5)
    d.callout(s, 7.6, 5.4, 5.25, 0.8, "faster rotor response or rate feedback would pay off in hover/conversion.",
              size=12.5, label="Design hint: ")
    d.callout(s, LEFT, 6.3, CONTENT_W, 0.55, "pitch-rate demand in gusts is concentrated where rotors alone must damp "
                                             "pitch, the hover–conversion region.", size=13.5)

    # ======================================================================= 32 monte carlo corridor
    s = d.slide("Result: Monte Carlo Robustness", """
Case 4 results. Each panel shows the 100 trials of one condition over the corridor: hover to cruise on top, cruise
to hover below; calm, light and moderate turbulence left to right. Blue band: 95 percent of the airspeeds visited at
each elevation; red: failed trials.
Calm air, model errors only: 99 of 100 pass in both directions. The one forward failure is an aircraft that cannot
hover within its rotor limits; every hover-capable aircraft passes. So the controller handles the model errors.
Light turbulence: 94 and 87 pass.
Moderate turbulence: 58 and 47. This is the weakness of the current design. Failures in moderate turbulence are
mostly height deviations above 3 m and brief stalls at low speed, especially in the back transition where the
aircraft flies close to the angle-of-attack protection while decelerating and has only about 3 degrees left for
gusts.
Peak pitch rate grows with turbulence: medians 7.6, 10.5 and 18.8 degrees per second forward.
Note on the stall rule: scored with the old rule (no stall at all), the numbers would be 99/92/45 forward and
99/75/29 back, so most of the improvement in moderate turbulence comes from the rule, not from better flying.""")
    d.image(s, fig("dynamic/monte_carlo/monte_carlo_corridor.png"), LEFT, 1.0, 7.0, 4.2, align="l", alt="Monte Carlo trajectories")
    d.table(s, LEFT, 5.25, 7.0, [["Pass / 100 (hover-capable / 80)", "Calm", "Light", "Moderate"],
                                 ["Hover → cruise", "99 (80)", "94 (77)", "58 (51)"],
                                 ["Cruise → hover", "99 (80)", "87 (74)", "47 (42)"]],
            col_w=[3.1, 1.3, 1.3, 1.3], size=12.5, row_h=0.36)
    d.table(s, 7.75, 1.05, 5.1, [["Condition", "Lost ctrl", "Peak |q| p50 / p95 (°/s)"],
                                 ["Fwd calm", "1", "7.6 / 8.3"],
                                 ["Fwd light", "2", "10.5 / 17.3"],
                                 ["Fwd moderate", "11", "18.8 / 39.3"],
                                 ["Back calm", "0", "7.7 / 8.7"],
                                 ["Back light", "1", "9.1 / 14.9"],
                                 ["Back moderate", "1", "20.0 / 42.7"]],
            col_w=[1.55, 1.05, 2.5], size=12, row_h=0.38)
    d.text(s, 7.75, 3.85, 5.1, 2.3, [
        {"text": "**Calm:** every hover-capable aircraft passes → model errors handled", "bullet": True},
        {"text": "**Moderate:** failures mostly height > 3 m and brief low-speed stalls (back: 48 height, 28 stall)",
         "bullet": True},
        {"text": "Old no-stall rule: 99/92/45 fwd, 99/75/29 back", "bullet": True},
    ], size=13)
    d.callout(s, 7.75, 6.25, 5.1, 0.6, "moderate turbulence is the open weakness.", size=13, label="Honest read: ")

    # ======================================================================= 33 MC metrics
    s = d.slide("Monte Carlo Metrics: Where the Margin Goes", """
Cumulative distributions of six metrics over all Monte Carlo trials: blue forward, orange back; dotted calm,
solid light, dashed moderate turbulence. A curve that ends below 1 means part of the trials lost control or never
reached that value.
Top row: peak angle of attack above 7.9 m/s, longest time above the stall angle, and largest height error. The
moderate-turbulence curves cross the 15-degree stall line and the 3 m height limit for a sizeable fraction of trials:
those are the failures.
Bottom row: transition time, peak pitch rate and peak pitch acceleration (new outputs). Turbulence raises the median
peak pitch rate from about 8 to about 19-20 degrees per second, with tails above 40 at the 95th percentile.
Interpretation for control: the failures are not instabilities; they are margin exhaustion. The aircraft is pushed
past the stall angle or the height limit by turbulence the loops cannot reject fast enough at low speed. The levers
are therefore: more angle-of-attack margin in the back transition (a faster path or a different path fraction), a
faster height loop using the rotors, or gust feedforward from an air-data sensor.""")
    d.image(s, fig("dynamic/monte_carlo/monte_carlo_metrics.png"), LEFT, 1.0, 8.0, 4.5, align="l", alt="Monte Carlo CDFs")
    d.text(s, 8.7, 1.05, 4.15, 4.5, [
        "!!How to read!!",
        {"text": "Blue forward, orange back; dotted calm, solid light, dashed moderate", "bullet": True},
        {"text": "A curve ending below 1 = trials that lost control", "bullet": True},
        "!!What it shows!!",
        {"text": "Failures are **margin exhaustion**, not instability: α past stall, height past 3 m", "bullet": True},
        {"text": "Median peak q: **≈ 8 → 19–20°/s** from calm to moderate", "bullet": True},
    ], size=13.5)
    d.callout(s, LEFT, 5.65, CONTENT_W, 1.15, "more α margin in the back transition (path fraction or speed), a faster "
                                               "rotor-driven height loop, or gust feedforward from air data.", size=14,
              label="Control levers for moderate turbulence: ")

    # ======================================================================= 34 sensitivity & climb
    s = d.slide("Sensitivity and Climb/Descent", """
How robust is the corridor itself to design and model changes?
Left: one factor at a time, change in mean usable corridor width (baseline 28.1 m/s). The CG position has the
biggest effect: 3 cm forward reduces the width by 13.5 percent, because the V-tail runs out of nose-up authority and
wing-borne flight becomes usable only from 25.1 m/s instead of 19.3. 3 cm aft widens it 5 percent but hover is no
longer usable: the rear rotors exceed their RPM headroom. Stall angle plus 2 degrees gives plus 7.2 percent; thrust
plus/minus 10 percent about plus/minus 5-6 percent.
Right: corridor while climbing and descending at 5 degrees. Climb squeezes the high-rotor-angle end (usable to 16.6
m/s at 90 degrees, versus 26.9 level and 35.9 descending), and the wing-borne entry moves from 19.3 level to 18.0
climbing and 20.4 descending. All three corridors still connect hover to cruise.
For control: the CG must be controlled tightly in the build, because it sets the V-tail's nose-up authority, and a
climbing transition needs the rotors tilted earlier.""")
    d.image(s, fig("sensitivity/sensitivity_tornado.png"), LEFT, 1.0, 6.3, 3.05, align="l", alt="Sensitivity tornado")
    d.image(s, fig("climb_descent/climb_descent.png"), 6.95, 1.0, 5.9, 2.55, align="l", alt="Climb and descent corridors")
    d.table(s, LEFT, 4.15, 6.3, [["Change", "Usable width", "Main effect"],
                                 ["CG 3 cm forward", "!!−13.5 %!!", "V-tail nose-up authority"],
                                 ["CG 3 cm aft", "+5.0 %", "hover not usable (rear RPM)"],
                                 ["Stall angle ±2°", "−4.6 / +7.2 %", "low-speed edge"],
                                 ["Thrust ±10 %", "−5.8 / +5.2 %", "upper edge at 90°"]],
            col_w=[1.9, 1.6, 2.8], size=12, row_h=0.36)
    d.table(s, 6.95, 3.7, 5.9, [["Flight path", "Max usable at 90°", "Wing-borne from (0°)"],
                                ["Climb 5°", "16.6 m/s", "18.0 m/s"],
                                ["Level", "26.9 m/s", "19.3 m/s"],
                                ["Descent 5°", "35.9 m/s", "20.4 m/s"]],
            col_w=[1.8, 2.05, 2.05], size=12, row_h=0.36)
    d.text(s, 6.95, 5.25, 5.9, 0.9, [{"text": "All three corridors still **connect hover to cruise**", "bullet": True}], size=13.5)
    d.callout(s, LEFT, 6.3, CONTENT_W, 0.55, "CG position sets the V-tail's nose-up authority: control it tightly in "
                                             "the build; a climbing transition must tilt earlier.", size=13.5)

    # ======================================================================= 35 cross-check
    s = d.slide("Cross-Check: What Changed and Why", """
Before finalising, all six cases were cross-checked and rerun. This slide is about transparency: what was wrong,
what changed, and how the numbers moved.
Fixes: the trim schedule had spikes in 5 rear-RPM and 6 V-tail cells; it now follows one smooth branch. The path is
smoothed with one speed profile each way, which removed a speed overshoot. A grid artefact had understated the time
inside the corridor; measured against the real outline every run is at 100 percent. Monte Carlo statistics had
included runs that had already lost control; these are now stopped and counted separately. The angle-of-attack
protection was raised from 12 to 13.5 degrees, and the integrator clamps were resized from the Monte Carlo errors.
The table shows before and after. One caution: the stall rule changed from 'never above stall' to 'not above stall for
more than 0.5 s'. With the old rule the moderate-turbulence numbers are 45 forward and 29 back: essentially unchanged.
So the real gains are in calm air and light turbulence, and stability margins.""")
    d.table(s, LEFT, 1.05, 7.4, [["Case", "Original", "After cross-check"],
                                 ["Transitions (6, calm)", "pass; α ≤ 13.3°, overshoot", "pass; α ≤ 10.1°, |Δh| ≤ 0.42 m"],
                                 ["Stability: stable / meet 6 dB, 45°", "281 / 280", "!!283 / 283!!"],
                                 ["Worst PM / GM / damping", "38.0° / 4.3 dB / 0.33", "!!47.8° / 6.8 dB / 0.40!!"],
                                 ["Gusts: cells for 2 / 3.5 / 5 m/s", "273 / 246 / 209", "279 / 266 / 234"],
                                 ["MC hover → cruise (calm/light/mod.)", "99 / 86 / 45", "99 / 94 / 58"],
                                 ["MC cruise → hover", "96 / 73 / 33", "99 / 87 / 47"],
                                 ["MC with the old no-stall rule", "—", "99 / 92 / 45 · 99 / 75 / 29"]],
            col_w=[2.85, 2.15, 2.4], size=12, row_h=0.45)
    d.text(s, 8.2, 1.05, 4.65, 0.35, "!!Fixes!!", size=14)
    d.text(s, 8.2, 1.45, 4.65, 4.3, [
        {"text": "Trim schedule: **one smooth branch** (spikes removed)", "bullet": True},
        {"text": "Path smoothed; **no speed overshoot**", "bullet": True},
        {"text": "Time-in-corridor grid artefact removed (**100 %**)", "bullet": True},
        {"text": "Lost-control runs **stopped and counted** separately", "bullet": True},
        {"text": "AoA protection **12° → 13.5°**", "bullet": True},
        {"text": "Integrator clamps **sized from MC errors**", "bullet": True},
        {"text": "Stall rule: **> 0.5 s above 15°** fails", "bullet": True},
    ], size=13.5, space_after=6)
    d.callout(s, LEFT, 4.85, 7.4, 1.25, "with the old stall rule, moderate turbulence is unchanged (45 / 29). The real "
                                         "gains are in calm air, light turbulence and stability margins.", size=13.5,
              label="Caution: ")
    d.callout(s, LEFT, 6.3, CONTENT_W, 0.55, "every number in this deck is from the rerun after the cross-check.", size=13.5)

    # ======================================================================= 36 limitations
    s = d.slide("Limitations and Next Steps", """
Limitations, in order of their impact on the conclusions.
1. Longitudinal model: no roll, yaw or sideslip. Transition is symmetric, so the main conclusions stand, but
crosswind transitions, asymmetric failures and lateral gusts cannot be assessed. A lateral or 6-DOF extension needs
consistent inertias (Ixx = 0.1 and Izz = 0.2 violate the triangle inequality with Iyy = 1.0; estimates are about 0.9
and 1.9) and a lateral controller structure, which is a design decision.
2. Propeller data: the thrust table implies a figure of merit of 3.4, which is impossible, and 27 of 37 upper-boundary
points use extrapolated thrust. Every thrust-limited edge is provisional.
3. Iyy is an estimate (0.8-1.5); the Monte Carlo covers that range, but it should be measured with a pendulum test.
4. Actuator time constants are assumed; sensors are ideal with no delay or noise. Rotor pitch damping is not modelled.
5. No flight or wind-tunnel validation yet; the validation script accepts flight data.
Next steps on the right, the first three are what most improves the control result.""")
    rows = [["Limitation", "Impact", "Next step"],
            ["Longitudinal only: p = r = 0", "no crosswind / lateral gusts", "6-DOF model + lateral controller"],
            ["I_xx 0.1, I_zz 0.2 (placeholders)", "violate I_xx + I_zz ≥ I_yy", "measure or set ≈ 0.9 / 1.9 kg·m²"],
            ["Propeller data: FM ≈ 3.4", "thrust-limited edges provisional", "confirm propeller, re-test"],
            ["I_yy = 1.0 estimate", "pitch loop bandwidth", "bifilar / compound pendulum"],
            ["Assumed actuators, ideal sensors", "margins optimistic", "bench data, sensor noise + delay"],
            ["Moderate turbulence 58 / 47 %", "operational limit", "gust feedforward, faster height loop"],
            ["No flight validation", "model confidence", "flight test via --flight-data"]]
    d.table(s, LEFT, 1.05, CONTENT_W, rows, col_w=[3.6, 3.6, 4.15], size=13, row_h=0.47, bold_first_col=False)
    d.callout(s, LEFT, 5.0, CONTENT_W, 1.1, "these limits do not change the symmetric-transition result, but they bound "
                                            "it: the next control step is a 6-DOF model with sensor dynamics and a gust "
                                            "rejection improvement for moderate turbulence.", size=14,
              label="Bottom line: ")
    d.callout(s, LEFT, 6.3, CONTENT_W, 0.55, "the most valuable next measurement is the propeller thrust and torque, "
                                             "then the three inertias.", size=13.5)

    # ======================================================================= 37 conclusions
    s = d.slide("Conclusions", """
To conclude, back to the research question: can a gain-scheduled PID with control allocation keep the tilt-rotor
inside its trimmed, controllable corridor through the transition?
In calm air and light turbulence, yes. The static analysis defines a usable corridor of 566 grid points, connected
from hover to cruise through a gap that closes at 71.7 degrees and 11.4 m/s. A scheduled PID with a damped
minimum-norm allocation stabilises the aircraft, which is open-loop unstable in 168 of 283 cells, with at least 6.8
dB and 47.8 degrees margin everywhere. It flies all six transitions with less than half a metre of height error and
peak pitch rates of 7.5 degrees per second. It rides out every 5 m/s gust in 83 percent of the corridor and handles
model errors in calm air (99 percent).
The key control insight: the allocation, built from the same physics as the corridor, hands pitch authority from
rotor thrust differences to the V-tail automatically; one constant set of PID gains is enough.
The open weakness is moderate turbulence, 58 and 47 percent pass rates, from margin exhaustion at low speed. That,
the 6-DOF extension and confirmed propeller data are the next steps. Thank you.""")
    stats = [("283 / 283", "corridor cells stable with\n≥ 6 dB, ≥ 45° margins", GREEN),
             ("6 / 6", "transitions pass,\nheight error ≤ 0.42 m", DARK_GREEN),
             ("234 / 283", "cells ride out every\n5 m/s gust", BLUE),
             ("99 %", "Monte Carlo pass in calm\nair with model errors", NAVY)]
    for i, (v, l, c) in enumerate(stats):
        d.stat(s, LEFT + i * 3.1, 1.1, 2.95, v, l, value_size=34, color=c, label_size=13, h=1.4)
    d.text(s, LEFT, 2.75, CONTENT_W, 2.6, [
        {"text": "**A usable transition corridor exists**: hover ↔ cruise connected through 71.7°, 11.4 m/s", "bullet": True},
        {"text": "**Allocation is the key**: built from the same physics, it hands pitch authority from rotor "
                 "differential thrust to the V-tail automatically; one constant set of PID gains suffices", "bullet": True},
        {"text": "**The controller stabilises** an aircraft that is open-loop unstable in 168 of 283 cells", "bullet": True},
        {"text": "**Transitions are gentle**: |q| ≤ 7.5°/s, α ≤ 10.1°, guidance limited by acceleration capability",
         "bullet": True},
        {"text": "**Open weakness:** moderate turbulence (58 % / 47 %), from margin exhaustion at low speed", "bullet": True},
    ], size=15, space_after=8)
    d.callout(s, LEFT, 5.55, CONTENT_W, 1.2, "yes in calm air (99 %) and in most light-turbulence cases (94 % / 87 %): "
                                             "a scheduled PID with control allocation keeps the tilt-rotor inside its "
                                             "controllable corridor through the whole transition. Next: 6-DOF, "
                                             "confirmed propeller data, and gust rejection.", size=15, label="Answer to the research question: ")

    d.save(OUT)
    print(f"saved {OUT} ({d.count} slides)")
    for w in WARNINGS:
        print("WARNING", w)


if __name__ == "__main__":
    build()
