"""Build the internal-workshop progress presentation (14 slides, three sections) on the KADA template.

Sections: 1 Studies (coursework + lab readings), 2 Research (robustness of transition control, simulation
results), 3 Winter plan (wind-tunnel testing with the design team, control fine-tuning).

Run with an environment that has python-pptx, matplotlib, pillow and lxml:
    python presentation/build_workshop.py
Output: presentation/Workshop_Progress_Presentation.pptx (the 37-slide technical deck is not touched).
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.util import Inches, Pt

import deck_figures
from deck_tools import (BLUE, CONTENT_W, DARK_GREEN, GREEN, GREY, LEFT, LIGHT_GREEN, LIGHT_GREY, LINE_GREY, NAVY, RIGHT,
                        S_BLUE, S_ORANGE, S_RED, S_TEAL, TEXT, WARNINGS, WHITE, Deck, rgb)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FIG = ROOT / "figures" / "transition_study"
BUILD = HERE / "build"
OUT = HERE / "Workshop_Progress_Presentation.pptx"
DATA = json.loads((HERE / "data.json").read_text(encoding="utf-8"))
AC = DATA["aircraft"]
G = DATA["gains"]
AMBER, AMBER_LINE = "FFF6E5", "D9A441"
SECTIONS = ("Studies", "Research", "Winter plan")


def fig(rel: str) -> Path:
    """Newest version of a study figure (a figure open in a viewer is saved next to it as *.saving.png)."""
    p = FIG / rel
    saving = p.with_name(p.stem + ".saving.png")
    if saving.exists() and saving.stat().st_mtime > p.stat().st_mtime:
        return saving
    return p


def tracker(d: Deck, s, k: int):
    """Section tracker in the footer: the current section in green."""
    parts = []
    for i, name in enumerate(SECTIONS, start=1):
        parts.append(f"**{i}  {name}**" if i == k else f"{i}  {name}")
    d.text(s, LEFT, 7.02, 7.0, 0.3, "     ·     ".join(parts), size=11, color="9AA3AD", space_after=0)


def bar_chart(s, x, y, w, h, cats, series, title, y_title, size=11):
    cd = CategoryChartData()
    cd.categories = cats
    for name, vals, _ in series:
        cd.add_series(name, vals)
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    gf.name = title
    ch = gf.chart
    ch.font.size = Pt(size)
    ch.font.name = "Arial"
    ch.font.color.rgb = rgb("404040")
    ch.has_title = True
    ch.chart_title.text_frame.text = title
    for p in ch.chart_title.text_frame.paragraphs:
        for r in p.runs:
            r.font.size = Pt(size + 1)
            r.font.bold = True
            r.font.color.rgb = rgb(TEXT)
    ch.has_legend = True
    ch.legend.position = XL_LEGEND_POSITION.BOTTOM
    ch.legend.include_in_layout = False
    plot = ch.plots[0]
    plot.gap_width = 70
    plot.overlap = -8
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.number_format = '0"%"'
    dl.number_format_is_linked = False
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    dl.font.size = Pt(size)
    dl.font.bold = True
    for ser, (_, _, col) in zip(plot.series, series):
        ser.format.fill.solid()
        ser.format.fill.fore_color.rgb = rgb(col)
    va = ch.value_axis
    va.minimum_scale, va.maximum_scale, va.major_unit = 0, 110, 20
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = rgb("E3E6EA")
    va.format.line.color.rgb = rgb("9AA3AD")
    va.tick_labels.font.size = Pt(size)
    va.has_title = True
    va.axis_title.text_frame.text = y_title
    for p in va.axis_title.text_frame.paragraphs:
        for r in p.runs:
            r.font.size = Pt(size)
            r.font.bold = False
    ca = ch.category_axis
    ca.format.line.color.rgb = rgb("9AA3AD")
    ca.tick_labels.font.size = Pt(size)
    return ch


def build():
    sch = deck_figures.make_all(BUILD / "figures")
    d = Deck(HERE / "template" / "slide_template.pptx", BUILD / "equations")

    # ======================================================================= 1 title + roadmap
    s = d.slide("Study and Research Progress: First Semester", """
(about 1 minute)
Good morning, professors and colleagues. My name is Alex Katuso Kiwaya. This is my first workshop presentation and
it covers my first semester in the lab.
The talk has three parts, shown at the bottom of the slide.
Part 1, Studies: the four courses I took this semester and the two flight dynamics and control textbooks the lab
gave me to read, and how they feed into my research.
Part 2, Research: my research topic, the robustness of transition control for a tilt-rotor UAM aircraft. I will
show the model, the controller and the simulation results.
Part 3, Winter plan: what I will do over the winter break. I will work with the design team on wind-tunnel testing,
which gives the measured data my model is missing, and I will fine-tune the transition controller.
The picture shows the aircraft in its three flight states: hover, conversion with the front rotors tilting, and
cruise with the wing carrying the weight. Transition is the passage between them, and controlling it is my topic.""",
                title_size=30)
    d.text(s, LEFT, 1.05, CONTENT_W, 0.95, [
        {"text": "Coursework, lab readings, and research on the **robustness of transition control** for a tilt-rotor "
                 "UAM aircraft", "size": 20},
    ])
    d.image(s, sch["strip"], LEFT, 1.95, CONTENT_W, 2.55, alt="Hover, conversion and cruise configurations")
    cards = [("1", "Studies", "4 courses this semester\n2 lab textbooks"),
             ("2", "Research", "robustness of transition control:\nmodel, controller, simulation results"),
             ("3", "Winter plan", "wind-tunnel testing with the design\nteam · control fine-tuning")]
    bw, gap = 3.95, 0.25
    for i, (num, head, body) in enumerate(cards):
        x = LEFT + i * (bw + gap)
        mid = i == 1
        col = WHITE if mid else TEXT
        d.box(s, x, 4.65, bw, 1.25, [{"text": f"{num}  {head}", "size": 17, "bold": True, "color": WHITE if mid else GREEN},
                                     *({"text": t, "size": 12.5, "color": col} for t in body.split("\n"))],
              fill=GREEN if mid else WHITE, line=GREEN)
        if i < 2:
            d.arrow(s, x + bw + 0.02, 5.27, x + bw + gap - 0.02, 5.27, color=GREEN, width=2)
    d.rect(s, LEFT, 6.12, CONTENT_W, 0.02, GREEN)
    d.text(s, LEFT, 6.22, 8.6, 0.65, [
        {"text": "!!Alex Katuso Kiwaya!!   ·   Konkuk University", "size": 15},
        {"text": "Internal lab workshop · 2026 Fall semester (first semester)", "size": 12.5, "color": GREY},
    ], space_after=2)
    d.text(s, 9.2, 6.22, 3.65, 0.65, [{"text": "December 2026", "size": 15, "align": "r", "color": GREY}])

    # ======================================================================= 2 coursework
    s = d.slide("Coursework: Four Courses This Semester", """
(about 1.5 minutes)
Part 1, my studies. I took four courses this semester. Each card shows the main content from the syllabus, and the
green line at the bottom says where it shows up in my research.
UAM Design 1 is a design course built around a team project on a regional air mobility aircraft: concept selection
with decision methods such as AHP, QFD and TOPSIS, then initial sizing, aerodynamics, stability and tail sizing,
weight, propulsion and mission performance. The stability and tail-sizing part is directly relevant: in my aircraft
the V-tail is the only pitch effector in cruise, and its authority sets the edge of the transition corridor.
UAM Motor Design is in electrical engineering. It goes from Maxwell's equations, Faraday's law and the Lorentz force
to permanent-magnet motors, BLDC and BLAC drives, and motor specifications for UAM. In my model the motor and
battery equations set the maximum rotor speed, and therefore the thrust reserve the controller works with.
Introduction to Space Drones covers drone types and flight principles, rotary and flapping flight, energy storage
and power conversion, orbital dynamics, vibration and reliability. Rotor flight principles and the reliability view
are what I use.
Research Ethics: research integrity and honest reporting. In practice this is why my results state openly which
data are unconfirmed and which settings are my own choices.
Status: the courses finish in week 16; final presentations, the motor-design assignment and final exams fall
between 7 and 19 December.
[Presenter: adjust the Research Ethics card to the actual course content if needed.]""")
    courses = [
        ("UAM Design 1", "Aerospace & Mobility Eng.",
         ["RAM concept & mission; AHP, QFD, TOPSIS", "Initial sizing, constraint analysis",
          "Aerodynamics; **stability: X-plot, tail sizing, controllability**", "Weight, propulsion, mission performance",
          "Team project: concept → sizing → final design"],
         "tail sizing and controllability ↔ V-tail pitch authority, static margin (12 % MAC)"),
        ("UAM Motor Design", "Electrical & Electronic Eng.",
         ["Maxwell, Faraday, Lorentz force → torque", "PM motors: 3-phase winding, rotating field",
          "**BLDC / BLAC** motors and drives", "UAM drive motors: specs, materials, structure",
          "Assignment: PM-motor applications (papers, patents)"],
         "motor + battery model (K_v, K_t, back-EMF) sets the rotor-speed ceiling and thrust reserve"),
        ("Intro. to Space Drones", "Aerospace & Mobility Eng.",
         ["Drone types, **flight principles**", "Rotary and flapping flight (Mars)",
          "Energy storage, power conversion", "Orbital dynamics; vibration analysis",
          "Reliability in extreme environments"],
         "rotor flight principles; reliability view of actuators and control margins"),
        ("Research Ethics", "Graduate school",
         ["Research integrity", "Honest data handling and reporting", "Authorship and citation"],
         "unconfirmed data and my own design choices are labelled as such in every result"),
    ]
    cw, cg = 2.95, 0.167
    for i, (name, dept, topics, use) in enumerate(courses):
        x = LEFT + i * (cw + cg)
        d.rect(s, x, 1.05, cw, 4.6, WHITE, line=GREEN)
        d.text(s, x, 1.05, cw, 0.72, [{"text": name, "bold": True, "size": 15, "color": WHITE, "align": "c"},
                                      {"text": dept, "size": 11, "color": "E8F2E3", "align": "c"}],
               fill=GREEN, shape=MSO_SHAPE.RECTANGLE, anchor="m", space_after=0)
        d.text(s, x + 0.05, 1.85, cw - 0.1, 2.55, [{"text": t, "bullet": True} for t in topics], size=12, space_after=4)
        d.text(s, x + 0.08, 4.42, cw - 0.16, 1.15, [f"**→ In my research:** {use}"], size=11.5, fill=LIGHT_GREEN,
               shape=MSO_SHAPE.RECTANGLE, anchor="m", inset=0.08, space_after=0)
    d.text(s, LEFT, 5.75, CONTENT_W, 0.45, [
        "!!Status:!! courses run to week 16 · UAM Design final presentation 7–12 Dec · motor-design assignment due 13 Dec "
        "· final exams / final project 14–19 Dec"], size=12.5, color=GREY)
    d.callout(s, LEFT, 6.25, CONTENT_W, 0.62, "the courses cover the three disciplines the transition problem joins: "
                                              "aircraft design and stability, electric propulsion, and rotor flight.",
              size=13.5)
    tracker(d, s, 1)

    # ======================================================================= 3 textbooks
    s = d.slide("Lab Reading: Flight Dynamics and Control", """
(about 1.5 minutes)
The lab gave me two textbooks, and they are the methodological backbone of my research.
Napolitano, Aircraft Dynamics: From Modeling to Simulation, is about building the model: aerodynamic forces and
moments, stability and control derivatives, the equations of motion in body axes, small-perturbation linearisation,
and the longitudinal and lateral modes. From it I took the wing and V-tail aerodynamic model with downwash and tail
pitch damping, and the way of reading open-loop modes: that is how I found that my aircraft is open-loop unstable in
the rotor-borne half of the corridor.
Stevens, Lewis and Johnson, Aircraft Control and Simulation, is about using the model: trim, linearisation,
simulation, classical control design with cascaded loops, robustness and frequency-domain analysis, and atmospheric
turbulence. From it I took the trim and linearisation procedure, the cascaded design with an inner pitch loop about
four times faster than the height loop, loop-at-a-time gain and phase margins, and the Dryden turbulence model.
The chain at the bottom is the order in which the two books are used in my work: modelling, equations of motion, trim
and linearisation, then control design and robustness checks.
Possible question: why PID and not LQR or nonlinear dynamic inversion? Answer: the scheduled PID with allocation is
the baseline that every other method should be compared against; it is simple to certify and tune, and the results
show where it runs out of margin. Model-based methods from Stevens et al. are a candidate for the fine-tuning phase.""")
    books = [
        ("M. R. Napolitano", "Aircraft Dynamics: From Modeling to Simulation", "Wiley, 2012",
         ["Aerodynamic forces and moments; stability and control derivatives",
          "Equations of motion in body axes; Euler angles",
          "Small-perturbation linearisation; longitudinal and lateral modes"],
         ["Wing and V-tail model with downwash and **tail pitch damping**",
          "Open-loop modes: unstable in **168 of 283** corridor cells"]),
        ("B. L. Stevens, F. L. Lewis, E. N. Johnson", "Aircraft Control and Simulation", "3rd ed., Wiley, 2016",
         ["Trim, linearisation and simulation tools",
          "Classical control design: cascaded loops, stability augmentation",
          "Robustness, frequency-domain margins; atmospheric turbulence"],
         ["**Trim solver** and linearised plant at every corridor cell",
          "**Cascaded PID**, gain and phase margins, **Dryden** turbulence"]),
    ]
    bw = 6.05
    for i, (auth, ttl, pub, topics, applied) in enumerate(books):
        x = LEFT + i * (bw + 0.25)
        d.rect(s, x, 1.05, bw, 3.75, WHITE, line=GREEN)
        d.text(s, x, 1.05, bw, 0.85, [{"text": ttl, "bold": True, "size": 15.5, "color": WHITE},
                                      {"text": f"{auth} · {pub}", "size": 11.5, "color": "E8F2E3"}],
               fill=GREEN, shape=MSO_SHAPE.RECTANGLE, anchor="m", inset=0.15, space_after=1)
        d.text(s, x + 0.1, 1.98, bw - 0.2, 0.32, "!!Topics studied!!", size=13, check=False)
        d.text(s, x + 0.1, 2.3, bw - 0.2, 1.2, [{"text": t, "bullet": True} for t in topics], size=12.5, space_after=3)
        d.text(s, x + 0.1, 3.55, bw - 0.2, 1.2, ["!!Applied in my research!!"] +
               [{"text": t, "bullet": True} for t in applied], size=12.5, space_after=3, fill=LIGHT_GREEN,
               shape=MSO_SHAPE.RECTANGLE, inset=0.12)
    chain = [("Aerodynamic modelling", "Napolitano"), ("Equations of motion", "Napolitano · Stevens et al."),
             ("Trim & linearisation", "Stevens et al."), ("Control design", "Stevens et al."),
             ("Robustness checks", "Stevens et al.")]
    cw, cg = 2.3, 0.21
    for i, (t, src) in enumerate(chain):
        x = LEFT + i * (cw + cg)
        d.box(s, x, 5.0, cw, 0.6, t, fill=AMBER if i == 4 else WHITE, line=AMBER_LINE if i == 4 else GREEN, size=12.5,
              bold=True)
        d.text(s, x, 5.62, cw, 0.3, [{"text": src, "align": "c"}], size=10.5, color=GREY)
        if i < 4:
            d.arrow(s, x + cw + 0.02, 5.3, x + cw + cg - 0.02, 5.3, color=GREEN, width=2)
    d.callout(s, LEFT, 6.25, CONTENT_W, 0.62, "Napolitano gave me how to build the model; Stevens et al. how to trim, "
                                              "control and stress-test it.", size=13.5)
    tracker(d, s, 1)

    # ======================================================================= 4 equations from theory
    s = d.slide("From Theory to My Model: Key Equations", """
(about 1.5 minutes)
This slide closes Part 1 by showing concretely where the studies enter the research: five groups of equations,
where each comes from, and what it does in my study.
Row 1, rigid-body longitudinal motion: Newton and Euler in the vertical plane, from the textbooks. This is the
simulation model, integrated with fourth-order Runge-Kutta at 10 ms.
Row 2, aerodynamics: linear lift below stall and the tail angle of attack including the pitch-rate term q times the
tail arm, which gives pitch damping, minus the wing downwash. This decides how much pitch authority the V-tail has.
Row 3, the motor and battery: torque proportional to rotor speed squared, current from the torque constant,
voltage from back-EMF. These are the motor-design course equations, and they set the maximum rotor speed.
Row 4, trim and linearisation: steady flight is a root of the dynamics; the Jacobians A and B are the linear model.
Trim builds the transition corridor and the controller's feedforward; B is used by the control allocation.
Row 5, stability and disturbances: the closed loop is stable when all eigenvalues are in the left half plane, with
at least 6 dB gain margin and 45 degrees phase margin; the Dryden filter generates the turbulence for the
robustness tests.""")
    rows = [
        ("Rigid-body motion", [r"m\,\dot V_x = F_x,\quad m\,\dot V_z = F_{up} - m g,\quad I_{yy}\,\dot q = M"],
         "3-DOF simulation (RK4, 10 ms)", "Napolitano; Stevens et al."),
        ("Wing and V-tail", [r"C_L = C_{L0} + a\,\alpha,\qquad \alpha_t = \mathrm{atan2}(w + q\,l_t,\ u) - \varepsilon"],
         "pitch authority, tail damping", "Napolitano"),
        ("Motor and battery", [r"Q = k_Q\,\omega^{2},\quad I = \frac{Q}{K_t} + I_0,\quad V_m = \frac{\mathrm{rpm}}{K_v} + I R_m"],
         "rotor-speed ceiling, thrust reserve", "UAM Motor Design"),
        ("Trim, linearisation", [r"\mathbf{f}(\mathbf{x}^*, \mathbf{u}^*) = 0,\qquad \delta\dot{\mathbf{x}} = \mathbf{A}\,\delta\mathbf{x} + \mathbf{B}\,\delta\mathbf{u},\quad \mathbf{A} = \frac{\partial \mathbf{f}}{\partial \mathbf{x}},\ \mathbf{B} = \frac{\partial \mathbf{f}}{\partial \mathbf{u}}"],
         "corridor, feedforward, allocation", "Stevens et al."),
        ("Stability, turbulence", [r"\max\,\mathrm{Re}\,\lambda(\mathbf{A}_{cl}) < 0,\quad \mathrm{GM} \geq 6\ \mathrm{dB},\ \mathrm{PM} \geq 45^\circ,\quad "
                                   r"H_u(s) = \sigma_u\sqrt{2L_u/\pi V}\ /\ (1 + s\,L_u/V)"],
         "robustness tests", "Stevens et al.; MIL-F-8785C"),
    ]
    d.text(s, LEFT, 1.02, 2.4, 0.3, "!!Topic!!", size=12.5, color=GREY)
    d.text(s, 3.05, 1.02, 6.5, 0.3, "!!Equation!!", size=12.5, color=GREY)
    d.text(s, 9.85, 1.02, 3.0, 0.3, "!!Used for · source!!", size=12.5, color=GREY)
    rh, y0 = 0.95, 1.35
    for i, (topic, eqs, use, src) in enumerate(rows):
        y = y0 + i * rh
        d.rect(s, LEFT, y, CONTENT_W, rh - 0.08, LIGHT_GREEN if i % 2 == 0 else LIGHT_GREY)
        d.text(s, LEFT + 0.05, y, 2.4, rh - 0.08, [f"!!{topic}!!"], size=13.5, anchor="m", space_after=0)
        ext = d.eq_extent(eqs, 15, max_w=6.6)
        d.eq(s, eqs, 3.05, y + (rh - 0.08 - ext) / 2, size=15, max_w=6.6)
        d.text(s, 9.85, y, 3.0, rh - 0.08, [{"text": use, "bold": True, "color": GREEN}, {"text": src, "italic": True,
                                                                                       "color": GREY, "size": 11.5}],
               size=12.5, anchor="m", space_after=1)
    d.callout(s, LEFT, 6.25, CONTENT_W, 0.62, "every equation in the research model traces back to a course or a lab "
                                              "textbook.", size=13.5)
    tracker(d, s, 1)

    # ======================================================================= 5 problem + research question
    path = [r for r in DATA["paths"]["forward"] if r["V"] <= 22.5]
    V = [r["V"] for r in path]
    s = d.slide("Research Problem: Control Through the Transition", """
(about 1.5 minutes)
Part 2, my research. The aircraft is a 14.3 kg tilt-rotor demonstrator: four rotors, the front pair tilts from
vertical to horizontal, the rear pair is fixed and stops in cruise, and a V-tail controls pitch in cruise.
Why is transition a control problem? The chart shows how much pitch acceleration each effector produces for a fixed
command step, along the forward transition path. In hover, pitch comes only from the difference between front and
rear rotor thrust. As speed builds, the rear rotors spin down and stop, and the V-tail grows with dynamic pressure
until it is the only pitch effector. So the controller must hand pitch authority from the rotors to the tail while
flying.
At the same time, the wing goes from a download in hover to carrying all the weight in cruise, and the aircraft is
open-loop unstable over much of the envelope: 168 of the 283 usable cells, with times to double as short as about
half a second. Near the low-speed edge the wing is close to stall.
So my research question is about robustness: does a gain-scheduled PID with control allocation keep the aircraft
safe through the whole transition, not only in calm air with a perfect model, but with gusts, turbulence and model
errors?
Possible question: why is the model longitudinal only? Answer: transition is a symmetric manoeuvre, so pitch, speed
and height are the critical axes. Roll and yaw are zero by construction; lateral gusts and crosswind need a 6-DOF
extension, which is planned after the measured data are available.""")
    d.xy_chart(s, LEFT, 1.0, 6.9, 4.3, [
        {"name": "Front rotors (+100 rad/s)", "x": V, "y": [r["qdot_front"] for r in path], "color": S_BLUE},
        {"name": "Rear rotors (+100 rad/s)", "x": V, "y": [r["qdot_rear"] for r in path], "color": S_ORANGE},
        {"name": "V-tail (+10°)", "x": V, "y": [r["qdot_tail"] for r in path], "color": S_TEAL},
    ], title="Pitch acceleration per command step, forward path (rad/s²)", x_title="True airspeed (m/s)",
        y_title="Pitch acceleration (rad/s²)", x_range=(0, 22.5), y_range=(-10, 8), x_major=2.5, y_major=2)
    d.caption(s, LEFT, 5.32, 6.9, "From the control-effectiveness matrix B(V, e) along the 25 m/s forward path.")
    d.text(s, 7.65, 1.05, 5.2, 0.35, "!!Why transition is hard to control!!", size=14.5)
    d.text(s, 7.65, 1.45, 5.2, 3.0, [
        {"text": "**Pitch effector changes:** rotor thrust difference (hover) → V-tail (cruise); rear rotors stop",
         "bullet": True},
        {"text": "**Lift moves** from rotors to wing: wing −24 % of weight in hover → 111 % in cruise", "bullet": True},
        {"text": "**Open-loop unstable** in 168 of 283 usable cells (time to double ≈ 0.5 s)", "bullet": True},
        {"text": "**Narrow margins** at low speed: wing near stall, little deceleration capability", "bullet": True},
    ], size=13.5, space_after=6)
    d.text(s, 7.65, 3.85, 5.2, 0.85, [
        {"text": "14.3 kg tilt-rotor demonstrator · 4 rotors (front pair tilts) · 2 m wing · V-tail", "color": GREY}],
           size=12, fill=LIGHT_GREY, shape=MSO_SHAPE.RECTANGLE, anchor="m", inset=0.12)
    d.callout(s, LEFT, 5.7, CONTENT_W, 1.15, "how robust is a gain-scheduled PID controller with control allocation "
                                             "through the whole transition, hover ↔ cruise, against gusts, turbulence "
                                             "and model errors it does not know about?", size=15,
              label="Research question: ")
    tracker(d, s, 2)

    # ======================================================================= 6 method
    s = d.slide("Method: From Aircraft Data to Robustness Tests", """
(about 1.5 minutes)
The method is a chain of five steps, the top row. Each step feeds the next, and all of it is scripted, so when the
input data change the whole chain can be rerun.
Step 1, aircraft data: the configuration file and the wind-tunnel thrust table for the rotors.
Step 2, a physics model in the vertical plane: rotors, wing with slipstream, V-tail with downwash, fuselage, motors,
battery and actuator dynamics. The state has ten entries: position, height, two velocities, pitch and pitch rate,
plus the four actuator states.
Step 3, trim and control margins: at 1159 grid points of airspeed and rotor angle I solve for steady flight; 752 can be
trimmed and 566 keep every control margin. That is the usable transition corridor.
Step 4, the controller: gain-scheduled PID with control allocation, built from the trim tables.
Step 5, the robustness tests, which are the core of the research.
The equations at the bottom are the model state, the equations of motion and the trim condition. The table on the
right is the main aircraft data.
Possible question: how is the model validated? Answer: not yet against experiment. That is exactly the purpose of
the winter wind-tunnel tests in Part 3; the validation script is already able to take measured data.""")
    steps = [("1", "Aircraft data", "configuration file,\nwind-tunnel thrust table"),
             ("2", "3-DOF model", "rotors, wing + slipstream,\nV-tail, motors, actuators"),
             ("3", "Trim & margins", "1159 points → 752 trimmable\n→ 566 usable (corridor)"),
             ("4", "Controller", "scheduled PID +\ncontrol allocation"),
             ("5", "Robustness tests", "stability, gusts,\nMonte Carlo")]
    bw, gap = 2.3, 0.21
    for i, (num, head, body) in enumerate(steps):
        x = LEFT + i * (bw + gap)
        hl = i == 4
        d.box(s, x, 1.08, bw, 1.45, [{"text": f"{num}  {head}", "size": 14.5, "bold": True, "color": WHITE if hl else GREEN},
                                     *({"text": t, "size": 11.5, "color": WHITE if hl else TEXT} for t in body.split("\n"))],
              fill=GREEN if hl else WHITE, line=GREEN)
        if i < 4:
            d.arrow(s, x + bw + 0.02, 1.8, x + bw + gap - 0.02, 1.8, color=GREEN, width=2)
    d.flow(s, LEFT, 2.75, 7.6, 3.4, [
        ("h", "State and equations of motion (vertical plane)"),
        ("eq", [r"\mathbf{x} = [\,x_N,\ h,\ V_x,\ V_z,\ \theta,\ q,\ \omega_f,\ \omega_r,\ \delta_t,\ \delta\,]^{\mathsf{T}}",
                r"m\,\dot V_x = F_x,\qquad m\,\dot V_z = F_{up} - m g,\qquad I_{yy}\,\dot q = M",
                r"F_x =T_f \sin(\delta-\theta) - T_r\sin\theta + X\cos\theta + Z\sin\theta",
                r"F_{up} = T_f \cos(\delta-\theta) + T_r\cos\theta + X\sin\theta - Z\cos\theta"], 15),
        ("h", "Trim: steady level flight at each (V, e)"),
        ("eq", [r"\mathbf{r}(\theta, \omega_f, \omega_r, \delta_t;\ V, e) = \left[\ \frac{a_x}{g},\ \frac{a_z}{g},\ \frac{M}{m g \bar c}\ \right]^{\mathsf{T}} = 0,\quad \Vert\mathbf{r}\Vert_\infty \leq 0.005"], 15),
    ], max_gap=0.2)
    d.table(s, 8.35, 2.8, 4.5, [["Aircraft (configured)", "Value"],
                                ["Mass, pitch inertia I_yy", f"{AC['mass']:.1f} kg, {AC['Iyy']:.1f} kg·m²"],
                                ["Wing span, area", f"{AC['span']:.1f} m, {AC['wing_area']:.1f} m²"],
                                ["Rotors", f"4 × {AC['prop_D']:.3f} m"],
                                ["RPM limit front / rear", f"{AC['front_rpm_limit']:.0f} / {AC['rear_rpm_limit']:.0f}"],
                                ["V-tail arm, travel", f"{AC['tail_arm']:.2f} m, ±22°"],
                                ["Tilt rate (front)", f"{AC['max_tilt_rate_deg_s']:.0f}°/s"]],
            col_w=[2.45, 2.05], size=12, row_h=0.37)
    d.callout(s, LEFT, 6.25, CONTENT_W, 0.62, "the whole chain is scripted: new measured data → rerun the corridor, "
                                              "the controller schedule and every robustness test.", size=13.5)
    tracker(d, s, 2)

    # ======================================================================= 7 static corridor
    s = d.slide("Transition Corridor: Where Controllable Flight Exists", """
(about 1.5 minutes)
The first result: the static transition corridor, in airspeed against front-rotor elevation (90 degrees is hover,
0 is cruise).
A point is trimmable if steady flight exists there: the blue line. It is usable only if it also keeps control
margins: 10 percent rotor-speed headroom, 5 degrees of V-tail travel, 5 degrees of pitch attitude, a 3 degree stall
margin, and at least 1 N m of pitch authority each way. That is the orange line, and it is the corridor the
controller is asked to fly.
The most important feature is the gap closure: the hover region and the wing-borne region connect at 71.7 degrees and
11.4 m/s, limited by the stall margin. Any transition must pass above that point, which is why the transition path
keeps the rotors high, at 70 to 75 degrees, until the wing has enough speed.
Wing-borne flight is usable from 19.3 m/s; the upper edges are set by rotor thrust, and they depend on the propeller
data, which still have to be confirmed. That is one of the reasons for the wind-tunnel tests.
Possible question: why define the corridor with margins instead of only trim? Answer: a trim point without reserve
cannot be controlled; the margins are the working room the controller needs to reject disturbances.""")
    d.image(s, fig("static_corridor.png"), LEFT, 1.0, 7.6, 4.6, align="l", alt="Static transition corridor")
    d.stat(s, 8.35, 1.05, 1.45, "1159", "grid points", value_size=26, color=GREY, h=0.95)
    d.stat(s, 9.85, 1.05, 1.45, "752", "trimmable", value_size=26, color=BLUE, h=0.95)
    d.stat(s, 11.35, 1.05, 1.5, "566", "usable", value_size=26, color=DARK_GREEN, h=0.95)
    d.table(s, 8.35, 2.1, 4.5, [["Control margin", "Requirement"],
                                ["Rotor speed", "10 % below limit"],
                                ["V-tail travel", "5° reserve of ±22°"],
                                ["Pitch attitude", "5° below 25°"],
                                ["Wing stall", "α ≤ 12° (V ≥ 7.9 m/s)"],
                                ["Pitch authority", "±1 N·m each way"]],
            col_w=[2.0, 2.5], size=12, row_h=0.36)
    d.text(s, 8.35, 4.4, 4.5, 1.3, [
        {"text": "Gap closes at **71.7°, 11.4 m/s** (stall margin)", "bullet": True},
        {"text": "Wing-borne flight usable from **19.3 m/s**", "bullet": True},
        {"text": "Upper edges set by **thrust** (provisional data)", "bullet": True},
    ], size=13, space_after=4)
    d.callout(s, LEFT, 5.8, CONTENT_W, 1.05, "a safe transition keeps the rotors high (≈ 70–75°) until the wing has "
                                             "≈ 15 m/s, then tilts down inside the band; the margins are the "
                                             "controller's working room.", size=14)
    tracker(d, s, 2)

    # ======================================================================= 8 control strategy (flowchart)
    s = d.slide("Control Strategy for a Robust Transition", """
(about 2 minutes)
This slide and the next are the core of my control work. This one is the strategy, as a flowchart; the next one is
the control law itself, equation by equation.
The strategy has two parts. The top row is done offline, from the model. First the static corridor: where trim
exists and every control margin is kept. Inside that corridor I place the transition path: the front-rotor angle as a
function of airspeed, and a speed profile whose acceleration never asks for more than half of what the aircraft can
deliver. And from the same model I store two tables over airspeed and rotor angle: the trim controls, u_trim, and the
local control-effectiveness matrix B.
The rest runs online, every 10 milliseconds. Follow the arrows. Guidance gives the speed, acceleration and height
references, and sets the rotor tilt from the measured airspeed. The outer loops, speed PI and height PID, ask for a
forward and a vertical acceleration. The force allocation uses B to decide how to produce them: pitch attitude, rotor
speeds or V-tail. The pitch command then passes the envelope protection: at most 20 degrees, and angle of attack at most
13.5 degrees above 8 m/s. The inner pitch PID asks for a pitch acceleration, and the moment allocation maps it onto
the front rotors, rear rotors and V-tail. Everything is added to the trim, clipped to the actuator limits, and sent to
the aircraft. The measured states close the loop.
The four boxes at the bottom are why I call it a robust transition strategy. One: the feedforward carries the
aircraft along the trim, so feedback only corrects small errors. Two: the allocation changes with B, so pitch authority
moves from the rotors to the V-tail without any mode switching. Three: the transition itself is planned with margin,
and protections keep the attitude and angle of attack in bounds. Four: anti-windup keeps the integrators from winding up
when an actuator saturates, and their authority is sized to absorb the model errors used in the Monte Carlo test.
Possible question: is the rotor tilt a feedback actuator? Answer: no. It follows the planned path as a function of
measured airspeed, never reverses, and moves at most at half the actuator rate. Using tilt as a feedback actuator is a
possible extension.""")
    navy_fill = "E8F0FA"
    # offline row
    oy, oh = 1.05, 0.66
    d.text(s, LEFT, oy, 1.3, oh, [{"text": "OFFLINE", "bold": True, "color": GREY, "align": "c"},
                                  {"text": "from the model", "size": 10.5, "color": GREY, "align": "c"}],
           size=12, fill=LIGHT_GREY, shape=MSO_SHAPE.RECTANGLE, anchor="m", space_after=0)
    off = [("Static corridor", "trim + control margins (566 cells)"),
           ("Transition schedule", "path e(V) · speed profile a ≤ ½ a_max"),
           ("Schedule tables", "trim u_trim(V, e) · effectiveness B(V, e)")]
    ow, og = 3.35, 0.45
    ox = [LEFT + 1.4 + i * (ow + og) for i in range(3)]
    for i, (head, body) in enumerate(off):
        d.box(s, ox[i], oy, ow, oh, [{"text": head, "bold": True, "size": 12.5}, {"text": body, "size": 10.5}],
              fill=LIGHT_GREY, line=LINE_GREY)
        if i < 2:
            d.arrow(s, ox[i] + ow + 0.02, oy + oh / 2, ox[i] + ow + og - 0.02, oy + oh / 2, color=GREY, width=1.75)

    # online loop: row A left -> right, row B right -> left
    ay, by, bh = 2.05, 3.55, 0.92
    bw, gap = 2.6, 0.65
    bx = [LEFT + i * (bw + gap) for i in range(4)]
    row_a = [("① Guidance", ["V_ref(t), a_ref, h_ref", "tilt e_cmd = e_path(V)"], WHITE, GREEN),
             ("② Outer loops", ["speed PI, height PID", "→ a_x, a_z"], LIGHT_GREEN, GREEN),
             ("③ Force allocation", ["B⁺·[a_x, a_z, 0]", "→ θ_cmd, Δu_F"], LIGHT_GREEN, GREEN),
             ("④ Envelope protection", ["θ_cmd ≤ 20°", "α ≤ 13.5° (V ≥ 8 m/s)"], AMBER, AMBER_LINE)]
    row_b = [("⑧ Aircraft", ["actuators + nonlinear", "3-DOF model, gusts"], navy_fill, BLUE),
             ("⑦ Command", ["u = u_trim + Δu_F + Δu_M", "clip · anti-windup"], LIGHT_GREEN, GREEN),
             ("⑥ Moment allocation", ["B⁺·[0, 0, q̇_dem]", "→ Δu_M (ω_f, ω_r, δ_t)"], LIGHT_GREEN, GREEN),
             ("⑤ Pitch loop PID", ["θ_cmd − θ, q", "→ q̇_dem"], LIGHT_GREEN, GREEN)]
    for row, y in ((row_a, ay), (row_b, by)):
        for i, (head, body, fill, line) in enumerate(row):
            d.box(s, bx[i], y, bw, bh, [{"text": head, "bold": True, "size": 13},
                                        *({"text": t, "size": 11} for t in body)], fill=fill, line=line)
    for i in range(3):
        d.arrow(s, bx[i] + bw + 0.02, ay + bh / 2, bx[i + 1] - 0.02, ay + bh / 2, color=GREEN, width=2)
        d.arrow(s, bx[i + 1] - 0.02, by + bh / 2, bx[i] + bw + 0.02, by + bh / 2, color=GREEN, width=2)
    d.arrow(s, bx[3] + bw / 2, ay + bh + 0.02, bx[3] + bw / 2, by - 0.02, color=GREEN, width=2)
    mid = (ay + bh + by) / 2
    # force increments go straight to the command sum
    d.polyline_arrow(s, [(bx[2] + 0.45, ay + bh + 0.02), (bx[2] + 0.45, mid), (bx[1] + bw - 0.45, mid),
                         (bx[1] + bw - 0.45, by - 0.02)], color=GREEN, width=1.5)
    d.text(s, bx[1] + bw + 0.02, mid - 0.27, gap + 0.4, 0.25, [{"text": "Δu_F", "align": "c"}], size=10.5,
           color=DARK_GREEN, check=False)
    # measured feedback: aircraft -> guidance and loops
    d.arrow(s, bx[0] + bw / 2, by - 0.02, bx[0] + bw / 2, ay + bh + 0.02, color=GREY, width=1.5, dash=True)
    d.text(s, bx[0] + bw / 2 + 0.08, mid - 0.14, 2.4, 0.28, "measured V, h, ḣ, θ, q, α", size=10.5, color=GREY,
           check=False)
    # schedule tables feed the allocation and the command (dashed, from the offline row)
    ym = (oy + oh + ay) / 2
    d.polyline_arrow(s, [(ox[2] + 0.5, oy + oh + 0.02), (ox[2] + 0.5, ym), (bx[2] + bw / 2, ym),
                         (bx[2] + bw / 2, ay - 0.02)], color=GREY, width=1.25, dash=True)
    d.text(s, ox[2] + 0.6, oy + oh + 0.01, 3.0, 0.3, "u_trim, B looked up at measured (V, e)", size=10.5,
           color=GREY, check=False)
    d.polyline_arrow(s, [(ox[1] + 0.5, oy + oh + 0.02), (ox[1] + 0.5, ym), (bx[0] + bw / 2, ym),
                         (bx[0] + bw / 2, ay - 0.02)], color=GREY, width=1.25, dash=True)
    d.text(s, ox[1] + 0.6, oy + oh + 0.01, 2.0, 0.3, "references", size=10.5, color=GREY, check=False)

    # robustness mechanisms
    mech = [("Scheduled feedforward", "u_trim(V, e) carries the aircraft along the trim; feedback only fixes small errors"),
            ("Allocation from B(V, e)", "pitch authority moves from rotor thrust to V-tail; no mode switching"),
            ("Planned margins + protection", "path inside the corridor, a ≤ ½ capability; θ and α limits"),
            ("Anti-windup", "integrators held when saturated; sized for ±10 % mass and thrust errors")]
    mw, mg, my = 2.95, 0.183, 4.78
    for i, (head, body) in enumerate(mech):
        x = LEFT + i * (mw + mg)
        b = d.text(s, x, my, mw, 1.2, [{"text": head, "bold": True, "color": GREEN, "size": 13.5}, {"text": body}],
                   size=12.5, fill=WHITE, shape=MSO_SHAPE.RECTANGLE, inset=0.1, space_after=3)
        b.line.color.rgb = rgb(GREEN)
    d.callout(s, LEFT, 6.25, CONTENT_W, 0.62, "one constant set of PID gains; the transition is handled by the "
                                              "schedule (feedforward + allocation), not by switching controllers.",
              size=13.5, label="Strategy: ")
    tracker(d, s, 2)

    # ======================================================================= 9 control law (equations)
    s = d.slide("Control Law: Equations of the Transition Controller", """
(about 2 minutes)
Now the control law, in the same order as the flowchart, so the numbers in brackets match the blocks.
Equation 1 is the guidance. The path speed at each rotor angle sits a fixed fraction of the way across the usable band,
0.3 forward and 0.5 back, kept 10 percent away from either edge. The rotor-angle command follows the measured airspeed
along that path. The reference acceleration is the smallest of three limits: the nominal 1 m/s squared, half the
acceleration capability at that point, and what half the tilt rate allows; plus a jerk limit of 1 m/s cubed.
Equation 2, the outer loops: a speed PI and a height PID, both giving an acceleration demand.
Equation 3, the force allocation: the demand [a_x, a_z, 0] goes through the weighted, damped minimum-norm inverse of B.
The zero means the force allocation must not create a pitching moment. The first component changes the pitch command.
Equation 4, the protection: the pitch command is limited to 20 degrees, and above 8 m/s to the air-path angle plus
13.5 degrees, which limits the angle of attack. That sits between the 12-degree corridor limit and the 15-degree stall.
Equation 5, the inner pitch PID, with output pitch acceleration. Its gains come from a second-order design: 5 rad/s
and damping 0.8.
Equation 6, the moment allocation: the pitch-acceleration demand goes through the same inverse, now only over the three
moment effectors.
Equation 7: the final command is trim plus both increments, saturated. The allocation inverse is at the bottom: W
scales each effector to a unit move, so it chooses the smallest move, and the small damping lambda keeps it well behaved
when an effector has no effect, such as the V-tail in hover or a stopped rear rotor.
Anti-windup: the outer integrators stop when the pitch command or an actuator is limited, the pitch integrator when an
actuator is limited, and all three are bounded.
Possible question: why minimum-norm and not constrained allocation? Answer: it is simple and smooth across the
envelope; constrained or prioritised allocation is a candidate for the fine-tuning, for the saturated low-speed cases.""")
    lx, lw = LEFT, 8.0
    blocks = [
        ("h", "① Guidance: transition schedule"),
        ("eq", [r"V_{path}(e) = V_{low}(e) + f\,[V_{high}(e) - V_{low}(e)],\quad e_{cmd} = e_{path}(V),\quad |\dot e_{cmd}| \leq 0.5\,\dot e_{max}",
                r"a_{ref} = \min\,(\,a_{nom},\ 0.5\,a_{max}(V, e),\ 0.5\,\dot e_{max}\,/\,|de/dV|\,),\qquad |\dot a_{ref}| \leq 1\ \mathrm{m/s^3}"], 13.5),
        ("h", "② Outer loops   ③ Force allocation   ④ Protection"),
        ("eq", [r"a_x = a_{ref} + K_V e_V + K_{Vi}\int\, e_V\,dt,\qquad a_z = \ddot h_{ref} + K_h e_h + K_{hd}\,\dot e_h + K_{hi}\int\, e_h\,dt",
                r"[\,\Delta\theta,\ \Delta\mathbf{u}_F\,]^{\mathsf{T}} = \mathbf{B}^{+}\,[\,a_x,\ a_z,\ 0\,]^{\mathsf{T}},\qquad \theta_{cmd} = \theta_{trim} + \Delta\theta",
                r"-20^\circ \leq \theta_{cmd} \leq \min(20^\circ,\ \gamma_a + 13.5^\circ)\qquad (\alpha = \theta - \gamma_a \leq 13.5^\circ\ \ \mathrm{for}\ V \geq 8\ \mathrm{m/s})"], 13.5),
        ("h", "⑤ Pitch loop   ⑥ Moment allocation   ⑦ Command"),
        ("eq", [r"\dot q_{dem} = K_\theta(\theta_{cmd} - \theta) - K_q\,q + K_{\theta i}\int\,(\theta_{cmd} - \theta)\,dt,\qquad \Delta\mathbf{u}_M = \mathbf{B}_u^{+}\,[\,0,\ 0,\ \dot q_{dem}\,]^{\mathsf{T}}",
                r"\mathbf{u} = [\,\omega_f,\ \omega_r,\ \delta_t\,]^{\mathsf{T}} = \mathrm{sat}\left(\mathbf{u}_{trim}(V, e) + \Delta\mathbf{u}_F + \Delta\mathbf{u}_M\right)"], 13.5),
        ("h", "Allocation inverse and effectiveness matrix"),
        ("eq", [r"\mathbf{B}^{+} = \mathbf{W}\mathbf{B}_W^{\mathsf{T}}\left(\mathbf{B}_W\mathbf{B}_W^{\mathsf{T}} + \lambda\mathbf{I}\right)^{-1},\quad \mathbf{B}_W = \mathbf{B}\mathbf{W},\quad \mathbf{B}(V, e) = \partial\,[\,a_x,\ a_z,\ \dot q\,]\ /\ \partial\,[\,\theta,\ \omega_f,\ \omega_r,\ \delta_t\,]"], 13.5),
    ]
    d.flow(s, lx, 1.02, lw, 5.1, blocks, max_gap=0.14)
    d.table(s, 8.55, 1.05, 4.3, [["Parameter", "Value"],
                                 ["Pitch K_θ, K_q, K_θi", f"{G['pitch_p']:.0f}, {G['pitch_d']:.0f}, {G['pitch_i']:.0f}  (ω_n 5, ζ 0.8)"],
                                 ["Height K_h, K_hd, K_hi", f"{G['height_p']}, {G['height_d']}, {G['height_i']}  (≈ 1.3 rad/s)"],
                                 ["Speed K_V, K_Vi", f"{G['speed_p']}, {G['speed_i']}"],
                                 ["Weights W", "10°, 100 rad/s, 100 rad/s, 10°"],
                                 ["Damping λ", "10⁻⁴ × mean diag(B_W B_Wᵀ)"],
                                 ["Path fraction f", "0.3 forward · 0.5 back"],
                                 ["Edge margin", "10 % of band width"]],
            col_w=[1.85, 2.45], size=11, row_h=0.36)
    d.text(s, 8.55, 4.12, 4.3, 0.32, "!!Anti-windup (conditional integration)!!", size=12.5, check=False)
    d.text(s, 8.55, 4.45, 4.3, 1.65, [
        {"text": "Outer integrators held when **θ_cmd is limited** or an effector **saturates**", "bullet": True},
        {"text": "Pitch integrator held when an effector saturates", "bullet": True},
        {"text": "Bounded: 0.75 m/s², 3 m/s², 7.5 rad/s² of authority, enough for the Monte Carlo errors",
         "bullet": True},
    ], size=11.5, space_after=3)
    d.callout(s, LEFT, 6.25, CONTENT_W, 0.62, "PID gains are constant; airspeed V and rotor angle e enter only "
                                              "through u_trim(V, e) and B(V, e).",
              size=13.5, label="Gain scheduling: ")
    tracker(d, s, 2)

    # ======================================================================= 9 robustness test plan
    dry = DATA["dryden"]
    s = d.slide("Robustness Test Plan: Five Verification Cases", """
(about 1.5 minutes)
How do I test robustness? Five verification cases, in the table. All run on the full nonlinear model, closed loop.
Case 1, nominal transitions: hover to cruise and back at 20, 25 and 35 m/s, in calm air.
Case 2, stability margins: at every one of the 283 usable cells on the stability grid, I linearise plant and
controller, check the closed-loop eigenvalues, and break each actuator loop to get gain and phase margins.
Case 3, discrete gusts: the standard 1-minus-cosine gust, from four directions and with three durations, at every
cell; the largest amplitude the aircraft tolerates is found by bisection up to 5 m/s.
Case 4, Monte Carlo: 100 aircraft per condition, each with random errors in eleven physical parameters, such as
mass, CG, inertia, thrust, lift slope, stall angle and downwash. The controller does not know the errors. This runs
in calm air and in light and moderate Dryden turbulence, the equations at the bottom left.
Case 5, acceleration capability: how hard the aircraft can speed up or slow down at each cell; it sets the guidance
limits.
The pass criteria are on the right. I chose these myself, so they are open for discussion with the team.
Possible question: why these criteria? Answer: they are typical small-UAS values; the 0.5 s stall allowance
accepts brief gust-induced excursions; I would welcome the committee's view on them.""")
    d.table(s, LEFT, 1.05, CONTENT_W, [
        ["Case", "What is tested", "Size", "Measured"],
        ["1  Nominal transitions", "hover ↔ cruise at 20, 25, 35 m/s, calm air", "6 runs", "height error, α, pitch rate q"],
        ["2  Stability margins", "linearised closed loop at every usable cell", "283 cells", "eigenvalues, gain / phase margin"],
        ["3  Discrete gusts", "1 − cos, 4 directions × 3 durations (1, 2, 4 s)", "283 cells", "largest gust tolerated (≤ 5 m/s)"],
        ["4  Monte Carlo", "11 model-parameter errors + Dryden turbulence", "600 runs", "pass rate, peak α, Δh, q"],
        ["5  Acceleration capability", "quasi-steady trim with acceleration", "all cells", "a_max, a_min → guidance limits"]],
        col_w=[2.55, 4.6, 1.3, 3.9], size=12.5, row_h=0.4, align=["l", "l", "c", "l"])
    d.flow(s, LEFT, 3.6, 6.9, 2.55, [
        ("h", "Disturbance models"),
        ("eq", [r"w_g(t) = \frac{A}{2}\left[1 - \cos\frac{2\pi(t - t_0)}{T}\right],\qquad 0 \leq A \leq 5\ \mathrm{m/s}",
                r"H_u(s) = \sigma_u\sqrt{\frac{2L_u}{\pi V}}\,\frac{1}{1 + (L_u/V)\,s},\qquad \sigma_w = 0.1\,W_{20}"], 15),
        ("b", [{"text": f"Light / moderate (W₂₀ = 15 / 30 kt): σ_w = {dry['light']['sigma_w']:.2f} / "
                        f"{dry['moderate']['sigma_w']:.2f} m/s at 100 m", "bullet": True}], 12.5),
    ], max_gap=0.15)
    d.table(s, 7.65, 3.65, 5.2, [["Pass criterion", "Limit"],
                                 ["Pitch attitude", "|θ| ≤ 25°"],
                                 ["Height error", "≤ 3 m"],
                                 ["Wing stall (V ≥ 7.9 m/s)", "α > 15° for ≤ 0.5 s"],
                                 ["Gust recovery", "within 6 s to 1 m, 1 m/s"],
                                 ["Lost control (run stopped)", "|θ| > 60° or |Δh| > 20 m"]],
            col_w=[2.6, 2.6], size=12, row_h=0.36)
    d.callout(s, LEFT, 6.25, CONTENT_W, 0.62, "pass criteria and controller settings are my own choices "
                                              "(scripts/pass_criteria.py) and are open for review by the team.",
              size=13.5, label="Note: ")
    tracker(d, s, 2)

    # ======================================================================= 11 results (nominal, gusts, Monte Carlo)
    s = d.slide("Results: Nominal Flight, Gusts and Model Errors", """
(about 2.5 minutes)
The results of the robustness tests, on one slide, from easiest to hardest.
Left, cases 1 and 2, nominal flight. The six transitions, hover to cruise and back at 20, 25 and 35 m/s, all pass
and stay inside the usable corridor, solid lines forward, dashed back, with height error below 0.42 m. The linearised
closed loop is stable at all 283 usable cells with at least 6.8 dB gain margin and 47.8 degrees phase margin, although
168 of these cells are unstable without the controller. So one constant gain set does real stabilising work.
Middle, case 3, discrete gusts. The colour is the largest 1-minus-cosine gust tolerated from every direction and
duration. 83 percent of the corridor, 234 of 283 cells, rides out every 5 m/s gust. The weak spots are slow flight
near stall: the rotor-borne corner at 75 to 85 degrees and 7 to 15 m/s, where only the rotors can damp pitch.
Right, case 4, Monte Carlo: 100 transitions per bar, each aircraft with random errors in eleven model parameters that
the controller does not know. In calm air 99 percent pass in both directions; the one failure cannot hover within its
rotor limits at all. Light turbulence: 94 and 87 percent. Moderate turbulence: 58 and 47 percent. That is the open
weakness. The failing runs do not go unstable; they run out of margin: more than 3 m height error or a brief stall at
low speed, mostly in the back transition.
Possible question: what changes with a strict no-stall rule? Answer: the criterion allows up to 0.5 s above the stall
angle; with a strict rule the moderate-turbulence numbers are 45 and 29 percent.""")
    cw, cg, cy = 3.95, 0.25, 1.02
    cols = [LEFT + i * (cw + cg) for i in range(3)]
    heads = ["Cases 1–2  Nominal flight and stability", "Case 3  Discrete gusts (1 − cos, ≤ 5 m/s)",
             "Case 4  Monte Carlo (100 runs per bar)"]
    for x, head in zip(cols, heads):
        d.text(s, x, cy, cw, 0.4, [{"text": head, "bold": True, "color": WHITE, "align": "c"}], size=13,
               fill=GREEN, shape=MSO_SHAPE.RECTANGLE, anchor="m", space_after=0)
    iy, ih = 1.5, 2.75
    d.image(s, fig("dynamic/transitions/transitions_corridor.png"), cols[0], iy, cw, ih, align="c",
            alt="Closed-loop transition paths over the corridor")
    d.image(s, fig("dynamic/gusts/gust_corridor.png"), cols[1], iy, cw, ih, align="c", alt="Gust tolerance map")
    bar_chart(s, cols[2], iy, cw, ih, ["Calm", "Light turb.", "Moderate turb."],
              [("Hover → cruise", (99, 94, 58), S_BLUE), ("Cruise → hover", (99, 87, 47), S_ORANGE)],
              "Pass rate with model errors (%)", "Pass rate (%)", size=10)
    sy, sw = 4.38, (cw - 0.1) / 2
    stats = [[("6 / 6", "transitions pass", GREEN), ("283 / 283", "cells stable", DARK_GREEN)],
             [("99 %", "cells: every 2 m/s gust", GREEN), ("83 %", "cells: every 5 m/s gust", DARK_GREEN)],
             [("99 %", "calm air", GREEN), ("58 / 47 %", "moderate turbulence", S_RED)]]
    for x, pair in zip(cols, stats):
        for k, (v, l, c) in enumerate(pair):
            d.stat(s, x + k * (sw + 0.1), sy, sw, v, l, value_size=22, color=c, h=0.95, label_size=11)
    notes = ["Δh ≤ 0.42 m; margins ≥ 6.8 dB / 47.8°, though **168** cells are open-loop unstable",
             "Weak spot: **slow flight near stall** (75–85°, 7–15 m/s), where only the rotors damp pitch",
             "Failures are **margin exhaustion** (Δh > 3 m, brief stall), not instability"]
    for x, n in zip(cols, notes):
        d.text(s, x, 5.42, cw, 0.7, [n], size=12, fill=LIGHT_GREY, shape=MSO_SHAPE.RECTANGLE, anchor="m", inset=0.1,
               space_after=0)
    d.callout(s, LEFT, 6.25, CONTENT_W, 0.62, "stable everywhere and robust to model errors and light turbulence; "
                                              "moderate turbulence (58 % / 47 %) is the open weakness.", size=13.5,
              label="Honest read: ")
    tracker(d, s, 2)

    # ======================================================================= 13 findings + limitations
    s = d.slide("Research Findings and Current Limitations", """
(about 1.5 minutes)
To summarise Part 2.
Findings, left. A usable transition corridor exists and is connected from hover to cruise through 71.7 degrees and
11.4 m/s. The control allocation, built from the same physics as the corridor, hands pitch authority from the rotors
to the V-tail automatically, so one constant set of PID gains is enough. The controller stabilises an aircraft that
is open-loop unstable in most of the rotor-borne corridor, with margins at every cell. It is robust to model errors
and light turbulence, but not yet to moderate turbulence.
Limitations, right, in order of impact. The model is longitudinal only. The propeller thrust table implies a figure
of merit of about 3.4, which is physically impossible, so every thrust-limited corridor edge is provisional. The
pitch inertia is an estimate and the roll and yaw inertias are placeholders. Actuators are assumed and sensors are
ideal. And there is no experimental validation yet.
The tags show what the winter work addresses: the wind-tunnel tests resolve the propeller data and validate the
aerodynamic model; fine-tuning targets moderate turbulence. That leads to Part 3.""")
    d.text(s, LEFT, 1.05, 6.05, 0.36, "!!What the simulations show!!", size=15)
    d.text(s, LEFT, 1.45, 6.05, 3.6, [
        {"text": "**Corridor exists:** hover ↔ cruise connected through 71.7°, 11.4 m/s", "bullet": True},
        {"text": "**Allocation is the key:** pitch authority moves rotors → V-tail automatically; one constant gain set",
         "bullet": True},
        {"text": "**Stabilises** an aircraft open-loop unstable in 168 of 283 cells, with ≥ 6.8 dB / 47.8°", "bullet": True},
        {"text": "**Robust** to model errors (99 %) and light turbulence (94 % / 87 %)", "bullet": True},
        {"text": "**Not yet robust** in moderate turbulence (58 % / 47 %): margin exhaustion at low speed",
         "bullet": True},
    ], size=13.5, space_after=10)
    lim = [["Limitation", "Effect", "Winter work"],
           ["Propeller data: FM ≈ 3.4", "thrust edges provisional", "!!wind tunnel!!"],
           ["Aero model not validated", "wing, slipstream, V-tail", "!!wind tunnel!!"],
           ["Moderate turbulence", "58 % / 47 % pass", "!!fine-tuning!!"],
           ["I_yy estimate; I_xx, I_zz placeholders", "pitch-loop bandwidth", "pendulum test"],
           ["Longitudinal only (p = r = 0)", "no crosswind, lateral gusts", "6-DOF later"],
           ["Assumed actuators, ideal sensors", "margins optimistic", "bench data"]]
    d.text(s, 6.8, 1.05, 6.05, 0.36, "!!What bounds the result!!", size=15)
    d.table(s, 6.8, 1.45, 6.05, lim, col_w=[2.55, 2.0, 1.5], size=11.5, row_h=0.5)
    d.callout(s, LEFT, 5.3, CONTENT_W, 0.85, "in calm air and light turbulence, yes; a scheduled PID with control "
                                             "allocation keeps the aircraft inside its controllable corridor through "
                                             "the whole transition.", size=14, label="Answer so far: ")
    d.callout(s, LEFT, 6.3, CONTENT_W, 0.57, "the two largest gaps, propeller data and an unvalidated aero model, are "
                                             "exactly what the winter wind-tunnel tests address.", size=13.5,
              label="Bridge to Part 3: ")
    tracker(d, s, 2)

    # ======================================================================= 14 winter: wind tunnel
    s = d.slide("Winter Plan: Wind-Tunnel Testing with the Design Team", """
(about 1.5 minutes)
Part 3, the winter plan. I am shifting gears: from pure simulation to working with the design team on wind-tunnel
testing, so that the model rests on measured data.
The table lists the measurements I would ask for, and why each matters for control. These are a proposal, to be
agreed with the design team and fitted to the tunnel time they have.
First and most important: propeller thrust and torque against rotor speed and inflow speed, ideally at several tilt
angles. The current table implies an impossible figure of merit, so this fixes the thrust map, the motor currents and
the rotor-speed limits, and with them the upper corridor edges and the thrust reserve.
Second: the rotor in-plane force at incidence, which matters during conversion. Third: wing lift and drag with the
rotors running, to check the slipstream model and the hover download. Fourth: V-tail effectiveness and downwash,
which set the pitch authority in cruise and the CG sensitivity.
On the right, how the data flow back: measured data update the model, the scripted chain reruns the corridor and all
robustness tests, I compare old and new results, and then I fine-tune the controller where the margins changed.
Possible question: what if the tunnel cannot do powered tests at tilt angles? Answer: the propeller thrust and torque
test alone already removes the largest uncertainty; the rest can be prioritised.""")
    d.table(s, LEFT, 1.05, 7.75, [
        ["Proposed measurement", "Why (current gap)", "Updates in my study"],
        ["Propeller thrust & torque vs RPM, inflow, tilt", "table implies FM ≈ 3.4", "thrust map, RPM limits, upper edges"],
        ["Rotor in-plane force at incidence", "momentum theory only", "rotor forces in conversion"],
        ["Wing lift / drag with rotors running", "slipstream split assumed", "hover download, gap closure"],
        ["V-tail effectiveness and downwash", "a_t, η, k_ε assumed", "cruise pitch authority, CG limits"]],
        col_w=[3.1, 2.15, 2.5], size=12, row_h=0.62, align=["l", "l", "l"])
    d.text(s, LEFT, 4.25, 7.75, 0.35, "!!My role in the collaboration!!", size=14)
    d.text(s, LEFT, 4.6, 7.75, 1.5, [
        {"text": "Define the **test points the control study needs** (RPM, inflow, tilt, incidence) with the design team",
         "bullet": True},
        {"text": "Process the data into the model's **thrust and aerodynamic tables**", "bullet": True},
        {"text": "Report back which **design changes** move the corridor (e.g. CG, tail size)", "bullet": True},
    ], size=13, space_after=4)
    fx, fw = 8.6, 4.25
    loop = [("Wind-tunnel data", WHITE, GREEN), ("Update model tables", LIGHT_GREEN, GREEN),
            ("Rerun corridor + robustness suite", LIGHT_GREEN, GREEN), ("Compare with current results", LIGHT_GREEN, GREEN),
            ("Fine-tune controller", AMBER, AMBER_LINE)]
    for i, (t, fill, line) in enumerate(loop):
        y = 1.1 + i * 1.0
        d.box(s, fx, y, fw, 0.65, t, fill=fill, line=line, size=13, bold=i in (0, 4))
        if i < 4:
            d.arrow(s, fx + fw / 2, y + 0.65, fx + fw / 2, y + 1.0, color=GREEN, width=1.75)
    d.polyline_arrow(s, [(fx + fw, 5.42), (fx + fw + 0.2, 5.42), (fx + fw + 0.2, 1.42), (fx + fw, 1.42)],
                     color=GREY, width=1.25, dash=True)
    d.callout(s, LEFT, 6.25, CONTENT_W, 0.62, "measured propeller data removes the largest uncertainty in the "
                                              "corridor, and the scripted chain turns it into new results quickly.",
              size=13.5)
    tracker(d, s, 3)

    # ======================================================================= 15 timeline + summary
    s = d.slide("Winter Timeline, Control Fine-Tuning and Summary", """
(about 1.5 minutes)
The timeline for the winter, December to February. The dates are a proposal; the wind-tunnel slots will be set with
the design team.
First I finish the semester: final presentations, the assignment and the exams, up to 19 December. In the second half
of December I agree the test matrix with the design team. January is the wind-tunnel campaign. From mid-January I
update the model with the measured data and rerun the corridor and the robustness tests. February is control
fine-tuning, and at the end of February a progress report to my supervisor.
Fine-tuning, a little, on three targets from the results: more angle-of-attack margin in the back transition, a
faster rotor-driven height loop for gust rejection at low speed, and a study of gust feedforward from an air-data
sensor. The goal is to raise the moderate-turbulence pass rate without losing the stability margins.
To summarise the talk: my coursework and readings gave the theory and the data for the model; the simulations show
that a scheduled PID with control allocation flies the transition robustly in calm air and light turbulence; and the
winter plan replaces assumptions with wind-tunnel measurements and targets the moderate-turbulence weakness.
Thank you. I welcome your questions and suggestions.""")
    start, end = date(2026, 12, 7), date(2027, 2, 28)
    span = (end - start).days
    gx, gw, gy, rh = 4.0, 8.85, 1.38, 0.36

    def gxp(dd):
        return gx + (dd - start).days / span * gw
    for m0, m1, name in ((date(2026, 12, 7), date(2027, 1, 1), "December"), (date(2027, 1, 1), date(2027, 2, 1), "January"),
                         (date(2027, 2, 1), date(2027, 2, 28), "February")):
        d.text(s, gxp(m0), 1.03, gxp(m1) - gxp(m0), 0.3, [{"text": name, "align": "c", "bold": True}], size=12,
               fill=LIGHT_GREY, shape=MSO_SHAPE.RECTANGLE, anchor="m", space_after=0)
    tasks = [("Finish semester (presentations, exams)", date(2026, 12, 7), date(2026, 12, 19), GREY),
             ("Agree test matrix with design team", date(2026, 12, 14), date(2026, 12, 31), GREEN),
             ("Wind-tunnel testing (design team)", date(2027, 1, 4), date(2027, 1, 31), BLUE),
             ("Update model, rerun robustness suite", date(2027, 1, 18), date(2027, 2, 14), DARK_GREEN),
             ("Control fine-tuning", date(2027, 2, 1), date(2027, 2, 24), S_ORANGE),
             ("Progress report to supervisor", date(2027, 2, 22), date(2027, 2, 28), NAVY)]
    for i, (name, a, b, col) in enumerate(tasks):
        y = gy + i * (rh + 0.04)
        d.text(s, LEFT, y, 3.45, rh, [name], size=12, anchor="m", space_after=0)
        d.rect(s, gxp(a), y + 0.06, gxp(b) - gxp(a), rh - 0.12, col, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    for m in (date(2027, 1, 1), date(2027, 2, 1)):
        d.arrow(s, gxp(m), 1.35, gxp(m), gy + 6 * (rh + 0.04), color="D5DAE0", width=0.75, head=False, dash=True)
    d.caption(s, gx, gy + 6 * (rh + 0.04), gw, "Proposed dates; wind-tunnel slots to be set with the design team.",
              align="r")
    yb = 4.12
    d.text(s, LEFT, yb, 6.05, 0.34, "!!Control fine-tuning targets!!", size=14)
    d.text(s, LEFT, yb + 0.36, 6.05, 1.55, [
        {"text": "More **α margin** in the back transition (path, speed profile)", "bullet": True},
        {"text": "Faster **rotor-driven height loop** for low-speed gust rejection", "bullet": True},
        {"text": "**Gust feedforward** from air data (study)", "bullet": True},
        {"text": "Goal: raise moderate-turbulence pass rate, keep ≥ 6 dB / 45°", "italic": True, "color": GREY},
    ], size=13, space_after=3)
    d.text(s, 6.8, yb, 6.05, 0.34, "!!Summary!!", size=14)
    d.text(s, 6.8, yb + 0.36, 6.05, 1.55, [
        {"text": "**Studies:** courses and textbooks supplied the theory and data for the model", "bullet": True},
        {"text": "**Research:** scheduled PID + allocation is robust in calm air and light turbulence", "bullet": True},
        {"text": "**Winter:** wind-tunnel data replace assumptions; fine-tuning targets moderate turbulence",
         "bullet": True},
    ], size=13, space_after=3)
    d.text(s, LEFT, 6.18, CONTENT_W, 0.7, [{"text": "Thank you — questions and suggestions are welcome", "align": "c",
                                            "bold": True, "size": 19, "color": WHITE}],
           fill=GREEN, shape=MSO_SHAPE.RECTANGLE, anchor="m", space_after=0)
    tracker(d, s, 3)

    d.save(OUT)
    print(f"saved {OUT} ({d.count} slides)")
    for w in WARNINGS:
        print("WARNING", w)


if __name__ == "__main__":
    build()
