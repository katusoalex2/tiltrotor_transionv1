"""Build the 13-slide presentation of UAM Design 1, Report #2 (Aerodynamics and Performance Analysis) on the KADA template.

Content, tables and figures come from the report (translated from Korean to English). The figures are the report's
own images, extracted unchanged from the PDF into build/performance_figures/. Table values are copied as printed.
This deck is independent of the transition-control research.

Run with an environment that has python-pptx, matplotlib, pillow and lxml:
    python presentation/build_performance.py
Output: presentation/UAM_Design1_Report2_Performance.pptx
"""
from __future__ import annotations

from pathlib import Path

from pptx.enum.shapes import MSO_SHAPE

from deck_tools import CONTENT_W, GREEN, GREY, LEFT, LIGHT_GREEN, RIGHT, TEXT, WARNINGS, WHITE, Deck

HERE = Path(__file__).resolve().parent
BUILD = HERE / "build"
FIGS = BUILD / "performance_figures"
OUT = HERE / "UAM_Design1_Report2_Performance.pptx"
FOOTER = "UAM Design 1  ·  Report #2  ·  Aerodynamics and Performance Analysis"


def footer(d: Deck, s):
    d.text(s, LEFT, 7.02, 8.0, 0.3, FOOTER, size=11, color="9AA3AD", space_after=0)


def figure(d: Deck, s, name, x, y, w, h, caption, align="c", alt=""):
    """A report figure fitted in the box, its caption directly below. Returns the bottom of the caption."""
    _, (px, py, pw, ph) = d.image(s, FIGS / name, x, y, w, h, align=align, alt=alt or caption)
    d.caption(s, x, py + ph + 0.03, w, caption, align="c")
    return py + ph + 0.33


def table(d: Deck, s, x, y, w, rows, caption, row_h=0.32, size=12, center=False, **kw):
    """A report table with its caption below (as in the report). Returns the bottom of the caption.
    center=True centres every column (tables of symbols and values, without a label column)."""
    if center:
        kw["align"] = ["c"] * len(rows[0])
    d.table(s, x, y, w, rows, row_h=row_h, size=size, **kw)
    yb = y + row_h * len(rows)
    d.caption(s, x, yb + 0.03, w, caption, align="c")
    return yb + 0.33


def build():
    d = Deck(HERE / "template" / "slide_template.pptx", BUILD / "equations")

    # ======================================================================= 1 title
    s = d.slide("Aerodynamics and Performance Analysis", """
(about 1 minute)
Good morning. This is our second report for UAM Design 1: the aerodynamics and performance analysis of our
Lift+Cruise UAM aircraft.
In Report 1 we set the mission and requirements and sized the aircraft. Now that the geometry is fixed, we can
calculate the aerodynamic coefficients instead of assuming them, and check the performance against the requirements.
The talk follows the four steps at the top: aerodynamics (lift, drag and L/D), level-flight power and speed range,
range and endurance, and finally climb performance, ceilings and the flight envelope.""", title_size=30)
    d.text(s, LEFT, 1.1, 8.7, 0.5, [{"text": "**UAM Design 1  ·  Report #2**", "size": 22}])
    d.text(s, LEFT, 1.62, 8.7, 0.85, [{"text": "Performance analysis of a **Lift+Cruise UAM**: aerodynamic "
                                               "characteristics, level flight, range and endurance, climb and flight "
                                               "envelope", "size": 17}])
    steps = ["Aerodynamics\nlift · drag · L/D", "Level flight\npower · speed range", "Range &\nendurance",
             "Climb · ceilings\nflight envelope"]
    bw, gap = 1.95, 0.27
    for i, t in enumerate(steps):
        x = LEFT + i * (bw + gap)
        lines = t.split("\n")
        d.box(s, x, 2.75, bw, 0.95, [{"text": lines[0], "bold": True, "color": GREEN, "size": 13.5},
                                     *({"text": l, "size": 12} for l in lines[1:])], fill=WHITE, line=GREEN)
        if i < 3:
            d.arrow(s, x + bw + 0.02, 3.22, x + bw + gap - 0.02, 3.22, color=GREEN, width=2)
    table(d, s, LEFT, 4.15, 8.6, [
        ["Professor", "Prof. Kim Sang-ho"],
        ["Department", "Aerospace and Mobility Engineering, Konkuk University"],
        ["Team", "Kwak In-yong  ·  Alex Katuso Kilwaya  ·  Yang Jun-hyeok"],
        ["Date", "23 October 2026"],
    ], "Report cover information", row_h=0.4, size=13, header=False, col_w=[1.6, 7.0], bold_first_col=True,
        align=["l", "l"])
    d.image(s, FIGS / "konkuk_seal.png", 9.45, 1.25, 3.2, 3.2, alt="Konkuk University seal")
    d.text(s, 9.2, 4.6, 3.7, 0.5, [{"text": "Konkuk University", "size": 15, "bold": True, "align": "c", "color": GREEN}])
    footer(d, s)

    # ======================================================================= 2 overview
    s = d.slide("Overview: From Sizing to Performance Analysis", """
(about 1.5 minutes)
In Report 1 we set the mission and performance requirements, sized a Lift+Cruise UAM, chose the propulsion and
energy system, and estimated the weight and main dimensions.
Table 1 is the baseline for this report: 2,699 kg final mass, 27.862 m2 wing reference area, a Rolls-Royce
250-B17F/2 engine with 283.366 kW shaft power, 39.835 kg total fuel of which 16.960 kg is cruise fuel, and the
required cruise at 450 m altitude and 160 km/h.
Because the geometry is now mostly fixed, the aerodynamic coefficients that were assumed in sizing can be calculated,
and we evaluate how the performance changes.
We analysed the cruise and climb segments of the mission: steady level flight and steady climb. The aerodynamic
analysis gives the minimum power required; the propulsion analysis gives the power available. With both we
calculate range, endurance and rate of climb, and finally draw the flight envelope.""")
    d.text(s, LEFT, 1.1, 6.5, 4.2, [
        {"text": "!!Report #1:!! mission and performance requirements set; **sizing** of a Lift+Cruise UAM; propulsion "
                 "and energy system selected; weight and main dimensions estimated", "bullet": True},
        {"text": "!!Report #2:!! the geometry is now mostly fixed, so the aerodynamic coefficients assumed in sizing "
                 "can be **calculated**, and the resulting change in performance evaluated", "bullet": True},
        {"text": "!!Scope:!! the **cruise** and **climb** segments of the mission profile (steady level flight, "
                 "steady climb)", "bullet": True},
        {"text": "!!Aerodynamic analysis!! → minimum **power required** for each flight condition", "bullet": True},
        {"text": "!!Propulsion analysis!! → **power available** from the selected engine and propeller",
         "bullet": True},
    ], size=15, space_after=10)
    table(d, s, 7.35, 1.1, 5.5, [
        ["Item", "Value", "Source"],
        ["Final aircraft mass", "2,699.030 kg", "Sizing"],
        ["Wing area (reference)", "27.862 m²", "Sizing"],
        ["Engine", "Rolls-Royce 250-B17F/2", "Sizing"],
        ["Engine shaft power", "283.366 kW", "Sizing"],
        ["Total fuel", "39.835 kg", "Sizing"],
        ["Cruise fuel", "16.960 kg", "Sizing"],
        ["Cruise altitude", "450 m", "Requirement"],
        ["Cruise speed", "160 km/h", "Requirement"],
    ], "Table 1. Aircraft specifications and mission baseline", row_h=0.36, size=12.5, col_w=[2.0, 2.2, 1.3])
    flow = ["Aerodynamics\nCL, CD0, K, L/D", "Power required\nvs power available", "Range · endurance\nrate of climb",
            "Flight envelope\nrequirement check"]
    bw, gap = 2.85, 0.32
    for i, t in enumerate(flow):
        x = LEFT + i * (bw + gap)
        a, b = t.split("\n")
        d.box(s, x, 5.55, bw, 0.95, [{"text": a, "bold": True, "color": WHITE if i == 3 else GREEN, "size": 14},
                                     {"text": b, "size": 12.5, "color": WHITE if i == 3 else TEXT}],
              fill=GREEN if i == 3 else WHITE, line=GREEN)
        if i < 3:
            d.arrow(s, x + bw + 0.02, 6.02, x + bw + gap - 0.02, 6.02, color=GREEN, width=2)
    footer(d, s)

    # ======================================================================= 3 lift
    s = d.slide("Lift Characteristics of the Main Wing", """
(about 1.5 minutes)
The wing and tail airfoils are the ones chosen in Report 1: NACA 23012 for the main wing and NACA 0012 for the tail,
both 12 percent thick. Table 2 lists the geometry and aerodynamic inputs: S = 27.862 m2, aspect ratio 9, Oswald
efficiency 0.7831, K = 0.04516 and CL,max = 1.50.
The wing lift curve is a linear approximation. We took the NACA 23012 section lift slope from the previous report and
applied the finite-wing correction valid at low Mach number, the equation shown. With AR = 9 the section slope of
6.016 per radian becomes 4.871 per radian for the wing.
The zero-lift angle of -1.2 degrees is the NACA 23012 test value in NACA Report 530, Table I. That test was at a
Reynolds number of 4.5 million, so it is a reference value from a nearby Reynolds number.
Lift from the fuselage and tail is very small, so Figure 1 shows the main wing only.
Possible question: why linear? Answer: the performance analysis works below stall, and CL,max = 1.50 is applied
separately as the limit.""")
    y = table(d, s, LEFT, 1.1, 6.2, [
        ["S", "AR", "e", "K", "CL,max"],
        ["27.862 m²", "9", "0.7831", "0.04516", "1.50"],
    ], "Table 2. Geometry and aerodynamic inputs", size=12.5, center=True)
    y = table(d, s, LEFT, y + 0.12, 6.2, [
        ["Part", "Airfoil", "t/c", "(x/c) max thickness"],
        ["Main wing", "NACA 23012", "0.12", "0.299"],
        ["Tail", "NACA 0012", "0.12", "0.300"],
    ], "Table 3. Airfoils and thickness ratios", size=12.5, col_w=[1.4, 1.6, 1.0, 2.2])
    d.text(s, LEFT, y + 0.12, 6.2, 0.35, "Finite-wing lift slope from the NACA 23012 section slope (low Mach):", size=14)
    h = d.eq(s, r"(C_{L\alpha})_w = \frac{2\pi AR}{2+\sqrt{4+\left(\frac{2\pi AR}{(C_{l\alpha})_w}\right)^2}}",
             LEFT + 0.25, y + 0.52, size=16)
    y2 = y + 0.52 + h + 0.12
    h = d.eq(s, r"C_{L,w} = (C_{L\alpha})_w\,(\alpha_w-\alpha_{0,w})", LEFT + 0.25, y2, size=16)
    d.text(s, LEFT, y2 + h + 0.12, 6.2, 0.8, [
        {"text": "α₀,w = −1.2°: NACA 23012 test value, NACA Report 530, Table I (Re = 4.5 × 10⁶, a reference value "
                 "from a nearby Reynolds number)", "bullet": True},
    ], size=13)
    yb = figure(d, s, "fig01_lift_curve.png", 7.05, 1.1, 5.8, 3.95,
                "Figure 1. Linear lift curve of the main wing (NACA 23012)")
    table(d, s, 7.05, yb + 0.12, 5.8, [
        ["(Clα)w", "(CLα)w", "α0,w", "AR"],
        ["6.016057 rad⁻¹", "4.870668 rad⁻¹", "−1.2 deg", "9"],
    ], "Table 4. Lift-curve values", size=12.5, center=True)
    footer(d, s)

    # ======================================================================= 4 zero-lift drag: skin friction
    s = d.slide("Zero-Lift Drag I: Component Build-Up and Skin Friction", """
(about 1.5 minutes)
The zero-lift drag coefficient is built up component by component: friction, form and interference drag of each
component are calculated and summed.
The analysis condition is the cruise speed, 44.44 m/s, which gives Mach 0.1306 (Table 6).
For each component c the skin-friction coefficient is multiplied by the form factor, the interference factor and the
wetted area, summed, and divided by the wing reference area. Miscellaneous drag and leakage-and-protuberance drag are
added on top.
The Reynolds number uses a representative length: the mean aerodynamic chord for the wing, the chord for the tails,
and the length of the fuselage, booms, motor pods, engine nacelle and skids.
Flat-plate friction is calculated for laminar and turbulent flow, and we assume a 50/50 split, so every component uses
the average of the two values. Table 7 shows the results; the fuselage, with the longest length and highest Reynolds
number, has the lowest Cf.
Possible question: why 50 percent laminar? Answer: it is a simplifying assumption for this stage; a turbulent-only
estimate would raise CD0 slightly.""")
    d.text(s, LEFT, 1.1, 6.3, 0.35, "!!Friction + form + interference drag, summed over the components:!!", size=14)
    h = d.eq(s, r"C_{D0} = \frac{\sum_c \left(C_{f,c}\,FF_c\,Q_c\,S_{wet,c}\right)}{S_{ref}} + C_{D\,misc} + C_{D\,L\text{&}P}",
             LEFT + 0.25, 1.55, size=16)
    y = 1.55 + h + 0.2
    y = table(d, s, LEFT, y, 6.3, [
        ["V", "ρ", "a", "μ", "M = V/a"],
        ["44.44 m/s", "1.1673 kg/m³", "340.29 m/s", "1.789 × 10⁻⁵ Pa·s", "0.130594"],
    ], "Table 6. Analysis condition (cruise speed)", size=12, center=True, col_w=[1.1, 1.3, 1.15, 1.65, 1.1])
    d.text(s, LEFT, y + 0.1, 6.3, 0.62, "Reynolds number from a representative length: mean aerodynamic chord (wing), "
                                        "chord (tails), length (fuselage, boom, pod, nacelle, skid)", size=13)
    h = d.eq(s, r"Re = \frac{\rho V l}{\mu}", LEFT + 0.25, y + 0.8, size=15)
    y2 = y + 0.8 + h + 0.12
    h = d.eq(s, [r"C_{f,lam} = \frac{1.328}{\sqrt{Re}},\quad C_{f,turb} = \frac{0.455}{(\log_{10}Re)^{2.58}\,(1+0.144M^2)^{0.65}}",
                 r"C_f = \frac{C_{f,lam}+C_{f,turb}}{2}\quad\mathrm{(laminar\ and\ turbulent\ each\ 50\%)}"],
             LEFT + 0.25, y2, size=15, max_w=6.05)
    table(d, s, 7.15, 1.1, 5.7, [
        ["Component", "l", "Re", "Cf"],
        ["Main wing", "1.844 m", "5.3470 × 10⁶", "0.00194798"],
        ["Fuselage", "8.000 m", "23.1972 × 10⁶", "0.00145284"],
        ["Horizontal tail", "1.630 m", "4.7266 × 10⁶", "0.00200085"],
        ["Vertical tail", "1.645 m", "4.7688 × 10⁶", "0.00199697"],
        ["Rotor boom", "5.500 m", "15.9481 × 10⁶", "0.00155927"],
        ["Motor pod", "0.600 m", "1.7398 × 10⁶", "0.00252002"],
        ["Engine nacelle", "1.800 m", "5.2194 × 10⁶", "0.00195817"],
        ["Skid", "3.200 m", "9.2789 × 10⁶", "0.00173556"],
    ], "Table 7. Representative length and skin-friction coefficient", row_h=0.4, size=12.5,
        col_w=[1.6, 1.0, 1.6, 1.5])
    d.callout(s, 7.15, 5.15, 5.7, 1.0, "the longest component (fuselage, 8 m) has the highest Re and the lowest "
                                       "Cf; the short motor pods have the highest Cf.", size=13, label="Reading: ")
    footer(d, s)

    # ======================================================================= 5 form factor, interference, wetted area
    s = d.slide("Zero-Lift Drag II: Form Factor, Interference and Wetted Area", """
(about 1.5 minutes)
The form factor FF corrects the flat-plate friction for the thickness and shape of each component. For the wing and
tails we use the equation at the top, with the maximum-thickness location (x/c)m and the sweep of the
maximum-thickness line, which we set to zero. The tails get an extra factor of 1.10 for the control surfaces.
For the fuselage the form factor depends on the fineness ratio f = l/d; the motor pods and the engine nacelle use the
nacelle form factor. The rotor booms and skids are assumed to have the fuselage form factor.
The interference factor Q accounts for aerodynamic interference between components: 1.0 for the high wing and the
fuselage, 1.04 for the tails, 1.30 for the booms, 1.50 for the motor pods and 1.25 for the skids (Table 8).
Wetted areas: the wing and tails use the exposed planform area and thickness ratio. The wing exposed area is taken as
73 percent of the reference area; the tails use their full planform area. The fuselage uses 3.4 times the average of
its side and top projected areas. Cylindrical parts use pi d l times their number, and the skids get 50 percent extra
for their struts (Table 9).""")
    h = d.eq(s, [r"FF = \left(1+\frac{0.6}{(x/c)_m}\frac{t}{c}+100\left(\frac{t}{c}\right)^4\right)\left(1.34M^{0.18}(\cos\Lambda_m)^{0.28}\right)",
                 r"f = \frac{l}{d},\quad FF_{fuselage} = 1+\frac{60}{f^3}+\frac{f}{400},\quad FF_{nacelle} = 1+\frac{0.35}{f}"],
             LEFT + 0.1, 1.12, size=15, max_w=6.5)
    d.text(s, 7.2, 1.1, 5.65, 1.5, [
        {"text": "Wing and tails: Λm = 0°; tails × **1.10** for control surfaces", "bullet": True},
        {"text": "Fuselage: fineness ratio f; pods and nacelle: nacelle FF", "bullet": True},
        {"text": "Rotor booms and skids: fuselage FF assumed", "bullet": True},
    ], size=13, space_after=4)
    y0 = 2.75
    table(d, s, LEFT, y0, 6.05, [
        ["Component", "FF", "Q", "Basis"],
        ["Main wing", "1.171850", "1.00", "Wing FF eq. / high wing"],
        ["Fuselage", "1.639480", "1.00", "Fuselage FF eq."],
        ["Horizontal tail", "1.288214", "1.04", "Tail FF eq. × 1.10"],
        ["Vertical tail", "1.288214", "1.04", "Tail FF eq. × 1.10"],
        ["Rotor boom", "1.639480", "1.30", "Fuselage FF used"],
        ["Motor pod", "1.128333", "1.50", "Nacelle FF eq."],
        ["Engine nacelle", "1.106944", "1.00", "Nacelle FF eq."],
        ["Skid", "1.639480", "1.25", "Fuselage FF used"],
    ], "Table 8. Form factors and interference factors", row_h=0.34, size=11.5, col_w=[1.45, 1.0, 0.6, 2.0])
    h = d.eq(s, r"S_{wet} = S_{exp}\left(1.977+0.52\frac{t}{c}\right),\quad S_{wet,fus} = 3.4\,\frac{A_{side}+A_{top}}{2},\quad S_{wet,cyl} = n\pi d\ell",
             7.2, 1.98 + 0.12, size=14, max_w=5.65)
    table(d, s, 6.8, y0, 6.05, [
        ["Component", "Input geometry", "Swet"],
        ["Main wing", "Exposed area 20.3393 m²", "41.4799 m²"],
        ["Horizontal tail", "Planform area 10.628 m²", "21.6747 m²"],
        ["Vertical tail", "Planform area 4.868 m²", "9.9278 m²"],
        ["Fuselage", "Length 8.00 / width·height 1.75 m", "47.6000 m²"],
        ["Rotor boom", "2 × length 5.50 / dia. 0.25 m", "8.6405 m²"],
        ["Motor pod", "8 × length 0.60 / dia. 0.22 m", "3.3180 m²"],
        ["Engine nacelle", "1 × length 1.80 / dia. 0.55 m", "3.1106 m²"],
        ["Skid", "2 × length 3.20 / dia. 0.08 m", "2.4131 m²"],
    ], "Table 9. Geometry used for the wetted areas, and results", row_h=0.34, size=11.5, col_w=[1.35, 3.1, 1.25])
    d.text(s, LEFT, 6.4, CONTENT_W, 0.45, "Wing exposed area = 73 % of the reference area; tails use the full "
                                          "planform area; skids +50 % for the struts [1].", size=12.5, color=GREY)
    footer(d, s)

    # ======================================================================= 6 CD0 result + induced drag
    s = d.slide("Zero-Lift Drag III: Result, and Induced Drag", """
(about 1.5 minutes)
Multiplying Cf, FF, Q and the wetted area of each component and summing gives Table 10. The right-hand column is
divided by the wing reference area, 27.862 m2. The fuselage and the main wing are the largest contributors, followed
by the horizontal tail. The components together give 0.0126.
On top of that we use a miscellaneous drag coefficient of 0.020, and leakage-and-protuberance drag of 10 percent of the
sum of component and miscellaneous drag, 0.0033. The total zero-lift drag coefficient is 0.03585 (Table 11).
Induced drag is modelled as proportional to CL squared. The Oswald efficiency comes from the empirical equation with
AR = 9: e = 0.783, and K = 1/(pi AR e) = 0.04516 (Table 12).
The drag polar is then CD = CD0 + K CL^2. Camber and trim shifts of the polar are not modelled, so the minimum drag
coefficient equals CD0 at zero lift.
Possible question: the miscellaneous term 0.020 is larger than all components together. Answer: it is the allowance for
items not modelled as components (for example lift-rotor hubs and blades in cruise, landing-gear details); it is the
largest uncertainty in CD0. [Presenter: confirm with the team what it was meant to cover.]""")
    table(d, s, LEFT, 1.1, 6.3, [
        ["Component", "Cf·FF·Q·Swet", "Cf·FF·Q·Swet / Sref"],
        ["Main wing", "0.094688 m²", "0.00339846"],
        ["Fuselage", "0.113378 m²", "0.00406928"],
        ["Horizontal tail", "0.058102 m²", "0.00208534"],
        ["Vertical tail", "0.026561 m²", "0.00095331"],
        ["Rotor boom", "0.028715 m²", "0.00103061"],
        ["Motor pod", "0.014152 m²", "0.00050792"],
        ["Engine nacelle", "0.006742 m²", "0.00024199"],
        ["Skid", "0.008583 m²", "0.00030804"],
        ["!!Total!!", "!!0.350921 m²!!", "!!0.01259496!!"],
    ], "Table 10. Drag contribution of each component (Sref = 27.862 m²)", row_h=0.4, size=12.5,
        col_w=[1.8, 2.1, 2.4], highlight_rows=(9,))
    d.text(s, 7.15, 1.1, 5.7, 0.55, "Miscellaneous drag 0.020; leakage & protuberance = 10 % of (components + misc.):",
           size=13)
    h = d.eq(s, r"C_{D\,L\text{&}P} = 0.10\left(\frac{\sum_c (C_{f,c}FF_cQ_cS_{wet,c})}{S_{ref}} + C_{D\,misc}\right)",
             7.35, 1.72, size=15, max_w=5.4)
    y = table(d, s, 7.15, 1.72 + h + 0.15, 5.7, [
        ["Item", "Drag coefficient"],
        ["Component drag total", "0.01259496"],
        ["Miscellaneous drag", "0.02000000"],
        ["Leakage and protuberance drag", "0.00325950"],
        ["!!Zero-lift drag coefficient CD0!!", "!!0.03585446!!"],
    ], "Table 11. Zero-lift drag coefficient", row_h=0.34, size=12.5, col_w=[3.5, 2.2], highlight_rows=(4,))
    h = d.eq(s, [r"e = 1.78\left(1-0.045AR^{0.68}\right)-0.64",
                 r"K = \frac{1}{\pi AR e},\quad C_{Di} = KC_L^2,\quad C_D = C_{D0}+KC_L^2"], 7.35, y + 0.1, size=15,
             max_w=5.4)
    table(d, s, 7.15, y + 0.1 + h + 0.15, 5.7, [
        ["AR", "e", "K"],
        ["9", "0.783124", "0.04516"],
    ], "Table 12. Induced-drag values", row_h=0.32, size=12.5, center=True)
    footer(d, s)

    # ======================================================================= 7 drag polar and L/D
    s = d.slide("Drag Polar and Lift-to-Drag Ratio", """
(about 1.5 minutes)
Figure 3 is the drag polar of the whole aircraft, CD = CD0 + K CL^2, drawn up to CL,max = 1.50. The tangent from the
origin touches the polar at the maximum lift-to-drag point.
L/D is the ratio of the coefficients. Setting its derivative with respect to CL to zero gives the maximum: there the
zero-lift drag equals the induced drag, CL = sqrt(CD0/K) = 0.891, and (L/D)max = 1/(2 sqrt(CD0 K)) = 12.43
(Figure 4).
Table 13 collects the aerodynamic coefficients used in the rest of the performance analysis. They are constants
fixed at the reference condition: the effect of Reynolds and Mach number with altitude and speed is not recalculated.
Possible question: is L/D of 12.4 realistic for a Lift+Cruise UAM? Answer: it is in the expected range; the stopped
lift rotors and booms are why it is lower than a clean aircraft of this aspect ratio.""")
    yb = figure(d, s, "fig03_drag_polar.png", LEFT, 1.1, 6.05, 3.6, "Figure 3. Drag polar of the whole aircraft")
    figure(d, s, "fig04_lift_to_drag.png", 6.8, 1.1, 6.05, 3.6, "Figure 4. Lift-to-drag ratio versus lift coefficient")
    h = d.eq(s, [r"\frac{L}{D} = \frac{C_L}{C_{D0}+KC_L^2}",
                 r"C_{L,(L/D)max} = \sqrt{\frac{C_{D0}}{K}},\quad \left(\frac{L}{D}\right)_{max} = \frac{1}{2\sqrt{C_{D0}K}}"],
             LEFT + 0.1, yb + 0.12, size=14.5, max_w=4.6)
    table(d, s, 5.35, yb + 0.15, 7.5, [
        ["CD0", "K", "CL,max", "CL,(L/D)max", "CD,(L/D)max", "(L/D)max"],
        ["0.03585446", "0.04516", "1.50", "0.891035", "0.07170892", "!!12.4257!!"],
    ], "Table 13. Aerodynamic coefficients used in the performance analysis", row_h=0.36, size=12.5, center=True,
        col_w=[1.35, 1.0, 0.95, 1.45, 1.45, 1.3])
    d.text(s, 5.35, yb + 1.25, 7.5, 0.6, "Coefficients are constants at the reference condition; Reynolds and Mach "
                                         "effects with altitude and speed are not recalculated.", size=12.5,
           color=GREY)
    footer(d, s)

    # ======================================================================= 8 level flight at cruise
    s = d.slide("Level Flight at Cruise: Power Required and Available", """
(about 1.5 minutes)
For the level-flight performance we use the Report 1 mass and wing area and the Table 13 coefficients. To keep the
calculation simple, the propeller efficiency (0.82) and the specific fuel consumption (386 g/kWh) are constant, and
the engine power lapse with altitude follows the density ratio. Air density is from the ISA standard atmosphere.
In steady level flight there is no acceleration and the altitude is constant, so lift equals weight and thrust
required equals drag. That gives the lift coefficient needed at each altitude and speed, then CD from the drag polar,
the drag, and the power required, D times V, divided by the propeller efficiency for shaft power.
At the reference cruise, 450 m and 44.444 m/s, CL is 0.820, drag is 2,137 N, and the power required is 95.0 kW
(115.9 kW at the shaft).
The engine shaft power at 450 m is 271.3 kW, and with the propeller efficiency 222.5 kW is available. That is more than
twice the power required, so the cruise condition is comfortably achievable.""")
    h = d.eq(s, [r"L = W,\quad T_{req} = D,\quad W = mg",
                 r"q = \frac{1}{2}\rho V^2,\quad C_L = \frac{W}{qS}",
                 r"C_D = C_{D0}+KC_L^2,\quad D = qSC_D",
                 r"P_{req} = DV,\quad P_{req,shaft} = \frac{P_{req}}{\eta_p}",
                 r"P_{engine}(h) = P_{engine,0}\,\frac{\rho(h)}{\rho_0},\quad P_{avl} = \eta_p P_{engine}"],
             LEFT + 0.1, 1.15, size=17, max_w=5.4)
    d.text(s, LEFT, 1.15 + h + 0.25, 5.4, 0.9, [
        {"text": "ISA atmosphere; ηp and SFC held constant", "bullet": True},
        {"text": "Engine power lapse with the density ratio", "bullet": True},
    ], size=13, space_after=3)
    x2, w2 = 6.15, 6.7
    y = table(d, s, x2, 1.1, w2, [
        ["Pengine", "ηp", "SFC"],
        ["283.366 kW", "0.82", "386 g/kWh"],
    ], "Table 14. Propulsion inputs", size=12.5, center=True)
    y = table(d, s, x2, y + 0.05, w2, [
        ["h", "V", "ρ", "q"],
        ["450 m", "44.444 m/s", "1.17295 kg/m³", "1,158.466 Pa"],
    ], "Table 16. Cruise condition (mass 2,699.030 kg)", size=12.5, center=True)
    y = table(d, s, x2, y + 0.05, w2, [
        ["CL", "CD", "D", "Preq", "Preq,shaft"],
        ["0.82004", "0.06622", "2,137.482 N", "!!94.999 kW!!", "115.853 kW"],
    ], "Table 17. Aerodynamic and propulsion data at cruise", size=12.5, center=True)
    y = table(d, s, x2, y + 0.05, w2, [
        ["h", "ρ0", "ρ", "Pengine", "Pavl"],
        ["450 m", "1.225 kg/m³", "1.17295 kg/m³", "271.325 kW", "!!222.486 kW!!"],
    ], "Table 18. Power at the cruise altitude", size=12.5, center=True)
    d.callout(s, x2, y + 0.08, w2, 0.62, "at 450 m, Pavl = **222.486 kW** > Preq = **94.999 kW**",
              size=14, label="Result: ")
    footer(d, s)

    # ======================================================================= 9 P-V diagram and speed range
    s = d.slide("P–V Diagram and Level-Flight Speed Range", """
(about 1.5 minutes)
Plotting power required and power available against speed gives the P-V diagram, Figure 5 for 450 m. Power required
rises at low speed because of induced drag and at high speed because of zero-lift drag. The crossings of the two curves
are the speed limits the propulsion can sustain in level flight.
The stall speed comes from CL,max. The real minimum speed is the larger of the power-limited minimum speed and the stall
speed. At 450 m the power-limited minimum is only 8.7 m/s, so stall governs: the level-flight range is 32.862 to
69.245 m/s (Table 19).
Figure 6 repeats the analysis at sea level and 3,000 m. With altitude the available power drops, and the true airspeed
needed for the same lift coefficient rises, so the stall speed increases and the feasible speed band narrows. Table 20
lists selected altitudes: at 6,000 m the band is only 43.8 to 58.6 m/s.""")
    yb = figure(d, s, "fig05_pv_450m.png", LEFT, 1.1, 6.0, 3.75, "Figure 5. P–V diagram at 450 m")
    h = d.eq(s, r"V_{stall} = \sqrt{\frac{2W}{\rho S C_{L,max}}},\quad V_{min} = \max(V_{min,power},\,V_{stall})",
             LEFT + 0.1, yb + 0.05, size=14, max_w=5.9)
    table(d, s, LEFT, yb + 0.05 + h + 0.1, 6.0, [
        ["Vmin,power", "Vstall", "Vmin", "Vmax"],
        ["8.718 m/s", "32.862 m/s", "!!32.862 m/s!!", "!!69.245 m/s!!"],
    ], "Table 19. Level-flight speed range at 450 m", row_h=0.3, size=12, center=True)
    _, (px, py, pw, ph) = d.image(s, FIGS / "fig06a_pv_sea_level.png", 6.75, 1.1, 3.0, 2.2, alt="P-V diagram, sea level")
    d.image(s, FIGS / "fig06b_pv_3000m.png", 9.85, 1.1, 3.0, 2.2, alt="P-V diagram, 3,000 m")
    d.caption(s, 6.75, py + ph + 0.02, 3.0, "Sea level", align="c")
    d.caption(s, 9.85, py + ph + 0.02, 3.0, "3,000 m", align="c")
    d.caption(s, 6.75, py + ph + 0.28, 6.1, "Figure 6. P–V diagrams at sea level and at 3,000 m", align="c")
    y = table(d, s, 6.75, py + ph + 0.65, 6.1, [
        ["h", "Pavl", "Vstall", "Vmin", "Vmax"],
        ["0 m", "232.360 kW", "32.156 m/s", "32.156 m/s", "69.533 m/s"],
        ["450 m", "222.486 kW", "32.862 m/s", "32.862 m/s", "69.245 m/s"],
        ["1,500 m", "200.696 kW", "34.600 m/s", "34.600 m/s", "68.427 m/s"],
        ["3,000 m", "172.444 kW", "37.326 m/s", "37.326 m/s", "66.744 m/s"],
        ["6,000 m", "125.132 kW", "43.818 m/s", "43.818 m/s", "58.633 m/s"],
    ], "Table 20. Power available and speed range by altitude", row_h=0.3, size=11.5)
    d.text(s, 6.75, y + 0.02, 6.1, 0.6, "Higher altitude: less power available, higher stall speed → the feasible "
                                        "speed band narrows.", size=12.5, color=GREY)
    footer(d, s)

    # ======================================================================= 10 range and endurance
    s = d.slide("Range and Endurance", """
(about 2 minutes)
Range and endurance depend on the fuel available in level flight. As in the lecture notes, we use only the fuel
allocated to cruise, 16.960 kg of the 39.835 kg total (Table 21). The cruise therefore starts at 2,695.994 kg and ends
at 2,679.034 kg.
We use the Breguet equations for a propeller aircraft, with constant propeller efficiency and SFC. The SFC of
386 g/kWh converts to c = 1.05 x 10^-6 N per W-s (Table 23).
Range depends on L/D and the weight ratio, and is largest at maximum L/D: 61.151 km at 42.6 m/s. Our baseline cruise
at 44.4 m/s gives 60.935 km, very close to the maximum, so the chosen cruise speed is efficient (Table 24).
Endurance is largest where the power required is smallest, at the maximum of CL^1.5/CD. The theoretical speed for that,
32.379 m/s, is below the stall speed, so within the usable range the best endurance is at the stall speed,
32.843 m/s, with 27.295 minutes. The baseline cruise gives 22.887 minutes (Table 25).
Note: the stall speed here, 32.843 m/s, is slightly lower than 32.862 m/s on the previous slide because it uses the
cruise-start mass.""")
    y = table(d, s, LEFT, 1.1, 2.95, [
        ["Item", "Mass"],
        ["Total fuel", "39.835 kg"],
        ["Climb fuel", "3.036 kg"],
        ["!!Cruise fuel!!", "!!16.960 kg!!"],
        ["Descent fuel", "0.588 kg"],
        ["Reserve fuel", "18.091 kg"],
        ["Residual fuel", "1.160 kg"],
    ], "Table 21. Fuel allocation", row_h=0.28, size=11.5, highlight_rows=(3,))
    table(d, s, 3.6, 1.1, 2.95, [
        ["Cruise start", "Cruise end"],
        ["2,695.994 kg", "2,679.034 kg"],
    ], "Table 22. Mass for range / endurance", row_h=0.28, size=11.5, center=True)
    y = table(d, s, LEFT, y + 0.05, 6.05, [
        ["W0", "W1", "SFC", "c"],
        ["26,438 N", "26,272 N", "386 g/kWh", "1.05149 × 10⁻⁶ N/(W·s)"],
    ], "Table 23. Values used in the Breguet equations", row_h=0.28, size=11.5, center=True,
        col_w=[1.2, 1.2, 1.3, 2.35])
    ye = y + 0.05
    h = d.eq(s, [r"R = \frac{\eta_p}{c}\,\frac{C_L}{C_D}\,\ln\frac{W_0}{W_1},\quad C_{L,R_{max}} = \sqrt{\frac{C_{D0}}{K}}",
                 r"E = \frac{\eta_p}{c}\sqrt{2\rho S}\,\frac{C_L^{3/2}}{C_D}\left(\frac{1}{\sqrt{W_1}}-\frac{1}{\sqrt{W_0}}\right)",
                 r"C_{L,E_{max}} = \sqrt{\frac{3C_{D0}}{K}},\quad V = \sqrt{\frac{2W_0}{\rho S C_L}}"],
             LEFT + 0.1, ye, size=14, max_w=5.9)
    yb = figure(d, s, "fig07_range_endurance.png", 6.8, 1.1, 6.05, 2.8,
                "Figure 7. Range–velocity and endurance–velocity at 450 m")
    table(d, s, 6.8, yb + 0.05, 6.05, [
        ["Condition", "Cruise start speed", "Range"],
        ["Maximum-range condition", "42.613 m/s", "!!61.151 km!!"],
        ["Baseline cruise", "44.4 m/s", "60.935 km"],
    ], "Table 24. Range", row_h=0.3, size=11.5, col_w=[2.75, 1.8, 1.5])
    table(d, s, 6.8, yb + 1.25, 6.05, [
        ["Condition", "Cruise start speed", "Endurance"],
        ["Theoretical max-endurance condition", "32.379 m/s", "27.303 min"],
        ["Max endurance within usable range", "32.843 m/s", "!!27.295 min!!"],
        ["Baseline cruise", "44.4 m/s", "22.887 min"],
    ], "Table 25. Endurance", row_h=0.3, size=11.5, col_w=[2.75, 1.8, 1.5])
    footer(d, s)

    # ======================================================================= 11 climb and ceilings
    s = d.slide("Climb Performance and Ceilings", """
(about 1.5 minutes)
The rate of climb is the altitude gained per unit time. For a shallow steady climb it is approximately the excess power,
power available minus power required, divided by the weight. We use the power curves already computed for each altitude
and speed.
At each altitude we compute the rate of climb over the usable speed range and take the largest value as the maximum
rate of climb. Figure 8 shows the curves for representative altitudes; the dots mark the maximum at each altitude.
A rate of climb of zero means the power required equals the power available and the altitude can only just be held; a
negative value means there is not enough power for steady level flight at that speed.
The ceilings are the altitudes where the maximum rate of climb falls to a given value: 1.5 m/s for the cruise ceiling,
0.5 m/s for the service ceiling and 0 for the absolute ceiling. Figure 9 and Table 26 give 4,965.7 m, 6,282.6 m and
6,966.1 m.
Possible question: why is the maximum rate of climb at the lowest speed? Answer: the minimum-power speed is below the
stall speed, so within the usable range the excess power is largest at the lowest usable speed.""")
    yb = figure(d, s, "fig08_roc.png", LEFT, 1.1, 6.05, 3.7, "Figure 8. Rate of climb and maximum rate of climb by altitude")
    figure(d, s, "fig09_ceilings.png", 6.8, 1.1, 6.05, 3.7, "Figure 9. Maximum rate of climb and ceilings")
    h = d.eq(s, [r"ROC(h,V) \approx \frac{P_{avl}-P_{req}}{W}",
                 r"ROC_{max}(h_{cruise}) = 1.5\,\mathrm{m/s},\quad ROC_{max}(h_{service}) = 0.5\,\mathrm{m/s}",
                 r"ROC_{max}(h_{absolute}) = 0\,\mathrm{m/s}"],
             LEFT + 0.1, yb + 0.1, size=14, max_w=5.9)
    table(d, s, 6.8, yb + 0.1, 6.05, [
        ["Ceiling", "Max rate of climb", "Altitude"],
        ["Cruise ceiling", "1.5 m/s", "4,965.7 m"],
        ["Service ceiling", "0.5 m/s", "!!6,282.6 m!!"],
        ["Absolute ceiling", "0 m/s", "6,966.1 m"],
    ], "Table 26. Ceilings", row_h=0.3, size=12)
    footer(d, s)

    # ======================================================================= 12 flight envelope
    s = d.slide("Flight Envelope", """
(about 1.5 minutes)
The flight envelope shows the speed range in which steady level flight is possible at each altitude. It is the region
that satisfies two conditions at once: the speed is above the stall speed, and the power available is at least the
power required.
In Figure 10 the orange dashed line is the stall speed and the blue line the maximum speed. Between the two lines level
flight is possible. The service ceiling is 6,283 m and the absolute ceiling 6,966 m.
Table 27 lists the representative altitudes on the calculation grid: density, the lowest non-stall grid speed, the
maximum grid speed, the maximum rate of climb and the speed at which it occurs. The maximum rate of climb falls from
5.83 m/s at sea level to 0.71 m/s at 6,000 m.
From about 7,000 m the power available is below the power required at every usable speed, so level flight is not
possible.""")
    yb = figure(d, s, "fig10_flight_envelope.png", LEFT, 1.1, 5.6, 3.55, "Figure 10. Flight envelope")
    d.eq(s, r"V \geq V_{stall},\qquad P_{avl} \geq P_{req}", LEFT + 1.2, yb + 0.12, size=17)
    d.callout(s, LEFT, yb + 0.75, 5.6, 0.95, "from about **7,000 m** the power available is below the power required "
                                             "at every usable speed, so level flight is not possible.", size=13,
              label="Limit: ")
    table(d, s, 6.3, 1.1, 6.55, [
        ["Altitude", "Density", "Min. non-stall grid speed", "Max. speed (grid)", "Max. rate of climb",
         "Speed at max. ROC"],
        ["0 m", "1.225000 kg/m³", "32.5 m/s", "69.5 m/s", "5.830 m/s", "32.5 m/s"],
        ["450 m", "1.172946 kg/m³", "33.0 m/s", "69.0 m/s", "5.394 m/s", "33.0 m/s"],
        ["1,000 m", "1.111643 kg/m³", "34.0 m/s", "68.5 m/s", "4.872 m/s", "34.0 m/s"],
        ["1,500 m", "1.058067 kg/m³", "35.0 m/s", "68.0 m/s", "4.409 m/s", "35.0 m/s"],
        ["2,000 m", "1.006490 kg/m³", "35.5 m/s", "67.5 m/s", "3.962 m/s", "35.5 m/s"],
        ["3,000 m", "0.909122 kg/m³", "37.5 m/s", "66.5 m/s", "3.094 m/s", "37.5 m/s"],
        ["4,000 m", "0.819129 kg/m³", "39.5 m/s", "65.0 m/s", "2.266 m/s", "39.5 m/s"],
        ["5,000 m", "0.736116 kg/m³", "41.5 m/s", "62.5 m/s", "1.474 m/s", "41.5 m/s"],
        ["6,000 m", "0.659697 kg/m³", "44.0 m/s", "58.5 m/s", "0.711 m/s", "44.0 m/s"],
        ["6,950 m", "0.592868 kg/m³", "46.5 m/s", "47.5 m/s", "0.011 m/s", "46.5 m/s"],
        ["7,000 m", "0.589501 kg/m³", "46.5 m/s", "—", "−0.024 m/s", "46.5 m/s"],
    ], "Table 27. Performance at representative altitudes", row_h=0.4, size=10.5,
        col_w=[0.85, 1.35, 1.1, 1.0, 1.1, 1.0], highlight_rows=(11,))
    footer(d, s)

    # ======================================================================= 13 conclusions
    s = d.slide("Conclusions and Requirement Check", """
(about 1.5 minutes)
Table 28 summarises the main results. Aerodynamics: CD0 = 0.0359, K = 0.0452, CL,max = 1.50 and (L/D)max = 12.43.
At 450 m the stall speed is 32.9 m/s and the maximum level-flight speed 69.2 m/s. The baseline cruise gives
60.9 km of range and 22.9 minutes of endurance on the cruise fuel. The maximum rate of climb is 5.83 m/s at sea level,
and the service ceiling is 6,283 m.
Table 29 checks these against the requirements from Report 1. The maximum cruise speed, 249 km/h, exceeds the required
180 km/h; the range of 60.9 km exceeds 50 km; the sea-level stall speed of 32.2 m/s is below the 35 m/s limit; the
maximum rate of climb of 5.83 m/s is almost twice the required 3.0 m/s; and the service ceiling is well above
1,500 m. Mass and payload also meet their requirements. All requirements are met.
The tightest margins are the stall speed (about 3 m/s below the limit) and the range (about 11 km above the
requirement), so these are the items to watch if the mass grows.
Thank you. We welcome your questions.""")
    table(d, s, LEFT, 1.1, 6.0, [
        ["Item", "Result"],
        ["Zero-lift drag coefficient", "0.03585446"],
        ["Induced-drag factor", "0.04516"],
        ["Maximum lift coefficient", "1.50"],
        ["Maximum L/D", "12.4257"],
        ["Stall speed / 450 m", "32.862 m/s"],
        ["Max. level-flight speed / 450 m", "69.245 m/s"],
        ["Range, baseline cruise", "60.935 km"],
        ["Maximum range", "61.151 km"],
        ["Endurance, baseline cruise", "22.887 min"],
        ["Max. endurance within usable range", "27.295 min"],
        ["Max. rate of climb / sea level", "5.830 m/s"],
        ["Max. rate of climb / 450 m", "5.394 m/s"],
        ["Cruise ceiling", "4,965.7 m"],
        ["Service ceiling", "6,282.6 m"],
        ["Absolute ceiling / linear interpolation", "6,966.1 m"],
        ["Level-flight speed range / 450 m / grid", "33.0–69.0 m/s"],
        ["Max. level-flight altitude / calc. grid", "6,950 m"],
    ], "Table 28. Main performance results", row_h=0.295, size=11, col_w=[3.9, 2.1])
    table(d, s, 6.85, 1.1, 6.0, [
        ["Check item", "Requirement", "Result", "Verdict"],
        ["Max. cruise speed", "≥ 180 km/h", "249.283 km/h", "**Met**"],
        ["Range", "≥ 50 km", "60.935 km", "**Met**"],
        ["Stall speed", "≤ 35 m/s", "32.156 m/s", "**Met**"],
        ["Max. rate of climb", "≥ 3.0 m/s", "5.830 m/s", "**Met**"],
        ["Service ceiling", "≥ 1,500 m", "6,282.6 m", "**Met**"],
        ["MTOM", "≤ 3,000 kg", "2,699.030 kg", "**Met**"],
        ["Payload", "≥ 360 kg", "360 kg", "**Met**"],
    ], "Table 29. Performance requirement check", row_h=0.36, size=12, col_w=[1.75, 1.35, 1.6, 1.0])
    d.text(s, 6.85, 4.45, 6.0, 1.3, [
        {"text": "Calculated aerodynamics give **(L/D)max = 12.43**", "bullet": True},
        {"text": "Baseline cruise is close to the maximum-range speed", "bullet": True},
        {"text": "Level flight possible up to about **6,950 m**", "bullet": True},
    ], size=13, space_after=4)
    d.text(s, 6.85, 5.75, 6.0, 0.95, ["!!All seven performance requirements are met.!!",
                                       {"text": "Thank you — questions are welcome.", "size": 15, "bold": True,
                                        "color": WHITE}],
           size=16, fill=GREEN, shape=MSO_SHAPE.RECTANGLE, anchor="m", inset=0.15, space_after=4, color=WHITE, align="c")
    footer(d, s)

    d.save(OUT)
    print(f"saved {OUT} ({d.count} slides)")
    for w in WARNINGS:
        print("WARNING:", w)


if __name__ == "__main__":
    build()
