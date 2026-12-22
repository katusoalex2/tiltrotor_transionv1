# Control and control allocation for robust tiltrotor aircraft transitions

**Research objective.** Develop and evaluate a longitudinal transition controller that transfers lift between rotors and the wing while maintaining altitude, airspeed, pitch stability, angle-of-attack margin and actuator authority, including during gust disturbances.

The aircraft has two front tilting rotors, two fixed rear rotors and a V-tail. Rotor elevation is 90° in hover and 0° in forward flight. The configuration, simulation code, saved plots and numerical results are included. All flight results are simulations.

## Main findings

| Study | Recorded result |
| --- | --- |
| Level-flight trim corridor | 752 of 1,159 cells trimmable, 566 with usable control margins |
| Acceleration capability (coarse grid) | 16 cells usable only during acceleration and 51 only during deceleration, in addition to 75 usable steady-trim cells |
| Calm-air closed-loop conversion | All six forward and return transitions at 20, 25 and 35 m/s passed the implemented flight and actuator checks. Maximum absolute height error was 0.44 m. |
| Gust rejection during forward conversion | All eight vertical gust cases at ±1 and ±2 m/s passed. Peak absolute angle of attack above 4 m/s was 10.00°, maximum height error 0.89 m and recorded actuator saturation 0%. |
| Dynamic corridor | Six successful calm-air routes spanning 127 sampled airspeed–tilt cells |
| Trajectory optimization | Quasi-steady longitudinal reference reached 20 m/s in 30 s with zero altitude loss at the modeled constraints. |
| Model verification | Rigid-body and CasADi loads agreed over 1,000 randomized states with maximum numerical difference of 8.53 × 10⁻¹⁴ in the compared quantities. |

## How the controller works

1. Compute a static corridor and trim schedule from the aerodynamic and propulsion models. The usable corridor also requires actuator and stall margins.
2. Schedule nacelle tilt and the airspeed reference along a transition path, using the acceleration capability map.
3. The scheduled PID speed and height loops demand incremental horizontal and vertical accelerations. The trim-dependent control-effectiveness matrix allocates these demands to pitch attitude, front and rear rotor speeds and V-tail deflection.
4. Limit the commanded angle of attack to 12° (blended in from 4 to 8 m/s), reallocating steady demand to the rotors and V-tail when pitch is constrained. The pitch loop allocates the remaining pitch acceleration demand using the local actuator effectiveness.
5. Replay the nonlinear longitudinal aircraft and actuator dynamics with calm air and injected wind. Assess tracking, stall margin, actuator limits and completion.

The implementation is in [scheduled_pid.py](src/control/scheduled_pid.py), [transition_schedule.py](src/control/transition_schedule.py), [trim_schedule.py](src/control/trim_schedule.py), [longitudinal.py](src/simulation/longitudinal.py) and the [wind model](src/wind/longitudinal.py). The general four-rotor allocation implementation is in [allocator.py](src/allocation/allocator.py).

## Figures in suggested presentation order

| Plot | What to discuss |
| --- | --- |
| [Static corridor](results/static_trim/static_corridor.png) | Feasibility, lower and upper speed bounds, usable control authority |
| [Trim maps](results/static_trim/trim_maps.png) | Scheduled pitch, front/rear rotor speed, V-tail and control margins |
| [Acceleration capability](results/acceleration/quick/acceleration_capability.png) | Additional feasible states during acceleration and deceleration |
| [Optimized transition](results/trajectory/optimized_longitudinal_transition.png) | Reference transition under modeled forces and actuator limits |
| [Lift support](results/trajectory/optimized_transition_lift_support.png) | Redistribution of vertical support from the rotors to the wing |
| [Forward transition responses](results/closed_loop/transitions_forward.png) | Tracking and actuator response across cruise target speeds |
| [Return transition responses](results/closed_loop/transitions_back.png) | Cruise-to-hover behavior |
| [Gust-transition comparison](results/gust_transition/transition_aoa_comparison.png) | Closed-loop angle of attack, rotor speeds and altitude under discrete vertical gusts |
| [Verified dynamic corridor](results/dynamic_corridor/dynamic_corridor.png) | Airspeed–tilt cells visited during successful calm-air routes |
| [Model verification](results/verification/verification_summary.png) | Numerical consistency and model-data limitations |

Use the plots with their corresponding CSV and JSON results in the same folders. The detailed [results guide](results/README.md) explains the data and its provenance.

## Repository layout

```text
config/                 Aircraft geometry, mass, aerodynamic and propulsion inputs
src/
  aero/                 Aerodynamics and rotor–wing interaction
  dynamics/             Rigid-body dynamics, actuators and trajectory loads
  configuration/        Model construction and parameter loading
  control/              Trim scheduling, feedback and control allocation
  allocation/           General rotor control allocator
  simulation/           Simulation plant and integration
  wind/                 Discrete gusts and Dryden turbulence
scripts/                Executable studies
results/                Plots, numerical data and summaries by study
docs/                   Reproduction instructions and experimental controller notes
tests/                  Model and controller regression tests
requirements.txt        Python package versions
```

## Scope and limitations

The primary successful controller is the longitudinal scheduled-PID controller, with paired front/rear rotor commands and V-tail allocation. Actuator dynamics and measurements are modeled. The demonstrated gust tolerance applies to the tested 20 m/s forward conversion, using four-second vertical gusts starting at 10 or 18 s.

The previous gust-cell, stability and Monte Carlo analyses remain in [preliminary results](results/preliminary/README.md) with their provenance limitations. The separate PX4-inspired 6-DOF controller experiment did not complete transition successfully.

The wind-tunnel thrust measurements at 5,695 RPM cover 0–20 m/s axial inflow. Outside this range, the model uses extrapolation or a static-thrust approximation. Installed rotor–wing interference, component mass distribution and inertia still require physical measurements. These simulation results establish feasibility within the specified model and test cases. Full 6-DOF gust robustness and flight-test validation remain open research tasks.

## Reproduce the studies

Follow [Reproduction instructions](docs/REPRODUCE.md). With the project's Python environment selected, run an individual study from VS Code or the terminal. Each study writes its results under `results/` and opens its plots by default. Use `--no-open` for unattended runs and `--quick` on grid-based studies that support it. The saved primary results use the model configuration recorded on 21 December 2026.
