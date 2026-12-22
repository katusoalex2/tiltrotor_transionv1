# Results guide

The primary saved simulation results come from the 21 December 2026 study and the aircraft configuration in [aircraft.yaml](../config/aircraft.yaml). The principal static corridor, acceleration map, calm-air replay, dynamic corridor and verification summaries carry aircraft signature `d7ca0a24c753f2a048aa6f9bdab01166bade971fdfcda39fb73ccebdf28e8994`.

| Folder | Contents |
| --- | --- |
| [static_trim](static_trim/) | Full static corridor grid; physical and usable boundary CSVs; trim schedule used by the controller; static and trim plots; summary |
| [acceleration/quick](acceleration/quick/) | Current coarse 160-cell acceleration/deceleration map, summary and plots. The earlier full-grid output used a different aircraft signature. |
| [trajectory](trajectory/) | CasADi reference trajectory, force and vertical lift-support plots, full time history. Independent load verification is in the verification report. |
| [closed_loop](closed_loop/) | Six calm-air runs, summary metrics, corridor overlay, forward/return tracking and rate plots. Individual time histories are in `runs/`. |
| [gust_transition](gust_transition/) | Eight discrete vertical gust histories, calm-air comparison, per-case metrics and the AoA/actuator comparison plot |
| [dynamic_corridor](dynamic_corridor/) | Verified calm-air routes and witnessed grid cells, observed cell transitions, route reports and samples |
| [verification](verification/) | Aircraft data coverage, inertia and model-implementation checks, numerical load comparison and optimized-trajectory check |
| [static_trim/quick](static_trim/quick/) | Coarse static level-flight grid and trim plots |
| [stability/quick](stability/quick/) | Closed-loop stability margins on a coarse grid |
| [gust_cells/quick](gust_cells/quick/) | Held-cell gust tolerance on the coarse grid |
| [climb_descent/quick](climb_descent/quick/) | Static corridors for descent, level flight and climb at −5°, 0° and +5° |
| [sensitivity/quick](sensitivity/quick/) | All seven design/model factors on the coarse sensitivity grid |
| [monte_carlo](monte_carlo/) | Execution-check run with three trials per turbulence level; rerun the study for a larger statistical sample |
| [px4_mirror/wind_tunnel](px4_mirror/wind_tunnel/) | Fresh experimental PX4-inspired controller run, including its lost-control termination |
| [preliminary](preliminary/README.md) | Earlier robustness studies and the unsuccessful 6-DOF experiment, retained with qualification |

## Gust histories

Each gust uses a four-second one-minus-cosine profile. All runs target a 20 m/s forward transition. Positive vertical wind follows the upward convention in the longitudinal wind model. The [summary](gust_transition/summary.csv) contains the pass/fail status, height and incidence excursions, actuator and corridor metrics.

| History file | Gust amplitude | Start time |
| --- | ---: | ---: |
| [forward_20.csv](closed_loop/runs/forward_20.csv) | Calm air | — |
| [case_01.csv](gust_transition/case_01.csv) | −1 m/s | 10 s |
| [case_02.csv](gust_transition/case_02.csv) | +1 m/s | 10 s |
| [case_03.csv](gust_transition/case_03.csv) | −2 m/s | 10 s |
| [case_04.csv](gust_transition/case_04.csv) | +2 m/s | 10 s |
| [case_05.csv](gust_transition/case_05.csv) | −1 m/s | 18 s |
| [case_06.csv](gust_transition/case_06.csv) | +1 m/s | 18 s |
| [case_07.csv](gust_transition/case_07.csv) | −2 m/s | 18 s |
| [case_08.csv](gust_transition/case_08.csv) | +2 m/s | 18 s |

The calm-air case originally had a byte-identical copy named `case_00.csv`; its canonical history is the forward 20 m/s replay above. The summary and comparison retain the calm-air baseline.

## Interpretation

- Static trim feasibility and usable control margins are steady-state properties. Acceleration capability accounts for nonzero acceleration demands.
- The optimized trajectory uses direct rotor-speed decision variables and quasi-steady pitch-moment balance. It is a reference for comparison with closed-loop replay.
- The dynamic corridor represents cells visited by six successful calm-air transitions. It is a sampled set of routes rather than a complete reachability or robustness proof.
- The gust-transition results demonstrate how the closed-loop controller responds to the specified disturbances. They are separate from the earlier held-cell gust tolerance and stochastic turbulence studies.
