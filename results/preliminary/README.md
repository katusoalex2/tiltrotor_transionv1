# Preliminary and experimental results

These studies expand the research toward broader disturbance tolerance, stability margins and six-degree-of-freedom control. Present them as preliminary or experimental evidence.

| Study | Saved output | Interpretation |
| --- | --- | --- |
| Held-cell gust tolerance, coarse grid (20 Dec 2026) | [Map](gust_cells/gust_corridor.png), [summary](gust_cells/gust_corridor.json) | 62 of 75 tested trim cells tolerated 5 m/s across the tested gust settings in the saved study. Holds fixed airspeed/tilt references. |
| Closed-loop stability, coarse grid (20 Dec 2026) | [Margins](stability/stability_margins.png), [summary](stability/stability_margins.json) | 75 of 75 tested trim cells met the saved 6 dB and 45° margin requirements. |
| Monte Carlo transitions (20 Dec 2026) | [Corridor](monte_carlo/monte_carlo_corridor.png), [metrics](monte_carlo/monte_carlo_metrics.png), [summary](monte_carlo/monte_carlo.json) | Includes 100 trials per direction and turbulence level, with parameter perturbations and calm, light and moderate Dryden turbulence. Includes failed trials and failure reasons. |
| PX4-inspired 6-DOF experiment (21 Dec 2026) | [Response](px4_mirror/wind_tunnel/px4_mirror_transition.png), [summary](px4_mirror/wind_tunnel/summary.json) | Transition failed after 12.26 s with 20.03 m maximum altitude loss. The result documents an unresolved controller experiment. |

The first three saved summaries lack an aircraft signature, so equivalence with the current aircraft and controller cannot be established from the saved files. Recompute them with the current model before quoting their numerical results as final robustness or stability findings. Earlier duplicate or superseded grid runs have been omitted.

The PX4-inspired experiment carries the current aircraft signature. It demonstrates the remaining challenge of full 6-DOF control and allocation. See [implementation notes](../../docs/PX4_MIRROR_GUIDE.md).

Commands to regenerate each study are in [Reproduction instructions](../../docs/REPRODUCE.md). Newly generated results go into their own study folders in `results/`.
