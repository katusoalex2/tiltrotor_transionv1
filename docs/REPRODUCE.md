# Reproduction instructions

## Set up

Start in the root of this project. The saved studies were run using Python 3.14.7 with the package versions in [requirements.txt](../requirements.txt). In Windows PowerShell:

```powershell
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
$py = '.\.venv\Scripts\python.exe'
```

On Linux or macOS, use `python3 -m venv .venv` and `.venv/bin/python`. The project uses NumPy, SciPy, CasADi, Matplotlib and PyYAML. Pytest runs the regression suite.

## Running scripts in VS Code

Open the project folder in VS Code and select its `.venv` Python interpreter. Open any executable study script and use **Run Python File**. Every study saves its output under this project's `results/` folder, even when the terminal starts in `scripts/`. By default, generated plots (or the CSV for the two sensitivity sweeps that produce tables) open in the system viewer at the end. Add `--no-open` to save without launching a viewer. The terminal prints the absolute output location.

For a first check, run `python scripts/model_validation.py` or `python scripts/dynamic_corridor.py`. Both can use the included current-configuration results. When static trim inputs are missing or stale, dependent studies regenerate them. A full grid can take several minutes or longer. Grid studies use the available CPU cores minus one by default, within the platform's worker limit. Use `--workers 1` for serial execution or `--workers 4` to reduce CPU usage.

## Primary studies

Run these commands in order. They regenerate the saved plots, data and summaries in the study folders under `results/`. The trim corridor is the prerequisite for the scheduled controller and each subsequent closed-loop test. The optimizer supplies the baseline in the gust comparison plot.

```powershell
& $py scripts/static_corridor.py --no-open --workers 4
& $py scripts/acceleration_capability.py --quick --no-open --workers 4
& $py scripts/optimize_longitudinal_transition.py --no-open
& $py scripts/dynamic_transitions.py --no-open
& $py scripts/transition_aoa_check.py --no-open
& $py scripts/dynamic_corridor.py --workers 1 --no-open
& $py scripts/model_validation.py --no-open
```

The full static grid contains 1,159 samples. The acceleration study uses a coarse speed/tilt grid. Omit `--quick` for the finer acceleration study. The controller prefers a compatible full acceleration map when present and uses the compatible coarse map otherwise.

## Extended robustness and stability studies

```powershell
& $py scripts/stability_margins.py --quick --no-open --workers 4
& $py scripts/gust_corridor.py --quick --no-open --workers 4
& $py scripts/monte_carlo_corridor.py --trials 100 --no-open --workers 4
& $py scripts/px4_mirror_transition.py --scenario wind_tunnel --no-open
```

These commands generate fresh results with the current aircraft configuration under `results/stability/`, `results/gust_cells/`, `results/monte_carlo/` and `results/px4_mirror/`. They can take substantial time. The last command reproduces the experimental 6-DOF controller case. Earlier saved results are documented in [preliminary results](../results/preliminary/README.md).

The sensitivity and climb/descent scripts are retained for additional analysis. Run them individually with the same Python interpreter:

```powershell
& $py scripts/wing_lift_sensitivity.py
& $py scripts/rotor_speed_limit_sensitivity.py
& $py scripts/climb_descent_corridor.py --quick
& $py scripts/corridor_sensitivity.py --quick
```

`transition_study.py` is also a command-line entry point for the static corridor. `corridor_plots.py`, `study_plots.py`, `pass_criteria.py` and `result_viewer.py` are shared utilities imported by the studies.

Omit `--quick` for the usual sensitivity grid of 2 m/s and 10 degrees. The quick sensitivity grid is 4 m/s and 30 degrees and keeps all seven design and model factors.

## Verification

```powershell
& $py -B -m pytest tests -q -p no:cacheprovider
```

The project-local environment passed all 76 regression tests, including checks for regenerating missing inputs and saving results when a viewer has locked a file. Scientific input validation and the scope of the model comparisons are documented in [validation.json](../results/verification/validation.json).
