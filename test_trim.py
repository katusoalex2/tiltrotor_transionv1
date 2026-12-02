#!/usr/bin/env python3
import sys
from pathlib import Path
import numpy as np

_project_root = Path(__file__).resolve().parents[0]
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from src.configuration.aircraft_parameters import load_aircraft_parameters
from src.configuration.aircraft_models import build_aircraft_dynamics
from src.dynamics.transition import solve_longitudinal_trim

aircraft = load_aircraft_parameters()
dynamics = build_aircraft_dynamics(aircraft)

# Try a simple trim at 0 m/s, 0 deg tilt
print("Testing trim solver at hover...")
result = solve_longitudinal_trim(dynamics, airspeed_mps=0.0, tilt_rad=0.0, residual_tolerance=0.005)

print(f'Feasible: {result.get("feasible", False)}')
print(f'Front RPM: {result.get("front_motor_rpm", "N/A")}')
print(f'Rear RPM: {result.get("rear_motor_rpm", "N/A")}')
print(f'Max residual: {result.get("max_normalized_residual", "N/A")}')
print(f'Result keys: {result.keys()}')


