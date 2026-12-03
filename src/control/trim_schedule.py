"""Interpolate the static-corridor trim schedule for gain scheduling.

``scripts/static_corridor.py`` writes figures/transition_study/trim_schedule.csv:
on a regular grid of airspeed and front-rotor elevation it holds the scheduled
(tail-centred) trim of the aircraft model - pitch, motor speeds, V-tail,
pair thrusts, battery current and power, wing vertical share and pitch
authority - with flags for trimmable points and for usable points (control
margins met).

Interpolation is bilinear between the four surrounding grid points. A query
counts as trimmable or usable only if every grid point that contributes to it
is, so the schedule never blends across the corridor boundary; values there are
NaN.

    schedule = TrimSchedule()
    trim = schedule.trim(airspeed_mps=18.0, tilt_deg=55.0)   # dict of floats
    if schedule.is_usable(18.0, 55.0):
        ...
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator

DEFAULT_SCHEDULE = Path(__file__).resolve().parents[2] / "figures" / "transition_study" / "trim_schedule.csv"
VALUE_FIELDS = (
    "pitch_deg", "front_rpm", "rear_rpm", "vtail_deg", "front_pair_thrust_n", "rear_pair_thrust_n",
    "wing_vertical_share", "battery_current_a", "battery_power_w",
    "nose_up_authority_nm", "nose_down_authority_nm",
)
FLAG_FIELDS = ("trimmable", "usable")


def _number(text: str) -> float:
    try:
        return float(text)
    except (TypeError, ValueError):
        return float("nan")


class TrimSchedule:
    """Bilinear lookup of the scheduled trim over (airspeed, front-rotor elevation)."""

    def __init__(self, path: str | Path = DEFAULT_SCHEDULE):
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found; run scripts/static_corridor.py first")
        with path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        if not rows:
            raise ValueError(f"{path} has no rows")
        self.speeds = np.array(sorted({float(row["airspeed_mps"]) for row in rows}))
        self.angles = np.array(sorted({float(row["front_tilt_deg"]) for row in rows}))
        index = {(float(row["front_tilt_deg"]), float(row["airspeed_mps"])): row for row in rows}
        self._interpolators = {}
        for field in VALUE_FIELDS + FLAG_FIELDS:
            table = np.full((len(self.angles), len(self.speeds)), np.nan if field in VALUE_FIELDS else 0.0)
            for i, angle in enumerate(self.angles):
                for j, speed in enumerate(self.speeds):
                    row = index.get((angle, speed))
                    if row is None:
                        continue
                    if field in FLAG_FIELDS:
                        table[i, j] = 1.0 if row.get(field) == "True" else 0.0
                    elif row.get("trimmable") == "True":
                        table[i, j] = _number(row.get(field))
            self._interpolators[field] = RegularGridInterpolator(
                (self.angles, self.speeds), table, bounds_error=False, fill_value=np.nan,
            )

    def _value(self, field: str, airspeed_mps: float, tilt_deg: float) -> float:
        return float(self._interpolators[field]([[tilt_deg, airspeed_mps]])[0])

    def trim(self, airspeed_mps: float, tilt_deg: float) -> dict[str, float]:
        """Scheduled trim at the query point; NaN outside the trimmable corridor."""
        values = {field: self._value(field, airspeed_mps, tilt_deg) for field in VALUE_FIELDS}
        if not self.is_trimmable(airspeed_mps, tilt_deg):
            values = {field: float("nan") for field in values}
        return values

    def is_trimmable(self, airspeed_mps: float, tilt_deg: float) -> bool:
        return self._value("trimmable", airspeed_mps, tilt_deg) >= 1.0 - 1e-9

    def is_usable(self, airspeed_mps: float, tilt_deg: float) -> bool:
        return self._value("usable", airspeed_mps, tilt_deg) >= 1.0 - 1e-9
