"""Transition schedules through the usable corridor (dynamic-corridor cases 1 and 2).

Front-rotor elevation follows the measured airspeed along a path inside the
static usable corridor. At each elevation e the path starts a fixed fraction
f of the way across the main usable band,

    V_path(e) = V_low(e) + f (V_high(e) - V_low(e)),

and is then shaped by four rules (CorridorPath): smoothed over elevation (the
band edges have corners, the sharpest where the lower edge drops to hover speed
above the low-speed pocket), kept a share of the band width away from either
edge, capped below a slow cruise speed (the rotors reach 0 deg before the
aircraft reaches cruise), and limited in slope so the speed falls strictly as
the elevation rises (no reversal, no near-vertical step). The speed reference is
integrated with a commanded acceleration that stays within a fraction of the
quasi-steady capability at the path point (case 6 map) and asks the tilt
actuator for at most a fraction of its rate:

    a = min(a_nominal, k_cap a_max_usable(V, e(V)), k_tilt rate_max / |de/dV|)

(mirrored with a_min when slowing down), with a jerk limit and a smooth arrival.
The schedule is a rule applied to the corridor maps; no optimiser is involved.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np


class CorridorPath:
    """Front-rotor elevation (deg) as a function of airspeed along a path through the usable corridor.

    ``fraction`` places the path across the main usable band (0 = lower edge, 1 = upper
    edge). The path is then smoothed with a Gaussian of ``smoothing_deg`` over elevation,
    kept ``edge_margin`` of the band width away from either edge, capped at
    ``speed_cap_mps`` (if given) and made monotonic with a slope of at most
    ``max_slope_deg_per_mps``, working from 0 deg upwards so the speed falls strictly
    as the elevation rises. The cap and the slope limit act after the edge margin:
    they can only lower the path speed.
    """

    def __init__(self, boundaries: dict, fraction: float, *, kind: str = "usable", smoothing_deg: float = 5.0,
                 edge_margin: float = 0.1, speed_cap_mps: float | None = None,
                 max_slope_deg_per_mps: float = 40.0):
        if not 0.0 <= fraction <= 1.0:
            raise ValueError("path fraction must be between 0 and 1")
        if not 0.0 <= edge_margin < 0.5:
            raise ValueError("edge margin must be between 0 and 0.5 of the band width")
        if max_slope_deg_per_mps <= 0.0:
            raise ValueError("the slope limit must be positive")
        lower, upper = {}, {}
        for row in boundaries[f"{kind}_lower"]:
            lower[float(row["front_tilt_deg"])] = float(row["min_airspeed_mps"])
        for row in boundaries[f"{kind}_upper"]:
            angle = float(row["front_tilt_deg"])
            upper[angle] = max(upper.get(angle, -np.inf), float(row["max_airspeed_mps"]))
        ascending = np.array(sorted(angle for angle in set(lower) & set(upper)
                                    if np.isfinite(lower[angle]) and np.isfinite(upper[angle])))  # 0 -> 90
        if len(ascending) < 2:
            raise ValueError("the corridor boundaries need at least two elevations")
        low = np.array([lower[angle] for angle in ascending])
        high = np.maximum(np.array([upper[angle] for angle in ascending]), low)
        speeds = low + fraction * (high - low)
        if smoothing_deg > 0.0:
            weights = np.exp(-0.5 * ((ascending[:, None] - ascending[None, :]) / smoothing_deg) ** 2)
            speeds = weights @ speeds / weights.sum(axis=1)
        speeds = np.clip(speeds, low + edge_margin * (high - low), high - edge_margin * (high - low))
        if speed_cap_mps is not None:
            speeds = np.minimum(speeds, float(speed_cap_mps))
        for i in range(1, len(ascending)):
            speeds[i] = min(speeds[i], speeds[i - 1] - (ascending[i] - ascending[i - 1]) / max_slope_deg_per_mps)
        reached = np.flatnonzero(speeds <= 0.0)
        if reached.size:  # the path reaches hover speed below 90 deg: it ends there
            speeds, ascending = np.append(speeds[:reached[0]], 0.0), ascending[:reached[0] + 1]
        self.fraction = float(fraction)
        self.speeds = speeds[::-1].copy()          # increasing
        self.elevations = ascending[::-1].copy()   # 90 -> 0 deg
        self.lower, self.upper = lower, upper
        self.speed_cap_mps = speed_cap_mps

    def elevation_deg(self, airspeed_mps: float) -> float:
        return float(np.interp(airspeed_mps, self.speeds, self.elevations))

    def slope_deg_per_mps(self, airspeed_mps: float, step: float = 0.25) -> float:
        return abs(self.elevation_deg(airspeed_mps + step) - self.elevation_deg(airspeed_mps - step)) / (2 * step)

    @property
    def cruise_entry_mps(self) -> float:
        """Path speed where the rotors reach 0 deg."""
        return float(self.speeds[-1])


class AccelerationCapability:
    """Bilinear lookup of the case 6 map (usable largest/smallest acceleration); NaN where unknown."""

    def __init__(self, path: str | Path):
        with Path(path).open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        self.speeds = np.array(sorted({float(row["airspeed_mps"]) for row in rows}))
        self.elevations = np.array(sorted({float(row["front_tilt_deg"]) for row in rows}))
        self.tables = {}
        for key in ("usable_max_accel_mps2", "usable_min_accel_mps2"):
            table = np.full((len(self.elevations), len(self.speeds)), np.nan)
            for row in rows:
                i = int(np.searchsorted(self.elevations, float(row["front_tilt_deg"])))
                j = int(np.searchsorted(self.speeds, float(row["airspeed_mps"])))
                table[i, j] = float(row[key])
            self.tables[key] = table

    def _lookup(self, key, airspeed_mps, elevation_deg):
        v = float(np.clip(airspeed_mps, self.speeds[0], self.speeds[-1]))
        e = float(np.clip(elevation_deg, self.elevations[0], self.elevations[-1]))
        j = min(int(np.searchsorted(self.speeds, v, side="right")) - 1, len(self.speeds) - 2)
        i = min(int(np.searchsorted(self.elevations, e, side="right")) - 1, len(self.elevations) - 2)
        fv = (v - self.speeds[j]) / (self.speeds[j + 1] - self.speeds[j])
        fe = (e - self.elevations[i]) / (self.elevations[i + 1] - self.elevations[i])
        t = self.tables[key]
        corners = np.array([t[i, j], t[i, j + 1], t[i + 1, j], t[i + 1, j + 1]])
        weights = np.array([(1 - fe) * (1 - fv), (1 - fe) * fv, fe * (1 - fv), fe * fv])
        known = np.isfinite(corners) & (weights > 0)
        if not known.any():
            return np.nan
        return float(np.sum(corners[known] * weights[known]) / np.sum(weights[known]))

    def largest(self, airspeed_mps, elevation_deg):
        return self._lookup("usable_max_accel_mps2", airspeed_mps, elevation_deg)

    def smallest(self, airspeed_mps, elevation_deg):
        return self._lookup("usable_min_accel_mps2", airspeed_mps, elevation_deg)


class FixedElevation:
    """A 'path' that holds one elevation (speed changes in cruise or hover)."""

    def __init__(self, elevation_deg: float):
        self.value = float(elevation_deg)

    def elevation_deg(self, airspeed_mps: float) -> float:
        return self.value

    def slope_deg_per_mps(self, airspeed_mps: float, step: float = 0.25) -> float:
        return 0.0


@dataclass
class SpeedProfile:
    time_s: np.ndarray
    speed_mps: np.ndarray
    acceleration_mps2: np.ndarray
    limited_by: list

    @property
    def duration_s(self) -> float:
        return float(self.time_s[-1])

    def at(self, t: float) -> tuple[float, float]:
        if t >= self.time_s[-1]:
            return float(self.speed_mps[-1]), 0.0
        return (float(np.interp(t, self.time_s, self.speed_mps)),
                float(np.interp(t, self.time_s, self.acceleration_mps2)))

    def then(self, other: "SpeedProfile") -> "SpeedProfile":
        """This profile followed by ``other`` (which starts at this one's end speed)."""
        shift = self.time_s[-1]
        return SpeedProfile(np.concatenate((self.time_s, shift + other.time_s[1:])),
                            np.concatenate((self.speed_mps, other.speed_mps[1:])),
                            np.concatenate((self.acceleration_mps2, other.acceleration_mps2[1:])),
                            self.limited_by + other.limited_by[1:])


class TiltCommand:
    """Elevation command along a path: never reverses the transition and moves at a limited rate.

    ``direction`` is "forward" (elevation only decreases) or "back" (only increases).
    """

    def __init__(self, path, direction: str, start_deg: float, rate_deg_s: float):
        if direction not in ("forward", "back"):
            raise ValueError("direction must be 'forward' or 'back'")
        self.path, self.direction, self.rate = path, direction, float(rate_deg_s)
        self.value, self.time = float(start_deg), None

    def __call__(self, t: float, airspeed_mps: float) -> float:
        target = self.path.elevation_deg(max(airspeed_mps, 0.0))
        target = min(self.value, target) if self.direction == "forward" else max(self.value, target)
        step = 0.0 if self.time is None else max(t - self.time, 0.0) * self.rate
        self.time = t
        self.value += float(np.clip(target - self.value, -step, step))
        return self.value


def plan_speed_profile(path: CorridorPath, *, start_mps: float, end_mps: float, nominal_mps2: float = 1.0,
                       capability: AccelerationCapability | None = None, capability_fraction: float = 0.5,
                       tilt_rate_deg_s: float = 20.0, tilt_rate_fraction: float = 0.5, jerk_mps3: float = 1.0,
                       dt: float = 0.01, max_time_s: float = 300.0) -> SpeedProfile:
    """Speed reference from ``start_mps`` to ``end_mps`` under the acceleration rules (module docstring)."""
    direction = 1.0 if end_mps >= start_mps else -1.0
    speed, accel, t = float(start_mps), 0.0, 0.0
    times, speeds, accels, limits = [0.0], [speed], [0.0], ["start"]
    while direction * (end_mps - speed) > 1e-3 and t < max_time_s:
        elevation = path.elevation_deg(speed)
        limit, reason = abs(nominal_mps2), "nominal"
        if capability is not None:
            cap = capability.largest(speed, elevation) if direction > 0 else -capability.smallest(speed, elevation)
            if np.isfinite(cap) and capability_fraction * cap < limit:
                limit, reason = max(capability_fraction * cap, 0.05), "capability"
        slope = path.slope_deg_per_mps(speed)
        if slope > 1e-6 and tilt_rate_fraction * tilt_rate_deg_s / slope < limit:
            limit, reason = tilt_rate_fraction * tilt_rate_deg_s / slope, "tilt rate"
        arrival = np.sqrt(2.0 * jerk_mps3 * abs(end_mps - speed))  # reach the end speed with zero acceleration
        if arrival < limit:
            limit, reason = arrival, "arrival"
        accel += float(np.clip(direction * limit - accel, -jerk_mps3 * dt, jerk_mps3 * dt))
        if direction * accel <= 0.0 and direction * (end_mps - speed) > 1e-3:
            accel = direction * 1e-3
        speed += accel * dt
        t += dt
        if direction * (speed - end_mps) > 0.0:
            speed = end_mps
        times.append(t)
        speeds.append(speed)
        accels.append(accel)
        limits.append(reason)
    while abs(accel) > 1e-9:  # bring what is left of the acceleration to zero at the jerk limit
        accel -= float(np.clip(accel, -jerk_mps3 * dt, jerk_mps3 * dt))
        t += dt
        times.append(t)
        speeds.append(speed)
        accels.append(accel)
        limits.append("arrival")
    return SpeedProfile(np.array(times), np.array(speeds), np.array(accels), limits)
