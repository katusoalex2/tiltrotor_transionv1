"""Longitudinal wind: steady wind, 1-cos discrete gusts and Dryden turbulence.

Every model returns the wind velocity in the earth frame as (horizontal, vertical
up) in m/s at time t; the horizontal component is positive along the flight
direction (a tailwind). Models are called once per simulation step in time order.

Dryden turbulence follows MIL-HDBK-1797 (MIL-F-8785C) for low altitude: the
intensities come from the wind speed at 20 ft (light 15 kt, moderate 30 kt,
severe 45 kt), the length scales from the height, and the longitudinal and
vertical components are white noise passed through the Dryden forming filters

    H_u(s) = sigma_u sqrt(2 L_u / (pi V)) / (1 + (L_u / V) s)
    H_w(s) = sigma_w sqrt(L_w / (pi V)) (1 + sqrt(3) (L_w / V) s) / (1 + (L_w / V) s)^2

(frozen turbulence carried past the aircraft at the airspeed V). Near hover the
frozen-field assumption fails; the airspeed in the filters is floored at
``min_airspeed_mps`` so the gusts keep a finite time scale.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FT = 0.3048
KNOT = 0.514444
WIND_AT_20FT_MPS = {"light": 15 * KNOT, "moderate": 30 * KNOT, "severe": 45 * KNOT}


def dryden_intensities(height_m: float, level: str = "light"):
    """Low-altitude Dryden intensities (sigma_u, sigma_w) in m/s and length scales (L_u, L_w) in m."""
    if level not in WIND_AT_20FT_MPS:
        raise ValueError(f"turbulence level must be one of {sorted(WIND_AT_20FT_MPS)}")
    height_ft = float(np.clip(height_m / FT, 10.0, 1000.0))
    sigma_w = 0.1 * WIND_AT_20FT_MPS[level]
    sigma_u = sigma_w / (0.177 + 0.000823 * height_ft) ** 0.4
    length_w = height_ft * FT
    length_u = height_ft / (0.177 + 0.000823 * height_ft) ** 1.2 * FT
    return sigma_u, sigma_w, length_u, length_w


class CalmAir:
    def __call__(self, t: float, airspeed_mps: float = 0.0) -> np.ndarray:
        return np.zeros(2)


@dataclass(frozen=True)
class SteadyWind:
    horizontal_mps: float = 0.0
    vertical_mps: float = 0.0

    def __call__(self, t: float, airspeed_mps: float = 0.0) -> np.ndarray:
        return np.array([self.horizontal_mps, self.vertical_mps])


@dataclass(frozen=True)
class OneMinusCosineGust:
    """Discrete gust: 0.5 (1 - cos(2 pi (t - start) / duration)) x peak, zero outside the gust.

    ``horizontal_mps`` > 0 blows along the flight direction (a tailwind gust; negative is a
    headwind gust), ``vertical_mps`` > 0 blows upward (an up-gust).
    """

    start_s: float
    duration_s: float
    horizontal_mps: float = 0.0
    vertical_mps: float = 0.0

    def __post_init__(self):
        if not (np.isfinite(self.start_s) and self.start_s >= 0.0 and np.isfinite(self.duration_s)
                and self.duration_s > 0.0):
            raise ValueError("gust start must be >= 0 and its duration positive")

    def __call__(self, t: float, airspeed_mps: float = 0.0) -> np.ndarray:
        phase = (float(t) - self.start_s) / self.duration_s
        if not 0.0 <= phase <= 1.0:
            return np.zeros(2)
        return 0.5 * (1.0 - np.cos(2.0 * np.pi * phase)) * np.array([self.horizontal_mps, self.vertical_mps])


class DrydenTurbulence:
    """Seeded Dryden turbulence (longitudinal u and vertical w components).

    The forming filters are propagated exactly over the time between calls
    (white noise sampled once per interval), starting from their stationary
    distribution, so the gusts have the Dryden spectra and intensities from
    the first sample on.
    """

    def __init__(self, height_m: float = 100.0, level: str = "light", *, seed: int | None = None,
                 min_airspeed_mps: float = 3.0, scale: float = 1.0):
        self.sigma_u, self.sigma_w, self.length_u, self.length_w = dryden_intensities(height_m, level)
        self.sigma_u *= float(scale)
        self.sigma_w *= float(scale)
        self.level = level
        self.min_airspeed_mps = float(min_airspeed_mps)
        self.seed = seed
        self.reset()

    def reset(self):
        self.rng = np.random.default_rng(self.seed)
        self.time = None
        self.u_state = 0.0
        self.w_state = np.zeros(2)
        self.rate = self.min_airspeed_mps / self.length_w

    def __call__(self, t: float, airspeed_mps: float = 0.0) -> np.ndarray:
        t = float(t)
        speed = max(float(airspeed_mps), self.min_airspeed_mps)
        a = speed / self.length_w
        if self.time is None:
            self.time, self.rate = t, a
            self.u_state = self.rng.normal(0.0, self.sigma_u)
            self.w_state = np.linalg.cholesky(_w_filter_covariance(a)) @ self.rng.normal(size=2)
            return self._output()
        dt = t - self.time
        if dt <= 0.0:
            return self._output()
        self.time, self.rate = t, a
        # u: first order with time constant L_u / V and stationary std sigma_u.
        decay = np.exp(-dt * speed / self.length_u)
        self.u_state = decay * self.u_state + self.sigma_u * np.sqrt(1.0 - decay**2) * self.rng.normal()
        # w: x1' = -a x1 + x2, x2' = -a x2 + n (unit white noise), propagated exactly over dt.
        e = np.exp(-a * dt)
        x1, x2 = self.w_state
        mean = np.array([e * (x1 + dt * x2), e * x2])
        e2 = np.exp(-2.0 * a * dt)
        q11 = (1.0 - e2 * (1.0 + 2.0 * a * dt + 2.0 * (a * dt) ** 2)) / (4.0 * a**3)
        q12 = (1.0 - e2 * (1.0 + 2.0 * a * dt)) / (4.0 * a**2)
        q22 = (1.0 - e2) / (2.0 * a)
        cov = np.array([[q11, q12], [q12, q22]]) + 1e-18 * np.eye(2)
        self.w_state = mean + np.linalg.cholesky(cov) @ self.rng.normal(size=2)
        return self._output()

    def _output(self) -> np.ndarray:
        # The Dryden w filter (1 + sqrt(3) s / a) / (1 + s / a)^2 applied to the noise gives
        # a^2 (x1 + sqrt(3)/a (x2 - a x1)); it is scaled to the intensity sigma_w.
        a = self.rate
        x1, x2 = self.w_state
        shape = x1 + np.sqrt(3.0) / a * (x2 - a * x1)
        return np.array([self.u_state, self.sigma_w * shape / np.sqrt(_dryden_w_variance(a))])


def _w_filter_covariance(a: float) -> np.ndarray:
    """Stationary covariance of x1' = -a x1 + x2, x2' = -a x2 + n (unit white noise)."""
    return np.array([[1.0 / (4.0 * a**3), 1.0 / (4.0 * a**2)], [1.0 / (4.0 * a**2), 1.0 / (2.0 * a)]])


def _dryden_w_variance(a: float) -> float:
    """Variance of x1 + sqrt(3)/a (x2 - a x1) under the stationary covariance."""
    p = _w_filter_covariance(a)
    c = np.array([1.0 - np.sqrt(3.0), np.sqrt(3.0) / a])
    return float(c @ p @ c)


@dataclass(frozen=True)
class WindSum:
    """Sum of several wind models (e.g. steady wind plus turbulence)."""

    parts: tuple

    def __call__(self, t: float, airspeed_mps: float = 0.0) -> np.ndarray:
        return sum((part(t, airspeed_mps) for part in self.parts), np.zeros(2))
