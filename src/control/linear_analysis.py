"""Linear analysis of the closed loop at an operating point: poles, loop-at-a-time margins.

The plant (with actuators) is linearised exactly by CasADi; the controller - any
object with the ``law(measurement, reference, integrators)`` interface - by
central finite differences of its outputs and integrator rates with respect to
the plant state (through the perfect air data) and its integrators. With
u = D x + C z and z' = B x + A z (deviations about the operating point):

    closed loop   [x'; z'] = [[Ap + Bp D, Bp C], [B, A]] [x; z]

Margins are taken at the plant input (each actuator channel in turn, the other
channels closed), the standard place to break a multi-loop system. With the
plant from command to state G(s) = (sI - Ap)^-1 Bp and the controller
K(s) = D + C (sI - A)^-1 B, the return ratio is M = K G (u -> u). For channel i,

    m_i(s) = M_ii + M_io (I - M_oo)^-1 M_oi,    loop gain l_i = -m_i  (negative feedback)

and the classical gain margin (where the phase of l_i crosses -180 deg), phase
margin (where |l_i| = 1) and vector margin min |1 + l_i| follow.
"""

from __future__ import annotations

import numpy as np

from src.simulation.longitudinal import air_data


def controller_linearization(controller, x, z, reference, *, channels=(0, 1, 2), relative_step=1e-6):
    """(D, C, B, A) of the controller about (x, z) for the given actuator ``channels`` of its command."""
    channels = list(channels)

    def evaluate(xv, zv):
        command, rate, _ = controller.law(air_data(xv, np.zeros(2)), reference, zv)
        return np.asarray(command)[channels], np.asarray(rate, dtype=float)

    n, nz = len(x), len(z)
    d = np.zeros((len(channels), n))
    b = np.zeros((nz, n))
    c = np.zeros((len(channels), nz))
    a = np.zeros((nz, nz))
    for i in range(n):
        step = relative_step * max(1.0, abs(x[i]))
        plus, minus = x.copy(), x.copy()
        plus[i] += step
        minus[i] -= step
        (u1, r1), (u0, r0) = evaluate(plus, z), evaluate(minus, z)
        d[:, i], b[:, i] = (u1 - u0) / (2 * step), (r1 - r0) / (2 * step)
    for i in range(nz):
        step = relative_step * max(1.0, abs(z[i]))
        plus, minus = z.copy(), z.copy()
        plus[i] += step
        minus[i] -= step
        (u1, r1), (u0, r0) = evaluate(x, plus), evaluate(x, minus)
        c[:, i], a[:, i] = (u1 - u0) / (2 * step), (r1 - r0) / (2 * step)
    return d, c, b, a


def closed_loop_matrix(ap, bp, d, c, b, a):
    return np.block([[ap + bp @ d, bp @ c], [b, a]])


def damping_and_frequency(eigenvalues):
    """Damping ratio and natural frequency (rad/s) of each eigenvalue."""
    magnitude = np.abs(eigenvalues)
    damping = np.where(magnitude > 1e-12, -np.real(eigenvalues) / np.maximum(magnitude, 1e-12), 1.0)
    return damping, magnitude


def frequency_response(a, b, frequencies):
    """(jw I - A)^-1 B for each frequency: array (len(frequencies), n, m)."""
    n = a.shape[0]
    return np.array([np.linalg.solve(1j * w * np.eye(n) - a, b) for w in frequencies])


def loop_margins(ap, bp, d, c, b, a, frequencies=None):
    """Loop-at-a-time margins at the plant input for every channel of ``bp``.

    Returns a list (one dict per channel) with gain margin (dB, the smaller of the
    upward and downward ones, inf if the phase never crosses -180 deg), phase
    margin (deg, inf without a gain crossover), their frequencies and the vector
    margin min |1 + l|.
    """
    if frequencies is None:
        frequencies = np.logspace(-3, 3, 1500)
    plant = frequency_response(ap, bp, frequencies)                      # (F, n, m)
    nz = a.shape[0]
    if nz:
        integrators = frequency_response(a, b, frequencies)              # (F, nz, n)
        controller = d[None] + c[None] @ integrators                     # (F, m, n)
    else:
        controller = np.repeat(d[None], len(frequencies), axis=0)
    loop = controller @ plant                                            # (F, m, m): u -> u
    m = loop.shape[1]
    results = []
    for i in range(m):
        others = [k for k in range(m) if k != i]
        gains = np.empty(len(frequencies), dtype=complex)
        for f in range(len(frequencies)):
            mf = loop[f]
            value = mf[i, i]
            if others:
                inner = np.eye(len(others)) - mf[np.ix_(others, others)]
                value += mf[i, others] @ np.linalg.solve(inner, mf[others, i])
            gains[f] = -value
        results.append(_margins_from_response(gains, frequencies))
    return results


INACTIVE_LOOP_GAIN = 1e-3   # a loop this weak at every frequency (an actuator with no effect) has no margins


def _margins_from_response(gains, frequencies):
    """Margins of one loop. Gain margin is signed: positive = gain may rise by that much, negative = it may
    only fall by that much (a lower margin, as with an unstable airframe); the smaller in size is kept."""
    magnitude = np.abs(gains)
    phase = np.unwrap(np.angle(gains))
    out = {"gain_margin_db": np.inf, "gain_margin_freq": np.nan, "phase_margin_deg": np.inf,
           "phase_margin_freq": np.nan, "vector_margin": float(np.min(np.abs(1.0 + gains))),
           "peak_loop_gain": float(np.max(magnitude)), "active": bool(np.max(magnitude) >= INACTIVE_LOOP_GAIN)}
    if not out["active"]:
        return out
    # Phase crossovers: phase = -180 deg (mod 360).
    shifted = (np.rad2deg(phase) + 180.0) / 360.0
    for k in np.where(np.floor(shifted[:-1]) != np.floor(shifted[1:]))[0]:
        level = np.ceil(min(shifted[k], shifted[k + 1]))
        t = (level - shifted[k]) / (shifted[k + 1] - shifted[k])
        mag = np.exp(np.log(max(magnitude[k], 1e-300)) * (1 - t) + np.log(max(magnitude[k + 1], 1e-300)) * t)
        margin = -20.0 * np.log10(max(mag, 1e-300))
        if abs(margin) < abs(out["gain_margin_db"]):
            out["gain_margin_db"] = float(margin)
            out["gain_margin_freq"] = float(frequencies[k] * (frequencies[k + 1] / frequencies[k]) ** t)
    # Gain crossovers: |l| = 1.
    above = magnitude >= 1.0
    for k in np.where(above[:-1] != above[1:])[0]:
        t = (0.0 - np.log(magnitude[k])) / (np.log(magnitude[k + 1]) - np.log(magnitude[k]))
        crossing_phase = np.rad2deg(phase[k] * (1 - t) + phase[k + 1] * t)
        # Angular distance of the crossing from -180 deg (0..180): the phase change that would put
        # the loop through the critical point. Closed-loop stability is judged from the poles.
        wrapped = (crossing_phase + 180.0) % 360.0 - 180.0
        margin = 180.0 - abs(wrapped)
        if margin < out["phase_margin_deg"]:
            out["phase_margin_deg"] = float(margin)
            out["phase_margin_freq"] = float(frequencies[k] * (frequencies[k + 1] / frequencies[k]) ** t)
    return out
