"""Fixed-step closed-loop simulation of the longitudinal plant with a controller and wind."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from src.simulation.longitudinal import air_data


def simulate(plant, controller, reference, wind, x0, *, duration_s: float, stop=None, record_every: int = 1):
    """Run the closed loop; returns a dict of arrays (one entry per recorded step) plus ``status``.

    ``reference(t, measurement)`` returns the reference dict, ``wind(t, airspeed)`` the
    wind [horizontal, vertical], ``stop(t, measurement)`` (optional) ends the run early
    (status "stopped"; the step that stops it is recorded whatever ``record_every``).
    The controller is sampled every plant step (zero-order hold); its integrators are
    advanced with forward Euler.
    """
    dt = plant.dt
    steps = int(round(duration_s / dt))
    x = np.asarray(x0, dtype=float).copy()
    z = controller.initial_integrators()
    log = defaultdict(list)
    airspeed = float(np.hypot(x[2], x[3]))
    status = "completed"
    for k in range(steps + 1):
        t = k * dt
        w = np.asarray(wind(t, airspeed), dtype=float)
        m = air_data(x, w)
        airspeed = m["airspeed_mps"]
        r = reference(t, m)
        command, rate, info = controller.law(m, r, z)
        stopping = k < steps and stop is not None and stop(t, m)
        if k % record_every == 0 or stopping:
            outputs = plant.outputs(x, w)
            log["time_s"].append(t)
            for key, value in m.items():
                log[key].append(value)
            for key in ("speed_mps", "height_m", "tilt_rad"):
                log[f"ref_{key}"].append(float(r[key]))
            log["ref_acceleration_mps2"].append(float(r.get("acceleration_mps2", 0.0)))
            for key, value in info.items():
                log[key].append(float(value))
            for name, value in zip(("cmd_front_omega", "cmd_rear_omega", "cmd_vtail_rad", "cmd_tilt_rad"), command):
                log[name].append(float(value))
            log["wind_x_mps"].append(float(w[0]))
            log["wind_z_mps"].append(float(w[1]))
            for key in ("alpha", "alpha_eff", "front_pair_thrust_n", "rear_pair_thrust_n", "wing_lift_n", "ax", "az"):
                log[key].append(outputs[key])
        if k == steps:
            break
        if stopping:
            status = "stopped"
            break
        x = plant.step(x, command, w)
        z = z + rate * dt
        # Diverged: non-finite, or speeds/rates no aircraft reaches (the run has long lost control).
        if not np.all(np.isfinite(x)) or np.hypot(x[2], x[3]) > 300.0 or abs(x[5]) > 50.0:
            status = "diverged"
            break
    result = {key: np.asarray(values) for key, values in log.items()}
    result["status"] = status
    result["final_state"] = x
    result["final_integrators"] = z
    result["final_command"] = command
    return result
