# PX4-inspired Python control mirror

This mirror connects a three-stage controller to the project's existing 6-DOF
tiltrotor plant. It is a research controller for simulation; it is not PX4
firmware, a flight-ready controller, or a safety certification.

## Architecture

1. `TiltrotorStateMachine` (`src/control/px4_mirror.py`) handles MC, forward
   transition, FW, and return transition. It accepts destination requests
   (`FW` from hover, `MC` from FW) as well as explicit transition phases. Rotor
   elevation follows the project convention: 90 degrees is vertical and 0 is
   forward. The transition has a timed first tilt phase and an airspeed-gated
   second phase. Quad-chute checks cover configured airspeed, pitch, body-rate,
   altitude-loss, timeout, external command, and optional pusher failure.
2. `AttitudeRateController` runs independent MC and FW rate PID/feedforward
   loops. The FW output is scheduled by airspeed and the state-machine weights
   blend the loop outputs per axis.
3. `DynamicControlAllocator` rebuilds the effectiveness matrix from the
   commanded front nacelle angle and solves bounded weighted least squares for
   four rotor thrusts and two V-tail deflections. Roll and pitch are weighted
   above collective thrust and yaw. Residuals and saturation are returned.

`PX4MirrorSimulation` (`src/simulation/px4_mirror.py`) derives airspeed from
the NED wind-relative velocity, calls the controller, advances the existing
`TiltrotorDynamics`, and stores CSV-ready state, command, allocation, altitude,
and wind histories.

## Minimal integration

```python
from src.allocation.allocator import ControlAllocator
from src.control.px4_mirror import PX4ControlMirror
from src.dynamics.state import AircraftState
from src.simulation.px4_mirror import PX4MirrorSimulation

allocator = ControlAllocator(
    k_thrust=dynamics.rotor.k_thrust,
    max_omega=dynamics.rotor.max_omega,
    motor_positions=dynamics.motor_positions,
    tilt_pivot_xz=dynamics.tilt_pivot_xz,
)
controller = PX4ControlMirror(allocator)
simulation = PX4MirrorSimulation(dynamics, controller)
state = AircraftState()  # replace with the hover initialization for the case

for tick in range(step_count):
    state, command = simulation.step(
        state,
        {"mode": "FW"},  # destination command starts a transition from MC
        dt=0.01,
        time_s=tick * 0.01,
        wind_earth=wind_model.sample(tick * 0.01),
        mc_rate_setpoint_rad_s=(0.0, 0.0, 0.0),
        fw_rate_setpoint_rad_s=(0.0, 0.0, 0.0),
        fw_thrust_n=0.0,
    )

simulation.save_csv("results/px4_mirror_transition.csv")
```

The `dynamics`, `step_count`, and `wind_model` above should be the project's
configured `TiltrotorDynamics`, chosen run length, and gust model. Supply a
3-by-2 V-tail effectiveness matrix in N·m/rad when using the rate controller;
otherwise the allocator's two tail columns have no authority. The state-machine
and controller parameters are constructor options in `px4_mirror.py`.

## Configuration and interpretation

`config/px4_mirror.yaml` records starter settings for inspection;
the current classes do not automatically load YAML. Values are placeholders,
not extracted PX4 parameters or calibrated aircraft limits. Adjust the
constructors from the aircraft configuration before interpreting plots.

The CSV `transition_altitude_loss_m` is altitude below the transition-entry
altitude (negative values indicate a gain). Allocation residual and saturation
are actuator-fit diagnostics, not a proof that nonlinear closed-loop forces
and moments track the requested command. Compare them with plant diagnostics,
stall margin, actual actuator rates, and gust-case replay when evaluating a
candidate corridor. The simplified rate loops do not implement PX4's full
quaternion attitude controllers, estimator, scheduler, arming logic, or
failsafe machinery.
