#!/usr/bin/env python3
"""
Test script demonstrating smart thrust scheduling with wind tunnel data.
Shows how motors command only required thrust during transition, not maximum.
"""
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.configuration.aircraft_parameters import load_aircraft_parameters
import numpy as np

def calculate_wing_lift(aircraft, airspeed_mps, pitch_rad):
    """Calculate wing lift at given airspeed and pitch angle."""
    if airspeed_mps < 0.5:
        return 0.0
    
    # Lift = 0.5 * rho * V^2 * S * CL
    # For this test, use a simple approximation: CL ≈ 0.3 + 0.5 * alpha (in radians)
    # This avoids the complex aerodynamics module dependency
    cl_approx = 0.3 + 0.5 * pitch_rad  # Simplified linear model
    cl_approx = np.clip(cl_approx, 0, 1.5)  # Clamp to reasonable range
    
    lift = 0.5 * aircraft.air_density * (airspeed_mps ** 2) * aircraft.wing_area * cl_approx
    return max(0.0, lift)

def smart_thrust_at_speed(aircraft, airspeed_mps, pitch_rad=0.0):
    """Calculate required motor thrust for smooth transition."""
    weight_n = aircraft.mass * aircraft.gravity
    wing_lift = calculate_wing_lift(aircraft, airspeed_mps, pitch_rad)
    
    # Required vertical thrust = Weight - Wing Lift
    # Distribute equally among all 4 motors
    total_required_thrust = max(0.0, weight_n - wing_lift)
    thrust_per_motor = total_required_thrust / 4.0
    
    return thrust_per_motor, wing_lift, total_required_thrust

def main():
    aircraft = load_aircraft_parameters()
    
    print("=" * 80)
    print("SMART THRUST SCHEDULING WITH WIND TUNNEL DATA")
    print("=" * 80)
    print()
    print("Aircraft Configuration")
    print(f"  Mass: {aircraft.mass} kg")
    print(f"  Weight: {aircraft.mass * aircraft.gravity:.2f} N")
    print(f"  Wing area: {aircraft.wing_area:.2f} m²")
    print()
    
    if aircraft.wind_tunnel_thrust and len(aircraft.wind_tunnel_thrust) > 0:
        print("Wind Tunnel Thrust Data (per motor):")
        for inflow_mps, thrust_n in aircraft.wind_tunnel_thrust:
            print(f"  At {inflow_mps:2.0f} m/s inflow: {thrust_n:5.1f} N")
        print()
        max_thrust_per_motor = aircraft.wind_tunnel_thrust[0][1]
        total_max_thrust = max_thrust_per_motor * 4
        print(f"  Maximum total thrust (4 motors): {total_max_thrust:.1f} N")
    else:
        print("No wind tunnel data available")
        return 1
    
    print()
    print("ILLUSTRATIVE LEVEL-FORCE BALANCE (not a transition simulation)")
    print("Assumes all motor thrust is vertical; does not check RPM or electrical limits.")
    print("-" * 80)
    print(f"{'Airspeed':<12} {'Motor Cmd':<14} {'Wing Lift':<14} {'Total Vert':<14} {'Accel':<10}")
    print(f"{'(m/s)':<12} {'(N/motor)':<14} {'(N)':<14} {'(N)':<14} {'(m/s²)':<10}")
    print("-" * 80)
    
    speeds = [0, 2, 5, 10, 15, 20, 25, 30]
    
    for speed in speeds:
        pitch_rad = 0.0  # Hover pitch at all speeds for simplicity
        thrust_per_motor, wing_lift, total_thrust = smart_thrust_at_speed(aircraft, speed, pitch_rad)
        
        weight = aircraft.mass * aircraft.gravity
        total_vertical = total_thrust + wing_lift
        net_force = total_vertical - weight
        accel_mps2 = net_force / aircraft.mass
        # Format acceleration display
        if abs(accel_mps2) < 0.05:
            accel_str = "stable"
        elif accel_mps2 > 0:
            accel_str = f"+{accel_mps2:.2f}"
        else:
            accel_str = f"{accel_mps2:.2f}"
        
        print(f"{speed:<12.1f} {thrust_per_motor:<14.2f} {wing_lift:<14.2f} {total_vertical:<14.2f} {accel_str:<10}")
    
    print("-" * 80)
    print()
    print("KEY INSIGHTS:")
    print("-" * 80)
    print()
    print("1. HOVER (0 m/s):")
    print(f"   Motor thrust needed: {smart_thrust_at_speed(aircraft, 0)[2]:.2f} N total")
    print(f"   Aircraft weight: {aircraft.mass * aircraft.gravity:.2f} N")
    print(f"   Fraction of unrestricted measured static maximum: {(smart_thrust_at_speed(aircraft, 0)[2]/total_max_thrust)*100:.1f}%")
    print()
    
    cruise_thrust = smart_thrust_at_speed(aircraft, 30)[2]
    print("2. ILLUSTRATIVE 30 m/s POINT:")
    print(f"   Vertical motor force: {cruise_thrust:.2f} N")
    print(f"   Estimated wing lift: {smart_thrust_at_speed(aircraft, 30)[1]:.2f} N")
    print()
    print("This arithmetic does not establish a feasible cruise or dynamic transition.")
    print()
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
