"""
Kinematic Model for Lane Change
Implements the vehicle kinematic model for smooth lane transitions.
"""

import numpy as np
from typing import Tuple


class KinematicLaneChange:
    """
    Kinematic model for lane change maneuvers.

    Paper Reference: Equation 20
    Implements kinematics with rear axle as origin.
    Uses proportional controller for lateral velocity and yaw rate.
    """

    def __init__(self, config: dict):
        """
        Args:
            config: Planning configuration
        """
        lane_change_config = config["planning"]["lane_change"]

        self.proportional_gain = lane_change_config["proportional_gain"]
        self.max_lateral_velocity = lane_change_config["max_lateral_velocity"]
        self.max_yaw_rate = lane_change_config["max_yaw_rate"]

        # Vehicle parameters
        self.wheelbase = 2.5  # meters (typical car)

    def compute_control(
        self,
        current_pos: np.ndarray,
        current_heading: float,
        target_lane_y: float,
        current_velocity: float,
    ) -> Tuple[float, float]:
        """
        Compute lateral velocity and yaw rate for lane change.

        Paper Reference: Equation 20

        Kinematics (rear axle as origin):
        dx/dt = v * cos(θ)
        dy/dt = v * sin(θ) + v_lat
        dθ/dt = ω

        Args:
            current_pos: Current position [x, y]
            current_heading: Current heading angle (radians)
            target_lane_y: Target lateral position (y-coordinate)
            current_velocity: Current longitudinal velocity

        Returns:
            v_lat: Lateral velocity command
            omega: Yaw rate command
        """
        # Lateral error
        lateral_error = target_lane_y - current_pos[1]

        # Proportional control for lateral velocity
        v_lat = self.proportional_gain * lateral_error

        # Clip to maximum lateral velocity
        v_lat = np.clip(v_lat, -self.max_lateral_velocity, self.max_lateral_velocity)

        # Yaw rate control
        # For smooth lane change, yaw rate should align vehicle with target lane
        if abs(lateral_error) > 0.1:  # Only adjust heading if significant error
            # Desired heading change to align with lane
            desired_heading_change = np.arctan2(
                lateral_error, 10.0
            )  # Smooth transition
            omega = self.proportional_gain * desired_heading_change
            omega = np.clip(omega, -self.max_yaw_rate, self.max_yaw_rate)
        else:
            # Near target lane, stabilize heading
            omega = -self.proportional_gain * current_heading
            omega = np.clip(omega, -self.max_yaw_rate, self.max_yaw_rate)

        return v_lat, omega

    def simulate_step(
        self, state: np.ndarray, v_long: float, v_lat: float, omega: float, dt: float
    ) -> np.ndarray:
        """
        Simulate one step of vehicle kinematics.

        Args:
            state: Current state [x, y, theta]
            v_long: Longitudinal velocity
            v_lat: Lateral velocity
            omega: Yaw rate
            dt: Time step

        Returns:
            Next state [x, y, theta]
        """
        x, y, theta = state

        # Update equations (Equation 20)
        x_next = x + dt * (v_long * np.cos(theta))
        y_next = y + dt * (v_long * np.sin(theta) + v_lat)
        theta_next = theta + dt * omega

        # Normalize heading to [-pi, pi]
        theta_next = np.arctan2(np.sin(theta_next), np.cos(theta_next))

        return np.array([x_next, y_next, theta_next])

    def plan_lane_change(
        self,
        start_state: np.ndarray,
        target_lane_y: float,
        velocity: float,
        time_horizon: float = 3.0,
        dt: float = 0.1,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Plan complete lane change trajectory.

        Args:
            start_state: Initial state [x, y, theta]
            target_lane_y: Target lane y-coordinate
            velocity: Constant longitudinal velocity
            time_horizon: Planning horizon
            dt: Time step

        Returns:
            trajectory: Array of states [N, 3]
            controls: Array of controls [N, 2] (v_lat, omega)
        """
        num_steps = int(time_horizon / dt)

        trajectory = [start_state]
        controls = []

        state = start_state.copy()

        for _ in range(num_steps):
            # Compute control
            v_lat, omega = self.compute_control(
                state[:2], state[2], target_lane_y, velocity
            )

            # Simulate step
            state = self.simulate_step(state, velocity, v_lat, omega, dt)

            trajectory.append(state)
            controls.append([v_lat, omega])

            # Check if reached target
            if abs(state[1] - target_lane_y) < 0.1:
                break

        return np.array(trajectory), np.array(controls)

    def is_lane_change_safe(
        self,
        current_pos: np.ndarray,
        target_lane_y: float,
        nearby_vehicles: list,
        safety_margin: float = 5.0,
    ) -> bool:
        """
        Check if lane change is safe given nearby vehicles.

        Args:
            current_pos: Current position [x, y]
            target_lane_y: Target lane y-coordinate
            nearby_vehicles: List of nearby vehicle positions
            safety_margin: Minimum safe distance

        Returns:
            True if lane change is safe
        """
        # Check if any vehicle is too close in target lane
        for vehicle_pos in nearby_vehicles:
            # Check if vehicle is in target lane
            if abs(vehicle_pos[1] - target_lane_y) < 2.0:  # 2m lane tolerance
                # Check longitudinal distance
                dx = abs(vehicle_pos[0] - current_pos[0])
                if dx < safety_margin:
                    return False

        return True


class BicycleKinematicModel:
    """
    More accurate bicycle kinematic model (optional advanced version).
    """

    def __init__(self, wheelbase: float = 2.5):
        """
        Args:
            wheelbase: Distance between front and rear axles (meters)
        """
        self.L = wheelbase

    def simulate_step(
        self, state: np.ndarray, velocity: float, steering_angle: float, dt: float
    ) -> np.ndarray:
        """
        Simulate bicycle model kinematics.

        Args:
            state: [x, y, theta, delta] where delta is steering angle
            velocity: Longitudinal velocity
            steering_angle: Front wheel steering angle
            dt: Time step

        Returns:
            Next state
        """
        x, y, theta = state[:3]

        # Bicycle model equations
        x_next = x + dt * velocity * np.cos(theta)
        y_next = y + dt * velocity * np.sin(theta)
        theta_next = theta + dt * (velocity / self.L) * np.tan(steering_angle)

        # Normalize heading
        theta_next = np.arctan2(np.sin(theta_next), np.cos(theta_next))

        return np.array([x_next, y_next, theta_next])
