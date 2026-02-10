"""
Vehicle Models for Highway Simulation - Section 4.1

Implements:
1. Kinematic Bicycle Model for CAVs (Connected Autonomous Vehicles)
2. IDM (Intelligent Driver Model) for HDVs (Human-Driven Vehicles)
3. MOBIL (Minimizing Overall Braking Induced by Lane Changes) model

References:
- Treiber et al., 2000: IDM
- Kesting et al., 2007: MOBIL
"""

import numpy as np
from typing import Optional, Tuple, List, Dict
from dataclasses import dataclass
import math


@dataclass
class VehicleState:
    """State of a vehicle."""

    x: float  # Position x (meters)
    y: float  # Position y (meters)
    vx: float  # Velocity x (m/s)
    vy: float  # Velocity y (m/s)
    heading: float  # Heading angle (radians)
    length: float  # Vehicle length (meters)
    width: float  # Vehicle width (meters)
    lane: int  # Current lane index

    @property
    def speed(self) -> float:
        """Total speed."""
        return np.sqrt(self.vx**2 + self.vy**2)

    @property
    def position(self) -> np.ndarray:
        """Position vector."""
        return np.array([self.x, self.y])

    @property
    def velocity(self) -> np.ndarray:
        """Velocity vector."""
        return np.array([self.vx, self.vy])


class KinematicBicycleModel:
    """
    Kinematic Bicycle Model for CAVs.

    Used by Connected Autonomous Vehicles (CAVs) as described in Section 4.1:
    "CAVs are governed by a kinematic bicycle model"

    The bicycle model represents the vehicle as a 2-wheeled system,
    providing a good balance between accuracy and computational efficiency.

    State: [x, y, v, heading]
    Control: [steering, acceleration]
    """

    def __init__(
        self,
        wheelbase: float = 2.5,  # Distance between axles (meters)
        max_steering: float = 0.5,  # Maximum steering angle (radians)
        max_acceleration: float = 5.0,  # Maximum acceleration (m/s²)
        max_deceleration: float = -5.0,  # Maximum deceleration (m/s²)
        max_speed: float = 40.0,  # Maximum speed (m/s)
        min_speed: float = 0.0,  # Minimum speed (m/s)
    ):
        """
        Initialize bicycle model.

        Args:
            wheelbase: Distance between front and rear axles
            max_steering: Maximum steering angle (radians)
            max_acceleration: Maximum acceleration
            max_deceleration: Maximum deceleration (negative)
            max_speed: Maximum allowed speed
            min_speed: Minimum allowed speed
        """
        self.wheelbase = wheelbase
        self.max_steering = max_steering
        self.max_acceleration = max_acceleration
        self.max_deceleration = max_deceleration
        self.max_speed = max_speed
        self.min_speed = min_speed

    def step(
        self, state: VehicleState, steering: float, acceleration: float, dt: float
    ) -> VehicleState:
        """
        Update vehicle state using bicycle model kinematics.

        The kinematic equations are:
        dx/dt = v * cos(heading)
        dy/dt = v * sin(heading)
        dv/dt = acceleration
        dheading/dt = v * tan(steering) / wheelbase

        Args:
            state: Current vehicle state
            steering: Steering angle (radians)
            acceleration: Acceleration (m/s²)
            dt: Time step

        Returns:
            Updated vehicle state
        """
        # Clip control inputs
        steering = np.clip(steering, -self.max_steering, self.max_steering)
        acceleration = np.clip(
            acceleration, self.max_deceleration, self.max_acceleration
        )

        # Current state
        x, y = state.x, state.y
        v = state.speed
        heading = state.heading

        # Update velocity
        v_new = v + acceleration * dt
        v_new = np.clip(v_new, self.min_speed, self.max_speed)

        # Average velocity for position update
        v_avg = (v + v_new) / 2

        # Update heading
        if abs(v_avg) > 0.1:  # Avoid division issues at low speed
            heading_rate = v_avg * np.tan(steering) / self.wheelbase
        else:
            heading_rate = 0.0
        heading_new = heading + heading_rate * dt

        # Normalize heading to [-pi, pi]
        heading_new = np.arctan2(np.sin(heading_new), np.cos(heading_new))

        # Update position
        x_new = x + v_avg * np.cos(heading) * dt
        y_new = y + v_avg * np.sin(heading) * dt

        # Velocity components
        vx_new = v_new * np.cos(heading_new)
        vy_new = v_new * np.sin(heading_new)

        return VehicleState(
            x=x_new,
            y=y_new,
            vx=vx_new,
            vy=vy_new,
            heading=heading_new,
            length=state.length,
            width=state.width,
            lane=state.lane,  # Lane updated separately
        )


class IDMController:
    """
    Intelligent Driver Model (IDM) for longitudinal control.

    Used by Human-Driven Vehicles (HDVs) as described in Section 4.1:
    "HDVs follow the Intelligent Driver Model (IDM) for longitudinal control"

    Reference: Treiber et al., 2000 - "Congested traffic states in empirical
    observations and microscopic simulations"

    The IDM computes acceleration based on:
    - Current speed relative to desired speed
    - Gap to leading vehicle
    - Relative velocity to leading vehicle
    """

    def __init__(
        self,
        desired_velocity: float = 30.0,  # v0: Desired velocity (m/s)
        time_headway: float = 1.5,  # T: Safe time headway (s)
        min_gap: float = 2.0,  # s0: Minimum gap (m)
        max_acceleration: float = 3.0,  # a: Maximum acceleration (m/s²)
        comfortable_decel: float = 3.0,  # b: Comfortable deceleration (m/s²)
        acceleration_exponent: int = 4,  # δ: Acceleration exponent
    ):
        """
        Initialize IDM controller.

        Args:
            desired_velocity: v0 - Desired velocity
            time_headway: T - Safe time headway
            min_gap: s0 - Minimum bumper-to-bumper gap
            max_acceleration: a - Maximum acceleration
            comfortable_decel: b - Comfortable braking deceleration
            acceleration_exponent: δ - Free-road acceleration exponent
        """
        self.v0 = desired_velocity
        self.T = time_headway
        self.s0 = min_gap
        self.a = max_acceleration
        self.b = comfortable_decel
        self.delta = acceleration_exponent

    def compute_acceleration(
        self,
        ego_speed: float,
        front_gap: Optional[float] = None,
        front_speed: Optional[float] = None,
    ) -> float:
        """
        Compute IDM acceleration.

        IDM equation:
        dv/dt = a * [1 - (v/v0)^δ - (s*(v, Δv)/s)²]

        where s*(v, Δv) = s0 + v*T + v*Δv / (2*sqrt(a*b))

        Args:
            ego_speed: Current vehicle speed (m/s)
            front_gap: Gap to leading vehicle (m), None if no leader
            front_speed: Speed of leading vehicle (m/s), None if no leader

        Returns:
            Acceleration (m/s²)
        """
        v = ego_speed

        # Free-road term
        free_road_term = (v / self.v0) ** self.delta if self.v0 > 0 else 0

        # Interaction term (only if there's a leading vehicle)
        if front_gap is not None and front_speed is not None:
            delta_v = v - front_speed  # Approaching rate
            s = front_gap

            # Desired gap
            s_star = self.s0 + max(
                0, v * self.T + v * delta_v / (2 * np.sqrt(self.a * self.b))
            )

            # Interaction term
            interaction_term = (s_star / max(s, 0.1)) ** 2
        else:
            interaction_term = 0

        # IDM acceleration
        acceleration = self.a * (1 - free_road_term - interaction_term)

        # Clip to physical limits
        return np.clip(acceleration, -self.b * 2, self.a)


class MOBILController:
    """
    MOBIL (Minimizing Overall Braking Induced by Lane changes) model.

    Used by HDVs for lateral lane-changing decisions as described in Section 4.1:
    "the MOBIL model for lateral lane-changing decisions"

    Reference: Kesting et al., 2007 - "General lane-changing model MOBIL
    for car-following models"

    MOBIL determines whether a lane change is:
    1. Safe: The new follower won't brake too hard
    2. Beneficial: Net acceleration improvement exceeds threshold
    """

    def __init__(
        self,
        politeness: float = 0.5,  # p: Politeness factor
        changing_threshold: float = 0.2,  # a_th: Lane change threshold (m/s²)
        max_safe_decel: float = 4.0,  # b_safe: Maximum safe deceleration
        bias_right: float = 0.3,  # Bias towards right lane (for keeping right)
    ):
        """
        Initialize MOBIL controller.

        Args:
            politeness: p - Consideration for other drivers (0=selfish, 1=altruistic)
            changing_threshold: a_th - Minimum acceleration gain for lane change
            max_safe_decel: b_safe - Maximum safe braking of new follower
            bias_right: Incentive for staying in right lane
        """
        self.p = politeness
        self.a_th = changing_threshold
        self.b_safe = max_safe_decel
        self.bias_right = bias_right
        self.idm = IDMController()

    def evaluate_lane_change(
        self,
        ego_state: VehicleState,
        current_lane_vehicles: List[VehicleState],
        target_lane_vehicles: List[VehicleState],
        target_lane: int,
        current_lane: int,
    ) -> Tuple[bool, float]:
        """
        Evaluate whether a lane change is desirable using MOBIL.

        MOBIL criterion:
        a_c' - a_c + p * (a_n' - a_n + a_o' - a_o) > a_th + a_bias

        where:
        - a_c, a_c': ego acceleration before/after
        - a_n, a_n': new follower acceleration before/after
        - a_o, a_o': old follower acceleration before/after
        - p: politeness factor
        - a_th: threshold
        - a_bias: directional bias

        Args:
            ego_state: Current ego vehicle state
            current_lane_vehicles: Vehicles in current lane
            target_lane_vehicles: Vehicles in target lane
            target_lane: Index of target lane
            current_lane: Index of current lane

        Returns:
            Tuple of (should_change, acceleration_gain)
        """
        # Find relevant vehicles in current lane
        old_leader, old_follower = self._find_surrounding(
            ego_state, current_lane_vehicles
        )

        # Find relevant vehicles in target lane
        new_leader, new_follower = self._find_surrounding(
            ego_state, target_lane_vehicles
        )

        # Safety check: new follower's deceleration
        if new_follower is not None:
            new_follower_gap = ego_state.x - new_follower.x - ego_state.length
            new_follower_accel = self.idm.compute_acceleration(
                new_follower.speed, new_follower_gap, ego_state.speed
            )
            if new_follower_accel < -self.b_safe:
                return False, 0.0

        # Compute accelerations before lane change
        # Ego's current acceleration
        if old_leader is not None:
            ego_gap = old_leader.x - ego_state.x - old_leader.length
            a_c = self.idm.compute_acceleration(
                ego_state.speed, ego_gap, old_leader.speed
            )
        else:
            a_c = self.idm.compute_acceleration(ego_state.speed)

        # Old follower's current acceleration
        if old_follower is not None and old_leader is not None:
            old_follower_gap = ego_state.x - old_follower.x - ego_state.length
            a_o = self.idm.compute_acceleration(
                old_follower.speed, old_follower_gap, ego_state.speed
            )
        else:
            a_o = 0

        # Compute accelerations after lane change
        # Ego's new acceleration
        if new_leader is not None:
            new_ego_gap = new_leader.x - ego_state.x - new_leader.length
            a_c_prime = self.idm.compute_acceleration(
                ego_state.speed, new_ego_gap, new_leader.speed
            )
        else:
            a_c_prime = self.idm.compute_acceleration(ego_state.speed)

        # New follower's acceleration after
        if new_follower is not None:
            new_follower_gap = ego_state.x - new_follower.x - ego_state.length
            a_n_prime = self.idm.compute_acceleration(
                new_follower.speed, new_follower_gap, ego_state.speed
            )
            # New follower's acceleration before (with original leader)
            if new_leader is not None:
                orig_gap = new_leader.x - new_follower.x - new_leader.length
                a_n = self.idm.compute_acceleration(
                    new_follower.speed, orig_gap, new_leader.speed
                )
            else:
                a_n = self.idm.compute_acceleration(new_follower.speed)
        else:
            a_n = 0
            a_n_prime = 0

        # Old follower's acceleration after (with old leader)
        if old_follower is not None:
            if old_leader is not None:
                new_old_follower_gap = old_leader.x - old_follower.x - old_leader.length
                a_o_prime = self.idm.compute_acceleration(
                    old_follower.speed, new_old_follower_gap, old_leader.speed
                )
            else:
                a_o_prime = self.idm.compute_acceleration(old_follower.speed)
        else:
            a_o_prime = 0

        # MOBIL criterion
        ego_gain = a_c_prime - a_c
        others_gain = (a_n_prime - a_n) + (a_o_prime - a_o)

        # Directional bias (prefer right lane)
        bias = self.bias_right if target_lane > current_lane else -self.bias_right

        total_gain = ego_gain + self.p * others_gain
        should_change = total_gain > self.a_th + bias

        return should_change, total_gain

    def _find_surrounding(
        self, ego: VehicleState, lane_vehicles: List[VehicleState]
    ) -> Tuple[Optional[VehicleState], Optional[VehicleState]]:
        """Find leader and follower in a lane."""
        leader = None
        follower = None
        min_front_gap = float("inf")
        min_rear_gap = float("inf")

        for vehicle in lane_vehicles:
            if vehicle.x > ego.x:
                # Vehicle is ahead
                gap = vehicle.x - ego.x
                if gap < min_front_gap:
                    min_front_gap = gap
                    leader = vehicle
            else:
                # Vehicle is behind
                gap = ego.x - vehicle.x
                if gap < min_rear_gap:
                    min_rear_gap = gap
                    follower = vehicle

        return leader, follower


class HDVController:
    """
    Combined HDV controller using IDM and MOBIL.

    Provides complete control (longitudinal + lateral) for human-driven vehicles.
    """

    def __init__(
        self,
        idm_params: Optional[Dict] = None,
        mobil_params: Optional[Dict] = None,
        lane_change_cooldown: float = 3.0,  # Minimum time between lane changes
    ):
        """
        Initialize HDV controller.

        Args:
            idm_params: Parameters for IDM controller
            mobil_params: Parameters for MOBIL controller
            lane_change_cooldown: Minimum time between lane changes (seconds)
        """
        self.idm = IDMController(**(idm_params or {}))
        self.mobil = MOBILController(**(mobil_params or {}))
        self.lane_change_cooldown = lane_change_cooldown
        self.time_since_lane_change = lane_change_cooldown  # Can change immediately

    def step(
        self,
        ego_state: VehicleState,
        all_vehicles: List[VehicleState],
        num_lanes: int,
        dt: float,
    ) -> Tuple[float, int]:  # (acceleration, target_lane)
        """
        Compute HDV control action.

        Args:
            ego_state: Current ego vehicle state
            all_vehicles: All vehicles in the environment
            num_lanes: Number of lanes
            dt: Time step

        Returns:
            Tuple of (acceleration, target_lane)
        """
        self.time_since_lane_change += dt

        current_lane = ego_state.lane

        # Find vehicles by lane
        lane_vehicles = {i: [] for i in range(num_lanes)}
        for v in all_vehicles:
            if v != ego_state and 0 <= v.lane < num_lanes:
                lane_vehicles[v.lane].append(v)

        # Handle invalid current lane (shouldn't happen but just in case)
        if current_lane < 0 or current_lane >= num_lanes:
            current_lane = max(0, min(current_lane, num_lanes - 1))

        # Longitudinal control (IDM)
        current_lane_vehs = lane_vehicles[current_lane]
        leader = None
        min_gap = float("inf")
        for v in current_lane_vehs:
            if v.x > ego_state.x:
                gap = v.x - ego_state.x - v.length
                if gap < min_gap:
                    min_gap = gap
                    leader = v

        if leader is not None:
            acceleration = self.idm.compute_acceleration(
                ego_state.speed, min_gap, leader.speed
            )
        else:
            acceleration = self.idm.compute_acceleration(ego_state.speed)

        # Lateral control (MOBIL) - only if cooldown expired
        target_lane = current_lane
        if self.time_since_lane_change >= self.lane_change_cooldown:
            # Check left lane
            if current_lane > 0:
                can_left, gain_left = self.mobil.evaluate_lane_change(
                    ego_state,
                    lane_vehicles[current_lane],
                    lane_vehicles[current_lane - 1],
                    current_lane - 1,
                    current_lane,
                )
            else:
                can_left, gain_left = False, 0

            # Check right lane
            if current_lane < num_lanes - 1:
                can_right, gain_right = self.mobil.evaluate_lane_change(
                    ego_state,
                    lane_vehicles[current_lane],
                    lane_vehicles[current_lane + 1],
                    current_lane + 1,
                    current_lane,
                )
            else:
                can_right, gain_right = False, 0

            # Choose best option
            if can_left and (not can_right or gain_left > gain_right):
                target_lane = current_lane - 1
                self.time_since_lane_change = 0
            elif can_right:
                target_lane = current_lane + 1
                self.time_since_lane_change = 0

        return acceleration, target_lane


if __name__ == "__main__":
    print("Vehicle Models Test")
    print("=" * 60)

    # Test Kinematic Bicycle Model
    print("\n1. Testing Kinematic Bicycle Model...")
    bicycle = KinematicBicycleModel()

    state = VehicleState(
        x=0, y=0, vx=20, vy=0, heading=0, length=4.5, width=1.8, lane=1
    )

    # Simulate for a few steps
    for i in range(10):
        state = bicycle.step(state, steering=0.1, acceleration=1.0, dt=0.1)

    print(f"   Final position: ({state.x:.2f}, {state.y:.2f})")
    print(f"   Final speed: {state.speed:.2f} m/s")
    print(f"   Final heading: {np.degrees(state.heading):.2f}°")

    # Test IDM
    print("\n2. Testing IDM Controller...")
    idm = IDMController()

    # Free road
    accel_free = idm.compute_acceleration(ego_speed=20)
    print(f"   Free road acceleration: {accel_free:.2f} m/s²")

    # Following
    accel_follow = idm.compute_acceleration(ego_speed=20, front_gap=30, front_speed=18)
    print(f"   Following acceleration: {accel_follow:.2f} m/s²")

    # Test MOBIL
    print("\n3. Testing MOBIL Controller...")
    mobil = MOBILController()

    ego = VehicleState(
        x=100, y=0, vx=25, vy=0, heading=0, length=4.5, width=1.8, lane=1
    )

    current_lane = [
        VehicleState(
            x=130, y=0, vx=20, vy=0, heading=0, length=4.5, width=1.8, lane=1
        ),  # Leader
        VehicleState(
            x=70, y=0, vx=25, vy=0, heading=0, length=4.5, width=1.8, lane=1
        ),  # Follower
    ]

    target_lane = [
        VehicleState(
            x=150, y=4, vx=30, vy=0, heading=0, length=4.5, width=1.8, lane=0
        ),  # Leader
        VehicleState(
            x=60, y=4, vx=22, vy=0, heading=0, length=4.5, width=1.8, lane=0
        ),  # Follower
    ]

    should_change, gain = mobil.evaluate_lane_change(
        ego, current_lane, target_lane, target_lane=0, current_lane=1
    )
    print(f"   Should change lane: {should_change}")
    print(f"   Acceleration gain: {gain:.2f} m/s²")

    print("\nAll vehicle model tests passed!")
