"""
Role-based Action Generation Framework (Section 3.1)

Implements the core novelty of decomposing action generation into:
1. Discrete role classification (9 roles from Table 1)
2. Continuous latent control regression in (0,1)²
3. Deterministic mapping function M(d, c) → a_final

This module contains:
- Role enum definitions (Table 1)
- Mapping function M (Equations 1 & 2)
- Proof implementation for Proposition 1
"""

from enum import IntEnum
from typing import Tuple, NamedTuple, Optional
import torch
import torch.nn as nn
import numpy as np


class Role(IntEnum):
    """
    Discrete roles from Table 1 of the paper.

    The role set D = {d1, ..., d9} forms a complete and disjoint partition
    of the action space, where each role corresponds to a unique behavioral primitive.

    Steering categories: Left (d1-d3), Straight (d4-d6), Right (d7-d9)
    Thrust categories: Decelerate (d1,d4,d7), Idle (d2,d5,d8), Accelerate (d3,d6,d9)
    """

    TURN_LEFT_DECELERATE = 0  # d1: (-steer_max, 0) × (dec_min, 0)
    TURN_LEFT_IDLE = 1  # d2: (-steer_max, 0) × {0}
    TURN_LEFT_ACCELERATE = 2  # d3: (-steer_max, 0) × (0, acc_max)
    STRAIGHT_DECELERATE = 3  # d4: {0} × (dec_min, 0)
    STRAIGHT_IDLE = 4  # d5: {0} × {0}
    STRAIGHT_ACCELERATE = 5  # d6: {0} × (0, acc_max)
    TURN_RIGHT_DECELERATE = 6  # d7: (0, steer_max) × (dec_min, 0)
    TURN_RIGHT_IDLE = 7  # d8: (0, steer_max) × {0}
    TURN_RIGHT_ACCELERATE = 8  # d9: (0, steer_max) × (0, acc_max)


class Action(NamedTuple):
    """Final executed action tuple."""

    steering: float  # a_steer ∈ (-steer_max, steer_max)
    acceleration: float  # a_accel ∈ (dec_min, acc_max)


class LatentAction(NamedTuple):
    """Latent action representation (intention)."""

    role: Role  # Discrete role d ∈ D
    c_steer: float  # Latent steering control ∈ (0, 1)
    c_accel: float  # Latent acceleration control ∈ (0, 1)


class ActionMapper:
    """
    Deterministic mapping function M: D × C → A_orig

    Maps from latent space (role, c_steer, c_accel) to physical action space.

    As per Proposition 1, this mapping ensures A_final = A_orig,
    maintaining full expressiveness of the original continuous action space.

    Implementation of Equations (1) and (2) from Section 3.1
    """

    # Role categories for vectorized operations
    LEFT_ROLES = {
        Role.TURN_LEFT_DECELERATE,
        Role.TURN_LEFT_IDLE,
        Role.TURN_LEFT_ACCELERATE,
    }
    STRAIGHT_ROLES = {
        Role.STRAIGHT_DECELERATE,
        Role.STRAIGHT_IDLE,
        Role.STRAIGHT_ACCELERATE,
    }
    RIGHT_ROLES = {
        Role.TURN_RIGHT_DECELERATE,
        Role.TURN_RIGHT_IDLE,
        Role.TURN_RIGHT_ACCELERATE,
    }

    DECELERATE_ROLES = {
        Role.TURN_LEFT_DECELERATE,
        Role.STRAIGHT_DECELERATE,
        Role.TURN_RIGHT_DECELERATE,
    }
    IDLE_ROLES = {Role.TURN_LEFT_IDLE, Role.STRAIGHT_IDLE, Role.TURN_RIGHT_IDLE}
    ACCELERATE_ROLES = {
        Role.TURN_LEFT_ACCELERATE,
        Role.STRAIGHT_ACCELERATE,
        Role.TURN_RIGHT_ACCELERATE,
    }

    def __init__(
        self, steer_max: float = 0.5, acc_max: float = 5.0, dec_min: float = -5.0
    ):
        """
        Initialize action mapper with physical bounds.

        Args:
            steer_max: Maximum steering angle (radians), > 0
            acc_max: Maximum acceleration (m/s²), > 0
            dec_min: Maximum deceleration (m/s²), < 0
        """
        assert steer_max > 0, "steer_max must be positive"
        assert acc_max > 0, "acc_max must be positive"
        assert dec_min < 0, "dec_min must be negative"

        self.steer_max = steer_max
        self.acc_max = acc_max
        self.dec_min = dec_min

        # Pre-compute role index mappings for efficiency
        self._setup_role_indices()

    def _setup_role_indices(self):
        """Setup role index arrays for vectorized operations."""
        self.left_indices = torch.tensor([r.value for r in self.LEFT_ROLES])
        self.straight_indices = torch.tensor([r.value for r in self.STRAIGHT_ROLES])
        self.right_indices = torch.tensor([r.value for r in self.RIGHT_ROLES])

        self.decel_indices = torch.tensor([r.value for r in self.DECELERATE_ROLES])
        self.idle_indices = torch.tensor([r.value for r in self.IDLE_ROLES])
        self.accel_indices = torch.tensor([r.value for r in self.ACCELERATE_ROLES])

    def map_steering(self, role: Role, c_steer: float) -> float:
        """
        Map latent steering to physical steering angle.

        Implements Equation (1) from Section 3.1:

        a_steer = M_steer(d_j, c_steer) =
            -c_steer * steer_max    if j ∈ {1, 2, 3}  (Left)
            0                       if j ∈ {4, 5, 6}  (Straight)
            c_steer * steer_max     if j ∈ {7, 8, 9}  (Right)

        Args:
            role: Discrete role d_j
            c_steer: Latent steering control ∈ (0, 1)

        Returns:
            Physical steering angle a_steer ∈ (-steer_max, steer_max)
        """
        if role in self.LEFT_ROLES:
            return -c_steer * self.steer_max
        elif role in self.STRAIGHT_ROLES:
            return 0.0
        else:  # RIGHT_ROLES
            return c_steer * self.steer_max

    def map_acceleration(self, role: Role, c_accel: float) -> float:
        """
        Map latent acceleration to physical acceleration.

        Implements Equation (2) from Section 3.1:

        a_accel = M_accel(d_j, c_accel) =
            c_accel * dec_min       if j ∈ {1, 4, 7}  (Decelerate)
            0                       if j ∈ {2, 5, 8}  (Idle)
            c_accel * acc_max       if j ∈ {3, 6, 9}  (Accelerate)

        Args:
            role: Discrete role d_j
            c_accel: Latent acceleration control ∈ (0, 1)

        Returns:
            Physical acceleration a_accel ∈ (dec_min, acc_max)
        """
        if role in self.DECELERATE_ROLES:
            return c_accel * self.dec_min  # Note: dec_min is negative
        elif role in self.IDLE_ROLES:
            return 0.0
        else:  # ACCELERATE_ROLES
            return c_accel * self.acc_max

    def map(self, role: Role, c_steer: float, c_accel: float) -> Action:
        """
        Complete mapping function M(d, c) → a_final

        Args:
            role: Discrete role d ∈ D
            c_steer: Latent steering control ∈ (0, 1)
            c_accel: Latent acceleration control ∈ (0, 1)

        Returns:
            Action tuple (a_steer, a_accel)
        """
        return Action(
            steering=self.map_steering(role, c_steer),
            acceleration=self.map_acceleration(role, c_accel),
        )

    def map_latent(self, latent: LatentAction) -> Action:
        """Map LatentAction to Action."""
        return self.map(latent.role, latent.c_steer, latent.c_accel)

    def map_batch(
        self, roles: torch.Tensor, c_steer: torch.Tensor, c_accel: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Batch mapping for efficient GPU operations.

        Args:
            roles: (batch_size,) tensor of role indices
            c_steer: (batch_size,) tensor of latent steering values
            c_accel: (batch_size,) tensor of latent acceleration values

        Returns:
            Tuple of (a_steer, a_accel) tensors
        """
        device = roles.device
        batch_size = roles.shape[0]

        # Initialize outputs
        a_steer = torch.zeros(batch_size, device=device)
        a_accel = torch.zeros(batch_size, device=device)

        # Steering mapping (Equation 1)
        left_mask = (roles == 0) | (roles == 1) | (roles == 2)
        right_mask = (roles == 6) | (roles == 7) | (roles == 8)
        # straight_mask implicitly has a_steer = 0

        a_steer[left_mask] = -c_steer[left_mask] * self.steer_max
        a_steer[right_mask] = c_steer[right_mask] * self.steer_max

        # Acceleration mapping (Equation 2)
        decel_mask = (roles == 0) | (roles == 3) | (roles == 6)
        accel_mask = (roles == 2) | (roles == 5) | (roles == 8)
        # idle_mask implicitly has a_accel = 0

        a_accel[decel_mask] = c_accel[decel_mask] * self.dec_min
        a_accel[accel_mask] = c_accel[accel_mask] * self.acc_max

        return a_steer, a_accel

    def inverse_map(self, a_steer: float, a_accel: float) -> LatentAction:
        """
        Inverse mapping from physical action to latent space.
        Used for proof of Proposition 1 and potential expert demonstrations.

        This implements the proof construction from Section 3.1:
        Given (x, y) ∈ A_orig, we can find (d_j, c) such that M(d_j, c) = (x, y)

        Args:
            a_steer: Physical steering angle
            a_accel: Physical acceleration

        Returns:
            LatentAction (role, c_steer, c_accel)
        """
        # Determine role based on signs
        if a_steer < 0:
            steer_category = "left"
        elif a_steer == 0:
            steer_category = "straight"
        else:
            steer_category = "right"

        if a_accel < 0:
            accel_category = "decel"
        elif a_accel == 0:
            accel_category = "idle"
        else:
            accel_category = "accel"

        # Map to role
        role_map = {
            ("left", "decel"): Role.TURN_LEFT_DECELERATE,
            ("left", "idle"): Role.TURN_LEFT_IDLE,
            ("left", "accel"): Role.TURN_LEFT_ACCELERATE,
            ("straight", "decel"): Role.STRAIGHT_DECELERATE,
            ("straight", "idle"): Role.STRAIGHT_IDLE,
            ("straight", "accel"): Role.STRAIGHT_ACCELERATE,
            ("right", "decel"): Role.TURN_RIGHT_DECELERATE,
            ("right", "idle"): Role.TURN_RIGHT_IDLE,
            ("right", "accel"): Role.TURN_RIGHT_ACCELERATE,
        }

        role = role_map[(steer_category, accel_category)]

        # Compute latent coordinates (from proof)
        if a_steer != 0:
            c_steer = abs(a_steer) / self.steer_max
        else:
            c_steer = 0.0  # Arbitrary when straight

        if a_accel > 0:
            c_accel = a_accel / self.acc_max
        elif a_accel < 0:
            c_accel = abs(a_accel) / abs(self.dec_min)
        else:
            c_accel = 0.0  # Arbitrary when idle

        return LatentAction(role=role, c_steer=c_steer, c_accel=c_accel)


class ActionMapperModule(nn.Module):
    """
    PyTorch Module wrapper for ActionMapper for differentiable operations.

    Note: The mapping itself is deterministic and not learned,
    but this wrapper allows integration into the computational graph.
    """

    def __init__(
        self, steer_max: float = 0.5, acc_max: float = 5.0, dec_min: float = -5.0
    ):
        super().__init__()
        self.register_buffer("steer_max", torch.tensor(steer_max))
        self.register_buffer("acc_max", torch.tensor(acc_max))
        self.register_buffer("dec_min", torch.tensor(dec_min))

    def forward(
        self, roles: torch.Tensor, c_steer: torch.Tensor, c_accel: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass for batch action mapping.

        Args:
            roles: (batch, num_agents) tensor of role indices [0-8]
            c_steer: (batch, num_agents) tensor of latent steering
            c_accel: (batch, num_agents) tensor of latent acceleration

        Returns:
            (a_steer, a_accel) tensors of same shape
        """
        # Create masks for each category
        # Left: roles 0, 1, 2
        left_mask = roles <= 2
        # Straight: roles 3, 4, 5
        straight_mask = (roles >= 3) & (roles <= 5)
        # Right: roles 6, 7, 8
        right_mask = roles >= 6

        # Decelerate: roles 0, 3, 6 (mod 3 == 0)
        decel_mask = roles % 3 == 0
        # Idle: roles 1, 4, 7 (mod 3 == 1)
        idle_mask = roles % 3 == 1
        # Accelerate: roles 2, 5, 8 (mod 3 == 2)
        accel_mask = roles % 3 == 2

        # Compute steering (Equation 1)
        a_steer = torch.where(
            left_mask,
            -c_steer * self.steer_max,
            torch.where(
                right_mask, c_steer * self.steer_max, torch.zeros_like(c_steer)
            ),
        )

        # Compute acceleration (Equation 2)
        a_accel = torch.where(
            decel_mask,
            c_accel * self.dec_min,
            torch.where(accel_mask, c_accel * self.acc_max, torch.zeros_like(c_accel)),
        )

        return a_steer, a_accel


def verify_proposition_1():
    """
    Verification of Proposition 1: A_final = A_orig

    Tests that every point in the original action space can be
    represented by some (role, c_steer, c_accel) combination.
    """
    mapper = ActionMapper(steer_max=0.5, acc_max=5.0, dec_min=-5.0)

    print("Verifying Proposition 1: A_final = A_orig")
    print("=" * 50)

    # Test grid of actions
    n_test = 100
    steering_range = np.linspace(-0.49, 0.49, n_test)
    accel_range = np.linspace(-4.9, 4.9, n_test)

    errors = []
    for a_steer in steering_range:
        for a_accel in accel_range:
            # Inverse map
            latent = mapper.inverse_map(a_steer, a_accel)
            # Forward map
            recovered = mapper.map_latent(latent)
            # Check error
            error = abs(recovered.steering - a_steer) + abs(
                recovered.acceleration - a_accel
            )
            if error > 1e-6:
                errors.append((a_steer, a_accel, recovered, error))

    if errors:
        print(f"FAILED: {len(errors)} errors found")
        for e in errors[:5]:
            print(
                f"  Input: ({e[0]:.4f}, {e[1]:.4f}), Recovered: {e[2]}, Error: {e[3]:.6f}"
            )
    else:
        print("PASSED: All actions can be represented in latent space")
        print(f"Tested {n_test * n_test} action pairs")

    return len(errors) == 0


def get_role_description(role: Role) -> str:
    """Get human-readable description of a role."""
    descriptions = {
        Role.TURN_LEFT_DECELERATE: "Turn Left & Decelerate",
        Role.TURN_LEFT_IDLE: "Turn Left & Idle Thrust",
        Role.TURN_LEFT_ACCELERATE: "Turn Left & Accelerate",
        Role.STRAIGHT_DECELERATE: "Straight & Decelerate",
        Role.STRAIGHT_IDLE: "Straight & Idle Thrust",
        Role.STRAIGHT_ACCELERATE: "Straight & Accelerate",
        Role.TURN_RIGHT_DECELERATE: "Turn Right & Decelerate",
        Role.TURN_RIGHT_IDLE: "Turn Right & Idle Thrust",
        Role.TURN_RIGHT_ACCELERATE: "Turn Right & Accelerate",
    }
    return descriptions[role]


if __name__ == "__main__":
    # Run verification
    verify_proposition_1()

    # Example usage
    mapper = ActionMapper()

    print("\nExample mappings:")
    print("-" * 50)

    # Example: Agent decides to turn left and accelerate moderately
    role = Role.TURN_LEFT_ACCELERATE
    c_steer, c_accel = 0.5, 0.6
    action = mapper.map(role, c_steer, c_accel)
    print(f"Role: {get_role_description(role)}")
    print(f"Latent: (c_steer={c_steer}, c_accel={c_accel})")
    print(
        f"Action: (steering={action.steering:.3f} rad, accel={action.acceleration:.3f} m/s²)"
    )
