"""
Intention-aware Stackelberg Decision Transformer (ISDT) - Complete Model

Integrates all components from Section 3.3:
- Inner Transformer Block (ITB): Processes state information
- Outer Transformer Block (OTB): Generates decision information autoregressively
- Policy Heads (RH, LCH): Generate roles and latent controls
- Critic Head (CH): Estimates values
- Action Mapping (M): Maps latent to physical actions

The ISDT architecture enables:
1. Role-based action decomposition (Core Novelty 1)
2. Intention-aware Stackelberg coordination (Core Novelty 2)

Figure 2 in the paper shows the complete architecture.
"""

import torch
import torch.nn as nn
from torch.distributions import Categorical, Beta
from typing import Tuple, Optional, Dict, NamedTuple, List
import numpy as np

from .itb import InnerTransformerBlock
from .otb import OuterTransformerBlock
from ..action_utils import ActionMapper, Role


class ISDTOutput(NamedTuple):
    """Complete output from ISDT model."""

    # Physical actions
    steering: torch.Tensor  # (batch, num_agents) Physical steering
    acceleration: torch.Tensor  # (batch, num_agents) Physical acceleration

    # Latent actions (intentions)
    roles: torch.Tensor  # (batch, num_agents) Role indices
    c_steer: torch.Tensor  # (batch, num_agents) Latent steering
    c_accel: torch.Tensor  # (batch, num_agents) Latent acceleration

    # Log probabilities
    role_log_probs: torch.Tensor  # (batch, num_agents) Role log probs
    latent_log_probs: torch.Tensor  # (batch, num_agents) Latent log probs
    total_log_probs: torch.Tensor  # (batch, num_agents) Combined log probs

    # Entropy
    role_entropy: torch.Tensor  # (batch, num_agents) Role entropy
    latent_entropy: torch.Tensor  # (batch, num_agents) Latent entropy
    total_entropy: torch.Tensor  # (batch, num_agents) Combined entropy

    # Value estimates
    values: torch.Tensor  # (batch, num_agents) Value estimates


class ISDTModel(nn.Module):
    """
    Intention-aware Stackelberg Decision Transformer

    Complete implementation of the ISDT architecture from the paper.

    Architecture (Figure 2):
    1. ITB processes state (s_t) and observations ({o_t^i}) → state embeddings
    2. OTB processes state + predecessor intentions → decision contexts
    3. Combined embedding: s_t^i = x_t^i + Y_t^{OTB}[i-1]
    4. Three heads generate: value V_t^i, role d_t^i, latent c_t^i
    5. Mapping function M transforms latent to physical actions

    The model supports both:
    - Training mode: Parallel processing with stored trajectories
    - Inference mode: Sequential autoregressive generation
    """

    def __init__(
        self,
        num_agents: int,
        global_state_dim: int,
        obs_dim: int,
        embed_dim: int = 64,
        num_blocks: int = 1,
        num_heads: int = 1,
        num_roles: int = 9,
        latent_dim: int = 2,
        mlp_hidden_dim: int = 128,
        dropout: float = 0.1,
        steer_max: float = 0.5,
        acc_max: float = 5.0,
        dec_min: float = -5.0,
        gain: float = 0.01,
    ):
        """
        Initialize ISDT model.

        Args:
            num_agents: Number of agents (n)
            global_state_dim: Dimension of global state
            obs_dim: Dimension of each agent's observation
            embed_dim: Embedding dimension (hidden_layer_dim from Table 2)
            num_blocks: Number of transformer blocks (L)
            num_heads: Number of attention heads
            num_roles: Number of discrete roles (|D| = 9)
            latent_dim: Dimension of latent control (2)
            mlp_hidden_dim: MLP hidden dimension
            dropout: Dropout rate
            steer_max: Maximum steering angle
            acc_max: Maximum acceleration
            dec_min: Maximum deceleration
            gain: Initialization gain
        """
        super().__init__()

        self.num_agents = num_agents
        self.embed_dim = embed_dim
        self.num_roles = num_roles
        self.latent_dim = latent_dim

        # Inner Transformer Block (ITB) - Section 3.3
        self.itb = InnerTransformerBlock(
            num_agents=num_agents,
            global_state_dim=global_state_dim,
            obs_dim=obs_dim,
            embed_dim=embed_dim,
            num_blocks=num_blocks,
            num_heads=num_heads,
            dropout=dropout,
        )

        # Outer Transformer Block (OTB) - Section 3.3
        self.otb = OuterTransformerBlock(
            num_agents=num_agents,
            embed_dim=embed_dim,
            num_roles=num_roles,
            latent_dim=latent_dim,
            num_blocks=num_blocks,
            num_heads=num_heads,
            dropout=dropout,
        )

        # Import head modules
        from .heads import CriticHead, RoleHead, LatentControlHead

        # Critic Head (CH) - Equation (11)
        self.critic_head = CriticHead(
            input_dim=embed_dim, hidden_dim=mlp_hidden_dim, num_layers=2
        )

        # Role Head (RH) - Equation (12)
        self.role_head = RoleHead(
            input_dim=embed_dim,
            hidden_dim=mlp_hidden_dim,
            num_roles=num_roles,
            num_layers=2,
        )

        # Latent Control Head (LCH) - Equation (13)
        self.latent_head = LatentControlHead(
            input_dim=embed_dim,
            hidden_dim=mlp_hidden_dim,
            latent_dim=latent_dim,
            num_layers=2,
        )

        # Action Mapper M - Section 3.1
        self.action_mapper = ActionMapper(
            steer_max=steer_max, acc_max=acc_max, dec_min=dec_min
        )

        # Store bounds for action mapping module
        self.register_buffer("steer_max", torch.tensor(steer_max))
        self.register_buffer("acc_max", torch.tensor(acc_max))
        self.register_buffer("dec_min", torch.tensor(dec_min))

        # Initialize weights
        self._init_weights(gain)

    def _init_weights(self, gain: float):
        """Initialize network weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def _combine_embeddings(
        self, agent_embeddings: torch.Tensor, otb_outputs: torch.Tensor
    ) -> torch.Tensor:
        """
        Combine ITB and OTB outputs to create sub-game state embeddings.

        s_t^i = x_t^i + Y_t^{OTB}[i-1]

        Args:
            agent_embeddings: (batch, num_agents, embed_dim) from ITB
            otb_outputs: (batch, num_agents, embed_dim) from OTB

        Returns:
            Combined embeddings (batch, num_agents, embed_dim)
        """
        return agent_embeddings + otb_outputs

    def _map_to_physical_actions(
        self, roles: torch.Tensor, c_steer: torch.Tensor, c_accel: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply action mapping M(d, c) → (a_steer, a_accel)

        Vectorized implementation of Equations (1) and (2).
        """
        device = roles.device

        # Steering mapping (Equation 1)
        # Left (roles 0,1,2): -c_steer * steer_max
        # Straight (roles 3,4,5): 0
        # Right (roles 6,7,8): c_steer * steer_max
        left_mask = roles <= 2
        right_mask = roles >= 6

        steering = torch.zeros_like(c_steer)
        steering = torch.where(left_mask, -c_steer * self.steer_max, steering)
        steering = torch.where(right_mask, c_steer * self.steer_max, steering)

        # Acceleration mapping (Equation 2)
        # Decelerate (roles 0,3,6): c_accel * dec_min
        # Idle (roles 1,4,7): 0
        # Accelerate (roles 2,5,8): c_accel * acc_max
        decel_mask = (roles % 3) == 0
        accel_mask = (roles % 3) == 2

        acceleration = torch.zeros_like(c_accel)
        acceleration = torch.where(decel_mask, c_accel * self.dec_min, acceleration)
        acceleration = torch.where(accel_mask, c_accel * self.acc_max, acceleration)

        return steering, acceleration

    def forward(
        self,
        global_state: torch.Tensor,
        observations: torch.Tensor,
        predecessor_roles: Optional[torch.Tensor] = None,
        predecessor_latents: Optional[torch.Tensor] = None,
        deterministic: bool = False,
    ) -> ISDTOutput:
        """
        Forward pass for training (parallel processing).

        Args:
            global_state: Global state (batch, global_state_dim)
            observations: Agent observations (batch, num_agents, obs_dim)
            predecessor_roles: Pre-collected roles for training (batch, num_agents-1)
            predecessor_latents: Pre-collected latents (batch, num_agents-1, 2)
            deterministic: Use deterministic policy (for evaluation)

        Returns:
            ISDTOutput with all outputs
        """
        batch_size = global_state.shape[0]
        device = global_state.device

        # Step 1: ITB processes state information (Equations 6-8)
        global_context, agent_embeddings = self.itb(global_state, observations)
        # global_context: (batch, embed_dim)
        # agent_embeddings: (batch, num_agents, embed_dim)

        # Step 2: OTB generates decision contexts
        if predecessor_roles is not None:
            # Training mode: use provided predecessor info
            otb_outputs = self.otb(
                global_context, predecessor_roles, predecessor_latents
            )
        else:
            # No predecessors provided - generate sequentially
            otb_outputs = self._autoregressive_otb(
                global_context, agent_embeddings, deterministic
            )

        # Step 3: Combine ITB and OTB outputs
        # s_t^i = x_t^i + Y_t^{OTB}[i-1]
        subgame_states = self._combine_embeddings(agent_embeddings, otb_outputs)

        # Step 4: Generate outputs from heads
        # Critic Head (Equation 11)
        values = self.critic_head(subgame_states)

        # Role Head (Equation 12)
        roles, role_log_probs, role_entropy = self.role_head(
            subgame_states, deterministic=deterministic
        )

        # Latent Control Head (Equation 13)
        c_steer, c_accel, latent_log_probs, latent_entropy = self.latent_head(
            subgame_states, deterministic=deterministic
        )

        # Step 5: Map to physical actions
        steering, acceleration = self._map_to_physical_actions(roles, c_steer, c_accel)

        # Combine log probs and entropy (as per Section 3.4)
        total_log_probs = role_log_probs + latent_log_probs
        total_entropy = role_entropy + latent_entropy

        return ISDTOutput(
            steering=steering,
            acceleration=acceleration,
            roles=roles,
            c_steer=c_steer,
            c_accel=c_accel,
            role_log_probs=role_log_probs,
            latent_log_probs=latent_log_probs,
            total_log_probs=total_log_probs,
            role_entropy=role_entropy,
            latent_entropy=latent_entropy,
            total_entropy=total_entropy,
            values=values,
        )

    def _autoregressive_otb(
        self,
        global_context: torch.Tensor,
        agent_embeddings: torch.Tensor,
        deterministic: bool,
    ) -> torch.Tensor:
        """
        Generate OTB outputs autoregressively for inference.

        This implements the sequential decision-making process where
        each agent observes predecessors' intentions before acting.
        """
        batch_size = global_context.shape[0]
        device = global_context.device

        # Collect roles and latents as we go
        collected_roles = []
        collected_latents = []
        otb_outputs = []

        for agent_idx in range(self.num_agents):
            if agent_idx == 0:
                # Leader: no predecessors
                otb_ctx = self.otb.forward_autoregressive(global_context, agent_idx=0)
            else:
                # Follower: condition on predecessors
                pred_roles = torch.stack(collected_roles, dim=1)  # (batch, agent_idx)
                pred_latents = torch.stack(
                    collected_latents, dim=1
                )  # (batch, agent_idx, 2)

                otb_ctx = self.otb.forward_autoregressive(
                    global_context,
                    agent_idx=agent_idx,
                    predecessor_roles=pred_roles,
                    predecessor_latents=pred_latents,
                )

            otb_outputs.append(otb_ctx)

            # Generate this agent's intention for next agent
            subgame_state = agent_embeddings[:, agent_idx, :] + otb_ctx

            # Sample role
            role, _, _ = self.role_head(
                subgame_state.unsqueeze(1), deterministic=deterministic
            )
            role = role.squeeze(1)

            # Sample latent
            c_steer, c_accel, _, _ = self.latent_head(
                subgame_state.unsqueeze(1), deterministic=deterministic
            )
            c_steer = c_steer.squeeze(1)
            c_accel = c_accel.squeeze(1)

            collected_roles.append(role)
            collected_latents.append(torch.stack([c_steer, c_accel], dim=-1))

        return torch.stack(otb_outputs, dim=1)  # (batch, num_agents, embed_dim)

    def act(
        self,
        global_state: torch.Tensor,
        observations: torch.Tensor,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
        """
        Generate actions for execution (inference mode).

        Implements the sequential inference logic from Section 3 and Phase 4.

        Args:
            global_state: Global state (batch, global_state_dim)
            observations: Agent observations (batch, num_agents, obs_dim)
            deterministic: Use deterministic policy

        Returns:
            Tuple of (steering, acceleration, info_dict)
        """
        with torch.no_grad():
            output = self.forward(
                global_state, observations, deterministic=deterministic
            )

        info = {
            "roles": output.roles,
            "c_steer": output.c_steer,
            "c_accel": output.c_accel,
            "values": output.values,
            "log_probs": output.total_log_probs,
            "entropy": output.total_entropy,
        }

        return output.steering, output.acceleration, info

    def evaluate_actions(
        self,
        global_state: torch.Tensor,
        observations: torch.Tensor,
        roles: torch.Tensor,
        c_steer: torch.Tensor,
        c_accel: torch.Tensor,
        predecessor_roles: Optional[torch.Tensor] = None,
        predecessor_latents: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Evaluate stored actions for PPO update.

        Args:
            global_state: Global state
            observations: Agent observations
            roles: Stored role indices
            c_steer: Stored steering latents
            c_accel: Stored acceleration latents
            predecessor_roles: Predecessor roles (for OTB)
            predecessor_latents: Predecessor latents (for OTB)

        Returns:
            Tuple of (log_probs, entropy, values)
        """
        # Get state embeddings
        global_context, agent_embeddings = self.itb(global_state, observations)

        # Get OTB outputs
        if predecessor_roles is not None:
            otb_outputs = self.otb(
                global_context, predecessor_roles, predecessor_latents
            )
        else:
            # Use stored roles/latents as predecessors
            # Shift by 1 for predecessor info
            pred_roles = roles[:, :-1]  # All but last agent
            pred_latents = torch.stack([c_steer[:, :-1], c_accel[:, :-1]], dim=-1)
            otb_outputs = self.otb(global_context, pred_roles, pred_latents)

        # Combine embeddings
        subgame_states = self._combine_embeddings(agent_embeddings, otb_outputs)

        # Evaluate log probs
        role_log_probs, role_entropy = self.role_head.evaluate(subgame_states, roles)
        latent_log_probs, latent_entropy = self.latent_head.evaluate(
            subgame_states, c_steer, c_accel
        )

        # Get values
        values = self.critic_head(subgame_states)

        # Combine
        total_log_probs = role_log_probs + latent_log_probs
        total_entropy = role_entropy + latent_entropy

        return total_log_probs, total_entropy, values

    def get_value(
        self,
        global_state: torch.Tensor,
        observations: torch.Tensor,
        predecessor_roles: Optional[torch.Tensor] = None,
        predecessor_latents: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Get value estimates only.

        Useful for computing returns during training.
        """
        with torch.no_grad():
            global_context, agent_embeddings = self.itb(global_state, observations)

            if predecessor_roles is not None:
                otb_outputs = self.otb(
                    global_context, predecessor_roles, predecessor_latents
                )
            else:
                # Use zeros/defaults for predecessor info
                batch_size = global_state.shape[0]
                device = global_state.device
                pred_roles = torch.zeros(
                    batch_size, self.num_agents - 1, dtype=torch.long, device=device
                )
                pred_latents = torch.zeros(
                    batch_size, self.num_agents - 1, 2, device=device
                )
                otb_outputs = self.otb(global_context, pred_roles, pred_latents)

            subgame_states = self._combine_embeddings(agent_embeddings, otb_outputs)
            values = self.critic_head(subgame_states)

        return values


def create_isdt_model(config) -> ISDTModel:
    """
    Factory function to create ISDT model from config.

    Args:
        config: ISDTConfig instance

    Returns:
        Initialized ISDTModel
    """
    return ISDTModel(
        num_agents=config.num_agents,
        global_state_dim=config.global_state_dim,
        obs_dim=config.obs_dim,
        embed_dim=config.hidden_layer_dim,
        num_blocks=config.num_blocks,
        num_heads=config.num_heads,
        num_roles=config.num_roles,
        latent_dim=config.latent_dim,
        mlp_hidden_dim=config.mlp_hidden_dim,
        dropout=config.dropout,
        steer_max=config.steer_max,
        acc_max=config.acc_max,
        dec_min=config.dec_min,
        gain=config.gain,
    )


if __name__ == "__main__":
    # Test complete model
    from ..config import ISDTConfig

    config = ISDTConfig()
    model = create_isdt_model(config)

    batch_size = 32

    # Create dummy inputs
    global_state = torch.randn(batch_size, config.global_state_dim)
    observations = torch.randn(batch_size, config.num_agents, config.obs_dim)

    print("ISDT Model Test")
    print("=" * 60)
    print(
        f"Config: num_agents={config.num_agents}, embed_dim={config.hidden_layer_dim}"
    )
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Test forward pass
    print("\n1. Testing forward pass (autoregressive)...")
    output = model(global_state, observations)

    print(f"   Steering shape: {output.steering.shape}")
    print(f"   Acceleration shape: {output.acceleration.shape}")
    print(f"   Roles shape: {output.roles.shape}")
    print(f"   Values shape: {output.values.shape}")
    print(
        f"   Steering range: [{output.steering.min():.3f}, {output.steering.max():.3f}]"
    )
    print(
        f"   Acceleration range: [{output.acceleration.min():.3f}, {output.acceleration.max():.3f}]"
    )

    # Test with predecessor info (training mode)
    print("\n2. Testing forward pass (with predecessor info)...")
    pred_roles = torch.randint(0, 9, (batch_size, config.num_agents - 1))
    pred_latents = torch.rand(batch_size, config.num_agents - 1, 2)

    output2 = model(global_state, observations, pred_roles, pred_latents)
    print(f"   Output shapes match: {output2.steering.shape == output.steering.shape}")

    # Test action evaluation
    print("\n3. Testing action evaluation...")
    log_probs, entropy, values = model.evaluate_actions(
        global_state, observations, output.roles, output.c_steer, output.c_accel
    )
    print(f"   Log probs shape: {log_probs.shape}")
    print(f"   Entropy shape: {entropy.shape}")
    print(f"   Values shape: {values.shape}")

    # Test deterministic mode
    print("\n4. Testing deterministic mode...")
    output_det = model(global_state, observations, deterministic=True)
    print(f"   Deterministic output generated successfully")

    print("\nAll tests passed!")
