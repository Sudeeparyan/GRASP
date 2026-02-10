"""
Policy and Value Heads - Section 3.3

Three separate heads that process the sub-game state embedding s_t^i:
1. Critic Head (CH): Value estimation V_t^i(s_t^i) - Equation (11)
2. Role Head (RH): Discrete role selection d_t^i ~ π_d^i(·|s_t^i) - Equation (12)
3. Latent Control Head (LCH): Continuous parameter c_t^i ~ π_c^i(·|s_t^i) - Equation (13)

The sub-game state embedding is created by combining ITB and OTB outputs:
    s_t^i = x_t^i + Y_t^{OTB}[i-1]
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical, Beta, Normal
from typing import Tuple, Optional, NamedTuple
import math


class PolicyOutput(NamedTuple):
    """Output from policy heads."""

    role: torch.Tensor  # Sampled role indices (batch, num_agents)
    role_logprob: torch.Tensor  # Log probability of sampled roles
    role_entropy: torch.Tensor  # Entropy of role distribution
    c_steer: torch.Tensor  # Sampled steering latent (batch, num_agents)
    c_accel: torch.Tensor  # Sampled acceleration latent (batch, num_agents)
    latent_logprob: torch.Tensor  # Log probability of latent samples
    latent_entropy: torch.Tensor  # Entropy of latent distribution


class CriticHead(nn.Module):
    """
    Critic Head (CH) - Equation (11)

    Estimates the value function:
        V_t^i(s_t^i) = V_t(s_t, d_t^{1:i-1}, c_t^{1:i-1}) = CH(s_t^i)

    The value function estimates the expected discounted return conditioned on
    the sub-game state which includes the intentions of predecessors.
    """

    def __init__(self, input_dim: int, hidden_dim: int = 128, num_layers: int = 2):
        """
        Initialize Critic Head.

        Args:
            input_dim: Dimension of sub-game state embedding
            hidden_dim: Hidden layer dimension
            num_layers: Number of hidden layers
        """
        super().__init__()

        layers = []
        current_dim = input_dim

        for i in range(num_layers):
            layers.append(nn.Linear(current_dim, hidden_dim))
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.ReLU())
            current_dim = hidden_dim

        # Output single value
        layers.append(nn.Linear(hidden_dim, 1))

        self.network = nn.Sequential(*layers)

        # Initialize output layer with small values
        self._init_weights()

    def _init_weights(self):
        """Initialize weights with orthogonal initialization."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=1.0)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        # Smaller initialization for output layer
        nn.init.orthogonal_(self.network[-1].weight, gain=0.01)

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        """
        Forward pass to estimate value.

        Args:
            s: Sub-game state embedding (batch, num_agents, embed_dim)
               or (batch, embed_dim) for single agent

        Returns:
            Value estimates (batch, num_agents) or (batch,)
        """
        if s.dim() == 3:
            # Multiple agents: (batch, num_agents, embed_dim)
            batch_size, num_agents, embed_dim = s.shape
            s_flat = s.reshape(batch_size * num_agents, embed_dim)
            values = self.network(s_flat).squeeze(-1)
            return values.reshape(batch_size, num_agents)
        else:
            # Single agent: (batch, embed_dim)
            return self.network(s).squeeze(-1)


class RoleHead(nn.Module):
    """
    Role Head (RH) - Equation (12)

    Generates discrete role distribution:
        d_t^i ~ π_d^i(·|s_t^i) = RH(s_t^i)

    The role head outputs logits for the 9 discrete roles from Table 1.
    Uses Categorical distribution for sampling during execution.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        num_roles: int = 9,
        num_layers: int = 2,
    ):
        """
        Initialize Role Head.

        Args:
            input_dim: Dimension of sub-game state embedding
            hidden_dim: Hidden layer dimension
            num_roles: Number of discrete roles (9 from Table 1)
            num_layers: Number of hidden layers
        """
        super().__init__()

        self.num_roles = num_roles

        layers = []
        current_dim = input_dim

        for i in range(num_layers):
            layers.append(nn.Linear(current_dim, hidden_dim))
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.ReLU())
            current_dim = hidden_dim

        # Output logits for each role
        layers.append(nn.Linear(hidden_dim, num_roles))

        self.network = nn.Sequential(*layers)

        # Initialize with small output weights
        self._init_weights()

    def _init_weights(self):
        """Initialize weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=1.0)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        # Smaller initialization for output layer (for exploration)
        nn.init.orthogonal_(self.network[-1].weight, gain=0.01)

    def forward(
        self, s: torch.Tensor, deterministic: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass to sample roles.

        Args:
            s: Sub-game state embedding (batch, num_agents, embed_dim)
               or (batch, embed_dim) for single agent
            deterministic: If True, return argmax instead of sampling

        Returns:
            Tuple of:
                - roles: Sampled role indices (batch, num_agents) or (batch,)
                - log_probs: Log probabilities of samples
                - entropy: Entropy of the distribution
        """
        single_agent = s.dim() == 2

        if single_agent:
            s = s.unsqueeze(1)  # (batch, 1, embed_dim)

        batch_size, num_agents, embed_dim = s.shape

        # Get logits
        s_flat = s.reshape(batch_size * num_agents, embed_dim)
        logits = self.network(s_flat)  # (batch * num_agents, num_roles)
        logits = logits.reshape(batch_size, num_agents, self.num_roles)

        # Create categorical distribution
        dist = Categorical(logits=logits)

        if deterministic:
            roles = logits.argmax(dim=-1)
        else:
            roles = dist.sample()

        log_probs = dist.log_prob(roles)
        entropy = dist.entropy()

        if single_agent:
            return roles.squeeze(1), log_probs.squeeze(1), entropy.squeeze(1)
        return roles, log_probs, entropy

    def get_logits(self, s: torch.Tensor) -> torch.Tensor:
        """Get raw logits for role distribution."""
        if s.dim() == 2:
            return self.network(s)
        else:
            batch_size, num_agents, embed_dim = s.shape
            s_flat = s.reshape(batch_size * num_agents, embed_dim)
            logits = self.network(s_flat)
            return logits.reshape(batch_size, num_agents, self.num_roles)

    def evaluate(
        self, s: torch.Tensor, roles: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Evaluate log probability and entropy for given roles.

        Args:
            s: Sub-game state embedding
            roles: Role indices to evaluate

        Returns:
            Tuple of (log_probs, entropy)
        """
        logits = self.get_logits(s)
        dist = Categorical(logits=logits)
        return dist.log_prob(roles), dist.entropy()


class LatentControlHead(nn.Module):
    """
    Latent Control Head (LCH) - Equation (13)

    Generates continuous latent control variables:
        c_t^i ~ π_c^i(·|s_t^i) = LCH(s_t^i)

    The latent control is a 2D vector (c_steer, c_accel) ∈ (0, 1)².
    Uses Beta distribution for bounded continuous values.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        latent_dim: int = 2,
        num_layers: int = 2,
        min_std: float = 1e-4,
        init_std: float = 0.5,
    ):
        """
        Initialize Latent Control Head.

        Args:
            input_dim: Dimension of sub-game state embedding
            hidden_dim: Hidden layer dimension
            latent_dim: Dimension of latent control (2 for c_steer, c_accel)
            num_layers: Number of hidden layers
            min_std: Minimum standard deviation for numerical stability
            init_std: Initial standard deviation
        """
        super().__init__()

        self.latent_dim = latent_dim
        self.min_std = min_std
        self.init_std = init_std

        # Shared feature extraction
        layers = []
        current_dim = input_dim

        for i in range(num_layers - 1):
            layers.append(nn.Linear(current_dim, hidden_dim))
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.ReLU())
            current_dim = hidden_dim

        self.features = nn.Sequential(*layers) if layers else nn.Identity()

        # Beta distribution parameters (alpha, beta) for each latent dimension
        # Using softplus to ensure positive parameters
        self.alpha_head = nn.Sequential(
            nn.Linear(current_dim if layers else input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.beta_head = nn.Sequential(
            nn.Linear(current_dim if layers else input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
        )

        self._init_weights()

    def _init_weights(self):
        """Initialize weights for good initial exploration."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=1.0)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        # Initialize beta parameters for uniform-ish distribution initially
        # Beta(1,1) is uniform on (0,1)
        for head in [self.alpha_head, self.beta_head]:
            nn.init.zeros_(head[-1].weight)
            nn.init.ones_(head[-1].bias)  # Start at alpha=beta=1 (uniform)

    def forward(
        self, s: torch.Tensor, deterministic: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass to sample latent controls.

        Args:
            s: Sub-game state embedding (batch, num_agents, embed_dim)
               or (batch, embed_dim) for single agent
            deterministic: If True, return mean instead of sampling

        Returns:
            Tuple of:
                - c_steer: Steering latent (batch, num_agents) or (batch,)
                - c_accel: Acceleration latent
                - log_probs: Log probabilities of samples
                - entropy: Entropy of the distribution
        """
        single_agent = s.dim() == 2

        if single_agent:
            s = s.unsqueeze(1)

        batch_size, num_agents, embed_dim = s.shape

        # Extract features
        s_flat = s.reshape(batch_size * num_agents, embed_dim)
        features = self.features(s_flat) if hasattr(self, "features") else s_flat

        # Get distribution parameters
        alpha = F.softplus(self.alpha_head(features)) + 1.0  # Ensure > 1 for unimodal
        beta = F.softplus(self.beta_head(features)) + 1.0

        # Create Beta distributions for each latent dimension
        dist = Beta(alpha, beta)

        if deterministic:
            # Mean of Beta distribution
            latent = alpha / (alpha + beta)
        else:
            latent = dist.rsample()  # Reparameterized sampling

        # Compute log probability (sum over latent dimensions)
        log_prob = dist.log_prob(latent).sum(dim=-1)

        # Compute entropy (sum over latent dimensions)
        entropy = dist.entropy().sum(dim=-1)

        # Reshape outputs
        latent = latent.reshape(batch_size, num_agents, self.latent_dim)
        log_prob = log_prob.reshape(batch_size, num_agents)
        entropy = entropy.reshape(batch_size, num_agents)

        # Split into steering and acceleration
        c_steer = latent[..., 0]
        c_accel = latent[..., 1]

        if single_agent:
            return (
                c_steer.squeeze(1),
                c_accel.squeeze(1),
                log_prob.squeeze(1),
                entropy.squeeze(1),
            )
        return c_steer, c_accel, log_prob, entropy

    def get_distribution_params(
        self, s: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get alpha and beta parameters of the Beta distribution."""
        if s.dim() == 3:
            batch_size, num_agents, embed_dim = s.shape
            s_flat = s.reshape(batch_size * num_agents, embed_dim)
        else:
            s_flat = s

        features = self.features(s_flat) if hasattr(self, "features") else s_flat
        alpha = F.softplus(self.alpha_head(features)) + 1.0
        beta = F.softplus(self.beta_head(features)) + 1.0

        if s.dim() == 3:
            alpha = alpha.reshape(batch_size, num_agents, self.latent_dim)
            beta = beta.reshape(batch_size, num_agents, self.latent_dim)

        return alpha, beta

    def evaluate(
        self, s: torch.Tensor, c_steer: torch.Tensor, c_accel: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Evaluate log probability and entropy for given latent controls.

        Args:
            s: Sub-game state embedding
            c_steer: Steering latent values
            c_accel: Acceleration latent values

        Returns:
            Tuple of (log_probs, entropy)
        """
        alpha, beta = self.get_distribution_params(s)

        # Stack latent values
        if c_steer.dim() == 1:
            latent = torch.stack([c_steer, c_accel], dim=-1)
        else:
            latent = torch.stack([c_steer, c_accel], dim=-1)

        # Clamp values to valid range for numerical stability
        latent = torch.clamp(latent, 1e-6, 1 - 1e-6)

        dist = Beta(alpha, beta)
        log_prob = dist.log_prob(latent).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)

        return log_prob, entropy


class GaussianLatentControlHead(nn.Module):
    """
    Alternative Latent Control Head using Gaussian distribution.

    Maps to (0, 1) using sigmoid transformation.
    May provide better gradient flow in some cases.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        latent_dim: int = 2,
        num_layers: int = 2,
        min_std: float = 0.01,
        max_std: float = 1.0,
    ):
        super().__init__()

        self.latent_dim = latent_dim
        self.min_std = min_std
        self.max_std = max_std

        # Shared features
        layers = []
        current_dim = input_dim

        for i in range(num_layers - 1):
            layers.append(nn.Linear(current_dim, hidden_dim))
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.ReLU())
            current_dim = hidden_dim

        self.features = nn.Sequential(*layers) if layers else nn.Identity()

        # Mean and log_std heads
        feat_dim = current_dim if layers else input_dim
        self.mean_head = nn.Linear(feat_dim, latent_dim)
        self.log_std_head = nn.Linear(feat_dim, latent_dim)

        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=1.0)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        # Initialize mean to produce ~0.5 after sigmoid
        nn.init.zeros_(self.mean_head.bias)  # sigmoid(0) = 0.5

    def forward(
        self, s: torch.Tensor, deterministic: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass."""
        single_agent = s.dim() == 2

        if single_agent:
            s = s.unsqueeze(1)

        batch_size, num_agents, embed_dim = s.shape
        s_flat = s.reshape(batch_size * num_agents, embed_dim)

        features = self.features(s_flat)
        mean = self.mean_head(features)
        log_std = self.log_std_head(features)

        # Constrain std
        std = torch.clamp(log_std, math.log(self.min_std), math.log(self.max_std)).exp()

        dist = Normal(mean, std)

        if deterministic:
            raw_latent = mean
        else:
            raw_latent = dist.rsample()

        # Map to (0, 1) using sigmoid
        latent = torch.sigmoid(raw_latent)

        # Log prob with Jacobian correction for sigmoid
        log_prob = dist.log_prob(raw_latent) - torch.log(latent * (1 - latent) + 1e-8)
        log_prob = log_prob.sum(dim=-1)

        entropy = dist.entropy().sum(dim=-1)

        # Reshape
        latent = latent.reshape(batch_size, num_agents, self.latent_dim)
        log_prob = log_prob.reshape(batch_size, num_agents)
        entropy = entropy.reshape(batch_size, num_agents)

        c_steer = latent[..., 0]
        c_accel = latent[..., 1]

        if single_agent:
            return (
                c_steer.squeeze(1),
                c_accel.squeeze(1),
                log_prob.squeeze(1),
                entropy.squeeze(1),
            )
        return c_steer, c_accel, log_prob, entropy


if __name__ == "__main__":
    # Test heads
    batch_size = 32
    num_agents = 5
    embed_dim = 64

    # Create dummy input
    s = torch.randn(batch_size, num_agents, embed_dim)

    # Test Critic Head
    print("Testing Critic Head:")
    critic = CriticHead(input_dim=embed_dim, hidden_dim=128)
    values = critic(s)
    print(f"  Input: {s.shape}")
    print(f"  Output: {values.shape}")
    assert values.shape == (batch_size, num_agents)

    # Test Role Head
    print("\nTesting Role Head:")
    role_head = RoleHead(input_dim=embed_dim, hidden_dim=128, num_roles=9)
    roles, role_log_probs, role_entropy = role_head(s)
    print(f"  Roles: {roles.shape}")
    print(f"  Log probs: {role_log_probs.shape}")
    print(f"  Entropy: {role_entropy.shape}")
    assert roles.shape == (batch_size, num_agents)

    # Test Latent Control Head (Beta)
    print("\nTesting Latent Control Head (Beta):")
    latent_head = LatentControlHead(input_dim=embed_dim, hidden_dim=128)
    c_steer, c_accel, latent_log_probs, latent_entropy = latent_head(s)
    print(
        f"  c_steer: {c_steer.shape}, range: [{c_steer.min():.3f}, {c_steer.max():.3f}]"
    )
    print(
        f"  c_accel: {c_accel.shape}, range: [{c_accel.min():.3f}, {c_accel.max():.3f}]"
    )
    print(f"  Log probs: {latent_log_probs.shape}")
    print(f"  Entropy: {latent_entropy.shape}")
    assert c_steer.shape == (batch_size, num_agents)
    assert (c_steer >= 0).all() and (c_steer <= 1).all()

    # Test evaluation
    print("\nTesting Evaluation:")
    role_log_eval, role_ent_eval = role_head.evaluate(s, roles)
    latent_log_eval, latent_ent_eval = latent_head.evaluate(s, c_steer, c_accel)
    print(f"  Role log prob diff: {(role_log_probs - role_log_eval).abs().max():.6f}")
    print(
        f"  Latent log prob diff: {(latent_log_probs - latent_log_eval).abs().max():.6f}"
    )

    print("\nAll tests passed!")
