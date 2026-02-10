"""
Neural Network Architectures for MAPPO and PPO baselines
Based on Section 3.2.1 (DRL Design) and Section 3.3 (Distribution Mapping)

Networks:
1. DistributionActor - Distribution-based actor (Eq 3, 4) for MAPPO/PPO
2. ValueActor - Value-based actor for baseline comparison
3. Critic - Centralized critic for MAPPO (Eq 7, 8)
4. LocalCritic - Local critic for standard PPO

Key equations:
- Eq 3: μ, σ = NN(s), a ~ N(μ, σ²)
- Eq 4: a = mapping_factor * tanh(N(μ, σ²))
- Eq 5: PPO clipped objective
- Eq 7, 8: Critic loss function
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
import numpy as np
from typing import Tuple, List, Optional

from config import NetworkConfig, get_config


def initialize_weights(layer: nn.Module, gain: float = np.sqrt(2)):
    """
    Initialize network weights using orthogonal initialization
    This is commonly used in PPO implementations for stable training
    """
    if isinstance(layer, nn.Linear):
        nn.init.orthogonal_(layer.weight, gain=gain)
        if layer.bias is not None:
            nn.init.constant_(layer.bias, 0)


class DistributionActor(nn.Module):
    """
    Distribution-based Actor Network

    Based on Section 3.2.1 and 3.3:
    - Outputs mean (μ) and standard deviation (σ) for Gaussian distribution
    - Actions sampled from N(μ, σ²)
    - Applies tanh mapping with scaling factor (Eq 4)

    This approach provides:
    - Balanced exploration and exploitation
    - Robustness against uncertainties
    - Smooth action transitions
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_sizes: Tuple[int, ...] = (256, 256),
        mapping_factor: float = 3.0,
        log_std_min: float = -20.0,
        log_std_max: float = 2.0,
        activation: str = "tanh",
    ):
        """
        Initialize Distribution Actor

        Args:
            obs_dim: Observation dimension
            action_dim: Action dimension (number of CAVs)
            hidden_sizes: Hidden layer sizes
            mapping_factor: Scaling factor for actions (max acceleration)
            log_std_min: Minimum log standard deviation
            log_std_max: Maximum log standard deviation
            activation: Activation function name
        """
        super().__init__()

        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.mapping_factor = mapping_factor
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max

        # Select activation function
        if activation == "tanh":
            self.activation = nn.Tanh()
        elif activation == "relu":
            self.activation = nn.ReLU()
        else:
            self.activation = nn.Tanh()

        # Build network layers
        layers = []
        input_dim = obs_dim

        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(input_dim, hidden_size))
            layers.append(self.activation)
            input_dim = hidden_size

        self.feature_extractor = nn.Sequential(*layers)

        # Mean head (μ) - Eq 3
        self.mean_head = nn.Linear(input_dim, action_dim)

        # Log standard deviation head (log σ) - Eq 3
        # Using log for numerical stability
        self.log_std_head = nn.Linear(input_dim, action_dim)

        # Initialize weights
        self.apply(lambda m: initialize_weights(m, gain=np.sqrt(2)))
        initialize_weights(self.mean_head, gain=0.01)
        initialize_weights(self.log_std_head, gain=0.01)

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass to get distribution parameters

        Args:
            obs: Observation tensor

        Returns:
            Tuple of (mean, std) for action distribution
        """
        features = self.feature_extractor(obs)

        # Get mean (μ)
        mean = self.mean_head(features)

        # Get log std and clamp for stability
        log_std = self.log_std_head(features)
        log_std = torch.clamp(log_std, self.log_std_min, self.log_std_max)
        std = torch.exp(log_std)

        return mean, std

    def get_action(
        self, obs: torch.Tensor, deterministic: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get action from the policy

        Implements Eq 3 and Eq 4:
        a ~ N(μ, σ²)
        a' = mapping_factor * tanh(a)

        Args:
            obs: Observation tensor
            deterministic: If True, return mean action (no exploration)

        Returns:
            Tuple of (action, log_prob)
        """
        mean, std = self.forward(obs)

        if deterministic:
            # For evaluation/execution - no exploration
            action_pre_tanh = mean
        else:
            # Sample from distribution (Eq 3)
            dist = Normal(mean, std)
            action_pre_tanh = dist.rsample()  # Reparameterization trick

        # Apply tanh mapping (Eq 4)
        action = self.mapping_factor * torch.tanh(action_pre_tanh)

        # Compute log probability with tanh correction
        # log π(a|s) = log p(u) - Σ log(1 - tanh²(u_i))
        if not deterministic:
            log_prob = dist.log_prob(action_pre_tanh)
            # Tanh squashing correction
            log_prob -= torch.log(
                self.mapping_factor * (1 - torch.tanh(action_pre_tanh).pow(2)) + 1e-6
            )
            log_prob = log_prob.sum(dim=-1, keepdim=True)
        else:
            log_prob = torch.zeros(obs.shape[0], 1, device=obs.device)

        return action, log_prob

    def evaluate_actions(
        self, obs: torch.Tensor, actions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Evaluate log probability and entropy for given actions
        Used during PPO update

        Args:
            obs: Observation tensor
            actions: Action tensor

        Returns:
            Tuple of (log_prob, entropy)
        """
        mean, std = self.forward(obs)
        dist = Normal(mean, std)

        # Inverse tanh to get pre-activation action
        # Need to clip to avoid numerical issues
        actions_clipped = torch.clamp(actions / self.mapping_factor, -0.999, 0.999)
        action_pre_tanh = torch.atanh(actions_clipped)

        # Log probability
        log_prob = dist.log_prob(action_pre_tanh)
        # Tanh correction
        log_prob -= torch.log(self.mapping_factor * (1 - actions_clipped.pow(2)) + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)

        # Entropy of the distribution
        entropy = dist.entropy().sum(dim=-1, keepdim=True)

        return log_prob, entropy


class ValueActor(nn.Module):
    """
    Value-based Actor Network (Baseline)

    Directly outputs action values instead of distribution parameters.
    Used as baseline comparison (value-based PPO in Section 4.2)

    This is the traditional approach that may lead to:
    - More abrupt action changes
    - Less robust to uncertainties
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_sizes: Tuple[int, ...] = (256, 256),
        mapping_factor: float = 3.0,
        activation: str = "tanh",
    ):
        """
        Initialize Value Actor

        Args:
            obs_dim: Observation dimension
            action_dim: Action dimension
            hidden_sizes: Hidden layer sizes
            mapping_factor: Scaling factor for actions
            activation: Activation function name
        """
        super().__init__()

        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.mapping_factor = mapping_factor

        # Select activation
        if activation == "tanh":
            self.activation = nn.Tanh()
        elif activation == "relu":
            self.activation = nn.ReLU()
        else:
            self.activation = nn.Tanh()

        # Build network
        layers = []
        input_dim = obs_dim

        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(input_dim, hidden_size))
            layers.append(self.activation)
            input_dim = hidden_size

        self.feature_extractor = nn.Sequential(*layers)

        # Output action values directly (with tanh for bounded output)
        self.action_head = nn.Linear(input_dim, action_dim)

        # Separate exploration noise (learnable or fixed)
        self.log_std = nn.Parameter(torch.zeros(action_dim))

        # Initialize weights
        self.apply(lambda m: initialize_weights(m, gain=np.sqrt(2)))
        initialize_weights(self.action_head, gain=0.01)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """
        Forward pass to get action values

        Args:
            obs: Observation tensor

        Returns:
            Action values (scaled)
        """
        features = self.feature_extractor(obs)
        action_raw = self.action_head(features)
        # Apply tanh and scale
        action = self.mapping_factor * torch.tanh(action_raw)
        return action

    def get_action(
        self, obs: torch.Tensor, deterministic: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get action from the policy

        Args:
            obs: Observation tensor
            deterministic: If True, return action without noise

        Returns:
            Tuple of (action, log_prob)
        """
        action_mean = self.forward(obs)

        if deterministic:
            return action_mean, torch.zeros(obs.shape[0], 1, device=obs.device)
        else:
            # Add exploration noise
            std = torch.exp(self.log_std)
            dist = Normal(action_mean, std)
            action = dist.sample()
            # Clip to valid range
            action = torch.clamp(action, -self.mapping_factor, self.mapping_factor)
            log_prob = dist.log_prob(action).sum(dim=-1, keepdim=True)
            return action, log_prob

    def evaluate_actions(
        self, obs: torch.Tensor, actions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Evaluate log probability and entropy for given actions

        Args:
            obs: Observation tensor
            actions: Action tensor

        Returns:
            Tuple of (log_prob, entropy)
        """
        action_mean = self.forward(obs)
        std = torch.exp(self.log_std)
        dist = Normal(action_mean, std)

        log_prob = dist.log_prob(actions).sum(dim=-1, keepdim=True)
        entropy = dist.entropy().sum(dim=-1, keepdim=True)

        return log_prob, entropy


class Critic(nn.Module):
    """
    Centralized Critic Network for MAPPO

    Based on Section 3.2.2:
    - Sees global state (all agent observations/actions)
    - Calculates centralized action-value function Q(s, a|φ)
    - Used only during training (centralized training)

    Loss function (Eq 7):
    loss(θ^C) = E[Q(s, a|φ) - y^MAPPO]²

    Target (Eq 8):
    y^MAPPO = r + γ * Q(s', a'|φ')
    """

    def __init__(
        self,
        state_dim: int,
        hidden_sizes: Tuple[int, ...] = (256, 256),
        activation: str = "tanh",
    ):
        """
        Initialize Centralized Critic

        Args:
            state_dim: Global state dimension (all vehicles)
            hidden_sizes: Hidden layer sizes
            activation: Activation function name
        """
        super().__init__()

        self.state_dim = state_dim

        # Select activation
        if activation == "tanh":
            self.activation = nn.Tanh()
        elif activation == "relu":
            self.activation = nn.ReLU()
        else:
            self.activation = nn.Tanh()

        # Build network
        layers = []
        input_dim = state_dim

        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(input_dim, hidden_size))
            layers.append(self.activation)
            input_dim = hidden_size

        self.feature_extractor = nn.Sequential(*layers)

        # Value head - outputs V(s)
        self.value_head = nn.Linear(input_dim, 1)

        # Initialize weights
        self.apply(lambda m: initialize_weights(m, gain=np.sqrt(2)))
        initialize_weights(self.value_head, gain=1.0)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Compute state value

        Args:
            state: Global state tensor

        Returns:
            State value V(s)
        """
        features = self.feature_extractor(state)
        value = self.value_head(features)
        return value


class LocalCritic(nn.Module):
    """
    Local Critic Network for standard PPO

    Unlike MAPPO's centralized critic, this only sees local observations.
    Used for distribution-based PPO and value-based PPO baselines.
    """

    def __init__(
        self,
        obs_dim: int,
        hidden_sizes: Tuple[int, ...] = (256, 256),
        activation: str = "tanh",
    ):
        """
        Initialize Local Critic

        Args:
            obs_dim: Local observation dimension
            hidden_sizes: Hidden layer sizes
            activation: Activation function name
        """
        super().__init__()

        self.obs_dim = obs_dim

        # Select activation
        if activation == "tanh":
            self.activation = nn.Tanh()
        elif activation == "relu":
            self.activation = nn.ReLU()
        else:
            self.activation = nn.Tanh()

        # Build network
        layers = []
        input_dim = obs_dim

        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(input_dim, hidden_size))
            layers.append(self.activation)
            input_dim = hidden_size

        self.feature_extractor = nn.Sequential(*layers)
        self.value_head = nn.Linear(input_dim, 1)

        # Initialize weights
        self.apply(lambda m: initialize_weights(m, gain=np.sqrt(2)))
        initialize_weights(self.value_head, gain=1.0)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """
        Compute value from local observation

        Args:
            obs: Local observation tensor

        Returns:
            State value V(s)
        """
        features = self.feature_extractor(obs)
        value = self.value_head(features)
        return value


def create_mappo_networks(
    obs_dim: int,
    global_state_dim: int,
    action_dim: int,
    config: Optional[NetworkConfig] = None,
) -> Tuple[DistributionActor, Critic]:
    """
    Create actor and critic networks for MAPPO

    Args:
        obs_dim: Local observation dimension
        global_state_dim: Global state dimension
        action_dim: Action dimension
        config: Network configuration

    Returns:
        Tuple of (actor, critic)
    """
    if config is None:
        config = get_config().network

    actor = DistributionActor(
        obs_dim=obs_dim,
        action_dim=action_dim,
        hidden_sizes=config.hidden_sizes,
        mapping_factor=config.mapping_factor,
        log_std_min=config.log_std_min,
        log_std_max=config.log_std_max,
        activation=config.activation,
    )

    critic = Critic(
        state_dim=global_state_dim,
        hidden_sizes=config.hidden_sizes,
        activation=config.activation,
    )

    return actor, critic


def create_dist_ppo_networks(
    obs_dim: int, action_dim: int, config: Optional[NetworkConfig] = None
) -> Tuple[DistributionActor, LocalCritic]:
    """
    Create networks for distribution-based PPO (baseline)

    Args:
        obs_dim: Observation dimension
        action_dim: Action dimension
        config: Network configuration

    Returns:
        Tuple of (actor, critic)
    """
    if config is None:
        config = get_config().network

    actor = DistributionActor(
        obs_dim=obs_dim,
        action_dim=action_dim,
        hidden_sizes=config.hidden_sizes,
        mapping_factor=config.mapping_factor,
        log_std_min=config.log_std_min,
        log_std_max=config.log_std_max,
        activation=config.activation,
    )

    critic = LocalCritic(
        obs_dim=obs_dim, hidden_sizes=config.hidden_sizes, activation=config.activation
    )

    return actor, critic


def create_value_ppo_networks(
    obs_dim: int, action_dim: int, config: Optional[NetworkConfig] = None
) -> Tuple[ValueActor, LocalCritic]:
    """
    Create networks for value-based PPO (baseline)

    Args:
        obs_dim: Observation dimension
        action_dim: Action dimension
        config: Network configuration

    Returns:
        Tuple of (actor, critic)
    """
    if config is None:
        config = get_config().network

    actor = ValueActor(
        obs_dim=obs_dim,
        action_dim=action_dim,
        hidden_sizes=config.hidden_sizes,
        mapping_factor=config.mapping_factor,
        activation=config.activation,
    )

    critic = LocalCritic(
        obs_dim=obs_dim, hidden_sizes=config.hidden_sizes, activation=config.activation
    )

    return actor, critic


if __name__ == "__main__":
    # Test networks
    print("Testing Neural Networks...")

    obs_dim = 12  # 6 vehicles * 2 (velocity, position)
    action_dim = 5  # 5 CAVs
    global_state_dim = 12
    batch_size = 32

    # Test Distribution Actor
    print("\n1. Distribution Actor:")
    dist_actor = DistributionActor(obs_dim, action_dim)
    obs = torch.randn(batch_size, obs_dim)
    action, log_prob = dist_actor.get_action(obs)
    print(f"   Action shape: {action.shape}")
    print(f"   Log prob shape: {log_prob.shape}")
    print(f"   Action range: [{action.min().item():.2f}, {action.max().item():.2f}]")

    # Test evaluate_actions
    log_prob_eval, entropy = dist_actor.evaluate_actions(obs, action)
    print(f"   Entropy shape: {entropy.shape}")

    # Test Value Actor
    print("\n2. Value Actor:")
    value_actor = ValueActor(obs_dim, action_dim)
    action, log_prob = value_actor.get_action(obs)
    print(f"   Action shape: {action.shape}")
    print(f"   Action range: [{action.min().item():.2f}, {action.max().item():.2f}]")

    # Test Centralized Critic
    print("\n3. Centralized Critic:")
    critic = Critic(global_state_dim)
    state = torch.randn(batch_size, global_state_dim)
    value = critic(state)
    print(f"   Value shape: {value.shape}")

    # Test Local Critic
    print("\n4. Local Critic:")
    local_critic = LocalCritic(obs_dim)
    value = local_critic(obs)
    print(f"   Value shape: {value.shape}")

    # Test factory functions
    print("\n5. Factory Functions:")
    mappo_actor, mappo_critic = create_mappo_networks(
        obs_dim, global_state_dim, action_dim
    )
    print(f"   MAPPO networks created successfully")

    dist_actor, dist_critic = create_dist_ppo_networks(obs_dim, action_dim)
    print(f"   Dist-PPO networks created successfully")

    val_actor, val_critic = create_value_ppo_networks(obs_dim, action_dim)
    print(f"   Value-PPO networks created successfully")

    print("\nAll network tests passed!")
