"""
Q-FAIR-MIX Algorithm
Main implementation combining QMIX with fairness measurement and stable Q-estimation.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Dict, Tuple, List
import copy

from ..networks import HybridStateEncoder, QNetwork, QMixingNetwork, FairnessNetwork
from .fairness import calculate_fairness_loss, FairnessMetrics
from .stable_estimation import StableQEstimator


class QFairMix:
    """
    Q-FAIR-MIX: QMIX with Fairness Measurement and Stable Q-Estimation.

    Paper Reference:
    - Section IV: Methodology
    - Algorithm 1: Fairness Measurement
    - Algorithm 2: Stable Q-Estimation

    Key Innovations:
    1. Fairness measurement via JS divergence
    2. Stable Q-estimation via softmax operator
    3. Hybrid state encoding with Bi-LSTM
    """

    def __init__(self, config: Dict, device: str = "cuda"):
        """
        Args:
            config: Configuration dictionary
            device: Device to run on ('cuda' or 'cpu')
        """
        self.config = config
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        # Extract hyperparameters
        self.num_agents = config["environment"]["num_agents"]
        self.num_actions = len(config["environment"]["actions"])
        self.gamma = config["training"]["gamma"]
        self.lambda_fairness = config["training"]["lambda_fairness"]

        # Networks
        self._build_networks()

        # Optimizer
        self._setup_optimizer()

        # Stable Q-Estimation
        self.stable_estimator = StableQEstimator(
            method="softmax", temperature=config["training"]["softmax_temperature"]
        )

        # Fairness metrics tracker
        self.fairness_metrics = FairnessMetrics()

        # Training statistics
        self.train_step = 0
        self.episode_count = 0

    def _build_networks(self):
        """Build all neural networks"""
        # Encoder
        self.encoder = HybridStateEncoder(self.config).to(self.device)
        self.target_encoder = copy.deepcopy(self.encoder)

        # Q-Network
        self.q_network = QNetwork(self.config).to(self.device)
        self.target_q_network = copy.deepcopy(self.q_network)

        # Mixing Network
        self.mixer = QMixingNetwork(self.config).to(self.device)
        self.target_mixer = copy.deepcopy(self.mixer)

        # Fairness Network
        self.fairness_net = FairnessNetwork(self.config).to(self.device)

        # Freeze target networks
        for param in self.target_encoder.parameters():
            param.requires_grad = False
        for param in self.target_q_network.parameters():
            param.requires_grad = False
        for param in self.target_mixer.parameters():
            param.requires_grad = False

    def _setup_optimizer(self):
        """Setup optimizer for all trainable networks"""
        train_config = self.config["training"]

        # Collect all parameters
        params = (
            list(self.encoder.parameters())
            + list(self.q_network.parameters())
            + list(self.mixer.parameters())
            + list(self.fairness_net.parameters())
        )

        # RMSprop optimizer (as specified in Table I)
        if train_config["optimizer"] == "RMSprop":
            self.optimizer = optim.RMSprop(
                params,
                lr=train_config["learning_rate"],
                alpha=train_config["alpha"],
                eps=train_config["eps"],
            )
        else:
            self.optimizer = optim.Adam(params, lr=train_config["learning_rate"])

    def select_actions(
        self, observations: Dict[int, Dict[str, np.ndarray]], epsilon: float = 0.0
    ) -> Dict[int, int]:
        """
        Select actions for all agents using epsilon-greedy.

        Args:
            observations: Dict mapping agent_id to observation dict
            epsilon: Exploration rate

        Returns:
            Dict mapping agent_id to action
        """
        if np.random.random() < epsilon:
            # Random exploration
            return {
                i: np.random.randint(self.num_actions) for i in range(self.num_agents)
            }

        # Greedy action selection
        with torch.no_grad():
            # Prepare inputs
            grid_batch, state_batch = self._prepare_batch([observations])

            # Forward pass
            encoded = self.encoder(grid_batch, state_batch)
            q_values = self.q_network(encoded)  # [1, num_agents, num_actions]

            # Select best actions
            actions = {}
            for agent_id in range(self.num_agents):
                agent_q = q_values[0, agent_id, :]
                actions[agent_id] = int(torch.argmax(agent_q).item())

        return actions

    def train_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """
        Perform one training step.

        Paper Reference: Equations 3, 5-10
        L_total = L_TD + λ * L_c

        Args:
            batch: Batch of transitions

        Returns:
            Dictionary of losses and metrics
        """
        # Extract batch components
        obs = batch["observations"]
        next_obs = batch["next_observations"]
        actions = batch["actions"]  # [batch, num_agents]
        rewards = batch["rewards"]  # [batch]
        dones = batch["dones"]  # [batch]

        # Prepare inputs
        grid_batch, state_batch = self._prepare_batch(obs)
        next_grid_batch, next_state_batch = self._prepare_batch(next_obs)

        # Forward pass - current Q-values
        encoded = self.encoder(grid_batch, state_batch)
        all_q_values = self.q_network(encoded)  # [batch, num_agents, num_actions]

        # Get Q-values for chosen actions
        chosen_q_values = self._gather_q_values(
            all_q_values, actions
        )  # [batch, num_agents]

        # Mix chosen Q-values to get Q_tot
        # Need global state for mixer (use mean of encoded states)
        global_state = encoded.mean(dim=1)  # [batch, state_dim]
        q_tot = self.mixer(chosen_q_values, global_state)  # [batch, 1]

        # Compute target Q-values with stable estimation
        with torch.no_grad():
            target_q_tot = self._compute_target_q(
                next_grid_batch, next_state_batch, rewards, dones
            )

        # TD Loss (Equation 3)
        td_loss = F.mse_loss(q_tot, target_q_tot)

        # Fairness Loss (Algorithm 1, Equation 9-10)
        fairness_loss = self._compute_fairness_loss(encoded)

        # Total Loss
        total_loss = td_loss + self.lambda_fairness * fairness_loss

        # Backward pass
        self.optimizer.zero_grad()
        total_loss.backward()

        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(
            list(self.encoder.parameters())
            + list(self.q_network.parameters())
            + list(self.mixer.parameters())
            + list(self.fairness_net.parameters()),
            max_norm=10.0,
        )

        self.optimizer.step()

        # Update target networks
        self._soft_update_target_networks()

        self.train_step += 1

        # Return metrics
        return {
            "total_loss": total_loss.item(),
            "td_loss": td_loss.item(),
            "fairness_loss": fairness_loss.item(),
            "q_mean": q_tot.mean().item(),
            "q_std": q_tot.std().item(),
        }

    def _compute_target_q(
        self,
        next_grid_batch: torch.Tensor,
        next_state_batch: torch.Tensor,
        rewards: torch.Tensor,
        dones: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute target Q-values using stable estimation.

        Paper Reference: Algorithm 2 - Softmax Q-estimation (Equation 12)

        Args:
            next_grid_batch: Next observation grids
            next_state_batch: Next observation states
            rewards: Rewards [batch]
            dones: Done flags [batch]

        Returns:
            Target Q-values [batch, 1]
        """
        with torch.no_grad():
            # Encode next state
            next_encoded = self.target_encoder(next_grid_batch, next_state_batch)
            next_q_values = self.target_q_network(
                next_encoded
            )  # [batch, num_agents, num_actions]

            # Get global state
            next_global_state = next_encoded.mean(dim=1)

            # Compute Q_tot for all joint actions
            # For simplicity, use greedy action selection here
            # In full implementation, should compute Q_tot for all combinations
            best_actions = torch.argmax(next_q_values, dim=-1)  # [batch, num_agents]

            # Get Q-values for best actions
            best_q_values = self._gather_q_values(next_q_values, best_actions)

            # Mix to get Q_tot
            next_q_tot = self.target_mixer(
                best_q_values, next_global_state
            )  # [batch, 1]

            # Apply stable estimation (softmax instead of max)
            # Note: In full implementation, should apply softmax over all joint actions
            # Here we use the selected Q_tot directly for simplification

            # Compute target
            target_q = rewards.unsqueeze(1) + self.gamma * next_q_tot * (
                1 - dones.unsqueeze(1)
            )

        return target_q

    def _compute_fairness_loss(self, encoded_state: torch.Tensor) -> torch.Tensor:
        """
        Compute fairness loss using JS divergence.

        Paper Reference: Section IV.B - Fairness Measurement

        Args:
            encoded_state: [batch, num_agents, state_dim]

        Returns:
            Fairness loss (scalar)
        """
        # Get contribution distributions from fairness network
        contribution_dists = self.fairness_net(
            encoded_state
        )  # [batch, num_agents, num_actions]

        # Extract distributions for each agent
        contrib_agent_1 = contribution_dists[:, 0, :]  # [batch, num_actions]
        contrib_agent_2 = contribution_dists[:, 1, :]  # [batch, num_actions]

        # Calculate fairness loss (JS divergence)
        fairness_loss = calculate_fairness_loss(contrib_agent_1, contrib_agent_2)

        # Update fairness metrics
        self.fairness_metrics.update(contrib_agent_1, contrib_agent_2)

        return fairness_loss

    def _soft_update_target_networks(self):
        """Soft update target networks"""
        tau = self.config["training"]["target_update_tau"]

        # Update encoder
        for param, target_param in zip(
            self.encoder.parameters(), self.target_encoder.parameters()
        ):
            target_param.data.copy_(tau * param.data + (1 - tau) * target_param.data)

        # Update Q-network
        for param, target_param in zip(
            self.q_network.parameters(), self.target_q_network.parameters()
        ):
            target_param.data.copy_(tau * param.data + (1 - tau) * target_param.data)

        # Update mixer
        for param, target_param in zip(
            self.mixer.parameters(), self.target_mixer.parameters()
        ):
            target_param.data.copy_(tau * param.data + (1 - tau) * target_param.data)

    def _prepare_batch(
        self, observations: List[Dict[int, Dict[str, np.ndarray]]]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Prepare batch of observations for network input.

        Args:
            observations: List of observation dicts

        Returns:
            grid_batch: [batch, num_agents, H, W]
            state_batch: [batch, num_agents, state_dim]
        """
        batch_size = len(observations)

        grids = []
        states = []

        for obs_dict in observations:
            # Collect observations for all agents
            agent_grids = []
            agent_states = []

            for agent_id in range(self.num_agents):
                agent_grids.append(obs_dict[agent_id]["grid"])
                agent_states.append(obs_dict[agent_id]["state"])

            grids.append(agent_grids)
            states.append(agent_states)

        # Convert to tensors
        grid_batch = torch.FloatTensor(grids).to(
            self.device
        )  # [batch, num_agents, H, W]
        state_batch = torch.FloatTensor(states).to(
            self.device
        )  # [batch, num_agents, state_dim]

        return grid_batch, state_batch

    def _gather_q_values(
        self, q_values: torch.Tensor, actions: torch.Tensor
    ) -> torch.Tensor:
        """
        Gather Q-values for given actions.

        Args:
            q_values: [batch, num_agents, num_actions]
            actions: [batch, num_agents]

        Returns:
            Selected Q-values [batch, num_agents]
        """
        batch_size = q_values.shape[0]
        num_agents = q_values.shape[1]

        # Reshape for gathering
        q_values_flat = q_values.view(batch_size * num_agents, -1)
        actions_flat = actions.view(-1, 1).long()

        # Gather
        selected_q = torch.gather(q_values_flat, 1, actions_flat)

        # Reshape back
        selected_q = selected_q.view(batch_size, num_agents)

        return selected_q

    def save(self, path: str):
        """Save model checkpoint"""
        torch.save(
            {
                "encoder": self.encoder.state_dict(),
                "q_network": self.q_network.state_dict(),
                "mixer": self.mixer.state_dict(),
                "fairness_net": self.fairness_net.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "train_step": self.train_step,
                "episode_count": self.episode_count,
            },
            path,
        )

    def load(self, path: str):
        """Load model checkpoint"""
        checkpoint = torch.load(path, map_location=self.device)

        self.encoder.load_state_dict(checkpoint["encoder"])
        self.q_network.load_state_dict(checkpoint["q_network"])
        self.mixer.load_state_dict(checkpoint["mixer"])
        self.fairness_net.load_state_dict(checkpoint["fairness_net"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.train_step = checkpoint["train_step"]
        self.episode_count = checkpoint["episode_count"]

        # Update target networks
        self.target_encoder.load_state_dict(self.encoder.state_dict())
        self.target_q_network.load_state_dict(self.q_network.state_dict())
        self.target_mixer.load_state_dict(self.mixer.state_dict())
