"""
Q-Network for Agent Decision Making
Implements the individual Q-network that outputs Q-values for each action.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict


class QNetwork(nn.Module):
    """
    Individual Q-Network for each agent.

    Paper Reference: Figure 4 - Agent Q-network
    Takes Bi-LSTM output and produces Q-values for 3 actions.
    Both agents share the same network parameters.
    """

    def __init__(self, config: Dict):
        super(QNetwork, self).__init__()

        q_config = config["networks"]["q_network"]

        self.input_dim = q_config["input_dim"]
        self.hidden1 = q_config["hidden1"]
        self.hidden2 = q_config["hidden2"]
        self.output_dim = q_config["output_dim"]  # Number of actions

        # Network layers
        self.fc1 = nn.Linear(self.input_dim, self.hidden1)
        self.fc2 = nn.Linear(self.hidden1, self.hidden2)
        self.fc3 = nn.Linear(self.hidden2, self.output_dim)

        # Layer normalization for stability
        self.ln1 = nn.LayerNorm(self.hidden1)
        self.ln2 = nn.LayerNorm(self.hidden2)

    def forward(self, encoded_state: torch.Tensor) -> torch.Tensor:
        """
        Forward pass to compute Q-values.

        Args:
            encoded_state: Output from hybrid encoder [batch, num_agents, input_dim]

        Returns:
            Q-values [batch, num_agents, num_actions]
        """
        batch_size = encoded_state.shape[0]
        num_agents = encoded_state.shape[1]

        # Reshape to process all agents together
        # [batch * num_agents, input_dim]
        x = encoded_state.view(batch_size * num_agents, -1)

        # Hidden layers with layer normalization
        x = self.ln1(F.relu(self.fc1(x)))
        x = self.ln2(F.relu(self.fc2(x)))

        # Output layer
        q_values = self.fc3(x)

        # Reshape back to [batch, num_agents, num_actions]
        q_values = q_values.view(batch_size, num_agents, self.output_dim)

        return q_values


class DuelingQNetwork(nn.Module):
    """
    Dueling Q-Network architecture for improved value estimation.
    Can be used as an alternative to standard Q-network.
    """

    def __init__(self, config: Dict):
        super(DuelingQNetwork, self).__init__()

        q_config = config["networks"]["q_network"]

        self.input_dim = q_config["input_dim"]
        self.hidden1 = q_config["hidden1"]
        self.hidden2 = q_config["hidden2"]
        self.output_dim = q_config["output_dim"]

        # Shared feature extraction
        self.feature_layer = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden1),
            nn.ReLU(),
            nn.LayerNorm(self.hidden1),
        )

        # Value stream
        self.value_stream = nn.Sequential(
            nn.Linear(self.hidden1, self.hidden2),
            nn.ReLU(),
            nn.LayerNorm(self.hidden2),
            nn.Linear(self.hidden2, 1),
        )

        # Advantage stream
        self.advantage_stream = nn.Sequential(
            nn.Linear(self.hidden1, self.hidden2),
            nn.ReLU(),
            nn.LayerNorm(self.hidden2),
            nn.Linear(self.hidden2, self.output_dim),
        )

    def forward(self, encoded_state: torch.Tensor) -> torch.Tensor:
        """
        Forward pass using dueling architecture.
        Q(s,a) = V(s) + (A(s,a) - mean(A(s,a)))
        """
        batch_size = encoded_state.shape[0]
        num_agents = encoded_state.shape[1]

        x = encoded_state.view(batch_size * num_agents, -1)

        # Extract features
        features = self.feature_layer(x)

        # Compute value and advantage
        value = self.value_stream(features)  # [batch*agents, 1]
        advantage = self.advantage_stream(features)  # [batch*agents, num_actions]

        # Combine value and advantage
        # Q(s,a) = V(s) + (A(s,a) - mean(A(s,a)))
        q_values = value + (advantage - advantage.mean(dim=1, keepdim=True))

        # Reshape
        q_values = q_values.view(batch_size, num_agents, self.output_dim)

        return q_values
