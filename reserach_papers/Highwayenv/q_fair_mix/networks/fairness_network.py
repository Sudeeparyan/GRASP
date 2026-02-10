"""
Fairness Network
Estimates contribution distribution for fairness measurement.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict


class FairnessNetwork(nn.Module):
    """
    Fairness Network for estimating agent contribution distributions.

    Paper Reference: Section IV.B - Fairness Measurement
    - Estimates contribution distribution q_i for each agent
    - Used in JS Divergence calculation (Equation 9-10)
    """

    def __init__(self, config: Dict):
        super(FairnessNetwork, self).__init__()

        fairness_config = config["networks"]["fairness"]

        # Input is the encoded state from Bi-LSTM
        encoder_config = config["networks"]["encoder"]["bilstm"]
        self.input_dim = encoder_config["hidden_size"] * 2  # Bidirectional

        self.hidden1 = fairness_config["hidden1"]
        self.hidden2 = fairness_config["hidden2"]
        self.output_dim = fairness_config["output_dim"]  # Number of actions

        # Network layers
        self.fc1 = nn.Linear(self.input_dim, self.hidden1)
        self.fc2 = nn.Linear(self.hidden1, self.hidden2)
        self.fc3 = nn.Linear(self.hidden2, self.output_dim)

        # Layer normalization
        self.ln1 = nn.LayerNorm(self.hidden1)
        self.ln2 = nn.LayerNorm(self.hidden2)

    def forward(self, encoded_state: torch.Tensor) -> torch.Tensor:
        """
        Estimate contribution distribution for each agent.

        Args:
            encoded_state: [batch, num_agents, input_dim]

        Returns:
            Contribution distributions [batch, num_agents, num_actions]
            (Probabilities, sum to 1 over actions for each agent)
        """
        batch_size = encoded_state.shape[0]
        num_agents = encoded_state.shape[1]

        # Reshape
        x = encoded_state.view(batch_size * num_agents, -1)

        # Hidden layers
        x = self.ln1(F.relu(self.fc1(x)))
        x = self.ln2(F.relu(self.fc2(x)))

        # Output layer
        logits = self.fc3(x)

        # Apply softmax to get probability distribution
        probs = F.softmax(logits, dim=1)

        # Reshape
        probs = probs.view(batch_size, num_agents, self.output_dim)

        return probs

    def get_contribution_logits(self, encoded_state: torch.Tensor) -> torch.Tensor:
        """
        Get log probabilities for KL divergence calculation.

        Args:
            encoded_state: [batch, num_agents, input_dim]

        Returns:
            Log probabilities [batch, num_agents, num_actions]
        """
        batch_size = encoded_state.shape[0]
        num_agents = encoded_state.shape[1]

        x = encoded_state.view(batch_size * num_agents, -1)

        x = self.ln1(F.relu(self.fc1(x)))
        x = self.ln2(F.relu(self.fc2(x)))
        logits = self.fc3(x)

        # Log softmax for numerical stability
        log_probs = F.log_softmax(logits, dim=1)

        log_probs = log_probs.view(batch_size, num_agents, self.output_dim)

        return log_probs
