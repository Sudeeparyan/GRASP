"""
Hybrid State Encoder Network
Implements the architecture from Figure 4 of the paper:
- CNN branch for occupancy grid
- FC branch for vehicle state
- Bi-LSTM communication layer
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Dict


class HybridStateEncoder(nn.Module):
    """
    Hybrid State Encoder combining CNN and FC branches.

    Paper Reference: Figure 4 - "Dual vehicle cooperative driving decision making system"

    Architecture:
    1. CNN Branch: Processes occupancy grid
    2. FC Branch: Processes vehicle state vector
    3. Fusion: Concatenates CNN and FC outputs
    4. Bi-LSTM: Communication layer for both agents
    """

    def __init__(self, config: Dict):
        super(HybridStateEncoder, self).__init__()

        self.config = config
        encoder_config = config["networks"]["encoder"]

        # CNN Branch for Occupancy Grid
        cnn_config = encoder_config["cnn"]
        self.conv1 = nn.Conv2d(
            in_channels=1,  # Single channel occupancy grid
            out_channels=cnn_config["conv1_channels"],
            kernel_size=cnn_config["conv1_kernel"],
            stride=cnn_config["conv1_stride"],
            padding=1,
        )
        self.conv2 = nn.Conv2d(
            in_channels=cnn_config["conv1_channels"],
            out_channels=cnn_config["conv2_channels"],
            kernel_size=cnn_config["conv2_kernel"],
            stride=cnn_config["conv2_stride"],
            padding=1,
        )
        self.pool = nn.MaxPool2d(
            kernel_size=cnn_config["pool_kernel"], stride=cnn_config["pool_kernel"]
        )

        # Calculate CNN output size
        # Assuming input grid is 12x12
        grid_size = config["environment"]["occupancy_grid"]["width"]
        cnn_out_h = grid_size // 4  # After 2 pooling layers
        cnn_out_w = grid_size // 4
        self.cnn_output_size = cnn_config["conv2_channels"] * cnn_out_h * cnn_out_w

        # FC Branch for Vehicle State
        fc_config = encoder_config["fc"]
        vehicle_state_dim = config["environment"]["vehicle_state_dim"]

        self.fc1 = nn.Linear(vehicle_state_dim, fc_config["hidden1"])
        self.fc2 = nn.Linear(fc_config["hidden1"], fc_config["hidden2"])

        # Fusion layer combines CNN and FC outputs
        self.fusion_dim = self.cnn_output_size + fc_config["hidden2"]

        # Bi-LSTM Communication Layer
        bilstm_config = encoder_config["bilstm"]
        self.bilstm = nn.LSTM(
            input_size=self.fusion_dim,
            hidden_size=bilstm_config["hidden_size"],
            num_layers=bilstm_config["num_layers"],
            batch_first=True,
            bidirectional=True,
        )

        # Output dimension (bidirectional doubles the hidden size)
        self.output_dim = bilstm_config["hidden_size"] * 2

    def forward(
        self, grid_batch: torch.Tensor, state_batch: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass through hybrid encoder.

        Args:
            grid_batch: Occupancy grids [batch, num_agents, H, W]
            state_batch: Vehicle states [batch, num_agents, state_dim]

        Returns:
            Encoded features [batch, num_agents, output_dim]
        """
        batch_size = grid_batch.shape[0]
        num_agents = grid_batch.shape[1]

        # Process each agent's observation
        agent_features = []

        for agent_id in range(num_agents):
            # Extract agent's data
            agent_grid = grid_batch[:, agent_id, :, :]  # [batch, H, W]
            agent_state = state_batch[:, agent_id, :]  # [batch, state_dim]

            # CNN Branch
            cnn_out = self._process_cnn_branch(agent_grid)

            # FC Branch
            fc_out = self._process_fc_branch(agent_state)

            # Fusion: Concatenate CNN and FC features
            fused = torch.cat([cnn_out, fc_out], dim=1)  # [batch, fusion_dim]
            agent_features.append(fused)

        # Stack features for all agents
        # Shape: [batch, num_agents, fusion_dim]
        stacked_features = torch.stack(agent_features, dim=1)

        # Bi-LSTM Communication Layer
        # Input: [batch, num_agents=2, fusion_dim]
        # Output: [batch, num_agents=2, hidden_size*2]
        lstm_out, _ = self.bilstm(stacked_features)

        return lstm_out

    def _process_cnn_branch(self, grid: torch.Tensor) -> torch.Tensor:
        """
        Process occupancy grid through CNN.

        Args:
            grid: [batch, H, W]

        Returns:
            CNN features [batch, cnn_output_size]
        """
        # Add channel dimension
        x = grid.unsqueeze(1)  # [batch, 1, H, W]

        # Conv1 + ReLU + Pool
        x = self.pool(F.relu(self.conv1(x)))

        # Conv2 + ReLU + Pool
        x = self.pool(F.relu(self.conv2(x)))

        # Flatten
        x = x.view(x.size(0), -1)  # [batch, cnn_output_size]

        return x

    def _process_fc_branch(self, state: torch.Tensor) -> torch.Tensor:
        """
        Process vehicle state through FC layers.

        Args:
            state: [batch, state_dim]

        Returns:
            FC features [batch, hidden2]
        """
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        return x

    def get_output_dim(self) -> int:
        """Get output dimension of the encoder"""
        return self.output_dim


class HybridStateEncoderSimple(nn.Module):
    """
    Simplified version without Bi-LSTM for ablation studies.
    """

    def __init__(self, config: Dict):
        super(HybridStateEncoderSimple, self).__init__()

        encoder_config = config["networks"]["encoder"]

        # CNN Branch
        cnn_config = encoder_config["cnn"]
        self.conv1 = nn.Conv2d(1, cnn_config["conv1_channels"], 3, padding=1)
        self.conv2 = nn.Conv2d(
            cnn_config["conv1_channels"], cnn_config["conv2_channels"], 3, padding=1
        )
        self.pool = nn.MaxPool2d(2, 2)

        grid_size = config["environment"]["occupancy_grid"]["width"]
        cnn_out_h = grid_size // 4
        cnn_out_w = grid_size // 4
        self.cnn_output_size = cnn_config["conv2_channels"] * cnn_out_h * cnn_out_w

        # FC Branch
        fc_config = encoder_config["fc"]
        vehicle_state_dim = config["environment"]["vehicle_state_dim"]

        self.fc1 = nn.Linear(vehicle_state_dim, fc_config["hidden1"])
        self.fc2 = nn.Linear(fc_config["hidden1"], fc_config["hidden2"])

        self.output_dim = self.cnn_output_size + fc_config["hidden2"]

    def forward(
        self, grid_batch: torch.Tensor, state_batch: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass without Bi-LSTM.

        Returns:
            [batch, num_agents, output_dim]
        """
        batch_size = grid_batch.shape[0]
        num_agents = grid_batch.shape[1]

        agent_features = []
        for agent_id in range(num_agents):
            agent_grid = grid_batch[:, agent_id, :, :]
            agent_state = state_batch[:, agent_id, :]

            # CNN
            x_cnn = agent_grid.unsqueeze(1)
            x_cnn = self.pool(F.relu(self.conv1(x_cnn)))
            x_cnn = self.pool(F.relu(self.conv2(x_cnn)))
            x_cnn = x_cnn.view(x_cnn.size(0), -1)

            # FC
            x_fc = F.relu(self.fc1(agent_state))
            x_fc = F.relu(self.fc2(x_fc))

            # Concatenate
            fused = torch.cat([x_cnn, x_fc], dim=1)
            agent_features.append(fused)

        return torch.stack(agent_features, dim=1)

    def get_output_dim(self) -> int:
        return self.output_dim
