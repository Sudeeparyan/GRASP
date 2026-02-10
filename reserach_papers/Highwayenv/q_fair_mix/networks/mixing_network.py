"""
QMIX Mixing Network
Implements the monotonic mixing function for combining individual Q-values.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict


class QMixingNetwork(nn.Module):
    """
    QMIX Mixing Network with hypernetworks.

    Paper Reference:
    - Based on QMIX algorithm (Section III.B)
    - Implements monotonic mixing function f(Q1, Q2) -> Q_tot
    - Uses hypernetworks to generate weights from global state

    Key property (Equation 1 - IGM):
    argmax_u Q_tot(s,u) = (argmax_u1 Q1(s,u1), ..., argmax_un Qn(s,un))
    """

    def __init__(self, config: Dict):
        super(QMixingNetwork, self).__init__()

        mixing_config = config["networks"]["mixing"]

        self.num_agents = config["environment"]["num_agents"]
        self.embed_dim = mixing_config["embed_dim"]
        self.hypernet_hidden = mixing_config["hypernet_hidden"]

        # State encoder dimension (from Bi-LSTM)
        encoder_config = config["networks"]["encoder"]["bilstm"]
        self.state_dim = encoder_config["hidden_size"] * 2  # Bidirectional

        # Hypernetwork for first layer weights
        # Generates weights of shape [num_agents, embed_dim]
        self.hyper_w1 = nn.Sequential(
            nn.Linear(self.state_dim, self.hypernet_hidden),
            nn.ReLU(),
            nn.Linear(self.hypernet_hidden, self.num_agents * self.embed_dim),
        )

        # Hypernetwork for first layer bias
        self.hyper_b1 = nn.Linear(self.state_dim, self.embed_dim)

        # Hypernetwork for second layer weights
        # Generates weights of shape [embed_dim, 1]
        self.hyper_w2 = nn.Sequential(
            nn.Linear(self.state_dim, self.hypernet_hidden),
            nn.ReLU(),
            nn.Linear(self.hypernet_hidden, self.embed_dim),
        )

        # Hypernetwork for second layer bias
        self.hyper_b2 = nn.Sequential(
            nn.Linear(self.state_dim, self.embed_dim),
            nn.ReLU(),
            nn.Linear(self.embed_dim, 1),
        )

    def forward(
        self, agent_q_values: torch.Tensor, global_state: torch.Tensor
    ) -> torch.Tensor:
        """
        Mix individual Q-values into joint Q_tot.

        Args:
            agent_q_values: Q-values for selected actions [batch, num_agents]
            global_state: Global state representation [batch, state_dim]
                         (In our case, aggregated Bi-LSTM output)

        Returns:
            Q_tot: Joint Q-value [batch, 1]
        """
        batch_size = agent_q_values.shape[0]

        # Reshape agent Q-values
        q = agent_q_values.view(
            batch_size, 1, self.num_agents
        )  # [batch, 1, num_agents]

        # Generate first layer weights and bias
        w1 = torch.abs(self.hyper_w1(global_state))  # [batch, num_agents * embed_dim]
        w1 = w1.view(
            batch_size, self.num_agents, self.embed_dim
        )  # [batch, num_agents, embed_dim]

        b1 = self.hyper_b1(global_state)  # [batch, embed_dim]
        b1 = b1.view(batch_size, 1, self.embed_dim)  # [batch, 1, embed_dim]

        # First layer: Q * W1 + B1
        hidden = F.elu(torch.bmm(q, w1) + b1)  # [batch, 1, embed_dim]

        # Generate second layer weights and bias
        w2 = torch.abs(self.hyper_w2(global_state))  # [batch, embed_dim]
        w2 = w2.view(batch_size, self.embed_dim, 1)  # [batch, embed_dim, 1]

        b2 = self.hyper_b2(global_state)  # [batch, 1]
        b2 = b2.view(batch_size, 1, 1)

        # Second layer: Hidden * W2 + B2
        q_tot = torch.bmm(hidden, w2) + b2  # [batch, 1, 1]

        # Return as [batch, 1]
        return q_tot.view(batch_size, 1)

    def mix_all_q_values(
        self, all_q_values: torch.Tensor, global_state: torch.Tensor
    ) -> torch.Tensor:
        """
        Mix Q-values for all action combinations.
        Used during action selection.

        Args:
            all_q_values: [batch, num_agents, num_actions]
            global_state: [batch, state_dim]

        Returns:
            Q_tot for all joint actions [batch, num_actions^num_agents]
        """
        batch_size = all_q_values.shape[0]
        num_actions = all_q_values.shape[2]

        # For 2 agents, we need to compute Q_tot for all 9 action combinations
        # This is used for finding argmax during action selection

        q_tots = []

        for a1 in range(num_actions):
            for a2 in range(num_actions):
                # Get Q-values for this action combination
                q1 = all_q_values[:, 0, a1]  # [batch]
                q2 = all_q_values[:, 1, a2]  # [batch]

                # Stack them
                joint_q = torch.stack([q1, q2], dim=1)  # [batch, 2]

                # Mix
                q_tot = self.forward(joint_q, global_state)  # [batch, 1]
                q_tots.append(q_tot)

        # Stack all Q_tots
        # [batch, num_actions^num_agents]
        all_q_tots = torch.cat(q_tots, dim=1)

        return all_q_tots


class VDNMixer(nn.Module):
    """
    Value Decomposition Network (VDN) - simpler baseline.
    Simply sums individual Q-values: Q_tot = sum(Q_i)
    """

    def __init__(self, config: Dict):
        super(VDNMixer, self).__init__()
        # VDN doesn't need parameters, just sums Q-values
        pass

    def forward(
        self, agent_q_values: torch.Tensor, global_state: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Sum individual Q-values.

        Args:
            agent_q_values: [batch, num_agents]
            global_state: Not used in VDN

        Returns:
            Q_tot [batch, 1]
        """
        return agent_q_values.sum(dim=1, keepdim=True)
