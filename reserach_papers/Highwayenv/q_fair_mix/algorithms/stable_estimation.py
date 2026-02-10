"""
Stable Q-Estimation using Softmax Operator
Mitigates overestimation bias in joint Q-values.
"""

import torch
import torch.nn.functional as F


def softmax_operator(q_values: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    """
    Softmax operator for stable Q-value estimation.

    Paper Reference: Equation 12 - Algorithm 2
    Instead of max(Q(s,a)), use softmax-weighted average:
    Q_soft(s) = sum_a [softmax(Q(s,a)/τ) * Q(s,a)]

    This reduces overestimation bias compared to the standard max operator.

    Args:
        q_values: Q-values for all actions [batch, num_actions] or [batch, num_joint_actions]
        temperature: Temperature parameter τ (lower = closer to max, higher = closer to average)

    Returns:
        Stable Q-value estimate [batch, 1]
    """
    # Calculate softmax weights
    # weights = exp(Q/τ) / sum(exp(Q/τ))
    weights = F.softmax(q_values / temperature, dim=-1)

    # Weighted average of Q-values
    q_soft = torch.sum(weights * q_values, dim=-1, keepdim=True)

    return q_soft


def mellowmax_operator(q_values: torch.Tensor, omega: float = 1.0) -> torch.Tensor:
    """
    Mellowmax operator (alternative to softmax).

    mellowmax_ω(Q) = (1/ω) * log(mean(exp(ω * Q)))

    Args:
        q_values: Q-values [batch, num_actions]
        omega: Mellowmax parameter (omega -> inf gives max operator)

    Returns:
        Mellowmax estimate [batch, 1]
    """
    # Numerical stability: subtract max before exp
    q_max = torch.max(q_values, dim=-1, keepdim=True)[0]
    q_shifted = q_values - q_max

    # mellowmax = (1/ω) * log(mean(exp(ω * Q)))
    mellow = (1.0 / omega) * torch.log(
        torch.mean(torch.exp(omega * q_shifted), dim=-1, keepdim=True)
    )

    # Add back the max for correct scale
    mellow = mellow + q_max

    return mellow


def boltzmann_operator(
    q_values: torch.Tensor, temperature: float = 0.1
) -> torch.Tensor:
    """
    Boltzmann (softmax) expectation operator.

    Similar to softmax operator but explicitly for Boltzmann exploration.

    Args:
        q_values: Q-values [batch, num_actions]
        temperature: Temperature parameter

    Returns:
        Boltzmann Q-estimate [batch, 1]
    """
    return softmax_operator(q_values, temperature)


class StableQEstimator:
    """
    Wrapper class for stable Q-value estimation methods.
    """

    def __init__(self, method: str = "softmax", temperature: float = 0.1):
        """
        Args:
            method: Estimation method ('max', 'softmax', 'mellowmax', 'mean')
            temperature: Temperature/omega parameter
        """
        self.method = method
        self.temperature = temperature

    def estimate(self, q_values: torch.Tensor) -> torch.Tensor:
        """
        Estimate Q-value using selected method.

        Args:
            q_values: Q-values [batch, num_actions]

        Returns:
            Estimated Q-value [batch, 1]
        """
        if self.method == "max":
            # Standard max operator
            return torch.max(q_values, dim=-1, keepdim=True)[0]

        elif self.method == "softmax":
            # Softmax operator (paper's method)
            return softmax_operator(q_values, self.temperature)

        elif self.method == "mellowmax":
            # Mellowmax operator
            return mellowmax_operator(q_values, self.temperature)

        elif self.method == "mean":
            # Simple mean (most conservative)
            return torch.mean(q_values, dim=-1, keepdim=True)

        else:
            raise ValueError(f"Unknown estimation method: {self.method}")

    def __call__(self, q_values: torch.Tensor) -> torch.Tensor:
        """Allow calling instance directly"""
        return self.estimate(q_values)


def double_q_learning_target(
    q_network,
    target_network,
    next_state: torch.Tensor,
    gamma: float,
    reward: torch.Tensor,
) -> torch.Tensor:
    """
    Double Q-learning for further bias reduction.

    Uses online network to select actions, target network to evaluate.

    Args:
        q_network: Online Q-network
        target_network: Target Q-network
        next_state: Next state
        gamma: Discount factor
        reward: Reward

    Returns:
        Target Q-value
    """
    with torch.no_grad():
        # Use online network to select best action
        next_q_online = q_network(next_state)
        best_actions = torch.argmax(next_q_online, dim=-1, keepdim=True)

        # Use target network to evaluate selected action
        next_q_target = target_network(next_state)
        next_q_value = torch.gather(next_q_target, -1, best_actions)

        # Compute target
        target = reward + gamma * next_q_value

    return target
