"""
Fairness Measurement Module
Implements JS Divergence calculation for fair cooperation.
"""

import torch
import torch.nn.functional as F
from typing import Tuple


def kl_divergence(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Calculate KL divergence: KL(P || Q) = sum(P * log(P/Q))

    Paper Reference: Equation 9

    Args:
        p: Probability distribution P [batch, num_classes]
        q: Probability distribution Q [batch, num_classes]
        eps: Small constant for numerical stability

    Returns:
        KL divergence [batch]
    """
    # Ensure probabilities are positive
    p = torch.clamp(p, min=eps)
    q = torch.clamp(q, min=eps)

    # KL(P || Q) = sum(P * log(P/Q))
    kl = torch.sum(p * torch.log(p / q), dim=-1)

    return kl


def js_divergence(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Calculate Jensen-Shannon (JS) Divergence.

    Paper Reference: Equation 10
    JS(P || Q) = 0.5 * KL(P || M) + 0.5 * KL(Q || M)
    where M = 0.5 * (P + Q)

    Args:
        p: Probability distribution for agent 1 [batch, num_classes]
        q: Probability distribution for agent 2 [batch, num_classes]
        eps: Small constant for numerical stability

    Returns:
        JS divergence [batch]
    """
    # Calculate mixture distribution M
    m = 0.5 * (p + q)

    # JS(P || Q) = 0.5 * KL(P || M) + 0.5 * KL(Q || M)
    js = 0.5 * kl_divergence(p, m, eps) + 0.5 * kl_divergence(q, m, eps)

    return js


def calculate_fairness_loss(
    contribution_dist_1: torch.Tensor, contribution_dist_2: torch.Tensor
) -> torch.Tensor:
    """
    Calculate fairness loss using JS divergence.

    Paper Reference: Section IV.B - Fairness Measurement
    L_c = JS(C_1 || C_2)

    The fairness loss penalizes unequal contributions between agents,
    promoting simultaneous decision-making (Fig. 3b vs Fig. 3a).

    Args:
        contribution_dist_1: Contribution distribution for agent 1 [batch, num_actions]
        contribution_dist_2: Contribution distribution for agent 2 [batch, num_actions]

    Returns:
        Fairness loss [scalar]
    """
    # Calculate JS divergence for each sample in batch
    js_div = js_divergence(contribution_dist_1, contribution_dist_2)

    # Average over batch
    fairness_loss = js_div.mean()

    return fairness_loss


def symmetric_kl_divergence(
    p: torch.Tensor, q: torch.Tensor, eps: float = 1e-8
) -> torch.Tensor:
    """
    Calculate symmetric KL divergence (another fairness metric).
    SKL(P, Q) = KL(P || Q) + KL(Q || P)

    Args:
        p: Distribution P
        q: Distribution Q
        eps: Numerical stability constant

    Returns:
        Symmetric KL divergence
    """
    kl_pq = kl_divergence(p, q, eps)
    kl_qp = kl_divergence(q, p, eps)

    return kl_pq + kl_qp


class FairnessMetrics:
    """
    Track and compute fairness-related metrics during training.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        """Reset all metrics"""
        self.js_divergences = []
        self.kl_divergences = []
        self.contribution_stds = []

    def update(self, contrib_1: torch.Tensor, contrib_2: torch.Tensor):
        """
        Update metrics with new batch.

        Args:
            contrib_1: Contribution distribution for agent 1
            contrib_2: Contribution distribution for agent 2
        """
        # JS divergence
        js = js_divergence(contrib_1, contrib_2).mean().item()
        self.js_divergences.append(js)

        # KL divergence (asymmetric)
        kl = kl_divergence(contrib_1, contrib_2).mean().item()
        self.kl_divergences.append(kl)

        # Contribution variance (another fairness indicator)
        # Lower variance means more equal contributions
        contrib_stack = torch.stack(
            [contrib_1, contrib_2], dim=1
        )  # [batch, 2, actions]
        contrib_std = contrib_stack.std(dim=1).mean().item()
        self.contribution_stds.append(contrib_std)

    def get_metrics(self) -> dict:
        """
        Get average metrics.

        Returns:
            Dictionary of metric values
        """
        import numpy as np

        return {
            "js_divergence": (
                np.mean(self.js_divergences) if self.js_divergences else 0.0
            ),
            "kl_divergence": (
                np.mean(self.kl_divergences) if self.kl_divergences else 0.0
            ),
            "contribution_std": (
                np.mean(self.contribution_stds) if self.contribution_stds else 0.0
            ),
        }

    def fairness_score(self) -> float:
        """
        Calculate overall fairness score (lower is better).

        Returns:
            Fairness score
        """
        metrics = self.get_metrics()
        # Combine JS divergence and contribution std
        # Lower values indicate better fairness
        return metrics["js_divergence"] + metrics["contribution_std"]
