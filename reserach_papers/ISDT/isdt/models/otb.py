"""
Outer Transformer Block (OTB) - Section 3.3

The OTB generates decision information autoregressively.
Uses Masked Multi-Head Self-Attention (MMHSA) to enforce the autoregressive property:
Agent i can only see agents 1 to i-1.

Input sequence: z_{0, t} = [s_t^0, d_t^1, c_t^1, ..., d_t^{n-1}, c_t^{n-1}]

Implements Equations (9) and (10) from the paper.

The OTB plays a critical role in SE (Stackelberg Equilibrium) strategy learning
by effectively managing the process of sequential asynchronous coordination.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
import math


class MaskedMultiHeadSelfAttention(nn.Module):
    """
    Masked Multi-Head Self-Attention (MMHSA) for OTB.

    The causal mask ensures that agent i's decision only depends on
    agents who have already acted (agents 1 to i-1), enforcing the
    autoregressive property required for Stackelberg game formulation.

    As per Equations (9): z'_{l_j, t} = MMHSA(LN(z_{l_{j-1}, t})) + z_{l_{j-1}, t}
    """

    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim**-0.5

        # Q, K, V projections
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

        self.dropout = nn.Dropout(dropout)

    def _create_causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """
        Create causal mask for autoregressive attention.

        The mask ensures position i can only attend to positions 0, 1, ..., i-1.
        This enforces the Stackelberg game hierarchy where followers can only
        observe leaders who have already committed to their actions.

        Returns:
            Mask tensor where True indicates positions that should be masked (not attended to)
        """
        # Lower triangular matrix (True on lower triangle including diagonal)
        mask = torch.triu(
            torch.ones(seq_len, seq_len, device=device), diagonal=1
        ).bool()
        return mask  # Shape: (seq_len, seq_len)

    def forward(
        self, x: torch.Tensor, custom_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass with causal masking.

        Args:
            x: Input tensor of shape (batch, seq_len, embed_dim)
            custom_mask: Optional custom attention mask

        Returns:
            Output tensor of shape (batch, seq_len, embed_dim)
        """
        batch_size, seq_len, _ = x.shape
        device = x.device

        # Compute Q, K, V
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # Reshape for multi-head attention
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        # Shape: (batch, heads, seq_len, head_dim)

        # Compute attention scores
        attn = (q @ k.transpose(-2, -1)) * self.scale  # (batch, heads, seq, seq)

        # Apply causal mask
        causal_mask = self._create_causal_mask(seq_len, device)
        attn = attn.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), float("-inf"))

        # Apply custom mask if provided
        if custom_mask is not None:
            attn = attn.masked_fill(custom_mask, float("-inf"))

        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        # Apply attention to values
        out = (attn @ v).transpose(1, 2).reshape(batch_size, seq_len, self.embed_dim)
        out = self.out_proj(out)

        return out


class MaskedTransformerBlock(nn.Module):
    """
    Masked Transformer block for OTB.

    Implements Equations (9) and (10):
        z'_{l_j, t} = MMHSA(LN(z_{l_{j-1}, t})) + z_{l_{j-1}, t}
        z_{l_j, t} = MLP(LN(z'_{l_j, t})) + z'_{l_j, t}
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MaskedMultiHeadSelfAttention(embed_dim, num_heads, dropout)

        self.norm2 = nn.LayerNorm(embed_dim)
        mlp_hidden = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through masked transformer block.

        Args:
            x: Input tensor (batch, seq_len, embed_dim)

        Returns:
            Output tensor (batch, seq_len, embed_dim)
        """
        # Masked self-attention with residual (Eq 9)
        x = x + self.attn(self.norm1(x))
        # MLP with residual (Eq 10)
        x = x + self.mlp(self.norm2(x))
        return x


class OuterTransformerBlock(nn.Module):
    """
    Outer Transformer Block (OTB) - Section 3.3

    Generates decision information autoregressively. The OTB receives:
    - Global state embedding s_t^0 from ITB
    - Sequence of predecessors' latent intentions (d^{1:i-1}, c^{1:i-1})

    The causal masking ensures the Stackelberg game structure:
    Agent i's policy is conditioned on the latent intentions of predecessors,
    not on agents who act after it.

    This implements the intention-aware conditioning mechanism (Core Novelty 2)
    as described in Proposition 2 and Section 3.2.
    """

    def __init__(
        self,
        num_agents: int,
        embed_dim: int = 64,
        num_roles: int = 9,
        latent_dim: int = 2,
        num_blocks: int = 1,
        num_heads: int = 1,
        dropout: float = 0.1,
    ):
        """
        Initialize OTB.

        Args:
            num_agents: Number of agents n
            embed_dim: Embedding dimension
            num_roles: Number of discrete roles |D| = 9
            latent_dim: Dimension of latent control (c_steer, c_accel) = 2
            num_blocks: Number of transformer blocks L
            num_heads: Number of attention heads
            dropout: Dropout rate
        """
        super().__init__()

        self.num_agents = num_agents
        self.embed_dim = embed_dim
        self.num_roles = num_roles
        self.latent_dim = latent_dim

        # Embedding for discrete roles
        self.role_embed = nn.Embedding(num_roles, embed_dim)

        # Embedding for continuous latent control variables
        self.latent_embed = nn.Sequential(
            nn.Linear(latent_dim, embed_dim), nn.LayerNorm(embed_dim), nn.ReLU()
        )

        # Global state projection (from ITB output)
        self.global_proj = nn.Linear(embed_dim, embed_dim)

        # Positional embeddings for the decision sequence
        # Sequence: [global, (role_1, latent_1), (role_2, latent_2), ...]
        # Length = 1 + 2*(n-1) = 2n - 1 (for n-1 predecessor intentions + global)
        max_seq_len = 1 + 2 * num_agents  # Slightly larger for flexibility
        self.pos_embed = nn.Parameter(torch.randn(1, max_seq_len, embed_dim) * 0.02)

        # Token type embeddings to distinguish global, role, and latent tokens
        self.token_type_embed = nn.Embedding(
            3, embed_dim
        )  # 0: global, 1: role, 2: latent

        # Masked Transformer blocks (Equations 9 & 10)
        self.blocks = nn.ModuleList(
            [
                MaskedTransformerBlock(embed_dim, num_heads, dropout=dropout)
                for _ in range(num_blocks)
            ]
        )

        # Output projection
        self.output_proj = nn.Sequential(
            nn.LayerNorm(embed_dim), nn.Linear(embed_dim, embed_dim)
        )

        # Agent position embeddings (to identify which agent's turn)
        self.agent_pos_embed = nn.Embedding(num_agents, embed_dim)

    def forward(
        self,
        global_context: torch.Tensor,
        predecessor_roles: Optional[torch.Tensor] = None,
        predecessor_latents: Optional[torch.Tensor] = None,
        agent_idx: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Forward pass through OTB.

        For training (batch processing all agents):
            - predecessor_roles: (batch, num_agents-1) - all predecessor roles
            - predecessor_latents: (batch, num_agents-1, 2) - all predecessor latents

        For inference (sequential, one agent at a time):
            - agent_idx: current agent index
            - predecessor_roles: (batch, agent_idx) - roles of agents before agent_idx
            - predecessor_latents: (batch, agent_idx, 2) - latents of agents before agent_idx

        Args:
            global_context: Global context from ITB (batch, embed_dim)
            predecessor_roles: Predecessor role indices (batch, num_predecessors)
            predecessor_latents: Predecessor latent values (batch, num_predecessors, 2)
            agent_idx: Current agent index for inference mode

        Returns:
            Decision context for each agent position (batch, num_agents, embed_dim)
        """
        batch_size = global_context.shape[0]
        device = global_context.device

        # Start with global context
        global_embed = self.global_proj(global_context).unsqueeze(
            1
        )  # (batch, 1, embed_dim)

        # Add token type embedding for global
        global_type = torch.zeros(batch_size, 1, dtype=torch.long, device=device)
        global_embed = global_embed + self.token_type_embed(global_type)

        # Build sequence based on predecessors
        if predecessor_roles is not None and predecessor_roles.shape[1] > 0:
            num_predecessors = predecessor_roles.shape[1]

            # Embed predecessor roles
            role_embeds = self.role_embed(
                predecessor_roles
            )  # (batch, num_pred, embed_dim)
            # Add token type for roles
            role_type = torch.ones(
                batch_size, num_predecessors, dtype=torch.long, device=device
            )
            role_embeds = role_embeds + self.token_type_embed(role_type)

            # Embed predecessor latents
            latent_embeds = self.latent_embed(
                predecessor_latents
            )  # (batch, num_pred, embed_dim)
            # Add token type for latents
            latent_type = torch.full(
                (batch_size, num_predecessors), 2, dtype=torch.long, device=device
            )
            latent_embeds = latent_embeds + self.token_type_embed(latent_type)

            # Interleave role and latent embeddings: [role_1, latent_1, role_2, latent_2, ...]
            interleaved = torch.stack(
                [role_embeds, latent_embeds], dim=2
            )  # (batch, num_pred, 2, embed_dim)
            interleaved = interleaved.reshape(
                batch_size, num_predecessors * 2, self.embed_dim
            )

            # Concatenate with global
            sequence = torch.cat(
                [global_embed, interleaved], dim=1
            )  # (batch, 1 + 2*num_pred, embed_dim)
        else:
            sequence = global_embed  # Just global context

        seq_len = sequence.shape[1]

        # Add positional embeddings
        sequence = sequence + self.pos_embed[:, :seq_len, :]

        # Pass through masked transformer blocks (Equations 9 & 10)
        for block in self.blocks:
            sequence = block(sequence)

        # Apply output projection
        output = self.output_proj(sequence)

        # Extract decision contexts
        # For each agent i, the decision context is the output at position that
        # contains information from all predecessors (1, ..., i-1)

        if agent_idx is not None:
            # Inference mode: return context for specific agent
            # Agent 0 (leader) uses only global context (position 0)
            # Agent i uses context at position 2*i-1 (after all predecessor role+latent pairs)
            if agent_idx == 0:
                return output[:, 0, :]  # (batch, embed_dim)
            else:
                # Position for agent_idx: 1 + 2*(agent_idx-1) + 1 = 2*agent_idx
                # But we need the last position in the sequence
                return output[:, -1, :]  # (batch, embed_dim)
        else:
            # Training mode: return contexts for all agents
            # We need to create decision contexts for each agent
            # This is done by taking the appropriate slice of the sequence
            return self._extract_all_decision_contexts(output, batch_size)

    def _extract_all_decision_contexts(
        self, sequence_output: torch.Tensor, batch_size: int
    ) -> torch.Tensor:
        """
        Extract decision contexts for all agents from the full sequence output.

        For agent i, the decision context comes from processing all predecessors.
        - Agent 0 (leader): Uses position 0 (global context only)
        - Agent i > 0: Uses position 2*i - 1 (after i-1 role+latent pairs)

        Returns:
            Decision contexts (batch, num_agents, embed_dim)
        """
        device = sequence_output.device
        decision_contexts = []

        for i in range(self.num_agents):
            if i == 0:
                # Leader uses global context (position 0)
                ctx = sequence_output[:, 0, :]
            else:
                # Agent i uses context at position min(2*i - 1, seq_len - 1)
                pos = min(2 * i - 1, sequence_output.shape[1] - 1)
                ctx = sequence_output[:, pos, :]
            decision_contexts.append(ctx)

        return torch.stack(decision_contexts, dim=1)  # (batch, num_agents, embed_dim)

    def forward_autoregressive(
        self,
        global_context: torch.Tensor,
        agent_idx: int,
        predecessor_roles: Optional[torch.Tensor] = None,
        predecessor_latents: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Autoregressive forward pass for a single agent during inference.

        This is the intended usage during execution phase, where agents
        act sequentially based on the Stackelberg priority.

        Args:
            global_context: Global context from ITB (batch, embed_dim)
            agent_idx: Current agent index in priority order
            predecessor_roles: Roles of predecessors (batch, agent_idx) or None if agent_idx=0
            predecessor_latents: Latents of predecessors (batch, agent_idx, 2) or None

        Returns:
            Decision context for current agent (batch, embed_dim)
        """
        return self.forward(
            global_context, predecessor_roles, predecessor_latents, agent_idx=agent_idx
        )


class OTBForTraining(nn.Module):
    """
    OTB variant optimized for parallel training.

    During training, we have access to the full trajectory and can
    process all agents' decisions in parallel with appropriate masking.
    """

    def __init__(
        self,
        num_agents: int,
        embed_dim: int = 64,
        num_roles: int = 9,
        latent_dim: int = 2,
        num_blocks: int = 1,
        num_heads: int = 1,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.num_agents = num_agents
        self.embed_dim = embed_dim

        # Combined embedding for (role, latent) pairs
        self.intention_embed = nn.Sequential(
            nn.Linear(num_roles + latent_dim, embed_dim),  # One-hot role + latent
            nn.LayerNorm(embed_dim),
            nn.ReLU(),
        )

        # Role embedding (separate for flexibility)
        self.role_embed = nn.Embedding(num_roles, embed_dim // 2)
        self.latent_proj = nn.Linear(latent_dim, embed_dim // 2)

        # Global state projection
        self.global_proj = nn.Linear(embed_dim, embed_dim)

        # Agent position encodings
        self.agent_pos_embed = nn.Parameter(
            torch.randn(1, num_agents, embed_dim) * 0.02
        )

        # Causal transformer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_blocks)

        # Output projection
        self.output_proj = nn.Linear(embed_dim, embed_dim)

    def forward(
        self,
        global_context: torch.Tensor,
        all_roles: torch.Tensor,
        all_latents: torch.Tensor,
    ) -> torch.Tensor:
        """
        Parallel forward for training.

        Args:
            global_context: (batch, embed_dim)
            all_roles: (batch, num_agents) - roles for all agents
            all_latents: (batch, num_agents, 2) - latents for all agents

        Returns:
            Decision contexts for all agents (batch, num_agents, embed_dim)
        """
        batch_size = global_context.shape[0]
        device = global_context.device

        # Embed intentions for all agents
        role_embeds = self.role_embed(all_roles)  # (batch, n, embed_dim/2)
        latent_embeds = self.latent_proj(all_latents)  # (batch, n, embed_dim/2)
        intentions = torch.cat(
            [role_embeds, latent_embeds], dim=-1
        )  # (batch, n, embed_dim)

        # Add agent position embeddings
        intentions = intentions + self.agent_pos_embed

        # Add global context as first token
        global_token = self.global_proj(global_context).unsqueeze(
            1
        )  # (batch, 1, embed_dim)
        sequence = torch.cat(
            [global_token, intentions], dim=1
        )  # (batch, n+1, embed_dim)

        # Create causal mask (n+1 x n+1)
        seq_len = self.num_agents + 1
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=device), diagonal=1
        ).bool()

        # Transform with causal masking
        output = self.transformer(sequence, mask=causal_mask)
        output = self.output_proj(output)

        # Return agent decision contexts (exclude global token)
        return output[:, 1:, :]  # (batch, num_agents, embed_dim)


if __name__ == "__main__":
    # Test OTB
    batch_size = 32
    num_agents = 5
    embed_dim = 64
    num_roles = 9

    otb = OuterTransformerBlock(
        num_agents=num_agents,
        embed_dim=embed_dim,
        num_roles=num_roles,
        latent_dim=2,
        num_blocks=1,
        num_heads=1,
    )

    # Test inputs
    global_context = torch.randn(batch_size, embed_dim)

    # Test with no predecessors (leader)
    print("OTB Test - Leader (no predecessors):")
    ctx_leader = otb.forward_autoregressive(global_context, agent_idx=0)
    print(f"  Output shape: {ctx_leader.shape}")

    # Test with predecessors
    print("\nOTB Test - Follower (with predecessors):")
    pred_roles = torch.randint(0, num_roles, (batch_size, 2))  # 2 predecessors
    pred_latents = torch.rand(batch_size, 2, 2)  # 2 predecessors, 2 latent dims

    ctx_follower = otb.forward_autoregressive(
        global_context,
        agent_idx=2,
        predecessor_roles=pred_roles,
        predecessor_latents=pred_latents,
    )
    print(f"  Output shape: {ctx_follower.shape}")

    # Test training mode (all agents)
    print("\nOTB Test - Training mode (all agents):")
    all_pred_roles = torch.randint(0, num_roles, (batch_size, num_agents - 1))
    all_pred_latents = torch.rand(batch_size, num_agents - 1, 2)

    all_contexts = otb(global_context, all_pred_roles, all_pred_latents)
    print(f"  Output shape: {all_contexts.shape}")

    assert all_contexts.shape == (batch_size, num_agents, embed_dim)
    print("  All shape checks passed!")
