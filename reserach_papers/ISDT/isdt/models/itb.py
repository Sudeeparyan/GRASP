"""
Inner Transformer Block (ITB) - Section 3.3

The ITB processes state information using n+1 input tokens:
- First token: Global state embedding e_{0,t}^0
- Subsequent n tokens: Agent local observation embeddings {e_{i,t}^i}

Implements Equations (6), (7), and (8) from the paper.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
import math


class MultiHeadSelfAttention(nn.Module):
    """
    Standard Multi-Head Self-Attention (MHSA) for ITB.

    As per Equations (6): e'_{l_j, t} = MHSA(LN(e_{l_{j-1}, t})) + e_{l_{j-1}, t}
    """

    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim**-0.5

        # Q, K, V projections
        self.qkv = nn.Linear(embed_dim, 3 * embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass for MHSA.

        Args:
            x: Input tensor of shape (batch, seq_len, embed_dim)
            mask: Optional attention mask

        Returns:
            Output tensor of shape (batch, seq_len, embed_dim)
        """
        batch_size, seq_len, _ = x.shape

        # Compute Q, K, V
        qkv = self.qkv(x)
        qkv = qkv.reshape(batch_size, seq_len, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, batch, heads, seq, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # Attention scores
        attn = (q @ k.transpose(-2, -1)) * self.scale

        if mask is not None:
            attn = attn.masked_fill(mask == 0, float("-inf"))

        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        # Apply attention to values
        out = (attn @ v).transpose(1, 2).reshape(batch_size, seq_len, self.embed_dim)
        out = self.out_proj(out)

        return out


class TransformerBlock(nn.Module):
    """
    Standard Transformer block for ITB.

    Implements Equations (6) and (7):
        e'_{l_j, t} = MHSA(LN(e_{l_{j-1}, t})) + e_{l_{j-1}, t}
        e_{l_j, t} = MLP(LN(e'_{l_j, t})) + e'_{l_j, t}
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
        self.attn = MultiHeadSelfAttention(embed_dim, num_heads, dropout)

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
        Forward pass through transformer block.

        Args:
            x: Input tensor (batch, seq_len, embed_dim)

        Returns:
            Output tensor (batch, seq_len, embed_dim)
        """
        # Self-attention with residual (Eq 6)
        x = x + self.attn(self.norm1(x))
        # MLP with residual (Eq 7)
        x = x + self.mlp(self.norm2(x))
        return x


class InnerTransformerBlock(nn.Module):
    """
    Inner Transformer Block (ITB) - Section 3.3

    Processes state information to produce:
    - Global context vector s_t^0
    - Agent-specific state embeddings {x_t^i}

    Input sequence: e_{l_0, t} = [e_{0,t}^0, e_{1,t}^1, ..., e_{n,t}^n] + E_pos

    Output (Equation 8):
        Y_t^{ITB} = MLP(e_{L, t}) = [s_t^0, x_t^1, ..., x_t^n]
    """

    def __init__(
        self,
        num_agents: int,
        global_state_dim: int,
        obs_dim: int,
        embed_dim: int = 64,
        num_blocks: int = 1,
        num_heads: int = 1,
        dropout: float = 0.1,
    ):
        """
        Initialize ITB.

        Args:
            num_agents: Number of agents n
            global_state_dim: Dimension of global state
            obs_dim: Dimension of each agent's observation
            embed_dim: Embedding dimension (hidden_layer_dim from Table 2)
            num_blocks: Number of transformer blocks L
            num_heads: Number of attention heads
            dropout: Dropout rate
        """
        super().__init__()

        self.num_agents = num_agents
        self.embed_dim = embed_dim

        # Global state embedding: s → e_0^0
        self.global_embed = nn.Sequential(
            nn.Linear(global_state_dim, embed_dim), nn.LayerNorm(embed_dim), nn.ReLU()
        )

        # Agent observation embedding: o^i → e_i^i
        self.obs_embed = nn.Sequential(
            nn.Linear(obs_dim, embed_dim), nn.LayerNorm(embed_dim), nn.ReLU()
        )

        # Positional embeddings E_pos for n+1 tokens
        self.pos_embed = nn.Parameter(torch.randn(1, num_agents + 1, embed_dim) * 0.02)

        # Transformer blocks (L blocks)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(embed_dim, num_heads, dropout=dropout)
                for _ in range(num_blocks)
            ]
        )

        # Output MLP (Equation 8)
        self.output_mlp = nn.Sequential(
            nn.LayerNorm(embed_dim), nn.Linear(embed_dim, embed_dim), nn.ReLU()
        )

    def forward(
        self, global_state: torch.Tensor, observations: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through ITB.

        Args:
            global_state: Global state tensor (batch, global_state_dim)
            observations: Agent observations (batch, num_agents, obs_dim)

        Returns:
            Tuple of:
                - global_context: (batch, embed_dim) - s_t^0
                - agent_embeddings: (batch, num_agents, embed_dim) - {x_t^i}
        """
        batch_size = global_state.shape[0]

        # Embed global state
        global_embed = self.global_embed(global_state)  # (batch, embed_dim)

        # Embed agent observations
        obs_flat = observations.reshape(batch_size * self.num_agents, -1)
        obs_embed = self.obs_embed(obs_flat)  # (batch * n, embed_dim)
        obs_embed = obs_embed.reshape(batch_size, self.num_agents, self.embed_dim)

        # Concatenate: [global, agent_1, ..., agent_n]
        sequence = torch.cat(
            [
                global_embed.unsqueeze(1),  # (batch, 1, embed_dim)
                obs_embed,  # (batch, n, embed_dim)
            ],
            dim=1,
        )  # (batch, n+1, embed_dim)

        # Add positional embeddings
        sequence = sequence + self.pos_embed

        # Pass through transformer blocks (Equations 6 & 7)
        for block in self.blocks:
            sequence = block(sequence)

        # Apply output MLP (Equation 8)
        output = self.output_mlp(sequence)  # (batch, n+1, embed_dim)

        # Split into global context and agent embeddings
        global_context = output[:, 0, :]  # s_t^0: (batch, embed_dim)
        agent_embeddings = output[:, 1:, :]  # {x_t^i}: (batch, n, embed_dim)

        return global_context, agent_embeddings


class ITBWithSharedParams(nn.Module):
    """
    Alternative ITB implementation with shared parameters across agents.
    This can improve parameter efficiency.
    """

    def __init__(
        self,
        num_agents: int,
        global_state_dim: int,
        obs_dim: int,
        embed_dim: int = 64,
        num_blocks: int = 1,
        num_heads: int = 1,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.num_agents = num_agents
        self.embed_dim = embed_dim

        # Shared embeddings
        self.global_embed = nn.Linear(global_state_dim, embed_dim)
        self.obs_embed = nn.Linear(obs_dim, embed_dim)

        # Agent type embedding (learnable per-agent embedding)
        self.agent_embed = nn.Embedding(num_agents, embed_dim)

        # Global token type embedding (to distinguish from agent tokens)
        self.global_type_embed = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)

        # Transformer encoder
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
        self, global_state: torch.Tensor, observations: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass."""
        batch_size = global_state.shape[0]
        device = global_state.device

        # Embed global state
        global_embed = self.global_embed(global_state).unsqueeze(
            1
        )  # (batch, 1, embed_dim)
        global_embed = global_embed + self.global_type_embed

        # Embed observations with agent type
        obs_embed = self.obs_embed(observations)  # (batch, n, embed_dim)
        agent_indices = torch.arange(self.num_agents, device=device)
        agent_type_embed = self.agent_embed(agent_indices)  # (n, embed_dim)
        obs_embed = obs_embed + agent_type_embed.unsqueeze(0)

        # Concatenate
        sequence = torch.cat(
            [global_embed, obs_embed], dim=1
        )  # (batch, n+1, embed_dim)

        # Transform
        output = self.transformer(sequence)
        output = self.output_proj(output)

        # Split
        global_context = output[:, 0, :]
        agent_embeddings = output[:, 1:, :]

        return global_context, agent_embeddings


if __name__ == "__main__":
    # Test ITB
    batch_size = 32
    num_agents = 5
    global_state_dim = 100
    obs_dim = 7
    embed_dim = 64

    itb = InnerTransformerBlock(
        num_agents=num_agents,
        global_state_dim=global_state_dim,
        obs_dim=obs_dim,
        embed_dim=embed_dim,
        num_blocks=1,
        num_heads=1,
    )

    # Create dummy inputs
    global_state = torch.randn(batch_size, global_state_dim)
    observations = torch.randn(batch_size, num_agents, obs_dim)

    # Forward pass
    global_ctx, agent_embeds = itb(global_state, observations)

    print(f"ITB Test:")
    print(f"  Input global_state: {global_state.shape}")
    print(f"  Input observations: {observations.shape}")
    print(f"  Output global_context: {global_ctx.shape}")
    print(f"  Output agent_embeddings: {agent_embeds.shape}")

    # Check shapes
    assert global_ctx.shape == (batch_size, embed_dim)
    assert agent_embeds.shape == (batch_size, num_agents, embed_dim)
    print("  All shape checks passed!")
