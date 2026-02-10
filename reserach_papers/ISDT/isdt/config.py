"""
Configuration module for ISDT implementation.

Contains all hyperparameters from Table 2 (Appendix A) of the paper:
"Intention-aware Stackelberg Decision Transformer: A MARL Framework for Continuous CAV Control"
"""

from dataclasses import dataclass, field
from typing import Tuple, Optional, List
import torch


@dataclass
class ISDTConfig:
    """
    Complete configuration for ISDT training and inference.
    All values are taken from Table 2 of the paper.
    """

    # ===========================================
    # Training Hyperparameters (Table 2)
    # ===========================================

    # Learning rates
    actor_lr: float = 5e-4  # Actor learning rate
    critic_lr: float = 5e-4  # Critic learning rate
    optim_eps: float = 1e-5  # Optimizer epsilon for Adam

    # PPO specific parameters
    ppo_epochs: int = 5  # Number of PPO epochs per update
    ppo_clip: float = 0.05  # PPO clipping parameter ε
    entropy_coef: float = 0.01  # Entropy coefficient η
    max_grad_norm: float = 0.5  # Maximum gradient norm for clipping

    # Training setup
    batch_size: int = 4000  # Batch size for training
    num_mini_batch: int = 1  # Number of mini-batches
    rollout_threads: int = 20  # Number of parallel rollout threads
    training_threads: int = 10  # Number of training threads
    training_steps: int = 4_000_000  # Total training steps (4×10^6)
    episode_length: int = 200  # Maximum episode length

    # Discount and GAE
    gamma: float = 0.99  # Discount factor γ
    gae_lambda: float = 0.95  # GAE lambda parameter

    # Network architecture
    num_blocks: int = 1  # Number of transformer blocks (L)
    num_heads: int = 4  # Number of attention heads
    hidden_layer_dim: int = 64  # Hidden layer dimension
    embed_dim: int = 128  # Embedding dimension for transformer
    num_itb_layers: int = 2  # Number of ITB layers
    num_otb_layers: int = 2  # Number of OTB layers
    stacked_frames: int = 1  # Number of stacked observation frames

    # Initialization
    gain: float = 0.01  # Gain for weight initialization

    # Optimizer
    optimizer: str = "Adam"  # Optimizer type

    # ===========================================
    # Action Space Parameters (Section 3.1)
    # ===========================================

    # Steering bounds
    steer_max: float = 0.5  # Maximum steering angle (radians)

    # Acceleration bounds
    acc_max: float = 5.0  # Maximum acceleration (m/s²)
    dec_min: float = -5.0  # Maximum deceleration (m/s²)

    # Number of discrete roles (Table 1)
    num_roles: int = 9  # |D| = 9 roles

    # Latent space dimension
    latent_dim: int = 2  # (c_steer, c_accel) ∈ (0,1)²

    # ===========================================
    # Environment Parameters (Section 4.1)
    # ===========================================

    # Number of controlled vehicles (agents)
    num_agents: int = 5  # Number of CAVs

    # Maximum number of HDVs in the environment
    max_hdvs: int = 10  # Human-driven vehicles

    # Observation dimensions
    obs_dim: int = 7  # Per-vehicle observation dimension
    # [x, y, vx, vy, heading, lane_id, relative_x]

    global_state_dim: int = 100  # Global state dimension

    # Road parameters
    num_lanes: int = 3  # Number of lanes on highway
    lane_width: float = 4.0  # Width of each lane (meters)
    ramp_length: float = 100.0  # On-ramp length (meters)
    merge_zone_start: float = 200.0  # Start of merge zone (meters)
    merge_zone_end: float = 300.0  # End of merge zone (meters)

    # Simulation parameters
    dt: float = 0.1  # Simulation timestep (seconds)
    simulation_frequency: int = 15  # Simulation frequency (Hz)

    # Speed limits
    speed_limit: float = 30.0  # Speed limit (m/s)
    min_speed: float = 10.0  # Minimum speed (m/s)

    # ===========================================
    # Reward Function Parameters (Section 4.1)
    # ===========================================

    # Reward weights
    reward_velocity_weight: float = 1.0  # Weight for velocity reward
    reward_collision_penalty: float = -100.0  # Penalty for collision
    reward_ramp_time_penalty: float = -0.1  # Penalty per timestep on ramp
    reward_headway_penalty: float = -1.0  # Penalty for unsafe headway
    reward_lane_center_penalty: float = -0.1  # Penalty for lane deviation

    # Safety thresholds
    min_headway: float = 1.0  # Minimum safe headway (seconds)
    collision_distance: float = 2.0  # Collision detection distance (meters)

    # ===========================================
    # Model Architecture Details
    # ===========================================

    # Embedding dimensions
    state_embed_dim: int = 64  # State embedding dimension
    role_embed_dim: int = 16  # Role embedding dimension
    latent_embed_dim: int = 32  # Latent control embedding dimension

    # MLP dimensions
    mlp_hidden_dim: int = 128  # MLP hidden layer dimension

    # Dropout (for regularization)
    dropout: float = 0.1  # Dropout rate

    # ===========================================
    # Logging and Checkpointing
    # ===========================================

    log_interval: int = 10  # Log every N episodes
    save_interval: int = 100  # Save checkpoint every N episodes
    eval_interval: int = 50  # Evaluate every N episodes

    # Training parameters
    rollout_steps: int = 512  # Steps per rollout
    mini_batch_size: int = 64  # Mini-batch size for PPO updates
    value_coef: float = 0.5  # Value loss coefficient

    # Paths
    log_dir: str = "logs/"  # Logging directory
    checkpoint_dir: str = "checkpoints/"  # Checkpoint directory

    # ===========================================
    # Device Configuration
    # ===========================================

    device: str = "cuda"  # Device for training
    seed: int = 42  # Random seed

    # ===========================================
    # Merging Level Configuration (Section 4.1)
    # ===========================================

    merging_level: int = 1  # Difficulty level (1, 2, or 3)

    # Traffic density per level
    traffic_density: dict = field(
        default_factory=lambda: {
            1: 0.1,  # Level 1: Low density
            2: 0.2,  # Level 2: Medium density
            3: 0.3,  # Level 3: High density
        }
    )

    def __post_init__(self):
        """Validate configuration after initialization."""
        assert self.steer_max > 0, "steer_max must be positive"
        assert self.acc_max > 0, "acc_max must be positive"
        assert self.dec_min < 0, "dec_min must be negative"
        assert self.num_roles == 9, "Number of roles must be 9 (as per Table 1)"
        assert 0 < self.gamma < 1, "Gamma must be in (0, 1)"
        assert self.ppo_clip > 0, "PPO clip must be positive"
        assert self.merging_level in [1, 2, 3], "Merging level must be 1, 2, or 3"

    def get_device(self) -> torch.device:
        """Get torch device."""
        if self.device == "cuda" and torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")

    def to_dict(self) -> dict:
        """Convert config to dictionary."""
        return {k: v for k, v in self.__dict__.items() if not k.startswith("_")}

    @classmethod
    def from_dict(cls, config_dict: dict) -> "ISDTConfig":
        """Create config from dictionary."""
        return cls(**config_dict)


# ===========================================
# Pre-defined configurations for experiments
# ===========================================


def get_default_config() -> ISDTConfig:
    """Get default configuration from paper."""
    return ISDTConfig()


def get_config_for_level(level: int) -> ISDTConfig:
    """Get configuration for a specific merging level."""
    config = ISDTConfig()
    config.merging_level = level
    return config


def get_debug_config() -> ISDTConfig:
    """Get configuration for debugging (smaller scale)."""
    return ISDTConfig(
        training_steps=10000,
        batch_size=256,
        episode_length=50,
        rollout_threads=2,
        training_threads=2,
        num_agents=3,
        log_interval=1,
        save_interval=10,
        eval_interval=5,
    )
