"""
Configuration file for MAPPO CAV Longitudinal Control Implementation
Based on Section 4.1 of the research paper
"""

from dataclasses import dataclass
from typing import Optional
import os


@dataclass
class EnvironmentConfig:
    """Environment configuration based on Section 4.1"""

    # Platoon configuration
    num_cavs: int = 5  # Number of CAV followers
    num_hdvs: int = 1  # Number of HDV leaders
    total_vehicles: int = 6  # Total vehicles in platoon

    # Initial conditions (Section 4.1)
    initial_velocity: float = 10.0  # m/s
    initial_gap: float = 20.0  # meters
    max_velocity: float = 30.0  # m/s
    min_velocity: float = 0.0  # m/s

    # Action constraints (Section 4.1)
    max_acceleration: float = 3.0  # m/s^2
    min_acceleration: float = -3.0  # m/s^2

    # Simulation parameters (Section 4.1)
    simulation_duration: float = 60.0  # seconds
    step_size: float = 0.1  # seconds per step
    total_steps: int = 600  # 60s / 0.1s

    # HDV Krauss model parameter (Section 4.1)
    hdv_sigma: float = 0.7  # Driving behavior randomness index

    # Safe distance parameters for reward function
    desired_gap: float = 20.0  # meters (d_desired)
    safe_gap: float = 5.0  # meters (d_safe) - minimum safe following distance

    # SUMO configuration
    sumo_config_path: str = "sumo_config"
    use_gui: bool = False


@dataclass
class PacketLossConfig:
    """Packet loss configuration based on Section 3.1 and 4.3"""

    # Packet loss rates to test (Section 4.3)
    packet_loss_rates: tuple = (0.1, 0.3, 0.5)  # 10%, 30%, 50%
    default_rate: float = 0.1  # Default 10% for training


@dataclass
class NetworkConfig:
    """Neural network configuration based on Section 3.2.1 and 3.3"""

    # Hidden layer sizes
    hidden_sizes: tuple = (256, 256)

    # Activation function
    activation: str = "tanh"

    # Output configuration for distribution-based actor
    log_std_min: float = -20.0
    log_std_max: float = 2.0

    # Mapping factor for action scaling (Eq 4)
    mapping_factor: float = 3.0  # max_acceleration


@dataclass
class MAPPOConfig:
    """MAPPO algorithm configuration based on Section 3.2.2"""

    # Learning rates
    actor_lr: float = 3e-4
    critic_lr: float = 1e-3

    # PPO hyperparameters (Eq 5)
    clip_epsilon: float = 0.2  # ε in clipped objective

    # GAE parameters
    gamma: float = 0.99  # Discount factor
    gae_lambda: float = 0.95

    # Training parameters
    batch_size: int = 64
    mini_batch_size: int = 64
    ppo_epochs: int = 10

    # Entropy coefficient for exploration
    entropy_coef: float = 0.01
    value_loss_coef: float = 0.5

    # Gradient clipping
    max_grad_norm: float = 0.5


@dataclass
class RewardConfig:
    """Reward function configuration based on Eq 6"""

    # Weights for reward components (Eq 6)
    w1: float = 1.0  # Weight for distance deviation penalty
    w2: float = 2.0  # Weight for safety violation penalty (higher for safety)


@dataclass
class TrainingConfig:
    """Training configuration based on Section 4.2"""

    # Training episodes (based on Figure 5 convergence ~200-300 steps)
    total_episodes: int = 300
    max_steps_per_episode: int = 600  # 60s at 0.1s step

    # Evaluation
    eval_frequency: int = 10  # Evaluate every N episodes
    eval_episodes: int = 5

    # Saving
    save_frequency: int = 50
    checkpoint_dir: str = "checkpoints"

    # Logging
    log_dir: str = "logs"
    use_tensorboard: bool = True

    # Random seed
    seed: int = 42


@dataclass
class Config:
    """Master configuration combining all configs"""

    env: EnvironmentConfig = None
    packet_loss: PacketLossConfig = None
    network: NetworkConfig = None
    mappo: MAPPOConfig = None
    reward: RewardConfig = None
    training: TrainingConfig = None

    def __post_init__(self):
        if self.env is None:
            self.env = EnvironmentConfig()
        if self.packet_loss is None:
            self.packet_loss = PacketLossConfig()
        if self.network is None:
            self.network = NetworkConfig()
        if self.mappo is None:
            self.mappo = MAPPOConfig()
        if self.reward is None:
            self.reward = RewardConfig()
        if self.training is None:
            self.training = TrainingConfig()


def get_config() -> Config:
    """Get default configuration"""
    return Config()


def save_config(config: Config, path: str):
    """Save configuration to YAML file"""
    import yaml

    config_dict = {
        "env": config.env.__dict__,
        "packet_loss": config.packet_loss.__dict__,
        "network": config.network.__dict__,
        "mappo": config.mappo.__dict__,
        "reward": config.reward.__dict__,
        "training": config.training.__dict__,
    }

    with open(path, "w") as f:
        yaml.dump(config_dict, f, default_flow_style=False)


def load_config(path: str) -> Config:
    """Load configuration from YAML file"""
    import yaml

    with open(path, "r") as f:
        config_dict = yaml.safe_load(f)

    return Config(
        env=EnvironmentConfig(**config_dict["env"]),
        packet_loss=PacketLossConfig(**config_dict["packet_loss"]),
        network=NetworkConfig(**config_dict["network"]),
        mappo=MAPPOConfig(**config_dict["mappo"]),
        reward=RewardConfig(**config_dict["reward"]),
        training=TrainingConfig(**config_dict["training"]),
    )
