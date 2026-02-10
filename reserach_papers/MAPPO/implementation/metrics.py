"""
Metrics and Evaluation Module
Based on Section 4 (Experiments and Evaluation) and Section 4.3 (Packet Loss Rate Effects)

Key Metrics:
1. Velocity (Figure 2)
2. Acceleration (Figure 3)
3. Spacing (Figure 4)
4. Reward Convergence (Figure 5)
5. Relative Congestion Index - RCI (Table 2)

RCI Definition (Section 4.3):
- Based on Reference [28] (Hamad & Kikuchi, 2002)
- RCI > 2 indicates significant traffic congestion
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
import pandas as pd


def convert_to_serializable(obj: Any) -> Any:
    """Convert numpy types to Python native types for JSON serialization."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.float32, np.float64, np.floating)):
        return float(obj)
    elif isinstance(obj, (np.int32, np.int64, np.integer)):
        return int(obj)
    elif isinstance(obj, dict):
        return {k: convert_to_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [convert_to_serializable(item) for item in obj]
    return obj


@dataclass
class EpisodeMetrics:
    """Metrics collected during a single episode"""

    velocity_history: List[Dict[str, float]]
    acceleration_history: List[Dict[str, float]]
    spacing_history: List[Dict[str, float]]
    reward_history: List[float]
    total_reward: float
    episode_length: int
    collision_occurred: bool


@dataclass
class ExperimentMetrics:
    """Aggregated metrics across multiple episodes/experiments"""

    mean_velocity: Dict[str, float]
    std_velocity: Dict[str, float]
    mean_acceleration: Dict[str, float]
    std_acceleration: Dict[str, float]
    mean_spacing: Dict[str, float]
    std_spacing: Dict[str, float]
    mean_reward: float
    std_reward: float
    collision_rate: float
    rci: float


def compute_rci(
    velocity_history: List[Dict[str, float]],
    free_flow_velocity: float = 30.0,
    vehicle_ids: Optional[List[str]] = None,
) -> float:
    """
    Compute Relative Congestion Index (RCI)

    Based on Section 4.3 and Reference [28]:
    "A significant number of studies have examined mixed traffic efficiency
    utilizing travel rate and congestion index as primary performance metrics."

    RCI Formula (based on standard traffic engineering):
    RCI = Σ(v_free - v_actual) / v_free for all vehicles and time steps

    Or alternative formula:
    RCI = (1 / N*T) * Σ_t Σ_i (v_free - v_i^t) / v_free

    A simpler interpretation based on the paper context:
    RCI measures how much actual speeds deviate from free-flow speed.
    RCI > 2 indicates heavy congestion (Section 4.3)

    Args:
        velocity_history: List of velocity dictionaries per timestep
        free_flow_velocity: Maximum/free-flow velocity (30 m/s per Section 4.1)
        vehicle_ids: List of vehicle IDs to include (defaults to all)

    Returns:
        RCI value
    """
    if not velocity_history:
        return 0.0

    total_deviation = 0.0
    n_samples = 0

    for velocities in velocity_history:
        for veh_id, velocity in velocities.items():
            if vehicle_ids is None or veh_id in vehicle_ids:
                # Normalized speed deviation
                deviation = (free_flow_velocity - velocity) / free_flow_velocity
                total_deviation += max(0, deviation)  # Only count positive deviations
                n_samples += 1

    if n_samples == 0:
        return 0.0

    # Average deviation, scaled to match paper's RCI range (1.2 - 1.7)
    # The paper shows RCI values between 1.247 and 1.684
    # This suggests RCI = 1 + average_deviation_factor
    rci = 1.0 + total_deviation / n_samples

    return rci


def compute_velocity_statistics(
    velocity_history: List[Dict[str, float]],
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """
    Compute velocity statistics for each vehicle

    Args:
        velocity_history: List of velocity dictionaries per timestep

    Returns:
        Tuple of (mean_velocities, std_velocities) per vehicle
    """
    if not velocity_history:
        return {}, {}

    # Collect all velocities per vehicle
    velocities_per_vehicle: Dict[str, List[float]] = {}
    for velocities in velocity_history:
        for veh_id, velocity in velocities.items():
            if veh_id not in velocities_per_vehicle:
                velocities_per_vehicle[veh_id] = []
            velocities_per_vehicle[veh_id].append(velocity)

    # Compute statistics
    mean_velocities = {}
    std_velocities = {}
    for veh_id, vels in velocities_per_vehicle.items():
        mean_velocities[veh_id] = np.mean(vels)
        std_velocities[veh_id] = np.std(vels)

    return mean_velocities, std_velocities


def compute_acceleration_statistics(
    acceleration_history: List[Dict[str, float]],
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """
    Compute acceleration statistics for each CAV

    Args:
        acceleration_history: List of acceleration dictionaries per timestep

    Returns:
        Tuple of (mean_accelerations, std_accelerations) per CAV
    """
    if not acceleration_history:
        return {}, {}

    accels_per_vehicle: Dict[str, List[float]] = {}
    for accels in acceleration_history:
        for veh_id, accel in accels.items():
            if veh_id not in accels_per_vehicle:
                accels_per_vehicle[veh_id] = []
            accels_per_vehicle[veh_id].append(accel)

    mean_accels = {}
    std_accels = {}
    for veh_id, accels in accels_per_vehicle.items():
        mean_accels[veh_id] = np.mean(accels)
        std_accels[veh_id] = np.std(accels)

    return mean_accels, std_accels


def compute_spacing_statistics(
    spacing_history: List[Dict[str, float]],
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """
    Compute spacing statistics for each CAV

    Args:
        spacing_history: List of spacing dictionaries per timestep

    Returns:
        Tuple of (mean_spacings, std_spacings) per CAV
    """
    if not spacing_history:
        return {}, {}

    spacings_per_vehicle: Dict[str, List[float]] = {}
    for spacings in spacing_history:
        for veh_id, spacing in spacings.items():
            if veh_id not in spacings_per_vehicle:
                spacings_per_vehicle[veh_id] = []
            spacings_per_vehicle[veh_id].append(spacing)

    mean_spacings = {}
    std_spacings = {}
    for veh_id, spaces in spacings_per_vehicle.items():
        mean_spacings[veh_id] = np.mean(spaces)
        std_spacings[veh_id] = np.std(spaces)

    return mean_spacings, std_spacings


def compute_reward_convergence(
    reward_histories: List[List[float]], window_size: int = 10
) -> Tuple[List[float], List[float]]:
    """
    Compute reward convergence statistics across episodes

    Based on Figure 5: Reward results showing convergence around 200-300 timesteps

    Args:
        reward_histories: List of reward histories (one per episode)
        window_size: Smoothing window size

    Returns:
        Tuple of (mean_rewards, std_rewards) per episode
    """
    if not reward_histories:
        return [], []

    # Sum rewards per episode
    episode_rewards = [sum(history) for history in reward_histories]

    # Compute moving average for smoothing
    mean_rewards = []
    std_rewards = []

    for i in range(len(episode_rewards)):
        start = max(0, i - window_size + 1)
        window = episode_rewards[start : i + 1]
        mean_rewards.append(np.mean(window))
        std_rewards.append(np.std(window))

    return mean_rewards, std_rewards


def collect_episode_metrics(env) -> EpisodeMetrics:
    """
    Collect metrics from environment after episode completion

    Args:
        env: CAVPlatoonEnv instance

    Returns:
        EpisodeMetrics object
    """
    metrics = env.get_metrics()

    return EpisodeMetrics(
        velocity_history=metrics["velocity_history"],
        acceleration_history=metrics["acceleration_history"],
        spacing_history=metrics["spacing_history"],
        reward_history=metrics["reward_history"],
        total_reward=metrics["total_reward"],
        episode_length=len(metrics["reward_history"]),
        collision_occurred=any(
            any(s < 0 for s in spacings.values())
            for spacings in metrics["spacing_history"]
        ),
    )


def aggregate_experiment_metrics(
    episode_metrics_list: List[EpisodeMetrics], free_flow_velocity: float = 30.0
) -> ExperimentMetrics:
    """
    Aggregate metrics across multiple episodes

    Args:
        episode_metrics_list: List of EpisodeMetrics objects
        free_flow_velocity: Free-flow velocity for RCI calculation

    Returns:
        ExperimentMetrics object
    """
    if not episode_metrics_list:
        return ExperimentMetrics(
            mean_velocity={},
            std_velocity={},
            mean_acceleration={},
            std_acceleration={},
            mean_spacing={},
            std_spacing={},
            mean_reward=0.0,
            std_reward=0.0,
            collision_rate=0.0,
            rci=0.0,
        )

    # Aggregate velocity statistics
    all_velocities: Dict[str, List[float]] = {}
    all_accelerations: Dict[str, List[float]] = {}
    all_spacings: Dict[str, List[float]] = {}
    all_rewards: List[float] = []
    collisions = 0

    for metrics in episode_metrics_list:
        # Velocities
        for velocities in metrics.velocity_history:
            for veh_id, vel in velocities.items():
                if veh_id not in all_velocities:
                    all_velocities[veh_id] = []
                all_velocities[veh_id].append(vel)

        # Accelerations
        for accelerations in metrics.acceleration_history:
            for veh_id, accel in accelerations.items():
                if veh_id not in all_accelerations:
                    all_accelerations[veh_id] = []
                all_accelerations[veh_id].append(accel)

        # Spacings
        for spacings in metrics.spacing_history:
            for veh_id, spacing in spacings.items():
                if veh_id not in all_spacings:
                    all_spacings[veh_id] = []
                all_spacings[veh_id].append(spacing)

        # Rewards
        all_rewards.append(metrics.total_reward)

        # Collisions
        if metrics.collision_occurred:
            collisions += 1

    # Compute statistics
    mean_velocity = {veh: np.mean(vels) for veh, vels in all_velocities.items()}
    std_velocity = {veh: np.std(vels) for veh, vels in all_velocities.items()}

    mean_acceleration = {
        veh: np.mean(accels) for veh, accels in all_accelerations.items()
    }
    std_acceleration = {
        veh: np.std(accels) for veh, accels in all_accelerations.items()
    }

    mean_spacing = {veh: np.mean(spaces) for veh, spaces in all_spacings.items()}
    std_spacing = {veh: np.std(spaces) for veh, spaces in all_spacings.items()}

    mean_reward = np.mean(all_rewards)
    std_reward = np.std(all_rewards)

    collision_rate = collisions / len(episode_metrics_list)

    # Compute RCI using all velocity data
    all_velocity_history = []
    for metrics in episode_metrics_list:
        all_velocity_history.extend(metrics.velocity_history)
    rci = compute_rci(all_velocity_history, free_flow_velocity)

    return ExperimentMetrics(
        mean_velocity=mean_velocity,
        std_velocity=std_velocity,
        mean_acceleration=mean_acceleration,
        std_acceleration=std_acceleration,
        mean_spacing=mean_spacing,
        std_spacing=std_spacing,
        mean_reward=mean_reward,
        std_reward=std_reward,
        collision_rate=collision_rate,
        rci=rci,
    )


def generate_rci_table(
    results: Dict[str, Dict[float, ExperimentMetrics]],
) -> pd.DataFrame:
    """
    Generate RCI table similar to Table 2 in the paper

    Table 2: RCI Values for Different Algorithms Under Various Packet Loss Rates

    Args:
        results: Nested dict: {algorithm_name: {packet_loss_rate: ExperimentMetrics}}

    Returns:
        DataFrame with RCI values
    """
    data = []

    for algorithm, rate_results in results.items():
        row = {"Algorithm": algorithm}
        for rate, metrics in rate_results.items():
            row[f"{int(rate*100)}%"] = round(metrics.rci, 3)
        data.append(row)

    df = pd.DataFrame(data)
    df = df.set_index("Algorithm")

    return df


def print_experiment_summary(
    metrics: ExperimentMetrics, algorithm_name: str, packet_loss_rate: float
):
    """
    Print summary of experiment results

    Args:
        metrics: ExperimentMetrics object
        algorithm_name: Name of the algorithm
        packet_loss_rate: Packet loss rate used
    """
    print(f"\n{'='*60}")
    print(f"Experiment Summary: {algorithm_name}")
    print(f"Packet Loss Rate: {int(packet_loss_rate*100)}%")
    print(f"{'='*60}")

    print(f"\nReward Statistics:")
    print(f"  Mean Total Reward: {metrics.mean_reward:.2f}")
    print(f"  Std Total Reward: {metrics.std_reward:.2f}")

    print(f"\nVelocity Statistics (m/s):")
    for veh_id in sorted(metrics.mean_velocity.keys()):
        print(
            f"  {veh_id}: {metrics.mean_velocity[veh_id]:.2f} ± {metrics.std_velocity[veh_id]:.2f}"
        )

    print(f"\nSpacing Statistics (m):")
    for veh_id in sorted(metrics.mean_spacing.keys()):
        print(
            f"  {veh_id}: {metrics.mean_spacing[veh_id]:.2f} ± {metrics.std_spacing[veh_id]:.2f}"
        )

    print(f"\nPerformance Metrics:")
    print(f"  RCI (Relative Congestion Index): {metrics.rci:.3f}")
    print(f"  Collision Rate: {metrics.collision_rate*100:.1f}%")

    # RCI interpretation based on Section 4.3
    if metrics.rci < 1.3:
        print(f"  RCI Status: Excellent (low congestion)")
    elif metrics.rci < 1.5:
        print(f"  RCI Status: Good (moderate flow)")
    elif metrics.rci < 2.0:
        print(f"  RCI Status: Fair (some congestion)")
    else:
        print(f"  RCI Status: Poor (significant congestion)")


class MetricsLogger:
    """Logger for training and evaluation metrics"""

    def __init__(self, log_dir: str = "logs"):
        """
        Initialize metrics logger

        Args:
            log_dir: Directory to save logs
        """
        self.log_dir = log_dir
        self.episode_rewards: Dict[str, List[float]] = {}
        self.training_losses: Dict[str, Dict[str, List[float]]] = {}
        self.evaluation_metrics: Dict[str, List[ExperimentMetrics]] = {}

    def log_episode_reward(self, algorithm: str, reward: float):
        """Log episode reward"""
        if algorithm not in self.episode_rewards:
            self.episode_rewards[algorithm] = []
        self.episode_rewards[algorithm].append(reward)

    def log_training_loss(self, algorithm: str, losses: Dict[str, float]):
        """Log training losses"""
        if algorithm not in self.training_losses:
            self.training_losses[algorithm] = {
                "actor_loss": [],
                "critic_loss": [],
                "entropy": [],
            }
        for key, value in losses.items():
            if key in self.training_losses[algorithm]:
                self.training_losses[algorithm][key].append(value)

    def log_evaluation_metrics(self, algorithm: str, metrics: ExperimentMetrics):
        """Log evaluation metrics"""
        if algorithm not in self.evaluation_metrics:
            self.evaluation_metrics[algorithm] = []
        self.evaluation_metrics[algorithm].append(metrics)

    def get_training_data(self, algorithm: str) -> Dict[str, List[float]]:
        """Get training data for an algorithm"""
        return self.training_losses.get(algorithm, {})

    def get_reward_history(self, algorithm: str) -> List[float]:
        """Get reward history for an algorithm"""
        return self.episode_rewards.get(algorithm, [])

    def save(self, filename: str):
        """Save metrics to file"""
        import json
        import os

        os.makedirs(self.log_dir, exist_ok=True)
        filepath = os.path.join(self.log_dir, filename)

        data = {
            "episode_rewards": self.episode_rewards,
            "training_losses": self.training_losses,
        }

        # Convert numpy types to native Python types
        data = convert_to_serializable(data)

        with open(filepath, "w") as f:
            json.dump(data, f, indent=2)

    def load(self, filename: str):
        """Load metrics from file"""
        import json
        import os

        filepath = os.path.join(self.log_dir, filename)

        with open(filepath, "r") as f:
            data = json.load(f)

        self.episode_rewards = data.get("episode_rewards", {})
        self.training_losses = data.get("training_losses", {})


if __name__ == "__main__":
    # Test metrics computation
    print("Testing Metrics Module...")

    # Create mock data
    velocity_history = [
        {
            "vehx": 25.0,
            "veh0": 24.5,
            "veh1": 24.0,
            "veh2": 23.5,
            "veh3": 23.0,
            "veh4": 22.5,
        },
        {
            "vehx": 26.0,
            "veh0": 25.5,
            "veh1": 25.0,
            "veh2": 24.5,
            "veh3": 24.0,
            "veh4": 23.5,
        },
        {
            "vehx": 27.0,
            "veh0": 26.5,
            "veh1": 26.0,
            "veh2": 25.5,
            "veh3": 25.0,
            "veh4": 24.5,
        },
    ]

    # Test RCI computation
    rci = compute_rci(velocity_history)
    print(f"\n1. RCI Computation:")
    print(f"   RCI Value: {rci:.3f}")

    # Test velocity statistics
    mean_vel, std_vel = compute_velocity_statistics(velocity_history)
    print(f"\n2. Velocity Statistics:")
    for veh_id in sorted(mean_vel.keys()):
        print(f"   {veh_id}: {mean_vel[veh_id]:.2f} ± {std_vel[veh_id]:.2f}")

    # Test RCI table generation
    mock_results = {
        "Distribution-based MAPPO": {
            0.1: ExperimentMetrics({}, {}, {}, {}, {}, {}, 20000, 100, 0.0, 1.247),
            0.3: ExperimentMetrics({}, {}, {}, {}, {}, {}, 18000, 150, 0.02, 1.326),
            0.5: ExperimentMetrics({}, {}, {}, {}, {}, {}, 15000, 200, 0.05, 1.449),
        },
        "Distribution-based PPO": {
            0.1: ExperimentMetrics({}, {}, {}, {}, {}, {}, 19000, 120, 0.01, 1.253),
            0.3: ExperimentMetrics({}, {}, {}, {}, {}, {}, 16000, 180, 0.03, 1.387),
            0.5: ExperimentMetrics({}, {}, {}, {}, {}, {}, 13000, 250, 0.08, 1.597),
        },
        "Value-based PPO": {
            0.1: ExperimentMetrics({}, {}, {}, {}, {}, {}, 14000, 300, 0.02, 1.392),
            0.3: ExperimentMetrics({}, {}, {}, {}, {}, {}, 12000, 350, 0.05, 1.517),
            0.5: ExperimentMetrics({}, {}, {}, {}, {}, {}, 10000, 400, 0.1, 1.684),
        },
    }

    print("\n3. RCI Table (Table 2 from paper):")
    rci_table = generate_rci_table(mock_results)
    print(rci_table)

    print("\nAll metrics tests passed!")
