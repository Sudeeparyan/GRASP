"""
Episode Replay Buffer
Stores and samples episode transitions for training.
"""

import numpy as np
from typing import Dict, List, Tuple
import random
from collections import deque


class EpisodeReplayBuffer:
    """
    Replay buffer that stores complete episodes.

    Paper Reference: Table I - Buffer size: 5000 episodes
    Samples batches of 32 episodes for training.
    """

    def __init__(self, capacity: int = 5000):
        """
        Args:
            capacity: Maximum number of episodes to store
        """
        self.capacity = capacity
        self.episodes = deque(maxlen=capacity)
        self.current_episode = []

    def add_transition(
        self,
        observation: Dict[int, Dict[str, np.ndarray]],
        action: Dict[int, int],
        reward: Dict[int, float],
        next_observation: Dict[int, Dict[str, np.ndarray]],
        done: Dict[int, bool],
    ):
        """
        Add a single transition to current episode.

        Args:
            observation: Current observations for all agents
            action: Actions taken by all agents
            reward: Rewards received by all agents
            next_observation: Next observations
            done: Done flags
        """
        transition = {
            "observation": observation,
            "action": action,
            "reward": reward,
            "next_observation": next_observation,
            "done": done,
        }

        self.current_episode.append(transition)

    def end_episode(self):
        """Mark current episode as complete and store it."""
        if len(self.current_episode) > 0:
            self.episodes.append(self.current_episode)
            self.current_episode = []

    def sample_batch(self, batch_size: int) -> Dict[str, np.ndarray]:
        """
        Sample a batch of episodes.

        Args:
            batch_size: Number of episodes to sample

        Returns:
            Dictionary with batched transitions
        """
        if len(self.episodes) < batch_size:
            return None

        # Sample random episodes
        sampled_episodes = random.sample(self.episodes, batch_size)

        # Flatten episodes into transitions
        observations = []
        actions = []
        rewards = []
        next_observations = []
        dones = []

        for episode in sampled_episodes:
            for transition in episode:
                observations.append(transition["observation"])

                # Convert action dict to array
                action_array = np.array(
                    [transition["action"][i] for i in range(len(transition["action"]))]
                )
                actions.append(action_array)

                # Use first agent's reward (shared reward)
                rewards.append(transition["reward"][0])

                next_observations.append(transition["next_observation"])

                # Use first agent's done flag (shared done)
                dones.append(float(transition["done"][0]))

        # Convert to numpy arrays
        batch = {
            "observations": observations,
            "actions": np.array(actions),
            "rewards": np.array(rewards),
            "next_observations": next_observations,
            "dones": np.array(dones),
        }

        return batch

    def __len__(self) -> int:
        """Return number of stored episodes"""
        return len(self.episodes)

    def is_ready(self, batch_size: int) -> bool:
        """Check if buffer has enough data to sample"""
        return len(self.episodes) >= batch_size


class TransitionReplayBuffer:
    """
    Standard transition-based replay buffer (alternative to episode buffer).
    Stores individual transitions instead of full episodes.
    """

    def __init__(self, capacity: int = 100000):
        """
        Args:
            capacity: Maximum number of transitions to store
        """
        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)

    def add(
        self,
        observation: Dict,
        action: Dict,
        reward: float,
        next_observation: Dict,
        done: bool,
    ):
        """Add single transition"""
        self.buffer.append(
            {
                "observation": observation,
                "action": action,
                "reward": reward,
                "next_observation": next_observation,
                "done": done,
            }
        )

    def sample(self, batch_size: int) -> Dict:
        """Sample random batch of transitions"""
        if len(self.buffer) < batch_size:
            return None

        samples = random.sample(self.buffer, batch_size)

        observations = [s["observation"] for s in samples]
        actions = np.array([[s["action"][i] for i in range(2)] for s in samples])
        rewards = np.array([s["reward"] for s in samples])
        next_observations = [s["next_observation"] for s in samples]
        dones = np.array([float(s["done"]) for s in samples])

        return {
            "observations": observations,
            "actions": actions,
            "rewards": rewards,
            "next_observations": next_observations,
            "dones": dones,
        }

    def __len__(self) -> int:
        return len(self.buffer)


class PrioritizedReplayBuffer:
    """
    Prioritized Experience Replay (optional advanced feature).
    Samples transitions based on TD error.
    """

    def __init__(self, capacity: int = 100000, alpha: float = 0.6):
        """
        Args:
            capacity: Buffer capacity
            alpha: Prioritization exponent
        """
        self.capacity = capacity
        self.alpha = alpha
        self.buffer = []
        self.priorities = []
        self.position = 0

    def add(self, transition: Dict, td_error: float = 1.0):
        """Add transition with priority based on TD error"""
        priority = (abs(td_error) + 1e-5) ** self.alpha

        if len(self.buffer) < self.capacity:
            self.buffer.append(transition)
            self.priorities.append(priority)
        else:
            self.buffer[self.position] = transition
            self.priorities[self.position] = priority

        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size: int, beta: float = 0.4) -> Tuple[List, np.ndarray]:
        """
        Sample batch with importance sampling weights.

        Args:
            batch_size: Number of samples
            beta: Importance sampling exponent

        Returns:
            samples: List of transitions
            weights: Importance sampling weights
        """
        if len(self.buffer) < batch_size:
            return None, None

        # Calculate sampling probabilities
        priorities = np.array(self.priorities[: len(self.buffer)])
        probs = priorities / priorities.sum()

        # Sample indices
        indices = np.random.choice(
            len(self.buffer), size=batch_size, p=probs, replace=False
        )

        # Calculate importance sampling weights
        weights = (len(self.buffer) * probs[indices]) ** (-beta)
        weights = weights / weights.max()  # Normalize

        samples = [self.buffer[i] for i in indices]

        return samples, weights
