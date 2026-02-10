"""Utility functions for observation processing"""

import numpy as np
from typing import Tuple


def normalize_occupancy_grid(grid: np.ndarray) -> np.ndarray:
    """
    Normalize occupancy grid to [0, 1] range.

    Args:
        grid: Raw occupancy grid

    Returns:
        Normalized grid
    """
    return np.clip(grid, 0.0, 1.0)


def extract_grid_features(grid: np.ndarray) -> np.ndarray:
    """
    Extract statistical features from occupancy grid.

    Args:
        grid: Occupancy grid

    Returns:
        Feature vector
    """
    features = np.array(
        [
            grid.mean(),  # Average occupancy
            grid.std(),  # Occupancy variance
            (grid < 0.3).sum(),  # Number of dangerous cells
            (grid > 0.8).sum(),  # Number of safe cells
        ],
        dtype=np.float32,
    )

    return features


def grid_to_tensor(grid: np.ndarray) -> np.ndarray:
    """
    Convert grid to tensor format for CNN.

    Args:
        grid: 2D occupancy grid (H, W)

    Returns:
        Tensor of shape (1, H, W) for single channel
    """
    return grid[np.newaxis, :, :]  # Add channel dimension


def normalize_vehicle_state(state: np.ndarray) -> np.ndarray:
    """
    Normalize vehicle state vector.

    Args:
        state: (x, y, vx, vy, delta_heading)

    Returns:
        Normalized state
    """
    # Normalize positions to reasonable range [-100, 100]
    state[0] = np.clip(state[0] / 100.0, -1.0, 1.0)
    state[1] = np.clip(state[1] / 100.0, -1.0, 1.0)

    # Normalize velocities to [-30, 30] m/s
    state[2] = np.clip(state[2] / 30.0, -1.0, 1.0)
    state[3] = np.clip(state[3] / 30.0, -1.0, 1.0)

    # Normalize heading to [-pi, pi]
    state[4] = np.clip(state[4] / np.pi, -1.0, 1.0)

    return state
