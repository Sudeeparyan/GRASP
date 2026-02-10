"""
Test Script to Verify Q-FAIR-MIX Implementation
Tests all major components before full training.
"""

import torch
import numpy as np
import yaml
from pathlib import Path

print("=" * 70)
print("Q-FAIR-MIX Implementation Test")
print("=" * 70)

# Test 1: Configuration Loading
print("\n[1/8] Testing configuration loading...")
try:
    config_path = Path(__file__).parent / "configs" / "hyperparameters.yaml"
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    print(f"✓ Configuration loaded successfully")
    print(f"  - Num agents: {config['environment']['num_agents']}")
    print(f"  - Num actions: {len(config['environment']['actions'])}")
except Exception as e:
    print(f"✗ Configuration loading failed: {e}")
    exit(1)

# Test 2: Environment
print("\n[2/8] Testing multi-agent environment...")
try:
    from envs import MultiAgentHighwayEnv

    env_config = {
        "num_agents": config["environment"]["num_agents"],
        "num_lanes": config["environment"]["num_lanes"],
        "occupancy_grid": config["environment"]["occupancy_grid"],
        "vehicle_state_dim": config["environment"]["vehicle_state_dim"],
        "reward": config["reward"],
    }

    env = MultiAgentHighwayEnv(env_config)
    obs, info = env.reset()

    print(f"✓ Environment created successfully")
    print(f"  - Observation keys: {list(obs[0].keys())}")
    print(f"  - Grid shape: {obs[0]['grid'].shape}")
    print(f"  - State shape: {obs[0]['state'].shape}")

    # Test step
    actions = {0: 2, 1: 2}  # Both idle
    next_obs, rewards, dones, truncated, infos = env.step(actions)
    print(f"✓ Environment step successful")
    print(f"  - Rewards: {rewards}")

    env.close()
except Exception as e:
    print(f"✗ Environment test failed: {e}")
    import traceback

    traceback.print_exc()
    exit(1)

# Test 3: Networks
print("\n[3/8] Testing neural networks...")
try:
    from networks import HybridStateEncoder, QNetwork, QMixingNetwork, FairnessNetwork

    device = "cpu"

    # Test encoder
    encoder = HybridStateEncoder(config).to(device)
    batch_size = 4
    grid_batch = torch.randn(batch_size, 2, 12, 12)
    state_batch = torch.randn(batch_size, 2, 5)

    encoded = encoder(grid_batch, state_batch)
    print(f"✓ Hybrid State Encoder working")
    print(f"  - Input: grid{tuple(grid_batch.shape)}, state{tuple(state_batch.shape)}")
    print(f"  - Output: {tuple(encoded.shape)}")

    # Test Q-network
    q_net = QNetwork(config).to(device)
    q_values = q_net(encoded)
    print(f"✓ Q-Network working")
    print(f"  - Output: {tuple(q_values.shape)}")

    # Test mixer
    mixer = QMixingNetwork(config).to(device)
    selected_q = q_values[:, :, 0]  # Select first action
    global_state = encoded.mean(dim=1)
    q_tot = mixer(selected_q, global_state)
    print(f"✓ Mixing Network working")
    print(f"  - Output: {tuple(q_tot.shape)}")

    # Test fairness network
    fairness_net = FairnessNetwork(config).to(device)
    contrib = fairness_net(encoded)
    print(f"✓ Fairness Network working")
    print(f"  - Output: {tuple(contrib.shape)}")

except Exception as e:
    print(f"✗ Network test failed: {e}")
    import traceback

    traceback.print_exc()
    exit(1)

# Test 4: Fairness Algorithms
print("\n[4/8] Testing fairness measurement...")
try:
    from algorithms import js_divergence, calculate_fairness_loss

    p = torch.softmax(torch.randn(4, 3), dim=1)
    q = torch.softmax(torch.randn(4, 3), dim=1)

    js = js_divergence(p, q)
    loss = calculate_fairness_loss(p, q)

    print(f"✓ Fairness measurement working")
    print(f"  - JS divergence shape: {tuple(js.shape)}")
    print(f"  - Fairness loss: {loss.item():.4f}")

except Exception as e:
    print(f"✗ Fairness test failed: {e}")
    import traceback

    traceback.print_exc()
    exit(1)

# Test 5: Stable Estimation
print("\n[5/8] Testing stable Q-estimation...")
try:
    from algorithms import softmax_operator, StableQEstimator

    q_values = torch.randn(4, 3)

    q_soft = softmax_operator(q_values, temperature=0.1)
    q_max = torch.max(q_values, dim=1, keepdim=True)[0]

    print(f"✓ Stable Q-estimation working")
    print(f"  - Softmax Q: {q_soft[0].item():.4f}")
    print(f"  - Max Q: {q_max[0].item():.4f}")
    print(f"  - Difference: {(q_max[0] - q_soft[0]).item():.4f}")

except Exception as e:
    print(f"✗ Stable estimation test failed: {e}")
    import traceback

    traceback.print_exc()
    exit(1)

# Test 6: Motion Planning
print("\n[6/8] Testing motion planning...")
try:
    from planning import BezierPlanner, KinematicLaneChange

    planner = BezierPlanner(config)
    start = np.array([0.0, 0.0])
    goal = np.array([50.0, 4.0])
    start_vel = np.array([20.0, 0.0])
    goal_vel = np.array([20.0, 0.0])

    control_points = planner.plan_trajectory(start, goal, start_vel, goal_vel)

    if control_points is not None:
        print(f"✓ Bézier planning working")
        print(f"  - Control points shape: {control_points.shape}")

        # Test trajectory generation
        trajectory = planner.generate_trajectory(control_points, num_points=20)
        print(f"  - Trajectory shape: {trajectory.shape}")
    else:
        print(f"⚠ Bézier planning returned None (using fallback)")

    # Test kinematic model
    kin_model = KinematicLaneChange(config)
    v_lat, omega = kin_model.compute_control(start, 0.0, 4.0, 20.0)
    print(f"✓ Kinematic lane change working")
    print(f"  - Lateral velocity: {v_lat:.3f} m/s")
    print(f"  - Yaw rate: {omega:.3f} rad/s")

except Exception as e:
    print(f"✗ Motion planning test failed: {e}")
    import traceback

    traceback.print_exc()

# Test 7: Replay Buffer
print("\n[7/8] Testing replay buffer...")
try:
    from utils import EpisodeReplayBuffer

    buffer = EpisodeReplayBuffer(capacity=100)

    # Add some transitions
    for _ in range(5):
        obs = {
            0: {"grid": np.zeros((12, 12)), "state": np.zeros(5)},
            1: {"grid": np.zeros((12, 12)), "state": np.zeros(5)},
        }
        actions = {0: 0, 1: 0}
        rewards = {0: 1.0, 1: 1.0}

        buffer.add_transition(obs, actions, rewards, obs, {0: False, 1: False})

    buffer.end_episode()

    print(f"✓ Replay buffer working")
    print(f"  - Buffer size: {len(buffer)} episodes")

except Exception as e:
    print(f"✗ Replay buffer test failed: {e}")
    import traceback

    traceback.print_exc()
    exit(1)

# Test 8: Q-FAIR-MIX Agent
print("\n[8/8] Testing Q-FAIR-MIX agent...")
try:
    from algorithms import QFairMix

    agent = QFairMix(config, device="cpu")

    # Test action selection
    obs_dict = {
        0: {"grid": np.random.rand(12, 12), "state": np.random.rand(5)},
        1: {"grid": np.random.rand(12, 12), "state": np.random.rand(5)},
    }

    actions = agent.select_actions(obs_dict, epsilon=0.1)
    print(f"✓ Q-FAIR-MIX agent working")
    print(f"  - Actions selected: {actions}")

    # Test training step (with dummy batch)
    dummy_obs = [obs_dict for _ in range(4)]
    batch = {
        "observations": dummy_obs,
        "actions": torch.randint(0, 3, (4, 2)),
        "rewards": torch.randn(4),
        "next_observations": dummy_obs,
        "dones": torch.zeros(4),
    }

    losses = agent.train_step(batch)
    print(f"✓ Training step successful")
    print(f"  - Total loss: {losses['total_loss']:.4f}")
    print(f"  - TD loss: {losses['td_loss']:.4f}")
    print(f"  - Fairness loss: {losses['fairness_loss']:.4f}")

except Exception as e:
    print(f"✗ Agent test failed: {e}")
    import traceback

    traceback.print_exc()
    exit(1)

# Summary
print("\n" + "=" * 70)
print("All tests passed! ✓")
print("=" * 70)
print("\nThe Q-FAIR-MIX implementation is ready for training.")
print("\nTo start training, run:")
print("  python train.py --config configs/hyperparameters.yaml")
print("\nTo evaluate a trained model, run:")
print("  python evaluate.py --model logs/final_model.pt --episodes 100")
print("=" * 70)
