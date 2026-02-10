# MAPPO CAV Longitudinal Control Implementation

Implementation of the research paper: **"Multi-Agent Deep Reinforcement Learning for Longitudinal Control of CAVs in Mixed Traffic Environments with Unreliable Communication"** by Shuncheng Cai and Melanie Bouroche (Trinity College Dublin).

## Overview

This implementation provides a complete replication of the paper's proposed algorithm for connected and autonomous vehicle (CAV) platoon control under unreliable V2V communication conditions.

### Key Contributions Implemented

1. **Distribution-based MAPPO Algorithm** (Section 3.2)
   - Centralized training, decentralized execution
   - Distribution-based action mapping mechanism (Eq 3, 4)
   - PPO clipped objective (Eq 5)

2. **Packet Loss Simulation** (Section 3.1)
   - Sample-and-Hold mechanism for simulating unreliable V2V communication
   - Support for varying packet loss rates (10%, 30%, 50%)

3. **Reward Function** (Eq 6)
   - Weighted aggregation of distance deviation and safety violation penalties
   - Designed for both efficiency and safety

4. **Baseline Comparisons** (Section 4.2)
   - Distribution-based PPO
   - Value-based PPO

## Project Structure

```
implementation/
├── __init__.py              # Package initialization
├── config.py                # Configuration management
├── env.py                   # SUMO environment wrapper with packet loss
├── networks.py              # Neural network architectures
├── agents.py                # MAPPO and baseline agents
├── metrics.py               # RCI and evaluation metrics
├── visualization.py         # Figure generation
├── main.py                  # Training/evaluation entry point
├── sumo_config_generator.py # SUMO network/route file generation
├── requirements.txt         # Python dependencies
└── README.md               # This file
```

## Installation

### Prerequisites

1. **Python 3.8+**
2. **SUMO** (Simulation of Urban MObility) - Optional for full simulation
   - Download from: https://sumo.dlr.de/docs/Downloads.php
   - Set `SUMO_HOME` environment variable

### Install Dependencies

```bash
cd implementation
pip install -r requirements.txt
```

## Quick Start

### 1. Training MAPPO Agent

```bash
# Train MAPPO with default settings (10% packet loss)
python main.py --mode train --algorithm mappo --num_episodes 300

# Train with GPU
python main.py --mode train --algorithm mappo --device cuda

# Train with different packet loss rate
python main.py --mode train --algorithm mappo --packet_loss_rate 0.3
```

### 2. Training All Algorithms for Comparison

```bash
# Train MAPPO, Dist-PPO, and Value-PPO
python main.py --mode train_all --num_episodes 300
```

### 3. Full Experiment (Paper Replication)

```bash
# Run complete experiment: train all algorithms + packet loss experiments
python main.py --mode full_experiment --num_episodes 300
```

### 4. Evaluation

```bash
# Evaluate a trained model
python main.py --mode evaluate --algorithm mappo --checkpoint results/mappo/checkpoints/best_model.pt
```

## Configuration

The `config.py` file contains all hyperparameters organized into dataclasses:

### Environment Configuration (Section 4.1)
- `num_cavs`: 5 CAV followers
- `num_hdvs`: 1 HDV leader
- `initial_velocity`: 10 m/s
- `initial_gap`: 20 m
- `max_velocity`: 30 m/s
- `simulation_duration`: 60 seconds
- `step_size`: 0.1 seconds

### Network Configuration (Section 3.2.1)
- `hidden_sizes`: (256, 256)
- `mapping_factor`: 3.0 (max acceleration)

### MAPPO Configuration (Section 3.2.2)
- `clip_epsilon`: 0.2
- `gamma`: 0.99
- `gae_lambda`: 0.95
- `actor_lr`: 3e-4
- `critic_lr`: 1e-3

## Key Equations Implemented

### Equation 1: State Representation
```
s_i^t = [v_1^t, x_1^t, v_2^t, x_2^t, ..., v_n^t, x_n^t]
```

### Equation 3: Distribution-based Action Sampling
```
μ, σ = NN(s), a ~ N(μ, σ²)
```

### Equation 4: Action Mapping
```
a' = mapping_factor × tanh(N(μ, σ²))
```

### Equation 5: PPO Clipped Objective
```
L^CLIP(θ) = E[min(r_t(θ)Â_t, clip(r_t(θ), 1-ε, 1+ε)Â_t)]
```

### Equation 6: Reward Function
```
r(s_i^t) = Σ(w1 × |d_i^t - d_desired| - w2 × max(0, d_safe - d_i^t))
```

### Equations 7-8: Critic Loss (MAPPO)
```
loss(θ^C) = E[Q(s, a|φ) - y^MAPPO]²
y^MAPPO = r + γQ(s', a'|φ')
```

## Expected Results

Based on the paper (Section 4.2 and 4.3):

### Reward Convergence (Figure 5)
- Distribution-based MAPPO: ~20,000 final reward
- Distribution-based PPO: ~20,000 final reward
- Value-based PPO: ~14,000 final reward

### RCI Values (Table 2)
| Packet Loss Rate | Dist-MAPPO | Dist-PPO | Value-PPO |
|-----------------|------------|----------|-----------|
| 10%             | 1.247      | 1.253    | 1.392     |
| 30%             | 1.326      | 1.387    | 1.517     |
| 50%             | 1.449      | 1.597    | 1.684     |

## Output Files

After running experiments, results are saved in:

```
results/
├── experiment_YYYYMMDD_HHMMSS/
│   ├── config.yaml
│   ├── mappo/
│   │   └── checkpoints/
│   ├── dist_ppo/
│   │   └── checkpoints/
│   ├── value_ppo/
│   │   └── checkpoints/
│   ├── figures/
│   │   ├── figure5_reward_convergence.png
│   │   └── table2_rci_chart.png
│   ├── table2_rci.csv
│   └── results_summary.json
```

## Testing Without SUMO

The implementation supports a mock simulation mode for testing without SUMO installed:

```bash
# Run without SUMO (uses mock simulation)
python main.py --mode train --algorithm mappo

# Run with SUMO
python main.py --mode train --algorithm mappo --use_sumo
```

## Extending the Implementation

### Adding New Algorithms
1. Implement agent class in `agents.py`
2. Create network architecture in `networks.py`
3. Register in `create_agent()` factory function

### Modifying Reward Function
Edit the `_compute_reward()` method in `env.py`

### Adjusting Packet Loss Behavior
Modify the `PacketLossSimulator` class in `env.py`

## Citation

If you use this implementation, please cite the original paper:

```bibtex
@inproceedings{cai2024mappo,
  title={Multi-Agent Deep Reinforcement Learning for Longitudinal Control of CAVs in Mixed Traffic Environments with Unreliable Communication},
  author={Cai, Shuncheng and Bouroche, Melanie},
  booktitle={ATT'24: Workshop Agents in Traffic and Transportation},
  year={2024}
}
```

## License

This implementation is provided for educational and research purposes.

## Acknowledgments

Based on research supported by:
- Science Foundation Ireland Centre for Research Training in AI (Grant No. 18/CRT/6223)
- Science Foundation Ireland CONNECT Research Centre Phase 2 (Grant 13/RC/2077p2)
