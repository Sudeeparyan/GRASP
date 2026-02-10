# Q-FAIR-MIX: Fair Cooperative Multi-Agent Reinforcement Learning for Twin-Vehicles

## Overview

This is a complete implementation of the Q-FAIR-MIX algorithm from the paper:

**"Multi-Agent Reinforcement Learning-Based Decision Making for Twin-Vehicles Cooperative Driving in Stochastic Dynamic Highway Environments"**

*IEEE Transactions on Vehicular Technology, Vol. 72, No. 10, October 2023*

### Key Features

- **Hybrid State Encoding**: CNN for occupancy grids + FC for vehicle states + Bi-LSTM for communication
- **QMIX Architecture**: Monotonic value mixing with hypernetworks
- **Fairness Measurement**: JS divergence to promote equal agent contributions
- **Stable Q-Estimation**: Softmax operator to reduce overestimation bias
- **Motion Planning**: Bézier curve planning with QP optimization and kinematic lane change model

## Installation

### Requirements

- Python 3.8+
- PyTorch 2.0+
- highway-env 1.8+
- cvxopt (for Bézier planning)

### Setup

```bash
# Clone or navigate to the project
cd q_fair_mix

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

### Training

```bash
python train.py --config configs/hyperparameters.yaml
```

### Evaluation

```bash
python evaluate.py --model logs/final_model.pt --episodes 100
```

### With Rendering

```bash
python evaluate.py --model logs/final_model.pt --episodes 10 --render
```

## Project Structure

```
q_fair_mix/
├── configs/
│   └── hyperparameters.yaml    # All hyperparameters (Table I from paper)
├── envs/
│   ├── highway_multi_agent.py  # Multi-agent environment wrapper
│   └── observation_utils.py    # Observation processing
├── networks/
│   ├── encoder.py              # Hybrid State Encoder (CNN + FC + Bi-LSTM)
│   ├── q_network.py            # Agent Q-Network
│   ├── mixing_network.py       # QMIX Mixing Network
│   └── fairness_network.py     # Fairness Contribution Network
├── algorithms/
│   ├── q_fair_mix.py           # Main Q-FAIR-MIX algorithm
│   ├── fairness.py             # JS Divergence (Eq 9-10)
│   └── stable_estimation.py    # Softmax Q-estimation (Eq 12)
├── planning/
│   ├── bezier_planner.py       # Bézier curve planning (Eq 15-19)
│   └── kinematic_model.py      # Lane change kinematics (Eq 20)
├── utils/
│   ├── replay_buffer.py        # Episode replay buffer
│   ├── metrics.py              # Metrics collection
│   └── visualization.py        # Plotting functions
├── train.py                    # Training script
├── evaluate.py                 # Evaluation script
├── requirements.txt
└── README.md
```

## Key Components

### 1. Environment (Section IV.A)

- **State Space**: Hybrid observation
  - Occupancy grid (12x12) with collision times
  - Vehicle state (x, y, vx, vy, δ_heading)
- **Action Space**: {Left, Right, Lane-keeping}
- **Reward Function** (Equations 5-8):
  - R_v: Speed reward (α=0.8)
  - R_lc: Lane change penalty (β=-0.5)
  - R_cor: Coordination reward (σ=-0.5)

### 2. Neural Networks

- **Hybrid State Encoder**: 
  - CNN (2 conv layers) for occupancy grid
  - FC (2 layers) for vehicle state
  - Bi-LSTM for agent communication
- **Q-Network**: Shared across agents, outputs Q(s,a) for 3 actions
- **Mixing Network**: QMIX with hypernetworks for monotonic mixing
- **Fairness Network**: Estimates contribution distributions

### 3. Training (Table I)

- Optimizer: RMSprop (lr=0.001)
- Buffer: 5000 episodes
- Batch size: 32 episodes
- Epsilon: 1.0 → 0.05 over 50k steps
- Discount: γ=0.99
- Fairness weight: λ=0.1

### 4. Algorithms

**Fairness Measurement (Algorithm 1)**:
```
L_c = JS(C_1 || C_2)
where JS(P||Q) = 0.5*KL(P||M) + 0.5*KL(Q||M), M=(P+Q)/2
```

**Stable Q-Estimation (Algorithm 2)**:
```
Q_soft(s) = Σ_a [softmax(Q(s,a)/τ) * Q(s,a)]
```

## Hyperparameters

All hyperparameters from Table I of the paper are in `configs/hyperparameters.yaml`:

- Environment: 4 lanes, dense traffic (50 vehicles)
- Network sizes: CNN(32,64), FC(32,16), LSTM(128), Q-net(128,64)
- Training: 10k episodes, batch=32, buffer=5000
- Exploration: ε from 1.0 to 0.05 over 50k steps
- Rewards: α=0.8, β=-0.5, σ=-0.5

## Evaluation Metrics

The system tracks (Section VI):

1. **Cooperative Rate**: % time vehicles stay in formation
2. **Average Speed**: Mean velocity during episodes
3. **Collision Rate**: % episodes with collisions
4. **Lane Change Frequency**: Average lane changes per episode
5. **Episode Return**: Cumulative reward
6. **Fairness Score**: JS divergence between agents

## Paper Equations Implemented

- **Eq 1**: IGM principle (argmax decomposition)
- **Eq 3**: TD loss for Q_tot
- **Eq 5-8**: Reward function components
- **Eq 9-10**: KL and JS divergence for fairness
- **Eq 12**: Softmax Q-estimation
- **Eq 15-19**: Bézier curve and polynomial planning
- **Eq 20**: Vehicle kinematics

## Differences from Paper

1. **Environment**: Uses highway-env instead of custom simulator
2. **Planning Integration**: High-level RL decisions, planning provides trajectories
3. **Simplifications**: Some constraints in Bézier QP simplified for stability

## Baselines

To compare with baselines:

```python
# In configs/hyperparameters.yaml, modify:
networks:
  encoder:
    bilstm:
      hidden_size: 0  # Disable Bi-LSTM for VDN baseline
  
training:
  lambda_fairness: 0.0  # Disable fairness for QMIX baseline
```

## Citation

If you use this code, please cite the original paper:

```bibtex
@article{chen2023multi,
  title={Multi-Agent Reinforcement Learning-Based Decision Making for Twin-Vehicles Cooperative Driving in Stochastic Dynamic Highway Environments},
  author={Chen, Siyuan and Wang, Meiling and Song, Wenjie and Yang, Yi and Fu, Mengyin},
  journal={IEEE Transactions on Vehicular Technology},
  volume={72},
  number={10},
  year={2023}
}
```

## License

This implementation is for research purposes. Please refer to the original paper for algorithm details.

## Troubleshooting

### CVXOPT Installation Issues

If cvxopt fails to install:
```bash
# The system will automatically use polynomial fallback
# Or install manually:
conda install -c conda-forge cvxopt
```

### GPU Memory Issues

Reduce batch size in config:
```yaml
training:
  batch_size: 16  # Reduce from 32
```

### Slow Training

Enable GPU if available, or reduce:
- Environment complexity (fewer vehicles)
- Buffer size
- Network sizes

## Contact

For questions about the implementation, please refer to the paper or open an issue.
