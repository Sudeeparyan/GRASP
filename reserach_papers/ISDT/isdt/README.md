# ISDT: Intention-aware Stackelberg Decision Transformer

A complete PyTorch implementation of the paper:

> **Intention-aware Stackelberg Decision Transformer: A MARL Framework for Continuous CAV Control**  
> Xiaofeng Zhao, Jiaping Zhen, and Dengfeng Sun  
> School of Aeronautics and Astronautics, Purdue University  
> 2025

## Overview

ISDT is a multi-agent reinforcement learning framework designed for coordinating Connected Autonomous Vehicles (CAVs) in V2I (Vehicle-to-Infrastructure) enabled highway merging scenarios. The key innovations include:

1. **Role-Based Action Decomposition**: Actions are decomposed into a discrete "role" component and a continuous "latent control" component, enabling structured coordination.

2. **Intention-Aware Conditioning**: Agents make decisions in a sequential Stackelberg order, where followers observe and condition on leaders' intentions.

3. **Transformer-Based Architecture**: Uses Inner Transformer Blocks (ITB) for state encoding and Outer Transformer Blocks (OTB) for autoregressive decision generation.

## Architecture

```
                    ┌─────────────────────────────────────────────┐
                    │            ISDT Model Architecture          │
                    └─────────────────────────────────────────────┘
                                         │
         ┌───────────────────────────────┼───────────────────────────────┐
         │                               │                               │
         ▼                               ▼                               ▼
  ┌─────────────┐               ┌─────────────┐               ┌─────────────┐
  │    State    │               │   Actions   │               │  Intention  │
  │   Encoder   │               │   Encoder   │               │  Embedding  │
  │    (ITB)    │               │   Encoder   │               │             │
  └─────────────┘               └─────────────┘               └─────────────┘
         │                               │                               │
         └───────────────────────────────┼───────────────────────────────┘
                                         │
                                         ▼
                              ┌─────────────────────┐
                              │  Outer Transformer  │
                              │       Block (OTB)   │
                              │  (Masked Attention) │
                              └─────────────────────┘
                                         │
                      ┌──────────────────┼──────────────────┐
                      │                  │                  │
                      ▼                  ▼                  ▼
               ┌───────────┐      ┌───────────┐      ┌───────────┐
               │  Critic   │      │   Role    │      │  Latent   │
               │   Head    │      │   Head    │      │  Control  │
               │ (Eq. 11)  │      │ (Eq. 12)  │      │ (Eq. 13)  │
               └───────────┘      └───────────┘      └───────────┘
                      │                  │                  │
                      │                  │                  │
                      ▼                  ▼                  ▼
                    Value            Role π_r         Latent π_c
                                 (9 categories)    (Beta distribution)
                                         │                  │
                                         ▼                  ▼
                              ┌─────────────────────────────────┐
                              │         Action Mapping M        │
                              │  a_phys = M(role, c_steer,      │
                              │              c_accel)           │
                              └─────────────────────────────────┘
                                         │
                                         ▼
                              Physical Actions (steer, accel)
```

## Project Structure

```
isdt/
├── __init__.py           # Package initialization
├── config.py             # Configuration (Table 2 hyperparameters)
├── action_utils.py       # Role definitions & action mapping (Eq. 1-2)
├── models/
│   ├── __init__.py
│   ├── itb.py            # Inner Transformer Block (Eq. 6-8)
│   ├── otb.py            # Outer Transformer Block (Eq. 9-10)
│   ├── heads.py          # Policy & value heads (Eq. 11-13)
│   └── isdt_model.py     # Complete ISDT model
├── envs/
│   ├── __init__.py
│   ├── vehicle_models.py       # Kinematic bicycle, IDM, MOBIL
│   └── highway_merging_env.py  # HORM environment
├── storage.py            # Rollout buffers for PPO
├── ppo.py                # PPO training (Eq. 14-15)
├── agent.py              # Sequential Stackelberg inference
├── train.py              # Training script
├── evaluate.py           # Evaluation script
└── requirements.txt      # Dependencies
```

## Key Equations Implemented

### Action Decomposition (Section 3.2)
- **Equation 1**: Steering from role and latent: `δ = δ_min + r_lat · c_steer · (δ_max - δ_min)`
- **Equation 2**: Acceleration from role and latent: `a = a_min + r_long · c_accel · (a_max - a_min)`

### Transformer Blocks (Section 3.3)
- **Equations 6-8**: Inner Transformer Block (ITB) for state encoding
- **Equations 9-10**: Outer Transformer Block (OTB) with masked attention

### Policy Heads (Section 3.3)
- **Equation 11**: Critic head for value estimation
- **Equation 12**: Role head (Categorical distribution over 9 roles)
- **Equation 13**: Latent control head (Beta distribution)

### PPO Training (Section 3.4)
- **Equation 14**: Clipped policy loss with joint probability
- **Equation 15**: Value function loss with clipping

## Installation

```bash
# Clone the repository
cd isdt

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Training

```bash
# Basic training
python train.py

# With custom parameters
python train.py \
    --total-steps 4000000 \
    --num-envs 16 \
    --num-agents 5 \
    --merging-level 1 \
    --device cuda
```

### Evaluation

```bash
# Evaluate a trained model
python evaluate.py \
    --checkpoint checkpoints/isdt_final.pt \
    --num-episodes 100 \
    --merging-levels 1 2 3
```

### Quick Test

```python
import torch
from isdt import ISDTConfig, ISDTModel, ISDTAgent

# Create configuration
config = ISDTConfig(
    num_agents=5,
    embed_dim=128,
    num_roles=9,
    latent_dim=2
)

# Create model
model = ISDTModel(config)

# Create agent
agent = ISDTAgent(model, config, device=torch.device('cpu'))

# Test inference
batch_size = 1
num_agents = 5
obs_dim = 35  # 7 features × 5 (self + 4 neighbors)
global_state_dim = 700  # max_vehicles × 7

global_state = torch.randn(batch_size, global_state_dim)
observations = torch.randn(num_agents, obs_dim)

result = agent.act(global_state, observations)
print(f"Roles: {result.roles}")
print(f"Physical actions: {result.physical_actions}")
```

## Training Parameters (Table 2)

| Parameter | Value |
|-----------|-------|
| Actor LR | 5e-4 |
| Critic LR | 5e-4 |
| Total Steps | 4M |
| Rollout Steps | 512 |
| PPO Epochs | 10 |
| PPO Clip | 0.05 |
| Entropy Coef | 0.01 |
| Value Coef | 0.5 |
| Discount (γ) | 0.99 |
| GAE Lambda | 0.95 |
| Max Grad Norm | 0.5 |
| Hidden Size | 128 |
| Attention Heads | 4 |
| ITB Layers | 2 |
| OTB Layers | 2 |

## Role Definitions (Table 1)

| Role | Lateral | Longitudinal | Description |
|------|---------|--------------|-------------|
| 0 | -1 | -1 | Lane change left + Decelerate |
| 1 | -1 | 0 | Lane change left + Cruise |
| 2 | -1 | 1 | Lane change left + Accelerate |
| 3 | 0 | -1 | Lane keep + Decelerate |
| 4 | 0 | 0 | Lane keep + Cruise |
| 5 | 0 | 1 | Lane keep + Accelerate |
| 6 | 1 | -1 | Lane change right + Decelerate |
| 7 | 1 | 0 | Lane change right + Cruise |
| 8 | 1 | 1 | Lane change right + Accelerate |

## Environment

The Highway On-Ramp Merging (HORM) environment simulates:

- **Main Highway**: 3 lanes, 500m length
- **On-Ramp**: 100m merging zone
- **CAVs**: Controlled by ISDT (kinematic bicycle model)
- **HDVs**: Rule-based (IDM + MOBIL)
- **Traffic Levels**: 1 (low), 2 (medium), 3 (high)

### Reward Function (Section 4.1)
- **+** High velocity
- **-** Collisions (large penalty)
- **-** Time on ramp
- **-** Unsafe headway
- **-** Lane center deviation
- **+** Successful merge bonus

## Key Contributions Implemented

1. **Role-Based Action Decomposition** (Proposition 1): Demonstrated that decomposing actions into roles maintains representational completeness while enabling structured coordination.

2. **Intention-Aware Sequential Inference** (Proposition 2): Followers condition on leaders' complete intentions (states + actions), enabling cooperative merging strategies.

3. **Transformer-Based MARL**: ITB processes state information while OTB generates sequential decisions with causal masking.

4. **Hybrid PPO**: Joint optimization of discrete roles and continuous latent controls using combined probability ratios.

## Citation

If you use this implementation, please cite the original paper:

```bibtex
@article{zhao2025intention,
  title={Intention-aware Stackelberg Decision Transformer: A MARL Framework for Continuous CAV Control},
  author={Zhao, Xiaofeng and Zhen, Jiaping and Sun, Dengfeng},
  journal={arXiv preprint},
  year={2025}
}
```

## License

This implementation is for research purposes only.
