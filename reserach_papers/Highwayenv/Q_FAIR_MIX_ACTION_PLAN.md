# Q-FAIR-MIX Complete Implementation Action Plan

## Paper Reference
**Title:** Multi-Agent Reinforcement Learning-Based Decision Making for Twin-Vehicles Cooperative Driving in Stochastic Dynamic Highway Environments  
**Authors:** Siyuan Chen, Meiling Wang, Wenjie Song, Yi Yang, Mengyin Fu  
**Published:** IEEE Transactions on Vehicular Technology, Vol. 72, No. 10, October 2023

---

## Implementation Checklist

### Phase 1: Project Setup & Dependencies
- [ ] Create Q-FAIR-MIX project directory structure
- [ ] Install highway-env library
- [ ] Install PyTorch for neural networks
- [ ] Install cvxopt for Bézier curve optimization
- [ ] Install numpy, matplotlib, tensorboard
- [ ] Create requirements.txt with all dependencies
- [ ] Setup logging and experiment tracking

### Phase 2: Multi-Agent Highway Environment
- [ ] Wrapper for highway-env with 2 controlled agents
- [ ] Configure 4-lane highway with dense traffic
- [ ] Implement occupancy grid observation (2D matrix with collision times)
- [ ] Implement vehicle state vector (x, y, vx, vy, δ_heading)
- [ ] Implement hybrid observation space (grid + state)
- [ ] Define action space: {0: Left, 1: Right, 2: Lane-keeping}
- [ ] Implement reward function components:
  - [ ] R_v: Speed reward (α=0.8)
  - [ ] R_lc: Lane change penalty (β=-0.5)
  - [ ] R_cor: Coordination reward (σ=-0.5)
- [ ] Test environment wrapper with random actions

### Phase 3: Neural Network Architectures

#### 3.1 Hybrid State Encoder
- [ ] CNN branch for occupancy grid (2 conv layers)
- [ ] FC branch for vehicle state (2 layers: 32, 16 units)
- [ ] Feature concatenation layer
- [ ] Bi-LSTM communication layer for both agents
- [ ] Test encoder with sample observations

#### 3.2 Agent Q-Network
- [ ] Input: Bi-LSTM output
- [ ] Hidden layers: 128, 64 units
- [ ] Output: Q-values for 3 actions
- [ ] Shared parameters for both agents
- [ ] Test Q-network forward pass

#### 3.3 Mixing Network (QMIX-based)
- [ ] Hypernetwork for weight generation
- [ ] Monotonic mixing function f(Q1, Q2) → Q_tot
- [ ] Non-negative weight constraints
- [ ] Bias generation network
- [ ] Test mixing network with sample Q-values

#### 3.4 Fairness Network
- [ ] 2-layer MLP for contribution estimation
- [ ] Output: Contribution distribution q_i for each agent
- [ ] Test fairness network forward pass

### Phase 4: Core Algorithms

#### 4.1 Q-FAIR-MIX Training
- [ ] Implement IGM principle verification
- [ ] TD loss calculation (Equation 3 from paper)
- [ ] Target network for stability
- [ ] Soft update mechanism

#### 4.2 Fairness Measurement (Algorithm 1)
- [ ] Implement JS Divergence calculation (Equation 10)
- [ ] KL divergence helper function
- [ ] Fairness loss L_c computation
- [ ] Combined loss: L_total = L_TD + λ * L_c
- [ ] Test fairness measurement with dummy data

#### 4.3 Stable Q-Estimation (Algorithm 2)
- [ ] Softmax Q-estimation (Equation 12)
- [ ] Replace max operator in target calculation
- [ ] Temperature parameter τ for softmax
- [ ] Overestimation bias reduction validation

### Phase 5: Motion Planning Module

#### 5.1 Bézier Curve Planning (Lane Keeping)
- [ ] Cubic Bézier curve formulation (Equation 15-18)
- [ ] QP problem setup with cvxopt
- [ ] Safety constraints (free space)
- [ ] State constraints (initial/goal position)
- [ ] Dynamical constraints (velocity/acceleration)
- [ ] Solve QP for control points
- [ ] Test Bézier planning with sample scenarios

#### 5.2 Quartic Polynomial Fallback
- [ ] Implement Equation 19 for fallback
- [ ] Trigger condition when QP fails
- [ ] Test polynomial fallback

#### 5.3 Kinematic Lane Change Model
- [ ] Implement Equation 20 (rear axle model)
- [ ] Proportional controller for lateral velocity
- [ ] Yaw angular velocity controller
- [ ] Smooth lane transition logic
- [ ] Test lane change execution

### Phase 6: Training Infrastructure

#### 6.1 Replay Buffer
- [ ] Episode-based storage
- [ ] Store (s, a, r, s', done) transitions
- [ ] Sample batches of 32 episodes
- [ ] Buffer size: 5000 episodes
- [ ] Test buffer operations

#### 6.2 Training Loop
- [ ] Episode execution with epsilon-greedy exploration
- [ ] Epsilon annealing (50k steps)
- [ ] Batch sampling from buffer
- [ ] Loss computation (TD + Fairness)
- [ ] Gradient descent with RMSProp (lr=0.001)
- [ ] Target network soft update
- [ ] Tensorboard logging

#### 6.3 Hyperparameters (Table I from paper)
- [ ] Discount factor γ
- [ ] Learning rate: 0.001
- [ ] Optimizer: RMSProp
- [ ] Batch size: 32 episodes
- [ ] Buffer size: 5000 episodes
- [ ] Exploration annealing: 50k steps
- [ ] Fairness weight λ
- [ ] Softmax temperature τ

### Phase 7: Evaluation & Metrics

#### 7.1 Performance Metrics
- [ ] Cooperative Rate (% time in formation)
- [ ] Average speed
- [ ] Collision rate
- [ ] Lane change frequency
- [ ] Episode return
- [ ] Fairness score (JS divergence tracking)

#### 7.2 Visualization
- [ ] Episode replay visualization
- [ ] Training curves (loss, reward, metrics)
- [ ] Occupancy grid visualization
- [ ] Vehicle trajectory plotting
- [ ] Cooperative behavior analysis

#### 7.3 Comparison Baselines
- [ ] VDN implementation
- [ ] Standard QMIX (without fairness)
- [ ] Q-FAIR-MIX (full method)
- [ ] Comparative performance tables

### Phase 8: Documentation & Testing

#### 8.1 Code Documentation
- [ ] Docstrings for all classes/functions
- [ ] Equation references in comments
- [ ] Architecture diagram generation
- [ ] README with usage instructions

#### 8.2 Unit Tests
- [ ] Environment wrapper tests
- [ ] Network architecture tests
- [ ] Reward function tests
- [ ] Planning module tests
- [ ] Training loop tests

#### 8.3 Integration Tests
- [ ] End-to-end training test
- [ ] Evaluation script test
- [ ] Checkpoint save/load test

### Phase 9: Experiments (Paper Reproduction)

#### 9.1 Scenario Testing
- [ ] Heavy traffic scenario
- [ ] Loose traffic scenario
- [ ] Emergency scenarios
- [ ] Formation maintenance test
- [ ] Free overtaking test

#### 9.2 Ablation Studies
- [ ] Without fairness measurement
- [ ] Without stable Q-estimation
- [ ] With/without Bi-LSTM communication
- [ ] Different reward weights

---

## Implementation Notes

### Critical Equations to Implement
1. **Equation 1 (IGM):** argmax_u Q_tot(s,u) = (argmax_u1 Q1, ..., argmax_un Qn)
2. **Equation 3 (TD Loss):** L = (r + γ max_a' Q_tot(s', a') - Q_tot(s, a))²
3. **Equations 5-8 (Reward):** R = R_v + R_lc + R_cor
4. **Equation 9-10 (Fairness):** JS Divergence calculation
5. **Equation 12 (Softmax):** Stable Q-estimation
6. **Equations 15-19 (Planning):** Bézier and polynomial trajectories
7. **Equation 20 (Kinematics):** Lane change model

### Key Architecture Components (Figure 4)
- Hybrid State Encoder (CNN + FC)
- Bi-LSTM Communication Layer
- Individual Q-Networks (shared weights)
- Mixing Network (hypernetworks)
- Fairness Network
- Motion Planning Module

### Paper-Specific Implementation Details
- **No V2X communication** - agents rely only on local observations
- **Decentralized execution** - each agent acts independently
- **Centralized training** - can access global state during training
- **Equal agent status** - no leader-follower hierarchy
- **Formation flexibility** - balance between coordination and individual driving

---

## File Structure
```
q_fair_mix/
├── requirements.txt
├── README.md
├── configs/
│   └── hyperparameters.yaml
├── envs/
│   ├── __init__.py
│   ├── highway_multi_agent.py
│   └── observation_utils.py
├── networks/
│   ├── __init__.py
│   ├── encoder.py           # Hybrid State Encoder
│   ├── q_network.py         # Agent Q-Network
│   ├── mixing_network.py    # QMIX Mixing Network
│   └── fairness_network.py  # Fairness Contribution Network
├── algorithms/
│   ├── __init__.py
│   ├── q_fair_mix.py        # Main algorithm
│   ├── fairness.py          # Fairness measurement
│   └── stable_estimation.py # Softmax Q-estimation
├── planning/
│   ├── __init__.py
│   ├── bezier_planner.py    # Bézier curve planning
│   └── kinematic_model.py   # Lane change kinematics
├── utils/
│   ├── __init__.py
│   ├── replay_buffer.py
│   ├── metrics.py
│   └── visualization.py
├── train.py
├── evaluate.py
└── experiments/
    ├── run_ablation.py
    └── compare_baselines.py
```

---

## Success Criteria
- [ ] All unit tests pass
- [ ] Training converges (increasing returns)
- [ ] Cooperative rate > 80% in formation scenarios
- [ ] Lower collision rate than baselines
- [ ] Fairness constraint reduces coordination time vs leader-follower
- [ ] Reproduces key results from paper Figures/Tables
