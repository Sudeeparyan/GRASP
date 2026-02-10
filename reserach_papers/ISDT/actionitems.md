This is a comprehensive, step-by-step action plan designed to guide an AI developer to implement the **Intention-aware Stackelberg Decision Transformer (ISDT)** paper from scratch in Python.

This plan breaks the paper down into modular software components, ensuring the specific mathematical formulations (Action Mapping, Stackelberg Logic, Modified PPO Loss) are implemented exactly as described.

---

# Implementation Progress Tracker

| Phase | Component | Status | File |
|-------|-----------|--------|------|
| 1 | Configuration | ✅ Completed | `isdt/config.py` |
| 1 | Environment Setup | ✅ Completed | `isdt/envs/highway_merging_env.py` |
| 2 | Action Mapping (M function) | ✅ Completed | `isdt/action_utils.py` |
| 2 | Role Definitions (Table 1) | ✅ Completed | `isdt/action_utils.py` |
| 3 | Inner Transformer Block (ITB) | ✅ Completed | `isdt/models/itb.py` |
| 3 | Outer Transformer Block (OTB) | ✅ Completed | `isdt/models/otb.py` |
| 3 | Policy & Value Heads | ✅ Completed | `isdt/models/heads.py` |
| 3 | Full ISDT Model | ✅ Completed | `isdt/models/isdt_model.py` |
| 4 | Sequential Inference Logic | ✅ Completed | `isdt/agent.py` |
| 5 | Rollout Buffer | ✅ Completed | `isdt/storage.py` |
| 5 | Hybrid PPO (Eq 14 & 15) | ✅ Completed | `isdt/ppo.py` |
| 6 | Training Loop | ✅ Completed | `isdt/train.py` |
| 6 | Evaluation & Visualization | ✅ Completed | `isdt/evaluate.py` |
| - | Vehicle Models (IDM, MOBIL, Bicycle) | ✅ Completed | `isdt/envs/vehicle_models.py` |
| - | Package & README | ✅ Completed | `isdt/__init__.py`, `isdt/README.md` |

**Legend:** ⬜ Not Started | 🔄 In Progress | ✅ Completed

**Overall Progress: 100% Complete (15/15 components implemented)**

---

## Implementation Summary

### Files Created:
1. **`isdt/config.py`** - All hyperparameters from Table 2
2. **`isdt/action_utils.py`** - Role enum (9 roles from Table 1), ActionMapper with M function (Equations 1-2)
3. **`isdt/models/__init__.py`** - Model package exports
4. **`isdt/models/itb.py`** - InnerTransformerBlock (Equations 6-8)
5. **`isdt/models/otb.py`** - OuterTransformerBlock with MMHSA (Equations 9-10)
6. **`isdt/models/heads.py`** - CriticHead (Eq 11), RoleHead (Eq 12), LatentControlHead (Eq 13)
7. **`isdt/models/isdt_model.py`** - Complete ISDT model integrating all components
8. **`isdt/storage.py`** - RolloutBuffer and MultiEnvRolloutBuffer with GAE
9. **`isdt/ppo.py`** - ISDT_PPO with hybrid discrete-continuous loss (Equations 14-15)
10. **`isdt/agent.py`** - ISDTAgent with sequential Stackelberg inference (Proposition 2)
11. **`isdt/envs/__init__.py`** - Environment package exports
12. **`isdt/envs/vehicle_models.py`** - KinematicBicycleModel, IDMController, MOBILController, HDVController
13. **`isdt/envs/highway_merging_env.py`** - HighwayMergingEnv (Gym-compatible HORM environment)
14. **`isdt/train.py`** - Full training script with parallel environments
15. **`isdt/evaluate.py`** - Comprehensive evaluation with metrics and plotting
16. **`isdt/__init__.py`** - Main package initialization
17. **`isdt/README.md`** - Documentation
18. **`isdt/requirements.txt`** - Dependencies

---

# Action Plan: Implementing ISDT for Continuous CAV Control

## Phase 1: Configuration & Environment Setup
**Goal:** Establish the simulation environment and define hyperparameters based on the paper's specifications.

1.  **Create `config.py`:**
    *   Implement a configuration class containing all hyperparameters from **Table 2** (Appendix A).
    *   Include: `actor_lr`, `critic_lr`, `batch_size`, `gamma`, `ppo_clip`, `entropy_coef`, `hidden_layer_dim`, `num_blocks`, etc.
    *   Define Action Space constants: `steer_max`, `acc_max`, `dec_min`.

2.  **Develop the Environment (`env.py`):**
    *   Since the paper uses a custom "High-fidelity HORM" simulation, create a Gym/Gymnasium compatible environment class `HighwayMergingEnv`.
    *   **Vehicle Models:**
        *   Implement **Kinematic Bicycle Model** for CAVs.
        *   Implement **IDM (Intelligent Driver Model)** and **MOBIL** for Human-Driven Vehicles (HDVs) (Section 4.1).
    *   **State Space:**
        *   Implement `get_global_state()`: Kinematics of all vehicles.
        *   Implement `get_local_observation(agent_id)`: Neighbors' kinematics.
    *   **Reward Function:** Implement the reward logic described in Section 4.1 (velocity, collision penalty, lane center deviation, headway).
    *   **Priority System:** Implement the random priority permutation logic $H = \{h^1, ..., h^n\}$ for the Stackelberg game.

---

## Phase 2: The Action Generation Framework (Core Novelty 1)
**Goal:** Implement the Role-based decomposition and the deterministic mapping function $M$.

3.  **Implement Action Mapping (`action_utils.py`):**
    *   Define the 9 Discrete Roles ($\mathcal{D}$) as per **Table 1**.
    *   Implement the **Mapping Function $M(d, c)$** (Equations 1 & 2):
        *   `map_steering(role, c_steer)`: Logic for Left/Straight/Right.
        *   `map_acceleration(role, c_accel)`: Logic for Decelerate/Idle/Accelerate.
    *   Implement the logic to map `Latent Space (0,1)` to actual physical bounds.

---

## Phase 3: The ISDT Model Architecture
**Goal:** Build the Neural Network consisting of the Inner and Outer Transformer Blocks.

4.  **Inner Transformer Block (ITB) (`model.py`):**
    *   Create `InnerTransformerBlock` class.
    *   **Inputs:** Global state embedding + Agent local observation embeddings.
    *   **Architecture:** Implement standard Transformer Encoder layers (Eq 6 & 7).
    *   **Output:** Produce `Y_ITB` (Global context + Agent-specific state embeddings).

5.  **Outer Transformer Block (OTB) (`model.py`):**
    *   Create `OuterTransformerBlock` class.
    *   **Inputs:** Global state $s^0$ + Sequence of *Predecessors'* latent intentions ($\mathbf{d}^{1:i-1}, \mathbf{c}^{1:i-1}$).
    *   **Masking:** Implement **Masked Multi-Head Self-Attention (MMHSA)** to enforce the autoregressive property (Agent $i$ can only see agents $1$ to $i-1$).
    *   **Output:** Decision context vectors for each agent.

6.  **Policy & Value Heads (`model.py`):**
    *   Create the composite `ISDT_Agent` class.
    *   Combine ITB and OTB outputs: $s_t^i = x_t^i + Y_t^{OTB}[i-1]$.
    *   **Critic Head (CH):** MLP projecting to Value $V(s)$.
    *   **Role Head (RH):** MLP projecting to logits for 9 roles (Categorical distribution).
    *   **Latent Control Head (LCH):** MLP projecting to Beta distribution parameters (alpha, beta) or Gaussian (mean, std) mapped to $(0,1)$ for `c_steer` and `c_accel`.

---

## Phase 4: Intention-Aware Execution Logic (Core Novelty 2)
**Goal:** Implement the sequential decision-making process where agents wait for leaders.

7.  **Implement Sequential Inference (`agent.py`):**
    *   Create an `act()` method that does *not* run in parallel for all agents initially.
    *   Loop through agents based on Priority $H$:
        1.  **Leader** acts based on state.
        2.  Sample Role $d$ and Latent $c$.
        3.  **Follower** takes Leader's $(d, c)$ as input into OTB.
        4.  Repeat until all agents have $(d, c)$.
    *   Compute final physical actions $a_{final} = M(d, c)$ for the environment step.

---

## Phase 5: PPO Training with Hybrid Loss
**Goal:** Implement the modified PPO loss function that handles mixed discrete/continuous spaces.

8.  **Buffer Implementation (`storage.py`):**
    *   Create a `RolloutBuffer`.
    *   **Crucial:** Store `obs`, `actions`, `log_probs`, `rewards`, `dones`, AND `latent_roles`, `latent_controls` (the $d$ and $c$ values).

9.  **Hybrid PPO Loss (`ppo.py`):**
    *   Implement `update()` function.
    *   **Probability Ratio ($r^i$):** Calculate joint probability of Role and Latent variables (product of Discrete prob and Continuous prob).
    *   **Entropy ($S$):** Sum of Discrete Entropy and Continuous Entropy.
    *   **Loss Calculation:** Implement Equation 14 (Clipped Surrogate Objective) using the joint probability and summed entropy.
    *   **Value Loss:** Implement Equation 15 (Clipped Value Loss).

---

## Phase 6: Main Training Loop & Evaluation
**Goal:** Orchestrate the training process.

10. **Training Loop (`train.py`):**
    *   Initialize Environment and ISDT Agent.
    *   Loop `training_steps` (4e6):
        *   Collect trajectories using the **Sequential Inference** logic.
        *   Calculate Advantages (GAE).
        *   Perform PPO update steps.
        *   Log returns, entropy, and losses.

11. **Evaluation & Visualization:**
    *   Implement a routine to save model checkpoints.
    *   Create a rendering script to visualize the highway merging (using Matplotlib or Gym's render).
    *   Compare performance metrics (Collision rate, Avg Velocity).

---

## Checklist for the AI
*   [ ] Did you implement the **Stackelberg Priority Permutation**?
*   [ ] Is the **OTB** properly masked so agent $i$ cannot see agent $i+1$?
*   [ ] Is the **Action Mapping $M$** deterministic and correct according to Eq 1 & 2?
*   [ ] Does the **PPO Loss** combine probabilities of discrete roles and continuous latents correctly?
*   [ ] Are the **Hyperparameters** exactly matching Table 2?