This action plan is designed to guide an AI developer to implement the **"Q-FAIR-MIX"** framework described in the paper. It breaks the implementation into modular phases, ensuring no theoretical components (like the Fairness Measurement or Softmax Q-estimation) are missed.

---

# Action Plan: Implementing Q-FAIR-MIX for Cooperative Driving

## Phase 1: Environment Setup & Modification
**Goal:** Establish the multi-agent highway simulation environment.
1.  **Base Library:** Use the `highway-env` library ([GitHub: eleurent/highway-env](https://github.com/eleurent/highway-env)).
2.  **Multi-Agent Configuration:** 
    *   Modify the `highway-v0` environment to support **two** controlled agents (twin-vehicles).
    *   Set the environment to a "dense traffic" scenario with four lanes.
    *   **Observation Space:** Implement the "Hybrid State."
        *   **Occupancy Grid:** A 2D matrix representing the collision time/presence of surrounding vehicles (to be processed by a CNN).
        *   **Vehicle State Vector:** $(x, y, v_x, v_y, \delta_{heading})$ for the cooperative vehicles (to be processed by an FC layer).
3.  **Action Space:** Define the discrete action set: `{0: Left, 1: Right, 2: Lane-keeping}`.

## Phase 2: Perception & Encoder Architecture
**Goal:** Build the "Hybrid State" encoder shown in Fig 4.
1.  **CNN Branch:** Create a 2-layer Convolutional Neural Network to extract features from the Occupancy Grid.
2.  **FC Branch:** Create a 2-layer Fully Connected network (32 and 16 units) for the host vehicle's state vector.
3.  **Fusion Layer:** Concatenate the CNN and FC outputs to form the **"Hybrid State."**
4.  **Communication Layer:** Implement a **Bi-LSTM** (Bidirectional LSTM) that takes the hybrid states of both agents. This replaces the need for a "Global State" in the Mixing Network.

## Phase 3: The Q-FAIR-MIX Algorithm (The Brain)
**Goal:** Implement the MARL architecture based on QMIX.
1.  **Agent Network (Q-net):** A deep Q-network that takes the Bi-LSTM output and produces individual $Q_i(s, a)$. Both agents share the same Q-net parameters.
2.  **Mixing Network:**
    *   Implement a monotonic mixing function $f(Q_1, Q_2)$ that produces $Q_{tot}$.
    *   Ensure the weights of the mixing network are produced by hypernetworks taking the Bi-LSTM output as input.
3.  **Reward Function Implementation (Eq 5-8):**
    *   $R_v$: Reward for speed (target vs. actual).
    *   $R_{lc}$: Penalty for lane changes (scaled by speed).
    *   $R_{cor}$: Coordination penalty (Standard deviation of lanes + normalized gap distance).
    *   **Weights:** Use $\alpha=0.8, \beta=-0.5, \sigma=-0.5$.

## Phase 4: Fairness & Stability Modules (Crucial Innovations)
**Goal:** Implement Algorithm 1 and Algorithm 2 from the paper.
1.  **Fairness Measurement (Algorithm 1):**
    *   Create a "Fairness-net" (2 hidden layers) to estimate the contribution distribution ($q_i$) of each agent.
    *   Implement **JS Divergence** (Eq 10) to calculate the difference between the agents' contribution distributions.
    *   Add this JS Divergence as a secondary loss objective ($\mathcal{L}_c$).
2.  **Stable Q-Estimation (Algorithm 2 / Softmax):**
    *   Replace the standard `max` operator in the target Q-value calculation with the **Softmax operator** (Eq 12).
    *   This mitigates overestimation bias in the joint Q-values.

## Phase 5: Low-Level Motion Planning
**Goal:** Bridge the high-level decisions (Lane Change/Keep) to smooth vehicle movement.
1.  **Lane Keeping (Bézier Curves):**
    *   Use the `cvxopt` library to solve the Quadratic Programming (QP) problem for a cubic Bézier curve (Eq 15-18).
    *   **Constraints:** Include Safety (free space), State (initial/goal pos), and Dynamical (velocity/acceleration) constraints.
    *   **Fallback:** If the QP solver fails, implement the **Quartic Polynomial** fallback (Eq 19).
2.  **Lane Change Model (Kinematic):**
    *   Implement the kinematics model (Eq 20) with the rear axle as the origin.
    *   Use a Proportional Controller to calculate lateral velocity and yaw angular velocity for smooth lane transitions.

## Phase 6: Training & Execution Pipeline
**Goal:** Define the learning loop.
1.  **Replay Buffer:** Store transitions $(s, a, r, s', d)$ for episodes.
2.  **Loss Function:** 
    *   Total Loss = TD Error Loss (Eq 3) + $\lambda$ * Fairness Loss ($\mathcal{L}_c$).
3.  **Training Hyperparameters (Table I):**
    *   Buffer: 5000 episodes.
    *   Batch Size: 32 episodes.
    *   Optimizer: RMSProp with Learning Rate 0.001.
    *   Exploration: Anneal noise over 50k steps.
4.  **Evaluation:** Monitor "Cooperative Rate" (percentage of time vehicles stay in the same lane/formation) and Average Speed.

---

### Implementation References for the AI:
*   **For QMIX Baseline:** Refer to the `Pymarl` framework or a clean PyTorch implementation of QMIX.
*   **For Environment:** Directly use `import highway_env` and configure `env.config["controlled_vehicles"] = 2`.
*   **For Optimization:** Use `import cvxopt` for the Bézier curve solving in Phase 5.