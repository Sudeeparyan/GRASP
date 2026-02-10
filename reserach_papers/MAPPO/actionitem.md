Here is a comprehensive, step-by-step action plan to implement the research paper **"Multi-Agent Deep Reinforcement Learning for Longitudinal Control of CAVs in Mixed Traffic Environments with Unreliable Communication"** in Python.

You can provide this plan directly to an AI coder along with the Markdown content of the paper.

---

# ✅ IMPLEMENTATION COMPLETE

**All phases have been implemented!** See the `implementation/` folder for the complete codebase.

**Quick Start:**
```bash
cd implementation
pip install -r requirements.txt
python main.py --mode full_experiment
```

For detailed implementation status, see: `implementation/IMPLEMENTATION_STATUS.md`

---

# Action Plan: Implementation of Distribution-Based MAPPO for CAV Longitudinal Control

**Objective:** Replicate the simulation environment (SUMO), the specific packet-loss mechanism, the custom Reward function, and the Distribution-based MAPPO algorithm as described in the provided research paper.

**Tech Stack:** Python 3.8+, PyTorch (for RL), SUMO (Simulation of Urban MObility), Traci (SUMO Python interface), Gymnasium (for environment wrapping), Matplotlib (for plotting).

---

## Phase 1: Environment Setup (SUMO & Traffic Generation)

**Goal:** Create the mixed traffic scenario described in **Section 4.1**.

1.  **Install Dependencies:**
    *   Ensure SUMO is installed on the system.
    *   Install Python packages: `sumolib`, `traci`, `gymnasium`, `torch`, `numpy`, `matplotlib`, `pandas`.
2.  **Define SUMO Network (`corridor.net.xml`):**
    *   Create a single-lane, intersection-free, infinitely long straight road (or a very long loop to simulate "infinitely long").
    *   *Constraint:* No lateral movement (lane changing disabled).
3.  **Define Traffic Route (`platoon.rou.xml`):**
    *   **Vehicle Types:**
        *   `type="HDV"`: Uses Krauss car-following model (`sigma=0.7` as per Section 4.1).
        *   `type="CAV"`: Controlled by external API (color yellow).
    *   **Platoon Configuration:**
        *   Total 6 vehicles.
        *   Leader: 1 HDV (Red).
        *   Followers: 5 CAVs (Yellow).
        *   Initial State: Velocity = 10 m/s, Gap = 20m.
        *   Constraints: Max velocity = 30 m/s, Acceleration range = $[-3, 3] m/s^2$.

## Phase 2: Custom Gymnasium Environment Wrapper

**Goal:** Build the Python interface that connects the RL agent to SUMO and handles the specific logic for "Unreliable Communication" (**Section 3.1**).

1.  **Create Class `CAVPlatoonEnv(gym.Env)`:**
    *   **`__init__`**: Initialize `traci` connection. Define Observation Space and Action Space.
    *   **State Representation (Eq 1):** `[v_1, x_1, v_2, x_2, ..., v_n, x_n]` (Velocity and Position of all CAVs).
2.  **Implement Packet Loss Logic (Crucial - Section 3.1):**
    *   Create a buffer variable to store the `last_valid_state` for every vehicle.
    *   Define a parameter `packet_loss_rate` (0.1, 0.3, 0.5).
    *   In the `step()` function:
        *   Generate a random number. If `random < packet_loss_rate`:
            *   The observation returned to the agent must be `last_valid_state`.
        *   Else:
            *   Update `last_valid_state` with current SUMO data and return current data.
3.  **Implement Reward Function (Eq 6):**
    *   Calculate $d_i^t$ (distance to preceding vehicle).
    *   Define weights $w_1, w_2$ (need to infer reasonable defaults or check Section 4 if specified, usually $w_1=1, w_2=1$ or similar).
    *   Implement penalty for deviation from $d_{desired}$ and penalty for safety violation ($d < d_{safe}$).
4.  **Action Application:**
    *   Receive action $a_t$ from Agent.
    *   Apply speed change to SUMO vehicles using `traci.vehicle.setSpeed` or `setAcceleration`.

## Phase 3: The MAPPO & Distribution-Based Mapping (The "Brain")

**Goal:** Implement the specific neural network architecture described in **Section 3.2.1 and 3.3**.

1.  **Feature Extraction:**
    *   Create a Neural Network (MLP) to process the state inputs.
2.  **Actor Network (Distribution-Based):**
    *   **Input:** Local observation (or Global state if fully centralized training).
    *   **Output:** Two heads — Mean ($\mu$) and Standard Deviation ($\sigma$).
    *   **Action Sampling (Eq 3):** Sample $a \sim \mathcal{N}(\mu, \sigma^2)$.
    *   **Mapping Mechanism (Eq 4):** Apply `tanh` and scale by `mapping_factor` (max acceleration 3).
    *   *Note:* The paper emphasizes this "Distribution-based" approach over deterministic values.
3.  **Critic Network:**
    *   **Input:** Global State (Concatenation of all agent observations/actions for MAPPO).
    *   **Output:** Value $V(s)$.
4.  **MAPPO Algorithm Logic:**
    *   **Centralized Training:** The Critic sees everything to calculate the Loss (Eq 7).
    *   **Decentralized Execution:** The Actor only uses its own observation during inference (Section 3.2.2).
    *   Implement PPO Clipped Objective (Eq 5).

## Phase 4: Training Loop

**Goal:** Train the agents.

1.  **Hyperparameters:**
    *   Timesteps: 60 seconds per episode (0.1s step size = 600 steps).
    *   Episodes: Sufficient to reach convergence (approx 200-300 based on Figure 5).
    *   Packet Loss Rate: Train initially at 10% (Section 4.2).
2.  **The Loop:**
    *   Reset Environment.
    *   Loop for `max_steps`:
        *   Get actions from Actor networks (with exploration noise).
        *   Step environment (simulate packet loss).
        *   Store tuple `(state, action, reward, next_state, done)` in Replay Buffer.
        *   Update Global State for Critic.
    *   **PPO Update:**
        *   Calculate Advantages (GAE).
        *   Update Actor and Critic networks using the PPO loss equations.

## Phase 5: Baseline Implementation (For Comparison)

**Goal:** Implement the baselines defined in **Section 4.2** to validate results.

1.  **Distribution-based PPO:**
    *   Same as MAPPO Actor, but train the Critic using only *local* observations (Standard Independent PPO).
2.  **Value-based PPO:**
    *   Modify Actor to output a deterministic scalar value directly, rather than a distribution ($\mu, \sigma$).
    *   Remove the sampling step.

## Phase 6: Evaluation & Visualization

**Goal:** Generate the graphs found in the paper (Figures 2, 3, 4, 5).

1.  **Experiment Scenarios:**
    *   Run trained models with Packet Loss Rates: 10%, 30%, 50%.
2.  **Metrics Calculation:**
    *   **Velocity & Acceleration:** Record per step.
    *   **Spacing:** Calculate distance between vehicles per step.
    *   **RCI (Relative Congestion Index):** Implement formula based on Reference [28] (or standard traffic engineering definition involving Velocity vs Free-flow Velocity).
3.  **Plotting:**
    *   **Figure 2:** Velocity vs Time (compare MAPPO, Dist-PPO, Value-PPO).
    *   **Figure 3:** Acceleration vs Time.
    *   **Figure 4:** Spacing vs Time.
    *   **Figure 5:** Reward Convergence Curve.
    *   **Table 2:** Print the RCI table for the 3 algorithms across 3 packet loss rates.

---

### Prompt for the AI Developer

*Copy and paste the following prompt to the AI along with the action plan above:*

> "I need you to implement the research paper provided in the attached Markdown file. Follow the **Action Plan** provided above strictly.
>
> **Crucial Implementation Details:**
> 1.  **Packet Loss:** Do not just add noise. You must implement the 'Sample and Hold' logic described in Section 3.1: if a packet is lost, the agent sees the *last successfully received* state vector.
> 2.  **Action Mapping:** Implement the `tanh` scaling mechanism described in Equation 4.
> 3.  **Simulator:** Use `sumo` and `traci`. If you cannot run SUMO in your current environment, please write the complete code for the Environment class assuming `traci` is installed, and mock the simulation step for testing purposes.
> 4.  **Algorithm:** Use PyTorch for the MAPPO implementation.
>
> Please generate the code in a modular fashion:
> 1. `env.py`: The SUMO environment wrapper.
> 2. `networks.py`: The Actor/Critic PyTorch models.
> 3. `agents.py`: The MAPPO and Baseline agent classes.
> 4. `main.py`: The training and evaluation loops."