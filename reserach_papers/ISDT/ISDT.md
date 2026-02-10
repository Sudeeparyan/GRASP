# Intention-aware Stackelberg Decision Transformer: A MARL Framework for Continuous CAV Control

**ResearchGate**

See discussions, stats, and author profiles for this publication at: [https://www.researchgate.net/publication/395450406](https://www.researchgate.net/publication/395450406)

**Preprint · September 2025**
DOI: 10.13140/RG.2.2.18829.40167

**CITATIONS**
0

**READS**
41

**3 authors, including:**

**Xiaofeng Zhao**
Purdue University West Lafayette
4 PUBLICATIONS 6 CITATIONS

---

*All content following this page was uploaded by Xiaofeng Zhao on 12 September 2025.*
*The user has requested enhancement of the downloaded file.*

---

# Intention-aware Stackelberg Decision Transformer: A MARL Framework for Continuous CAV Control

**Xiaofeng Zhao$^a$, Jiaping Zhen$^a$ and Dengfeng Sun$^a$**

$^a$*School of Aeronautics and Astronautics, Purdue University, West Lafayette, IN 47906 USA*

## ARTICLE INFO

**Keywords:**
Multi-agent reinforcement learning
Connected autonomous vehicles
Decision transformer
Vehicle-to-Infrastructure

## ABSTRACT

Effective coordination of Connected and Autonomous Vehicles (CAVs) in complex mixed-traffic scenarios remains a significant challenge, particularly for policies that must operate in continuous action spaces. Existing multi-agent reinforcement learning (MARL) frameworks, enabled by Vehicle-to-Infrastructure (V2I) communication, often simplify this problem by using discrete actions or relying on coordination mechanisms that are ill-suited for mixed-motive tasks. To address these limitations, this paper introduces the Intention-aware Stackelberg Decision Transformer (ISDT), an autoregressive MARL framework that models multi-agent coordination as a Stackelberg game. ISDT improves learning efficiency by decomposing the complex policy learning task into two tractable sub-problems: the classification of discrete roles and the regression of a continuous latent control variable. Furthermore, it improves coordination by having agents sequentially condition their policies on the latent intentions of their predecessors, a signaling mechanism we formally prove to be information-theoretically superior to observing final executed actions. We demonstrate through extensive experiments in a high-fidelity highway merging environment that ISDT achieves state-of-the-art performance and sample efficiency, significantly outperforming existing Transformer-based MARL baselines.

---

## 1. Introduction

Connected and Autonomous Vehicles (CAVs) hold immense promise for revolutionizing transportation by enhancing road safety, improving traffic efficiency, and reducing fuel consumption (Mohebifard and Hajbabaie, 2021; Yu et al., 2021; Zhou et al., 2023). However, realizing these benefits at a system level is not inherent to the vehicles alone; it hinges on a strategic investment in the integration between vehicles and intelligent infrastructure. This synergy is enabled by Vehicle-to-Infrastructure (V2I) communication, empowering coordination nodes like roadside units (RSUs) with a complete and accurate view of the local traffic environment. The RSUs collect global state data from all participating vehicles, effectively creating a dynamic system model that it uses to compute and disseminate globally optimized maneuver instructions (Chou et al., 2009; Ying and Feng, 2024). This process allows the system to preemptively resolve conflicts and smooth traffic flow far more effectively than individual vehicles operating on limited sensor data. Recent investigations validate this centralized control strategy, confirming its capacity to substantially increase traffic throughput and guarantee safety, thereby providing a compelling justification for its implementation in real-world intelligent transportation systems (Martin-Gasulla and Elefteriadou, 2021; Qian et al., 2021; Sun et al., 2020).

Multi-Agent Reinforcement Learning (MARL) has emerged as a powerful paradigm for developing the next generation of traffic control algorithms (Govinda et al., 2025). The V2I infrastructure provides a natural foundation for a centralized training and centralized execution (CTCE) MARL framework, which offers the potential for real-time system-level optimization by allowing a single agent to learn and dictate policies based on complete observability and control (Luo et al., 2023; Rios-Torres and Malikopoulos, 2017; Zhou et al., 2024). Despite the promise of this CTCE MARL approach, a notable limitation of many current methods is their reliance on meta-discrete actions—high-level decisions like 'accelerate' or 'change lane'—while delegating actual vehicle control to low-level controllers (Chen et al., 2023; Xu et al., 2022). This hierarchical abstraction simplifies the learning problem but fails to capture the nuance required for smooth and precise vehicle control, often leading to suboptimal or jerky maneuvers. The true control of a vehicle is inherently continuous, and developing MARL policies that can directly manage these continuous action spaces remains a critical and underexplored challenge. This highlights a significant gap between current research and the practical deployment of algorithms capable of fully leveraging the potential of V2I infrastructure (Haklidir and Temeltaş, 2022; Siboo et al., 2023; Wang and Althoff, 2024). This paper aims to address this gap by proposing a novel CTCE MARL framework capable of direct and continuous control for complex multi-agent coordination tasks.

As previous works tackle the complexities of continuous control, the exponential growth of the joint-action space in MARL becomes the primary obstacle (Fujimoto et al., 2018; Lowe et al., 2017). To manage this combinatorial explosion, a promising research direction has been the application of autoregressive sequence models, particularly the Transformer architecture, which frames multi-agent decision-making as a conditional sequence generation problem (Chen et al., 2021; Hu et al., 2021; Wen et al., 2022). A prominent example is the Multi-Agent Transformer (MAT), which incorporates this powerful architecture and employs the advantage decomposition theorem to solve fully cooperative tasks. However, its theoretical foundation only applies to purely cooperative scenarios, strictly limiting its ability to handle diverse tasks. In situations like mixed traffic, where agents may have conflicting objectives, defining a coherent joint advantage value becomes challenging. This limitation has motivated the exploration of alternative inductive biases. Frameworks such as Stackelberg Decision Transformer (STEER) impose a hierarchical structure by modeling the multi-agent interaction as a Stackelberg Game (SG) to address asynchronous coordination (Zhang et al., 2024). In this paradigm, a designated 'leader' first commits to an action, which constrains the followers' optimization to a much smaller conditional action space. This sequentialization breaks critical decision-making symmetries and reduces environmental uncertainty, thereby simplifying the followers' learning task and promoting more stable and coordinated policies. The sequential MARL with role assignment using transformer (SMART) framework further introduces a strong inductive bias through role-based task decomposition, where a multi-agent task is factorized into a set of archetypal roles. Each agent is assigned a role and subsequently optimizes its policy within a constrained role-specific action space (Lan et al., 2025). However, this framework presents several significant drawbacks. First, it incurs additional computational overhead by requiring a separate transformer for the role assignment process. Furthermore, the algorithm as presented is not directly applicable to continuous action spaces. A fundamental structural limitation also exists in its coordination mechanism. The action selection policy for an agent is conditioned on its own assigned role but does not receive the concurrent roles of its teammates as direct input. As a consequence, explicit coordination is restricted to the high-level stage of role assignment, rather than occurring at the action-selection level.

In this paper, we introduced the Intention-aware Stackelberg Decision Transformer (ISDT), a novel MARL framework for direct continuous control in complex multi-agent coordination tasks. The core of our approach lies in two synergistic principles: a role-based action decomposition and an intention-aware conditioning scheme. Ultimately, this structured interaction is designed to produce higher peak performance and more efficient coordination policies in complex environments. Our contributions are threefold:

1.  We introduce a role-based action generation framework that enhances learning efficiency by decomposing the policy learning task into two sub-problems: role classification and latent control regression. We provide a deterministic mapping from the latent variables to the final action space that guarantees full expressiveness.
2.  We propose an Intention-aware Stackelberg Decision Transformer (ISDT) architecture where agents sequentially condition their decisions on the latent intentions (role with latent control variables) of predecessors. We formally prove, via the Data Processing Inequality, that this is an information-theoretically superior signal for coordination compared to observing final executed actions.
3.  We demonstrate through extensive experiments that our proposed method achieves state-of-the-art performance and sample efficiency in a challenging high-fidelity MARL highway merging environment, significantly outperforming existing baselines.

## 2. Preliminary

### 2.1. Markov Games

Markov game (MG) provides a general framework for modeling multi-agent decision-making in stochastic environments. Formally, it is defined by the tuple $\Gamma \triangleq \langle \mathcal{I}, S, \{A^i\}_{i \in \mathcal{I}}, P, \{r^i\}_{i \in \mathcal{I}}, \gamma \rangle$, where $\mathcal{I}$ is the set of agents with $|\mathcal{I}| = n$, and $s \in S$ denotes the state. Without loss of generality, we identify $\mathcal{I}$ with $\{1, \dots, n\}$. Each agent $i$ selects an action $a^i \in A^i$, yielding a joint action $a = (a^1, \dots, a^n) \in A = \prod_{i=1}^n A^i$. The environment evolves according to the transition kernel $P : S \times A \to \Omega(S)$, where $\Omega(X)$ denotes the set of probability distributions over $X$. Each agent receives a reward $r^i : S \times A \to \mathbb{R}$, and $\gamma \in [0, 1)$ is the discount factor.

At each time step $t$, agent $i$ acts according to its policy $\pi^i : S \to \Omega(A^i)$. The environment transitions to $s_{t+1} \sim P(\cdot \mid s_t, a_t)$ after receiving the joint action $a_t$, and provides private rewards $r^i(s_t, a_t)$ to each agent. The joint policy is $\pi(s) = \prod_{i=1}^n \pi^i(s)$. Together, the joint policy and the transition kernel induce a marginal state distribution $\rho_\pi$. Each agent seeks to maximize its expected discounted return $R^i(\tau) = \sum_{t=0}^T \gamma^t r^i(s_t, a_t)$ along a trajectory $\tau$ of length $T$.
The Bellman equation for the action-value function of agent $i$ is:

$$Q_\pi^i(s, a') = \mathbb{E}_{s \sim \rho, a \sim \pi} \left[ \sum_{t=0}^\infty \gamma^t r^i(s_t, a_t) \biggm| s_0 = s \right]. \tag{1}$$

The corresponding value function is $V_\pi^i(s) = \sum_{a' \in A} \pi^i(a' \mid s) Q_\pi^i(s, a')$. In some settings, agents have access only to local observations $\{o^i\}_{i \in \mathcal{I}}$. When $r^1 = \dots = r^n$, the task is fully cooperative; otherwise, it is mixed.

### 2.2. Stackelberg Games

The Stackelberg game (SG) models hierarchical multi-agent interactions where certain agents (leaders) commit to actions before others (followers), who then respond optimally (Von Stackelberg, 2010). Leaders act under the assumption that followers always respond optimally to their actions. For illustration, consider a two-agent case with policies $\pi = (\pi^1, \pi^2)$. The interaction can be formulated as a bi-level optimization problem:

$$
\begin{aligned}
\max_{\pi^1 \in \Pi^1} \left\{ \mathcal{J}^1(\pi^1, \pi^2) \biggm| \pi^2 \in \arg \max_{\pi'^2 \in \Pi^2} \mathcal{J}^2(\pi^1, \pi'^2) \right\}, \\
\max_{\pi^2 \in \Pi^2} \mathcal{J}^2(\pi^1, \pi^2),
\end{aligned} \tag{2}
$$

where $\Pi^i$ is the policy space of agent $i$ and $\mathcal{J}^i(\pi^1, \pi^2) = \mathbb{E}_{s \sim \rho, a \sim \pi} [\sum_{t=0}^\infty \gamma^t r^i(s_t, a_t^1, a_t^2)]$ is the expected discounted return of agent $i$. The Stackelberg equilibrium (SE) corresponds to the optimal solution of this bi-level problem.

## 3. Methodology

### 3.1. Role-based Action Generation

To overcome the challenges of direct continuous control in multi-agent systems, we introduce a role-based action generation framework. Let the target action space, consisting of steering $a_{\text{steer}}$ and acceleration $a_{\text{accel}}$, be denoted by $\mathcal{A}_{\text{orig}}$, where $\mathcal{A}_{\text{orig}} = (-steer_{\text{max}}, steer_{\text{max}}) \times (dec_{\text{min}}, acc_{\text{max}})$, where $steer_{\text{max}} > 0$ and $dec_{\text{min}} < 0 < acc_{\text{max}}$. The framework's central principle is the decomposition of the action generation process into two stages: stochastic latent sampling followed by deterministic mapping, which simplifies the function approximation task for the policy network $\pi_\theta$. Specifically, the policy parameterizes two independent distributions to sample a discrete role $d$ from a finite set $\mathcal{D} = \{d_1, \dots, d_9\}$ and a latent control variable $c = (c_{\text{steer}}, c_{\text{accel}})$ from the normalized space $\mathcal{C} = (0, 1)^2$.

A fixed, deterministic mapping function, $M: \mathcal{D} \times \mathcal{C} \to \mathcal{A}_{\text{orig}}$, computes the final executable action $a_{\text{final}} = M(d, c)$. The set of all possible actions that can be generated by this framework is the final action space, $\mathcal{A}_{\text{final}}$, defined as the union of the images of the mapping function across all roles:

$$
\mathcal{A}_{\text{final}} \triangleq \bigcup_{d \in \mathcal{D}} \text{Image}(M(d, \mathcal{C}))
$$

**Table 1**
**Predefined Role Definitions and Action Space Partitions**

| Role ID | Description | Corresponding Action Subset ($\mathcal{A}_{d_j}$) |
| :--- | :--- | :--- |
| $d_1$ | Turn Left & Decelerate | $(-steer_{\text{max}}, 0) \times (dec_{\text{min}}, 0)$ |
| $d_2$ | Turn Left & Idle Thrust | $(-steer_{\text{max}}, 0) \times \{0\}$ |
| $d_3$ | Turn Left & Accelerate | $(-steer_{\text{max}}, 0) \times (0, acc_{\text{max}})$ |
| $d_4$ | Straight & Decelerate | $\{0\} \times (dec_{\text{min}}, 0)$ |
| $d_5$ | Straight & Idle Thrust | $\{0\} \times \{0\}$ |
| $d_6$ | Straight & Accelerate | $\{0\} \times (0, acc_{\text{max}})$ |
| $d_7$ | Turn Right & Decelerate | $(0, steer_{\text{max}}) \times (dec_{\text{min}}, 0)$ |
| $d_8$ | Turn Right & Idle Thrust | $(0, steer_{\text{max}}) \times \{0\}$ |
| $d_9$ | Turn Right & Accelerate | $(0, steer_{\text{max}}) \times (0, acc_{\text{max}})$ |

The mapping function $M$ is defined by its two components, $M_{\text{steer}}$ and $M_{\text{accel}}$, which interpret the latent control variable $c$ based on the chosen role $d_j$.

$$a_{\text{final}} = M(d_j, c) = (M_{\text{steer}}(d_j, c_{\text{steer}}), M_{\text{accel}}(d_j, c_{\text{accel}}))$$

The steering component is determined by the role's steering category (Left, Straight, or Right):

$$
a_{\text{steer}} = M_{\text{steer}}(d_j, c_{\text{steer}}) =
\begin{cases}
-c_{\text{steer}} \cdot steer_{\text{max}} & \text{if } j \in \{1, 2, 3\} \\
0 & \text{if } j \in \{4, 5, 6\} \\
c_{\text{steer}} \cdot steer_{\text{max}} & \text{if } j \in \{7, 8, 9\}
\end{cases}
\tag{1}
$$

The acceleration component is determined by the role's thrust category (Decelerate, Idle, or Accelerate):

$$
a_{\text{accel}} = M_{\text{accel}}(d_j, c_{\text{accel}}) =
\begin{cases}
c_{\text{accel}} \cdot dec_{\text{min}} & \text{if } j \in \{1, 4, 7\} \\
0 & \text{if } j \in \{2, 5, 8\} \\
c_{\text{accel}} \cdot acc_{\text{max}} & \text{if } j \in \{3, 6, 9\}
\end{cases}
\tag{2}
$$

The role set $D$ is designed to form a complete and disjoint partition of the action space, where each role $d_j$ corresponds to a unique behavioral primitive (formally defined in Table 1). This design ensures the framework maintains full expressiveness, as formalized below.

**Proposition 1.** *Given the mapping function $M$ defined above, where the image of the latent space for each role $d_j$, $\text{Image}(M(d_j, \mathcal{C}))$, is equal to the corresponding action subset $\mathcal{A}_{d_j}$, and the subsets $\{\mathcal{A}_{d_j}\}_{j=1}^9$ form a partition of $\mathcal{A}_{\text{orig}}$, then the constructed final action space is identical to the original action space, i.e., $\mathcal{A}_{\text{final}} = \mathcal{A}_{\text{orig}}$.*

*Proof.* The inclusion $\mathcal{A}_{\text{final}} \subseteq \mathcal{A}_{\text{orig}}$ holds trivially since $M : \mathcal{D} \times \mathcal{C} \to \mathcal{A}_{\text{orig}}$ by definition. It remains to prove $\mathcal{A}_{\text{orig}} \subseteq \mathcal{A}_{\text{final}}$. Let $(x, y) \in \mathcal{A}_{\text{orig}} = (-steer_{\text{max}}, steer_{\text{max}}) \times (dec_{\text{min}}, acc_{\text{max}})$. We select the role $d_j$ according to the signs of $x$ and $y$: if $x < 0$ then $d_j$ is chosen from $\{d_1, d_2, d_3\}$, if $x = 0$ then from $\{d_4, d_5, d_6\}$, and if $x > 0$ then from $\{d_7, d_8, d_9\}$. Analogously, if $y < 0$ the role is selected from the deceleration group, if $y = 0$ from the idle group, and if $y > 0$ from the acceleration group. This uniquely determines $d_j \in \mathcal{D}$.
Next, define the latent coordinates

$$
c_{\text{steer}} =
\begin{cases}
|x| / steer_{\text{max}}, & x \neq 0 \\
0, & x = 0
\end{cases}
\quad
c_{\text{accel}} =
\begin{cases}
y / acc_{\text{max}}, & y > 0, \\
0, & y = 0 \\
|y| / |dec_{\text{min}}|, & y < 0
\end{cases}
$$

which lies in $(0, 1)^2 = \mathcal{C}$. By construction of $M_{\text{steer}}$ and $M_{\text{accel}}$, we obtain $M(d_j, (c_{\text{steer}}, c_{\text{accel}})) = (x, y)$. Therefore every $(x, y) \in \mathcal{A}_{\text{orig}}$ belongs to the image of some role $d_j$, and hence $\mathcal{A}_{\text{orig}} \subseteq \mathcal{A}_{\text{final}}$. Together with the first inclusion, we conclude that $\mathcal{A}_{\text{final}} = \mathcal{A}_{\text{orig}}$.

The decomposition of the learning problem is designed to reduce the complexity of the function that the policy network must approximate. A direct generation policy must learn to parameterize a single, often multi-modal, distribution over the entire bipolar action space, a notoriously difficult function approximation task (Hausknecht and Stone, 2016). Our architecture circumvents this by factoring the problem into two distinct and more tractable sub-problems: (i) a classification task to select a discrete role, leveraging the high proficiency of neural networks for such functions, and (ii) a regression task over a smaller and unipolar latent space of magnitudes. The regression sub-problem is thereby rendered more well-conditioned, which provides a formal basis for the expected improvements in sample efficiency.

### 3.2. Intention-Aware Stackelberg Decision-Making Mechanism

Our framework builds upon the RL-based Stackelberg Decision Mechanism (SDM), which approach the coordination problem by allocating each agent $i$ to a priority level $h^i$ within a prioritized permutation of agents, $H = \{h^1, \dots, h^n\}$. Each agent assumes the role of a follower to higher-priority agents while simultaneously acting as a leader to lower-priority agents. This hierarchical decision-making process narrows the ideal action space for follower agents once the leaders have committed to their actions. This constraint reduces the risk of agents pursuing disparate optimal strategies, which can lead to game failure, and facilitates the natural identification of a Stackelberg Equilibrium (SE) point.

**(a)** A sequential decision-making mechanism that reacts to leaders' final actions increases the risk of collision due to insufficient reaction time.
**(b)** A sequential decision-making mechanism conditioned on leaders' roles with latent control variables enables the follower vehicle to accelerate proactively, thereby preventing a potential collision.

**Figure 1:** By detecting subtle cues that foreshadow a sharp maneuver in the subsequent time steps, the intention-aware mechanism enables the following vehicle to accelerate proactively. Such protective action preemptively reduces the risk of a collision.

Our framework extends this concept by redefining the information structure. Instead of observing the final executed actions of predecessors, our architecture allows each agent to observe their roles and latent control variables. Under this new information structure, the sub-game state for agent $i$ at time $t$, $s_t^i$, is no longer just a function of the environment state and prior actions, but of the prior roles and latent control variables. It is defined as $s_t^i = (s_t, \mathbf{d}_t^{1:i-1}, \mathbf{c}_t^{1:i-1})$, where $\mathbf{d}_t^{1:i-1} = (d_t^1, \dots, d_t^{i-1})$ is the predecessors' roles and $\mathbf{c}_t^{1:i-1} = (c_t^1, \dots, c_t^{i-1})$ is the predecessors' latent control variables. The design of our sequential coordination mechanism is formally justified by the information-theoretic principle that a leader's latent intentions are a more expressive and less ambiguous signal than its final executed actions. Consequently, our architecture requires each agent to condition its policy on the latent variables—the discrete roles and continuous control variables—sampled by its leaders, rather than on their final actions.

**Proposition 2.** *Consider a leader whose unobserved strategy is denoted by $S$. The leader's policy stochastically samples a discrete role $d$ and a latent control variable $c$. The final action is a deterministic function $a_{\text{final}} = M(d, c)$. If the mapping function $M$ is not injective, then the mutual information a follower can gain about the leader's strategy from observing its latent intention is strictly greater than from observing its final action. Formally:*

$$I(S; d, c) > I(S; a_{\text{final}}).$$

*Proof.* The information flow from the leader's strategy to its final executed action constitutes the Markov chain $S \to (d, c) \to a_{\text{final}}$. By the Data Processing Inequality (Cover and Thomas, 2006), it holds that $I(S; a_{\text{final}}) \leq I(S; d, c)$. Equality holds if and only if the mapping from $(d, c)$ to $a_{\text{final}}$ is information-lossless with respect to $S$. By design, the mapping function $M$ is non-injective, as multiple distinct latent variables $(d, c)$ map to the same final action $a_{\text{final}}$. Because this mapping is information-lossy, the condition for equality is violated, and the inequality must therefore be strict.

This proposition provides a formal guarantee that the latent variables $(d, c)$ are a more expressive and less ambiguous signal of a leader's strategic intent than the final action. A follower agent observing the full latent tuple can distinguish between a leader's high-confidence maneuver (e.g., $d$ = 'Straight & Decelerate', $c_{\text{steer}} = 0.01$) and a state of high conflict where a different maneuver is imminent (e.g., $d$ = 'Straight & Decelerate', $c_{\text{steer}} = 0.9$), a nuance that is completely lost when observing only the final action. The latent variable $c_{\text{steer}}$ thus provides a crucial predictive signal to other agents that is illustrated in Figure 1. This signal structure allows a follower agent to move beyond simple reactive behavior and engage in proactiv and anticipatory coordination. This form of anticipatory coordination is a direct result of the expressiveness of the latent variable signal.

Consequently, the policy and value functions are conditioned on the predecessors' roles and latent control variables as follows:

$$
Q_\pi^i(s, \mathbf{d}^{1:i-1}, \mathbf{c}^{1:i-1}, d^i, c^i) = \mathbb{E}_{s \sim \rho, (d, c) \sim \pi} \left[ \sum_{t=0}^\infty \gamma^t \cdot r^i(s_t, \mathbf{a}_{\text{final}, t}) \mid s_0 = s, (\mathbf{d}_0^{1:i}, \mathbf{c}_0^{1:i}) = (\mathbf{d}^{1:i}, \mathbf{c}^{1:i}) \right]
\tag{3}
$$

where the final joint action $\mathbf{a}_{\text{final}, t} = M(\mathbf{d}_t, \mathbf{c}_t)$.

$$
V_\pi^i(s, \mathbf{d}^{1:i-1}, \mathbf{c}^{1:i-1}) = \sum_{d^i \in \mathcal{D}^i} \int_{\mathcal{C}^i} \pi^i(d^i, c^i | s, \mathbf{d}^{1:i-1}, \mathbf{c}^{1:i-1}) Q_\pi^i(s, \mathbf{d}^{1:i-1}, \mathbf{c}^{1:i-1}, d^i, c^i) dc^i
\tag{4}
$$

$$
A_\pi^i(s, \mathbf{d}^{1:i-1}, \mathbf{c}^{1:i-1}, d^i, c^i) = Q_\pi^i(s, \mathbf{d}^{1:i-1}, \mathbf{c}^{1:i-1}, d^i, c^i) - V_\pi^i(s, \mathbf{d}^{1:i-1}, \mathbf{c}^{1:i-1})
\tag{5}
$$

Here, $\mathcal{D}^i$ is the discrete role space and $\mathcal{C}^i$ is the latent continuous space for agent $i$. Note that the state-value function $V_\pi^i$ in Equation (4) involves both a summation over the discrete roles and an integral over the continuous latent variables, reflecting the hybrid nature of the latent action space.

### 3.3. Intention-aware Stackelberg Decision Transformer Framework

Inherited from the STEER architecture, Intention-aware Stackelberg Decision Transformer (ISDT) employs the Inner and Outer Transformer Blocks (ITB and OTB) along with an action mapping function $M$. The ITB is tasked with processing state information, while the OTB handles decision information in an autoregressive manner. This information is then used to parameterize the policy and value functions. The mapping function $M$ maps the policy's latent outputs to final executed actions.

**Inner Transformer Block (ITB)** The ITB processes state information using $n + 1$ input tokens. The first token is a global state embedding $e_{0,t}^0$, while the subsequent $n$ tokens $\{e_{i,t}^i\}_{i \in \mathcal{I}}$ are embeddings of each agent's local observation. The full input sequence, combined with positional embeddings $E_{\text{pos}}$, is $e_{l_0, t} = [e_{0,t}^0, e_{1,t}^1, \dots, e_{n,t}^n] + E_{\text{pos}}$. This sequence is processed by $L$ standard Transformer blocks. Using multi-head self-attention (MHSA), multilayer perceptron (MLP) and layer normalization (LN), the operations in the $j$-th block are:

$$e'_{l_j, t} = \text{MHSA}(\text{LN}(e_{l_{j-1}, t})) + e_{l_{j-1}, t}, \tag{6}$$
$$e_{l_j, t} = \text{MLP}(\text{LN}(e'_{l_j, t})) + e'_{l_j, t}. \tag{7}$$

**Figure 2:** The overall architecture of ISDT. The Inner Transformer Block (ITB) first processes the environment state $s_t$ and agent observations $\{o_t^i\}$ into state embeddings. Subsequently, the Outer Transformer Block (OTB) autoregressively generates a decision context for each agent by conditioning on the latent intentions of its predecessors as the roles $\mathbf{d}_t^{1:i-1}$ and control variables $\mathbf{c}_t^{1:i-1}$. This context is then fed to three parallel heads: a Role Head and a Latent Control Head generate the agent's own role with latent control variables $(d_t^i, c_t^i)$, while a Critic Head concurrently estimates the value function $V_t^i$. Finally, the latent variables are transformed into a final executed action $a_{\text{final}, t}^i$ via a deterministic mapping function $M$.

The final output of the ITB provides both a global context vector and agent-specific state embeddings:

$$Y_t^{ITB} = \text{MLP}(e_{L, t}) = [s_t^0, x_t^1, \dots, x_t^n]. \tag{8}$$

**Outer Transformer Block (OTB)** The OTB generates decision information autoregressively. Its input sequence is formed from the ITB's global state embedding $s_t^0$ and the latent variables sampled by higher-priority agents as the roles $\mathbf{d}_t^{1:i-1}$ and control variables $\mathbf{c}_t^{1:i-1}$. Assuming an embedding layer for these variables, the input sequence of is $z_{0, t} = [s_t^0, d_t^1, c_t^1, \dots, d_t^{n-1}, c_t^{n-1}]$. To enforce the autoregressive property (i.e., an agent's decision only depends on agents who have already acted), the OTB's Transformer blocks utilize masked multi-head self-attention (MMHSA). The process for the $j$-th block is:

$$z'_{l_j, t} = \text{MMHSA}(\text{LN}(z_{l_{j-1}, t})) + z_{l_{j-1}, t}, \tag{9}$$
$$z_{l_j, t} = \text{MLP}(\text{LN}(z'_{l_j, t})) + z'_{l_j, t}. \tag{10}$$

The final output $Y_t^{OTB} = \text{MLP}(z_{L, t})$ contains the generated decision information for each agent. OTB plays a critical role in SE strategy learning by effectively managing the process of sequential asynchronous coordination.

**Policy and Value Heads** By combining the current state information from ITB with decision information from OTB, the sub-game state embedding for each agent is created as $s_t^i = x_t^i + Y_t^{OTB}[i-1]$, where $x_t^i$ is the agent-specific embedding from the ITB. This embedding is forwarded to three separate heads: a Critic Head (CH) for value estimation, a Role Head (RH) for discrete role selection, and a Latent Control head (LCH) for continuous parameter generation. These heads recursively approximate the value and policy functions:

$$V_t^i(s_t^i) = V_t(s_t, \mathbf{d}_t^{1:i-1}, \mathbf{c}_t^{1:i-1}) = \text{CH}(s_t^i), \tag{11}$$
$$d_t^i \sim \pi_d^i(\cdot | s_t^i) = \text{RH}(s_t^i), \tag{12}$$
$$c_t^i \sim \pi_c^i(\cdot | s_t^i) = \text{LCH}(s_t^i). \tag{13}$$

The outputs of the policy heads, the latent variables $(d_t^i, c_t^i)$, are deterministically mapped to the final executable action via the function $M$, as detailed in Section 3.1. This two-stage process is critical: it allows follower agents to coordinate based on the expressive latent intentions of their predecessors, while the mapping function guarantees that the policy retains full expressiveness over the entire continuous action space.

### 3.4. Training Paradigm

The proposed hybrid policy is trained end-to-end using Proximal Policy Optimization (PPO) (Schulman et al., 2017). Let the shared Transformer blocks of the network be parameterized by $\theta$, the Role Head by $\omega$, the Latent Control Head by $\zeta$, and the Critic Head by $\phi$. The policy is trained by updating its parameters $(\theta, \omega, \zeta)$ to maximize the PPO clipping objective function:

$$
\mathcal{L}(\theta, \omega, \zeta) = \hat{\mathbb{E}}_{t, i} \left[ \min(r_{\theta, \omega, \zeta}^i \hat{A}_\pi^i, \text{clip}(r_{\theta, \omega, \zeta}^i, 1 \pm \epsilon) \hat{A}_\pi^i) + \eta S(\pi_{\theta, \omega, \zeta}(d^i, c^i | s_t, \mathbf{d}^{1:i-1}, \mathbf{c}^{1:i-1})) \right], \tag{14}
$$

where $\hat{A}_\pi^i$ is the advantage estimate, $S(\cdot)$ is the Shannon entropy, and $\eta$ is its coefficient.
For our hybrid policy, the probability ratio $r_{\theta, \omega, \zeta}^i$ and the entropy $S(\cdot)$ are defined over the joint distribution of the latent variables $(d^i, c^i)$. Due to the structural independence of the Role and Latent Control heads, the policy probability factorizes as:

$$\pi_{\theta, \omega, \zeta}(d^i, c^i | s_t, \mathbf{d}^{1:i-1}, \mathbf{c}^{1:i-1}) = \pi_{\theta, \omega}(d^i | s_t, \mathbf{d}^{1:i-1}, \mathbf{c}^{1:i-1}) \cdot \pi_{\theta, \zeta}(c^i | s_t, \mathbf{d}^{1:i-1}, \mathbf{c}^{1:i-1})$$

The probability ratio is thus defined as $r_{\theta, \omega, \zeta}^i = \frac{\pi_{\theta, \omega, \zeta}(d^i, c^i | s_t, \mathbf{d}^{1:i-1}, \mathbf{c}^{1:i-1})}{\pi_{\theta_{old}, \omega_{old}, \zeta_{old}}(d^i, c^i | s_t, \mathbf{d}^{1:i-1}, \mathbf{c}^{1:i-1})}$. Furthermore, the total Shannon entropy is the sum of the entropies from the discrete and continuous distributions:

$$S(\pi_{\theta, \omega, \zeta}(\cdot | \dots)) = H(\pi_{\theta, \omega}(d^i | s_t, \mathbf{d}^{1:i-1}, \mathbf{c}^{1:i-1})) + H(\pi_{\theta, \zeta}(c^i | s_t, \mathbf{d}^{1:i-1}, \mathbf{c}^{1:i-1}))$$

The value network parameters $(\phi, \theta)$ are updated through the minimization of the empirical Bellman TD-error, using the clipped value loss objective:

$$\mathcal{L}(\theta, \phi) = \mathbb{E}_{t, i} \left[ \max \left( (V_{\theta, \phi}^i(s^i) - R^i)^2, \left( \text{clip}(V_{\theta, \phi}^i(s^i), V_{\theta_{old}, \phi_{old}}^i(s^i) \pm \epsilon) - R^i \right)^2 \right) \right] \tag{15}$$

where $R^i$ is the discounted cumulative return.
Consistent with the STEER framework, our model distinguishes between the execution and training phases. During execution, actions are generated autoregressively. For training, entire joint action sequences are stored in a replay buffer, enabling efficient, parallelized updates that significantly increase training speed.

## 4. Experiment

### 4.1. Case Study Setup

**Evaluation Environment** Our experiments are conducted in a high-fidelity simulation of a Vehicle-to-Infrastructure (V2I) enabled highway on-ramp merging (HORM) environment, designed to test the efficacy of a centralized MARL coordinator. The setup models a roadside unit (RSU) that facilitates the centralized training and centralized execution (CTCE) of policies and enables system-level safety supervision. The simulation features mixed traffic of controlled CAVs and rule-based human-driven vehicles (HDVs). Scenario difficulty is scaled by the 'merging level,' which increases traffic density to reduce available gaps and make coordination more challenging. The environment provides a global state consisting of the kinematic information of all vehicles, as would be aggregated by an RSU. Agents receive a private reward based on a local assignment strategy considering neighboring vehicles; this reward promotes high velocity while penalizing collisions, time spent on the ramp, unsafe headway distances, and deviations from the lane center. CAVs are governed by a kinematic bicycle model, while HDVs follow the Intelligent Driver Model (IDM) for longitudinal control and the MOBIL model for lateral lane-changing decisions (Kesting et al., 2007; Treiber et al., 2000).

**Baseline Algorithms** We compare our proposed method against advanced, Transformer-based MARL methods, using two key algorithms as our primary baselines: the Multi-Agent Transformer (MAT) and the Stackelberg Decision Transformer (STEER). MAT is a prominent framework that models multi-agent decision-making as a sequence generation problem. STEER serves as our most direct baseline, as it models the multi-agent interaction as a Stackelberg game and uses an autoregressive Transformer to find Stackelberg Equilibrium (SE) strategies.

**(a) (b) (c)**

**Figure 3:** Performance comparison of ISDT against baselines (STEER, MAT) and an ablated variant (ISDT W/O intention) in the highway on-ramp merging environment across three difficulty levels.

### 4.2. Simulation Results

The primary results of our experiments are presented in Fig. 3, which shows the mean episode return of our Intention-aware Stackelberg Decision Transformer (ISDT) against the baselines across three HORM scenarios of increasing difficulty. The results demonstrate that ISDT consistently outperforms both STEER and MAT in terms of final performance, sample efficiency, and learning stability.
ISDT demonstrates a clear advantage over MAT. While MAT is a powerful sequence-based model, its theoretical foundation is best suited for fully cooperative tasks. In the mixed-motive HORM environment, this mismatch leads to a notably volatile learning process and a lower final return compared to ISDT in all scenarios. This indicates that ISDT’s Stackelberg game formulation provides a more appropriate inductive bias for this environment, resulting in more stable and effective policies.
The comparison between ISDT and STEER is particularly salient, as it isolates the benefits of our proposed architectural enhancements: the learning task decomposition and the intention-aware conditioning mechanism. Across all merging levels, ISDT converges to a significantly higher mean return than STEER. Notably, this performance advantage is maintained across all scenarios and becomes most pronounced in the highest complexity Merging Level 3 setting. This suggests that the benefits of our approach are especially critical as the coordination problem becomes more challenging.

### 4.3. Ablation Study

To isolate and rigorously evaluate the contribution of our intention-aware conditioning mechanism, we conduct an ablation study against a variant, labeled "ISDT W/O intention," which is constrained to condition only on the final executed actions of predecessors. The results reveal that this modification induces a lack of robustness, significant learning instability, and overall performance degradation. As shown in the learning curves, the ablated variant exhibits higher performance variance, indicating that independent training runs frequently converge to different and often suboptimal policies. In addition, the learning instability is particularly evident in the Merging Level 1 scenario, where the policy’s average performance collapses after an initial phase of learning.
These deficiencies are consistent with our theoretical analysis (Proposition 2), which posits that this behavior stems from the information loss inherent in observing final actions. As formalized by the proposition, the final action is an information-lossy signal of a leader’s true strategy. This creates strategic ambiguity for the follower, as it is unable to distinguish a leader’s confident maneuver from a high-conflict state where a different maneuver is imminent. This ambiguity, in turn, complicates the credit assignment problem and leads to brittle policies that are prone to failure when a leader’s behavior shifts. In contrast, the full ISDT model’s stable convergence to a superior policy suggests that conditioning on information-rich latent intentions is a key factor in achieving robust multi-agent coordination.

## 5. Conclusion

In this paper, we introduced the Intention-aware Stackelberg Decision Transformer (ISDT), a novel MARL framework designed to address the challenges of multi-agent coordination in continuous action spaces. Our approach simplifies the complex policy learning task by decomposing action generation into two tractable sub-problems: role classification and latent control regression. We designed the architecture such that agents sequentially condition their decisions on the latent intentions of their predecessors. We formally proved this is an information-theoretically superior signal for coordination that reduces strategic ambiguity compared to observing final actions. Finally, extensive experiments demonstrated that ISDT achieves state-of-the-art performance and sample efficiency in a challenging high-fidelity highway merging environment.

A promising direction for future research is to explore a conditionally dependent generation process. In our current architecture, an agent’s policy generates the discrete role and the latent control variable simultaneously and independently. An alternative design would be for the agent to first sample its discrete role, and then condition the generation of its latent control variable on that chosen role. This two-stage internal process could allow the policy to learn more specialized control magnitudes tailored to each strategic role, potentially improving learning stability and enabling even finer-grained vehicle control.

## Appendix A. Implementation Details

This section details the hyperparameter configuration used for training the reinforcement learning agent in the Highway On-Ramp Merging environment. The agent was trained using the Proximal Policy Optimization (PPO) algorithm with the Adam optimizer. The specific settings are provided in Table 2.

**Table 2**
**Hyperparameter settings for Highway On-Ramp Merging.**

| hyperparameter | value | hyperparameter | value | hyperparameter | value | hyperparameter | value |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| actor lr | $5 \times 10^{-4}$ | num blocks | 1 | batch size | 4000 | gamma | 0.99 |
| critic lr | $5 \times 10^{-4}$ | num head | 1 | rollout threads | 20 | gain | 0.01 |
| ppo epochs | 5 | stacked frames | 1 | episode length | 200 | training threads | 10 |
| ppo clip | 0.05 | hidden layer dim | 64 | num mini-batch | 1 | max grad norm | 0.5 |
| entropy coef | 0.01 | optim eps | $1 \times 10^{-5}$ | training steps | $4 \times 10^6$ | optimizer | Adam |

## References

Chen, D., Hajidavalloo, M.R., Li, Z., Chen, K., Wang, Y., Jiang, L., Wang, Y., 2023. Deep multi-agent reinforcement learning for highway on-ramp merging in mixed traffic. IEEE Transactions on Intelligent Transportation Systems .

Chen, L., Lu, K., Rajeswaran, A., Lee, K., Grover, A., Laskin, M., Abbeel, P., Srinivas, A., Mordatch, I., 2021. Decision transformer: reinforcement learning via sequence modeling, in: Proceedings of the 35th International Conference on Neural Information Processing Systems.

Chou, C.M., Li, C.Y., Chien, W.M., Lan, K.C., 2009. A feasibility study on vehicle-to-infrastructure communication: WiFi vs. WiMAX, in: Proceedings of the 10th International Conference on Mobile Data Management: Systems, Services and Middleware, IEEE. pp. 397–398.

Cover, T.M., Thomas, J.A., 2006. Elements of Information Theory. 2nd ed., John Wiley & Sons.

Fujimoto, S., van Hoof, H., Meger, D., 2018. Addressing function approximation error in actor-critic methods, in: International Conference on Machine Learning.

Govinda, S., Brik, B., Harous, S., 2025. A survey on deep reinforcement learning applications in autonomous systems: Applications, open challenges, and future directions. IEEE Transactions on Intelligent Transportation Systems 26, 11088–11113.

Haklidir, M., Temeltaş, H., 2022. Autonomous driving systems for decision-making under uncertainty using deep reinforcement learning, in: 2022 30th Signal Processing and Communications Applications Conference (SIU), pp. 1–4.

Hausknecht, M.J., Stone, P., 2016. Deep reinforcement learning in parameterized action space, in: 4th International Conference on Learning Representations, ICLR 2016, San Juan, Puerto Rico, May 2-4, 2016, Conference Track Proceedings.

Hu, S., Zhu, F., Chang, X., Liang, X., 2021. Updet: Universal multi-agent RL via policy decoupling with transformers, in: 9th International Conference on Learning Representations, ICLR 2021, Virtual Event, Austria, May 3-7, 2021.

Kesting, A., Treiber, M., Helbing, D., 2007. General lane-changing model MOBIL for car-following models. Transportation Research Record: Journal of the Transportation Research Board 1999, 86–94.

Lan, Y., Gao, H., Xu, X., Fang, Q., Zeng, Y., 2025. Smart: Sequential multiagent reinforcement learning with role assignment using transformer. IEEE Transactions on Cognitive and Developmental Systems 17, 615–630.

Lowe, R., Wu, Y., Tamar, A., Harb, J., Abbeel, P., Mordatch, I., 2017. Multi-agent actor-critic for mixed cooperative-competitive environments, in: Proceedings of the 31st International Conference on Neural Information Processing Systems, p. 6382–6393.

Luo, J., Zhang, T., Hao, R., Li, D., Chen, C., Na, Z., Zhang, Q., 2023. Real-time cooperative vehicle coordination at unsignalized road intersections. IEEE Transactions on Intelligent Transportation Systems 24, 5390–5405.

Martin-Gasulla, M., Elefteriadou, L., 2021. Traffic management with autonomous and connected vehicles at single-lane roundabouts. Transportation Research Part C: Emerging Technologies 125, 102964.

Mohebifard, R., Hajbabaie, A., 2021. Connected automated vehicle control in single lane roundabouts. Transportation Research Part C: Emerging Technologies 131, 103308.

Qian, G., Guo, M., Zhang, L., Wang, Y., Hu, S., Wang, D., 2021. Traffic scheduling and control in fully connected and automated networks. Transportation Research Part C: Emerging Technologies 126, 103011.

Rios-Torres, J., Malikopoulos, A.A., 2017. A survey on the coordination of connected and automated vehicles at intersections and merging at highway on-ramps. IEEE Transactions on Intelligent Transportation Systems 18, 1066–1077.

Schulman, J., Wolski, F., Dhariwal, P., Radford, A., Klimov, O., 2017. Proximal policy optimization algorithms. ArXiv abs/1707.06347.

Siboo, S., Bhattacharyya, A., Naveen Raj, R., Ashwin, S.H., 2023. An empirical study of ddpg and ppo-based reinforcement learning algorithms for autonomous driving. IEEE Access 11, 125094–125108.

Sun, Z., Huang, T., Zhang, P., 2020. Cooperative decision-making for mixed traffic: A ramp merging example. Transportation Research Part C: Emerging Technologies 120, 102764.

Treiber, M., Hennecke, A., Helbing, D., 2000. Congested traffic states in empirical observations and microscopic simulations. Physical Review E 62, 1805–1824.

Von Stackelberg, H., 2010. Market structure and equilibrium. Springer Science & Business Media.

Wang, X., Althoff, M., 2024. Safe reinforcement learning for automated vehicles via online reachability analysis. IEEE Transactions on Intelligent Vehicles 9, 5490–5505.

Wen, M., Kuba, J.G., Lin, R., Zhang, W., Wen, Y., Wang, J., Yang, Y., 2022. Multi-agent reinforcement learning is a sequence modeling problem.

Xu, S.Y., Chen, X.M., Wang, Z.J., Hu, Y.H., Han, X.T., 2022. Decision-making models for autonomous vehicles at unsignalized intersections based on deep reinforcement learning, in: 2022 International Conference on Advanced Robotics and Mechatronics (ICARM), pp. 672–677.

Ying, J., Feng, Y., 2024. Infrastructure-assisted cooperative driving and intersection management in mixed traffic conditions. Transportation Research Part C: Emerging Technologies 158, 104443.

Yu, H., Jiang, R., He, Z., Zheng, Z., Li, L., Liu, R., Chen, X., 2021. Automated vehicle-involved traffic flow studies: A survey of assumptions, models, speculations, and perspectives. Transportation Research Part C: Emerging Technologies 127, 103101.

Zhang, B., Mao, H., Li, L., Xu, Z., Li, D., Zhao, R., Fan, G., 2024. Sequential asynchronous action coordination in multi-agent systems: a stackelberg decision transformer approach, in: Proceedings of the 41st International Conference on Machine Learning, JMLR.org.

Zhou, D., Hang, P., Sun, J., 2024. Reasoning graph-based reinforcement learning to cooperate mixed connected and autonomous traffic at unsignalized intersections. Transportation Research Part C: Emerging Technologies 167, 104807.

Zhou, Q., Zhou, B., Hu, S., Roncoli, C., Wang, Y., Hu, J., Lu, G., 2023. A safety-enhanced eco-driving strategy for connected and autonomous vehicles: A hierarchical and distributed framework. Transportation Research Part C: Emerging Technologies 156, 104320.