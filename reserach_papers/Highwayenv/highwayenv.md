This document has been converted from the provided images and OCR data into a structured Markdown format.

---

# Multi-Agent Reinforcement Learning-Based Decision Making for Twin-Vehicles Cooperative Driving in Stochastic Dynamic Highway Environments

**IEEE TRANSACTIONS ON VEHICULAR TECHNOLOGY, VOL. 72, NO. 10, OCTOBER 2023**

**Authors:** Siyuan Chen, Meiling Wang, *Member, IEEE*, Wenjie Song, *Member, IEEE*, Yi Yang, *Member, IEEE*, and Mengyin Fu, *Member, IEEE*

---

### Abstract
In the past decade, reinforcement learning (RL) has achieved encouraging results in autonomous driving, especially in well-structured and regulated highway environments. However, few researches pay attention to RL-based multiple-vehicles cooperative driving, which is much more challenging because of dynamic real-time interactions and transient scenarios. This article proposes a Multi-Agent Reinforcement Learning (MARL) based twin-vehicles cooperative driving decision making method which achieves the generalization adaptation of the RL method in highly dynamic highway environments and enhances the flexibility and effectiveness of collaborative decision making system. The proposed fair cooperative MARL method pays equal attention to the individual intelligence and the cooperative performance, and employs a stable estimation method to reduce the propagation of overestimated joint Q-values between agents. Thus, the twin-vehicles system strikes a balance between maintaining formation and free overtaking in dynamic highway environments, to intelligently adapt to different scenarios, such as heavy traffic, loose traffic, even some emergency. Targeted experiments show that our method has strong cooperative performance, also further increases the possibility of creating a harmonious driving environment.

**Index Terms—** Cooperative driving, fair cooperation, multi-agent reinforcement learning (MARL), overestimation.

---

## I. INTRODUCTION

AUTONOMOUS driving has received significant research interests in the past two decades due to its many potential social and economical benefits. Compared to human driving vehicles, autonomous vehicles (AVs) not only promise fewer emissions but are expected to improve safety and efficiency.

![Fig. 1. Collaborative driving scenarios.](https://screenshot_placeholder_for_fig1)

In current industrial applications, like Baidu Apollo [1], decision making modules for AVs are mostly rule-based, and have made significant progress in urban roads, semi-closed parks and highway scenarios. However, the rule-based methods are computationally intensive and still lack of flexibility and intelligence in practical applications. Reinforcement Learning (RL) is thriving, which has emerged as a promising framework for autonomous driving due to its online adaptation capabilities and the ability to solve complex problems [2], [3], [4]. At the same time, with the in-depth development of object detection [5], [6] and behavior prediction [7], the results can be used as the input of reinforcement learning, which effectively improves the learning effect. Many researchers have successfully used the RL-based approaches for cruising and lane changing in simple scenarios with an end-to-end way.

Furthermore, on the basis of single-vehicle autonomous driving, the cooperation between AVs also becomes an important research content with the development of the actual intelligent transport system, as shown in Fig. 1. It can greatly improve the safety and efficiency of the transport system on the premise of making full use of road capacity. Many companies, like Hyundai, used V2V communication, as well as the traditional leader-follower path planning framework for truck formation. But these cooperative tasks based on traditional formation control is not flexible enough in highway scenarios, which is easy to cause interference to the surrounding normal driving vehicles when there are many participants. In order to reduce the impact of formation on the surrounding vehicles and improve the driving efficiency of the fleet, limited priority can be given to obstacle avoidance when necessary to weaken the requirements of formation, which can be gradually restored when the number of surrounding vehicles decreases. Such requirements often put higher demands on the intelligence level of both the individual vehicle and the fleet, which is difficult to formulate in terms of rules.

In the aspect of synchronously improving the individual intelligence and collaborative intelligence, Multi-Agent Reinforcement Learning (MARL) has been greatly developed and successfully applied to a variety of complex Multi-Agent Systems such as games [8], traffic light control [9]. In their work, agents can collaborate with each other to achieve common goals. However, few researches focused on AVs collaboration tasks. Although [10] and [11] claimed that they solved the consultation between AVs, they just treated the other AVs as a part of the environment. So it is clear that the consultation was one-sided. According to our analysis, there are several significant challenges for using MARL for collaborative driving tasks. First, it is difficult to extract high-level decision features because the driving scenes including the number of surrounding vehicles, their spatial distribution and driving status are highly stochastic, resulting in extremely large sample space. Second, learning to cooperate is more difficult than learning to compete since the reward function always drives agents to adopt self-interested strategies. Third, the estimation error in single-agent RL methods will be further amplified in MARL methods, which will further affect the performance and learning stability of the model.

In order to solve these problems, we constructs a twin-vehicles cooperative driving task in stochastic dynamic highway environments based on previous work [12], which is modelled as a Markov Game problem. A cooperative MARL algorithm with a fairness measurement factor is introduced to realize the fairness collaboration. Different from the existing methods, its characteristics are as follows: 1) Using distributed decision making mode, each vehicle has independent intelligence, which can realize cooperative formation on the premise of achieving safe obstacle avoidance; 2) When one of the vehicles in the team breaks down, the other vehicle can continue to run normally. Targeted experiments show that our method not only has strong cooperative performance, but also has better stability and environmental adaptability.

## II. RELATED WORK

Multi-Agent system has been studied and applied to the fields of area exploration, payload transportation and game in prior works [13], [14], [15], which is seldom applied in the field of autonomous driving. Our work focuses on the cooperative driving of twin-vehicles in complex highway scenarios. In the field of autonomous driving, multi-agent collaborative driving can be divided into two categories, rule-based and learning-based collaborative driving methods. These two aspects are discussed in this section.

### A. Traditional Cooperative Approaches
In terms of rule-based methods, various control algorithms have been implemented to keep the agents in formation which are typically based on leader-follower [16], virtual structure [17] and behaviour modeling based control architecture [18]. The shortcomings of these methods are evident in the lack of system flexibility and adaptability to stochastic dynamic environments.

### B. Learning-Based Cooperative Approaches
Learning-based methods, especially RL-based methods, have been widely used in the field of single agent autonomous driving due to their outstanding representation ability for diverse states and the self-adaptive ability for the complex tasks. [19], [20] uses RL for formation control in conjunction with leader-follower architecture, from which the agent can learn how to maintain a specified distance from a designated leader. The RL-based controller alongside a behaviour based controller is used in [21], in which the action was denoted as the average of these two controllers. In these cases, the agents work together for individual goals without considering overall goal of the system. Particularly, for multi-vehicles cooperative driving, collaborative tasks between agents should also be emphasized to achieve the balance between the whole system and the individual flexible driving. Some works focus on the interaction between to cooperate. M. Knopp et al. [19] leverages global information for centralized training to learn to merge into lanes on ramps. [22] and [23] take advantage of the communication between agents to enable information sharing. With this communication assumption, the agents can be treat as individual agents. However, prior knowledge and interaction may play a defining role in these algorithms which are hard to obtain. Up to now, there have been relatively few such studies about MARL-based cooperative autonomous driving.

Actually, MARL algorithms have been successfully applied to collaborative tasks in game fields such as StarCraft [15], which are mainly divided into policy based and value based methods. Lowe et al. [15] proposed a policy based algorithm MADDPG, which provides a general idea to solve the multi-agent problem. Yu et al. [24] proposed an on-policy algorithm multi-agent proximal policy optimization (MAPPO), whose performance is comparable to that of off-policy algorithms. In terms of value-based methods, QMIX [25] is proposed as an improvement over value decomposition network (VDN) [26], which estimates joint action values as a non-linear monotonic function of per-agent values. However, due to the monotonic assumption, it is easy to fall into a local optima. QTRAN [27], Weighted-QMIX [28], QPLEX [29] are proposed to relaxed the monotonic constraint. These methods expand the solution space of joint action-value function. But the performance still need to be improved in many complex scenarios [30].

As we mentioned before, our work aims to solve the problem of twin-vehicles cooperation in stochastic dynamic scenarios without information interaction, which have more randomness, interactions and constraints than game scenarios and require ensuring the generalizability and robustness of the model. Inspired by the above methods, we designed a hybrid framework (Fig. 4), in which the upper decision making module is separated from the lower control module.

---

## III. PRELIMINARIES

In this section, the algorithms involved in our work including the preliminaries of decentralized partially observable Markov decision processes (Dec-POMDPs), centralized training with decentralized execution (CTDE), and the QMIX algorithm are presented.

![Fig. 2. Local observations in the form of occupied grid map.](https://screenshot_placeholder_for_fig2)

![Fig. 3. Representative cooperative driving scenarios. (a) The unfair cooperative driving scenario. (b) The fair cooperative driving scenario.](https://screenshot_placeholder_for_fig3)

### A. Decentralized Partially Observable Markov Decision Process
For multi-vehicle driving problem, each agent can only obtain incomplete perception and probability execution. Therefore, we model the cooperation between vehicles as partially observable Markov decision process model (POMDP), particularly modelling it as a distributed POMDPs model in this article. It can usually be expressed in a tuple,
$$G = \langle S, A, P, r, Z, O, n, \gamma \rangle$$
where $s \in S$ describes the true state of the environment. Specially, Dec-POMDPs consider a partially observable scenario in which each agent has individual, partial observation $z \in Z$ according to observation function $O(s, a) : S \times A \to [0, 1]$. At each time step, each agent $i \in N \equiv \{1, \dots, n\}$ chooses an action $a_i \in A_i$ according to its policy $\pi_i(a_i | \tau_i) : \mathcal{T} \times A \to [0, 1]$, where $\tau_i \in \mathcal{T} := (Z \times A)^*$ represents the action-observation history. All those actions form a joint action $\mathbf{a} \in \mathcal{A} \equiv A^n$. And then the next state is produced according to the state transition function $P(s' | s, a) : S \times \mathcal{A} \times S \to [0, 1]$. All agents share the same reward function $r(s, a) : S \times \mathcal{A} \to \mathbb{R}$. The action-value function is defined as $Q^\pi(s_t, a_t) = \mathbb{E}_{s_{t+1:\infty}, a_{t+1:\infty}} [R_t | s_t, a_t]$, where $R_t = \sum_{i=0}^{\infty} \gamma^i r_{t+i}$ is a discounted form.

### B. Centralized Training With Decentralized Execution
CTDE [31] has been shown to be a powerful paradigm achieving better performance. With this framework, the agents can use additional information (e.g. the global state, actions or rewards of the environment) during training while make decisions only according to its own action-observation history when execution.

To enable the CTDE paradigm effectively used for multi-agent, it is critical that the joint optimal behavior should be equivalent to the set of individual optimal behavior, which is known as IGM principle. The relationship between individual agent and the whole system is usually measured by value decomposition, which is quite consistent with the cooperative scenarios.

Recent works including VDN and QMIX also follows the CTDE framework. Agents are trained in a centralized way with access to the overall action-observation history and global state during training, but during execution have access only to their own local action-observation histories. Compared with centralised method, there is no need to optimize the joint policy, just individual policy, which seems more easier. IGM property is a popular concept to realize efficient CTDE as in (1), where $Q_{tot}$ and $Q_a$ denote the joint-action Q-function and agent-wise utilities respectively.
$$\arg \max_{\mathbf{u}} Q_{tot}(s, \mathbf{u}) = \left( \arg \max_{u_1} Q_1(s, u_1), \dots, \arg \max_{u_n} Q_n(s, u_n) \right) \tag{1}$$

---

## IV. METHODOLOGY

### A. Problem Presentation
In this article, we focus on high-level behavioral decision making for twin-vehicles cooperative driving. Novel methods and targeted experiments are also carried out around the intelligent decision-making of two vehicles. In order to make the system complete, we use conventional planning and control methods as well, which are briefly introduced in Section IV. We formulate the cooperative lane-changing of twin-vehicles as a partially observable Markov decision process. As mentioned before, the tuple is composed of three elements: state space $S$, action space $A$, reward function $R$.

![Fig. 4. Dual vehicle cooperative driving decision making and planning system.](https://screenshot_placeholder_for_fig4)

**1) State Space:** To learn and cooperate more effectively, it is an effective representation to separate the vehicles in the environment according to their roles. As shown in the upper left figure in Fig. 4, observation of the agent is divided into two parts, the cooperative vehicle state and the surrounding vehicle state (occupying grid form). The cooperative vehicle state is described as $(x, y, v_x, v_y, \delta_{heading})$, and the surrounding vehicle state is described by occupation grid.

As we assume that there is no support of Vehicle-to-X (V2X) communication mechanism and each vehicle only relies on on-board sensors to detect the surrounding traffic situations, a two-dimensional occupancy grid that reflects the traffic situation around each vehicle is established. Compared with the kinematic characteristics of fixed number surrounding vehicles, the form of occupancy grid can effectively improve the adaptation of agents to the environment. It is suitable for multiple traffic scenarios, instead of depending on road geometry or the number of surrounding vehicles. Fig. 2 gives an example of the grid map, the yellow one is the host car which is one of the cooperation vehicles. The value is set to the collision time for cells occupied by vehicles and 1 for empty cells. The occupied grid map is represented by a matrix and features are extracted by a convolutional layer network, as shown in Fig. 4.

**2) Action Space:** Action $a_i$ denotes the lane-changing decision of vehicle $i$ and all the actions at each time step form a joint action $a \in \mathcal{A} \equiv A^n$. $A$ is a set defined as follows:
$$a_i \in A = \{ \text{left, right, lane-keeping} \}$$
A vehicle can choose to change to the left/right lane or just keep the lane. We use the RL algorithm to learn the proper lane-changing decision, and then the speed is calculated through optimization and control methods which will be described in Section IV.

**3) Reward Function:** Reward denotes the immediate return after performing an action, and it defines the goal of the learning progress. In this article, reward is a trade-off among speed, collaboration, and smoothness of the vehicles. We designed the reward function as follows:
$$R = R_v + R_{lc} + R_{cor} \tag{5}$$
$$R_v = \alpha(v_{avg} - v_{ex}) \tag{6}$$
$$R_{lc} = \begin{cases} \beta \frac{v_i}{v_{max}} & \text{if change lane} \\ 0 & \text{others} \end{cases} \tag{7}$$
$$R_{cor} = \sigma(S_{lane} + d_{gap}) \tag{8}$$
In this cooperative task, we use the difference with the expected speed to encourage the improvement of speed, which corresponding to $R_v$. $v_{avg}$ and $v_{ex}$ denote the average velocity and the expected average velocity, respectively. As for $R_{lc}$, lane changing behavior is discouraged, the higher the speed, the greater the punishment. $v_{max}$ denotes the max velocity. For $R_{cor}$, the unexpected formation is also punished. We use $S_{lane}$, the normalized standard deviation of the lane in which the cooperation vehicles are, and the $d_{gap}$, the normalized form of the gaps between cooperation vehicles to represent the gap with the expected formation. $\alpha, \beta, \sigma$ is the weight factors, which can be changed to appeal to the different tasks. In order to better learn these three features, the three parts need to be clearly differentiated in order of magnitude, so they take the values $(0.8, -0.5, -0.5)$ in this article.

### B. Fairness Measurement
In collaborative scenarios, the agent not only needs to interact with obstacle vehicles, but also needs to consider their teammates, so the dynamic interaction is more difficult. Although the existing methods show outstanding results in some games like StarCraft Multi-Agent Challenge (SMAC), they cannot perform well in some complex cooperative tasks. The performance is even worse than QMIX. Experiments show that it is easy to learn obstacle avoidance and overtaking, while learning to drive cooperatively through the global value function learning is difficult. This is also the reason for low returns. Compared with leader-follower controlling models [32], our collaborative task has no obvious role distinction. Each vehicle has equal status without any "command & obedience" relationship. We hope that their contributions for the whole task are equal, that is, their collaboration is fair.

Some researches solving the problem of social dilemma (such as inequity aversion theory [33]) have inspired us that restricting fairness can promote cooperation effectively. As shown in Fig. 3, through fairness constraints, multiple agents can simultaneously contribute to the cooperative goal. The leader-follower model in which the rear vehicle following the front one has low efficiency for coordination. As shown in Fig. 3(a), it requires two decision cycles to achieve coordination. By contrast, fairness constraint can promote the decision of lane change of two vehicles at the same time, and the coordination can be achieved within one decision cycle (e.g. Fig. 3(b)).

Considering that the agents do not perform explicit communication, we estimate the contribution value distribution of each agent’s action and minimize the divergence of the two distributions to achieve fair cooperation. The KL divergence for calculating the distribution difference between two agents is defined as follows:
$$D_{KL}(C_1 || C_2) = \mathbb{E}(1) - \mathbb{E}(2)$$
$$= \frac{1}{N} \sum_{n=1}^{N} C(x_{1n}) - \frac{1}{N} \sum_{n=1}^{N} C(x_{2n})$$
$$= \frac{1}{N} \sum_{n=1}^{N} [-\ln q_1(x_n | o_1) + \ln q_2(x_n | o_2)] \tag{9}$$
where $x_{in} (i = 1, 2)$ denotes the contribution value of the two agents, $q_1$ and $q_2$ denote the contribution value distribution of each agent, and $C_1, C_2$ are abbreviations.

Although KL divergence is a measure of the difference between two probability distributions $C_1$ and $C_2$, it is not symmetric, i.e $D_{KL}(C_1 || C_2) \neq D_{KL}(C_2 || C_1)$. Therefore, we consider using JS divergence, as shown below.
$$JS(C_1 || C_2) = \frac{1}{2} D_{KL} \left( C_1 || \frac{C_1 + C_2}{2} \right) + \frac{1}{2} D_{KL} \left( C_2 || \frac{C_1 + C_2}{2} \right) \tag{10}$$
Then, the second objective of the loss function comes up as $\mathcal{L}_c$:
$$\mathcal{L}_c(\theta_c) = JS(C_1 || C_2) \tag{11}$$
The procedure of calculating fairness loss is shown in Algorithm 1.

### C. Stable Estimation of Q-Values
As researches [34] mentioned that Deep Q-Network (DQN) [35] was known to overestimate action values under certain conditions due to the max operation. Since the very basic network of QMIX is DQN, the overestimate problem may even worse in QMIX due to the summarize of each Q value.

Double DQN [34] maintains two deep Q networks to prevent overestimation of Q values in Max operations. However, in the environment of large state space such as autonomous driving with two-vehicle cooperation in this article, double DQN still does not eliminate the severe overestimation bias in the joint action Q function and the performance degrades in the late period of training. We propose a stable Q-value estimation method by using the *softmax* operation to avoid overestimation.

The softmax operator for $q^-(s, \cdot)$ is defined in (12), where $\tau \geq 0$ is the inverse temperature parameter, $q(s, a)$ is action-value function and $q^-(s, a)$ is the target action-value function.
$$sm_{\tau, A} (q^-(s, \cdot)) = \sum_{a \in A} \frac{e^{\tau q(s, a)}}{\sum_{a' \in A} e^{\tau q(s, a')}} q^-(s, a) \tag{12}$$

| **Algorithm 1: Fairness Measurement Construction.** |
| :--- |
| **Input:** Action $a$, Local observation $o_{local}$, Cooperative observation $o_{cor}$ |
| **Output:** Fairness loss $loss_{fair}$ |
| 1 **for** $episode = 1, \dots, N_{eps}$ **do** |
| 2 &nbsp;&nbsp;&nbsp;&nbsp;**for** *every agent i* **do** |
| 3 &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;(1) Compute the state features : |
| 4 &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;parameters are shared with DQN network |
| 5 &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;$hidden_{local} = \text{ConvLayer}(o_{local})$ |
| 6 &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;$hidden_{cor} = \text{FC}(o_{cor})$ |
| 7 &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;(2) State features are obtained by stitching hidden layer feature vectors. $state_i = \text{VectorStack}(hidden_{local}, hidden_{cor})$ |
| 8 &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;$m_i, s_i = \text{CalculateGaussianParams}(a_i, state_i)$ |
| 9 &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;$C_i \sim \text{Uniform}(m_i, s_i)$ |
| 10 &nbsp;&nbsp;&nbsp;&nbsp;**end** |
| 11 &nbsp;&nbsp;&nbsp;&nbsp;$\mathcal{L}_c = JS(C_1 || C_2)$ |
| 12 **end** |

| **Algorithm 2: Softmax to Mitigate Overestimation.** |
| :--- |
| **Input:** $Q_1, Q_2, \dots, Q_n; Q_1^-, Q_2^-, \dots, Q_n^-$ |
| **Output:** $Q_{tot}$ |
| 1 **for** $episode = 1, \dots, N_{eps}$ **do** |
| 2 &nbsp;&nbsp;&nbsp;&nbsp;**for** *every agent i* **do** |
| 3 &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Calculate the softmax factor: $w = \frac{e^{\tau Q_i(s, a)}}{\sum_{a' \in A} e^{\tau Q_i(s, a')}}$ |
| 4 &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Calculate softmax $Q_i^-$: $sm_{\tau, A}(Q_i^-) = \sum_{a \in A} w \cdot Q_i^-$ |
| 5 &nbsp;&nbsp;&nbsp;&nbsp;**end** |
| 6 &nbsp;&nbsp;&nbsp;&nbsp;Compute the $Q_{tot}$: $Q_{tot} = f(sm_{\tau, A}(Q_1^-), \dots, sm_{\tau, A}(Q_n^-))$ |
| 7 **end** |

---

### D. Model and Training Framework
The proposed model is shown in Fig. 4, which is composed of three parts: observation encoder, deep Q-network and mixing network. For more flexible representation, the states of the surrounding obstacle vehicles and the cooperating vehicles are encoded separately. For the surrounding vehicles, the occupancy grid map is input to the convolutional layer. While for the cooperative vehicles, we input the state vector to the fully connected layer. After connecting the results of these two encoding parts, we compute the individual action values based on the deep Q-network. The fairness measurement network is set up to compute the distribution of contributions for each agent in the cooperative task.

Inspired by the vehicle communication field, in which agents need to interact with each other, the Bidirectional LSTM (Bi-LSTM) network [36] was used to make the agents interact with each other so that they can perceive more plentiful information of the surrounding status. In this article, we also utilize the information interaction to replace the use of global state.

---

## V. MOTION PLANNING

### A. Optimization of Bézier Curve in Lane Keeping Scenarios
In lane keeping scenarios, an optimal trajectory under dynamic constraints is generated by Bézier curve optimization method based on ST-graph. As shown in Fig. 5(a), the convex hull property of the Bézier curve ensures that the curve is completely confined to the convex hull supported by control points. Thus, by limiting the control points inside the convex free space, the curve obtained is guaranteed to be collision free. A degree-m Bézier curve $f(t)$ is defined by $m + 1$ control points as follows,
$$f(t) = p_0 B_m^0(t) + p_1 B_m^1(t) + \dots + p_m B_m^m(t) = \sum_{i=0}^{m} p_i \cdot B_m^i(t), \quad t \in [0, 1] \tag{15}$$
where $p_i$ denotes the control point and $B_m^i(t) = \binom{m}{i} t^i \cdot (1 - t)^{m-i}$ is the Bernstein basis.

**1) Safety Constraints:** To guarantee the generated trajectory is collision-free, we constrain the control points of trajectory in the free space formed by the front and rear vehicles of the ego one.

**2) State Constraints:** The generated lane keeping trajectory should start from the given initial state $[s_0^{(0)}, s_0^{(1)}, s_0^{(2)}]$ and terminate at the given goal state $[t_1^{(0)}]$.

**3) Dynamical Constraints:** Velocity and acceleration of ego vehicle are constrained in $[v_{max}^-, v_{max}^+]$ and $[a_{max}^-, a_{max}^+]$.
$$v_{max}^- \leq m \cdot (p_{i+1} - p_i) \leq v_{max}^+$$
$$a_{max}^- \leq m \cdot (m - 1) \cdot (p_{i+2} - 2p_{i+1} + p_i) \leq a_{max}^+ \tag{17}$$

We minimize the cost function given by the time integral of the square of the acceleration:
$$J = \int_0^1 \left( \frac{d^2f(t)}{dt^2} \right)^2 + \left( v_{max}^+ - \frac{df(t)}{dt} \right)^2 dt = \mathbf{p}^T \mathbf{Q} \mathbf{p} + \mathbf{C}^T \mathbf{p} \tag{18}$$

### B. Lane Change Model
As shown in (20), vehicle kinematics model with the rear axle as the origin is adopted in lane change scenes [39].
$$\begin{bmatrix} \dot{X} \\ \dot{Y} \\ \dot{\phi} \end{bmatrix} = \begin{bmatrix} \cos \phi \\ \sin \phi \\ \tan \delta / L \end{bmatrix} v \tag{20}$$
The proportional controller is used to calculate the lateral velocity ($v_d$) and the yaw angular velocity ($\omega$):
$$v_d = K_P^v \cdot \Delta d$$
$$\phi^* = \arcsin(v_d/v)$$
$$\omega = K_P^{heading} \cdot (\phi^* - \phi) \tag{21}$$

---

## VI. EXPERIMENTS AND RESULTS

### A. Experiment Setup
The OpenAI gym-based *highway-env* simulator [40] is employed. We improved and converted it to the multi-agent module. We focused on the dense traffic scene in a four-lane one-way highway.

### B. Model Configuration
The combined perception result is referred to hybrid state. The Q-net, mixing-net, and the fairness-net all take the hybrid state as input.

| **TABLE I: PARAMETERS OF Q-FAIR-MIX** | |
| :--- | :--- |
| **Setting** | **Item** | **Value** |
| Training setting | Size of replay buffer | 5000 episodes |
| | Batch size | 32 episodes |
| | Exploration | Anneal noise = 50K STEPS |
| | Discount factor | 0.99 |
| Network setting | Optimizer | RMSProp |
| | Learning rate | 0.001 |

### C. Study of the Learning Curve
Four algorithms including QMIX, Weighted QMIX, QPLEX and ours are compared. As can be seen from Fig. 6, our method reaches the highest reward.

### D. Experiments on Environmental Adaptation
As shown in Figs. 8 and 9, the state representation of our method performs better overall than the kinetic representation of fixed number of surrounding vehicles. Our method can effectively avoid betrayal, and the vehicles can stay in the same lane or close to each other while overtaking safely.

### E. Experiments on Collaborative Performance
Furthermore, it is clear from Fig. 13 that our method enables two agents to merge into the same lane at the same decision step when conditions permit. In order to visualise the benefits, average speed and cooperative rate are calculated in Table II.

| **TABLE II: COMPARISON OF COLLABORATIVE PERFORMANCE IN DIFFERENT TRAFFIC CONDITIONS** | | | | |
| :--- | :--- | :--- | :--- | :--- |
| **Traffic conditions** | **Heavy Traffic** | | **Loose Traffic** | |
| **Methods** | **Our Method** | Weighted QMIX | **Our Method** | Weighted QMIX |
| Average Speed (m/s) | **24.53** | 24.49 | **24.73** | 24.67 |
| Cooperative Rate (%) | **60.69** | 31.79 | **82.94** | 50.58 |

### F. Experiments on Learning Stability
The proposed method significantly reduces overestimation of Q values in QMIX, thereby improving model performance and enhancing model stability without catastrophic performance degradation.

---

## VII. CONCLUSION
In this article, a modified MARL algorithm is applied to address the distributed twin-vehicles cooperative driving problem. By introducing the fairness measurement, the proposed method can balance the self-interested and mutual benefit. Using *softmax* operation instead of max operation shows the brilliant ability to avoid overestimating. Experimental results demonstrate that the proposed method significantly improve the cooperativeness while ensuring the driving efficiency.

---

## REFERENCES
(Selected References from 40 listed in document)
[1] H. Fan et al., "Baidu apollo em motion planner," 2018.
[15] R. Lowe et al., "Multi-agent actor-critic for mixed cooperative-competitive environments," 2017.
[25] T. Rashid et al., "QMIX: Monotonic value function factorisation for deep multi-agent reinforcement learning," 2018.
[40] E. Leurent, "An environment for autonomous driving decision-making," 2018.

---

### AUTHOR BIOGRAPHIES

**Siyuan Chen** received the B.S. degree in automation from Beijing Forestry University. She is currently working toward the Ph.D. degree with the School of Automation, Beijing Institute of Technology. Her research interests include the decision and motion planning for autonomous driving.

**Meiling Wang** (*Member, IEEE*) is currently the Director of Integrated navigation and intelligent navigation laboratory, Beijing Institute of Technology. Her research interests include advanced technology of sensing and detecting and vehicle intelligent navigation.

**Wenjie Song** (*Member, IEEE*) is currently a Professor with the School of Automation, Beijing Institute of Technology. His research interests include unmanned system autonomous navigation, bionic robot design and control.

**Yi Yang** (*Member, IEEE*) is currently a Professor with the School of Automation, Beijing Institute of Technology. His research interests include autonomous vehicles, bioinspired robots, intelligent navigation, semantic mapping, and scene understanding.

**Mengyin Fu** (*Member, IEEE*) was elected as a Member of the Chinese Academy of Engineering in 2021. His research interest include integrated navigation, intelligent navigation, image processing, learning and recognition. He is the President of the Nanjing University of Science and Technology.