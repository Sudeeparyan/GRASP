# GRASP — 14-Slide Conference Presentation Script

> **Presentation:** `GRASP_Presentation.pptx` (14 slides)  
> **Total time:** ~14 minutes (including ~2 min demo)  
> **Before you start:** Open `index.html` in a browser tab so the demo is ready.

---

## Slide 1 — Title (0:00 – 0:45)

> Good morning/afternoon everyone. My name is Sudeep Aryan Gaddameedi, and today I'll be presenting GRASP — a scalable architecture that makes self-driving cars smarter and safer using Large Language Models.
>
> In a nutshell, GRASP achieved a **91% reduction in collisions**, a **weighted score of 0.945**, and **98.2% compliance** with traffic regulations — all while keeping response times under 200 milliseconds.
>
> We evaluated **9 different AI models** from three major providers — OpenAI, Anthropic, and Google. Let me show you how we did it.

---

## Slide 2 — The Problem (0:45 – 2:00)

> So what's the problem? Self-driving cars today face four major challenges.
>
> **First**, AI models are trained once and become outdated. Traffic laws change, new roads are built, but the AI doesn't know about these updates. Retraining takes weeks.
>
> **Second**, most systems only work with one AI provider. If you build your system for GPT, you can't easily switch to Claude or Gemini without rewriting everything.
>
> **Third** — and this is the big one — cars today share their *position and speed* with each other, but they don't share their *intentions*. They don't say "I plan to turn right" or "I'm yielding to you." They just broadcast numbers, and other cars have to guess what they're going to do. Imagine driving without turn signals — that's essentially what current V2V communication looks like.
>
> **Fourth**, there's no standard way to plug an AI model into a car, so every research team builds everything from scratch.
>
> Our solution is GRASP — a modular framework that gives cars updatable knowledge through RAG, lets them share intentions in plain language through A2A, and works with any AI model through MCP.

---

## Slide 3 — Literature Review (2:00 – 3:00)

> Before presenting GRASP, let me briefly survey why no existing work solves this problem completely.
>
> **In LLMs for autonomous vehicles**, systems like GPT-Driver, LanguageMPC, SafeDrive, and AccidentGPT have shown promising results. But they all rely on static pre-trained knowledge and are typically tied to one AI provider. They also don't address how vehicles communicate with each other intelligently.
>
> **In RAG systems**, general frameworks like LangChain and LlamaIndex are excellent for document retrieval — but they're not designed for traffic regulations, HD map data, or vehicle-specific scenarios. Newer approaches like R²AG and MiA-RAG are promising but still general-purpose.
>
> **In multi-agent communication**, reinforcement learning methods like MAPPO require 2 to 5 million training steps and produce opaque policies. V2X standards like SAE J2735 and C-V2X only transmit telemetry — position, speed, heading — no semantic intent.
>
> **The gap is clear:** no prior work integrates all three — dynamic knowledge, semantic intent sharing, and vendor-agnostic deployment — in one architecture. That's exactly what GRASP does.

---

## Slide 4 — GRASP Architecture — Three Pillars (3:00 – 4:15)

> GRASP is built on three independent pillars — you can see the system architecture diagram on the right.
>
> **The first pillar is RAG — the Knowledge Layer.** Instead of relying on what the AI memorized during training, we dynamically retrieve the latest traffic laws, HD map data, and similar past driving scenarios from a vector database. This retrieval takes about 45 milliseconds. So the AI always has up-to-date knowledge.
>
> **The second pillar is A2A — the Communication Layer.** This is where vehicles share their intentions in natural language. Instead of just sending GPS coordinates, a car says: "I'm yielding because the vehicle on my right has priority — confidence 94 percent." The other car understands this and can coordinate proactively, not reactively.
>
> **The third pillar is MCP — the Integration Layer.** Think of this as a USB port for AI models. It provides a standardized interface, so you can plug in GPT-5 today and swap to Claude or Gemini tomorrow — with 92% of the code staying the same.
>
> The driving decision combines all three: updatable knowledge, shared intentions, and standardized vehicle state — all within a 200 millisecond time budget.

---

## Slide 5 — GRASP Full Pipeline Architecture (4:15 – 5:45)

> *(Point at the diagram as a whole)* This is the heart of GRASP — the complete end-to-end decision-making pipeline. Let me walk you through it layer by layer.
>
> *(Point at Row 1 — blue and purple boxes)*
> At the top we have the **Input Layer**. Three parallel streams feed into the system simultaneously: Sensors go through the Perception Module — fusing LiDAR, camera, and radar. Knowledge Bases feed the RAG Engine, which retrieves relevant laws and past scenarios. And Vehicle Resources connect through the MCP Interface, which standardises everything so any LLM can plug in. All three streams then converge into the next layer.
>
> *(Point at Row 2 — amber boxes)*
> The **Context Builder** takes all three inputs and assembles them into one rich prompt. That prompt is then handed to the **Chain-of-Thought Reasoning** engine — this is the LLM thinking step by step. It doesn't just output an answer; it explains its reasoning. That's critical for safety and auditability.
>
> *(Point at Row 3 — red boxes)*
> The output goes through our **Safety Layer**. The Guardrails and Assertions module runs three checks in parallel: schema validity, traffic law compliance using the RAG knowledge, and physical feasibility. If anything fails — that's the red ✗ path — the decision is sent to the Retry and Self-Correct node, which sends the error hint back to Chain-of-Thought for another attempt. Only when all checks pass does the decision proceed.
>
> *(Point at Row 4 — green boxes)*
> On the **Action Layer**, the Action Decision selects the optimal manoeuvre. The Intention Sharing Protocol then broadcasts that decision — in natural language — to nearby vehicles through the V2V Network. Not just telemetry. Actual intent.
>
> *(Point at Row 5 — purple and gold boxes)*
> Finally, the **Optimization Loop**. Every trip generates scenario logs. A Metric Evaluator scores safety and compliance. The DSPy Teleprompter — using MIPRO and Bootstrap algorithms — automatically optimises the prompt weights. And those Optimised Weights feed back into the Context Builder at the top.
>
> *(Gesture at the feedback arrow at the bottom)*
> That dashed feedback arrow is what makes GRASP a learning system, not just a static one. Every vehicle on the fleet contributes to making the next trip safer.

---

## Slide 6 — Pipeline Walk-Through — Layer by Layer (5:45 – 6:45)

> Let me now go deeper into what each layer actually does and *why* it was designed this way.
>
> *(Point at card ① — Input Layer)*
> The **Input Layer** solves the vendor-lock-in problem from Slide 2. Sensors talk to the Perception Module — standard computer vision. Knowledge Bases talk to the RAG Engine — so instead of the LLM guessing traffic laws, it reads them fresh on every decision. And the MCP Interface normalises vehicle state into a format any LLM understands. Swap the model, keep everything else.
>
> *(Point at card ② — Context & CoT)*
> The **Context and Reasoning Layer** is where the three input streams become one coherent picture. The Context Builder merges perception data, retrieved laws, and vehicle tools into a single prompt. Chain-of-Thought then forces the model to reason out loud — for example: *"Speed limit here is 30 km/h. The vehicle ahead is braking. RAG confirms right-of-way is with the pedestrian. I should decelerate."* That step-by-step trace is what makes the decision auditable — you can replay it and understand exactly why the car did what it did.
>
> *(Point at card ③ — Safety Layer)*
> The **Safety Layer** is a three-tier guard — not just one check. First, schema validation: is the output structurally valid? Second, legal compliance: does this decision violate any retrieved traffic regulation? Third, physical feasibility: is this manoeuvre actually possible given current speed and road conditions? If any tier fails, the retry loop kicks in and re-reasons with the error attached. This is what cuts the hallucination rate from 5.4% to 1.8%.
>
> *(Point at card ④ — Action & V2V)*
> The **Action and V2V Layer** is the innovation that produces the 91% collision reduction. Instead of just executing a manoeuvre, the vehicle announces it to neighbours: *"I am yielding — resuming in 3 seconds — confidence 96%."* Other vehicles receive this, update their plans, and conflicts dissolve before they become collisions. This is semantic coordination, not just positional awareness.
>
> *(Point at card ⑤ — Optimization)*
> The **Optimization Loop** is what makes GRASP improve over time without manual retraining. The Metric Evaluator automatically scores every decision on safety, regulatory compliance, and latency. DSPy's Teleprompter — specifically the MIPRO and Bootstrap algorithms — searches for prompt configurations that maximise those scores across fleet data. The result feeds back into every vehicle's Context Builder. It is, effectively, fleet-wide learning.

---

## Slide 7 — 7-Step Real-Time Pipeline (6:45 – 7:45)

> Now let me show you the exact timing for how those layers execute in real-time. There are 7 steps, all completing within 200 milliseconds.
>
> **Step 1** — Fuse sensor data from LiDAR, camera, and radar — 15 milliseconds.
>
> **Step 2** — Retrieve relevant traffic laws and past scenarios from the RAG knowledge base — 45 milliseconds.
>
> **Step 3** — Normalize everything through MCP so any AI model can read it — 10 milliseconds.
>
> **Step 4** — This is the core step. The AI reasons through the scenario using Chain-of-Thought with safety guardrails — 80 milliseconds.
>
> **Step 5** — Broadcast the decision to nearby vehicles through the A2A protocol — 25 milliseconds.
>
> **Step 6** — Three-layer safety validation: schema, laws, physics — 15 milliseconds.
>
> **Step 7** — An offline optimization loop that continuously learns from fleet data to improve future decisions — this runs asynchronously.
>
> The total latency is under 200 milliseconds, which is fast enough for highway-speed decisions.

---

## Slide 8 — Intention Sharing Results (7:45 – 8:45)

> Now let's look at the most important result of this paper.
>
> This chart shows the collision rate **with** and **without** intention sharing across all 8 test scenarios.
>
> The **red bars** show what happens when cars don't share intentions. Collision rates range from 2.5% to 8.5%. The worst case is a 4-car intersection at 8.5% — because when four cars arrive simultaneously, each one independently guesses what the others will do.
>
> The **green bars** show what happens when we turn A2A intention sharing ON. Collision rates drop to between 0.2% and 0.8%. That's a **91% average reduction**.
>
> Why does this work so well? Because at an intersection, vehicles now exchange their plans: "I'm going straight, confidence 94%" — "OK, I'll yield, confidence 96%." The ambiguity completely disappears.
>
> This validates our core hypothesis: **semantic communication is fundamentally better than just sharing position data.** It's the difference between seeing someone's brake lights versus hearing them say "I'm stopping for you."

---

## Slide 9 — LLM Benchmarking Results (8:45 – 9:30)

> Another unique contribution is that this is the **first comprehensive benchmark** of next-generation LLMs in safety-critical driving scenarios.
>
> We tested 9 models from 3 families — OpenAI's GPT-5 series, Anthropic's Claude 4.5 family, and Google's Gemini 3 lineup — across 59 scenarios and 2,160 total trials.
>
> **Claude Opus 4.5 with RAG** is the clear winner — highest accuracy at 96.8%, highest collision avoidance at 99.6%, and a weighted score of 0.945. It responds in 195 milliseconds, just under the 200ms threshold.
>
> **Gemini 3 Flash** is the fastest at just 95 milliseconds — ideal for emergency braking where you need instant decisions.
>
> **GPT-5 Mini** is the most cost-effective at just 18 cents per thousand decisions.
>
> This suggests a **hybrid deployment strategy**: use fast, cheap models for routine highway driving, and route complex intersections to the premium models. MCP makes this seamless.

---

## Slide 10 — RAG Ablation (9:30 – 10:15)

> To prove that RAG actually matters and isn't just overhead, we ran an ablation study. We started with no RAG and progressively added each component.
>
> Without RAG, collision rate was **4.2%**. Adding traffic regulations dropped it to 2.8% — because the AI now knows jurisdiction-specific laws instead of guessing. Adding historical scenarios brought it to 2.1% — the AI learns from past mistakes. Adding HD map context — 1.5%. And the full pipeline achieved just **0.4%** — a ten-fold reduction.
>
> The total latency cost for all of this? Only **45 milliseconds** added — going from 150ms to 195ms. That's a tiny price for a ten-fold improvement in safety.
>
> Each component adds distinct value and they work synergistically together. No single component can be removed without meaningful degradation.

---

## Slide 11 — Complexity, Latency & Cost (10:15 – 11:00)

> Let me highlight three more findings from the paper.
>
> **First, scenario complexity** — the left chart shows how accuracy degrades as scenarios become more complex. RAG-enhanced models — Claude Opus, GPT-5 Pro, Gemini Ultra — all maintain above 95% accuracy even in Critical scenarios like emergency response and aggressive drivers. Non-RAG models degrade much more steeply. The RAG knowledge compensates for exactly the edge cases where vanilla models fail.
>
> **Second, response time tails** — the center chart shows not just mean latency but P95 and P99. For safety-critical applications, what matters is the worst-case response. Gemini 3 Flash is the only model that stays well under 200ms at P99. Premium models trade tail latency for accuracy.
>
> **Third, cost-performance tradeoff** — the right chart shows accuracy versus cost per 1,000 decisions. GPT-5 Mini at $0.18 is the best value. Claude Opus at $3.45 provides the best safety. And our adaptive selection strategy achieves 37% cost reduction while maintaining 96.2% accuracy.

---

## Slide 12 — Live Demo (11:00 – 13:00)

> Now let me show you this in action.

**[Switch to browser — open `index.html`]**

### Demo Step 1 — Traffic Simulation (~30 seconds)

- Scroll to the **Live Traffic Simulation** section
- Select **Scenario 3: 4-Car Coordinated** from the sidebar
- Click **Run Simulation**
- Point at the canvas:

> "Each vehicle here is being controlled by the GRASP pipeline. You can see the A2A intention messages appearing in real-time below — each car is broadcasting what it plans to do and why."

### Demo Step 2 — Toggle A2A OFF (~30 seconds)

- Click the **A2A Intentions** toggle to OFF
- Wait for the collision to happen:

> "Now watch what happens when we turn off intention sharing. The vehicles can no longer coordinate. They're back to guessing each other's plans..."
>
> *[Point at collision/warning]* "There — collision. Without semantic communication, the vehicles have no way to resolve the right-of-way conflict."

- Toggle A2A **back ON**:

> "And when we turn it back on, vehicles immediately start coordinating again — sharing plans before the conflict point. Collision rate drops back to near zero. This is the 91% reduction we showed in the paper."

### Demo Step 3 — RAG Knowledge Retrieval (~20 seconds)

- Scroll to the **RAG Knowledge Retrieval** section
- Click the preset query: **"Vehicle approaching intersection from right side"**

> "The RAG system retrieves the relevant right-of-way regulation from our vector database in 45 milliseconds. You can see the similarity scores, the source law, and the retrieval pipeline steps. This is the knowledge that grounds the AI's decision."

### Demo Step 4 — Results Dashboard (~20 seconds)

- Scroll to **Results & Analysis**
- Click the **Intention Sharing** tab to show Figure 3
- Click the **Performance Tables** tab to show the model comparison

> "All the figures from the paper are interactive here. You can explore every metric across all 9 models."

**[Switch back to slides]**

---

## Slide 13 — Contributions & Future Work (13:00 – 13:40)

> To summarize, our five key contributions are:
>
> **One** — GRASP is the first architecture to integrate RAG, A2A, and MCP together for autonomous vehicles.
>
> **Two** — We provide the first benchmark of GPT-5, Claude 4.5, and Gemini 3 in safety-critical AV scenarios.
>
> **Three** — MCP enables 92% code reuse and reduces integration time from weeks to just hours.
>
> **Four** — Our hybrid safety architecture combines AI guardrails with deterministic physics-based fallbacks — the AI advises, but a physics controller always has the final say.
>
> **Five** — We empirically validated a 91% collision reduction across 59 scenarios and 2,160 trials.
>
> For future work, we're looking at multi-modal RAG to process camera feeds alongside text, federated learning for privacy-preserving knowledge sharing across vehicle fleets, edge-optimized models to push latency below 50 milliseconds, and formal verification methods for ISO 26262 safety certification.

---

## Slide 14 — Thank You (13:40 – 14:00)

> In conclusion, GRASP represents a paradigm shift — from monolithic, vendor-specific AV systems toward composable, knowledge-driven architectures.
>
> The key takeaway is simple: **when you give self-driving cars updatable knowledge and let them share their intentions in plain language, collisions drop by 91%.**
>
> Thank you very much. I'm happy to take any questions.

---

## Appendix: Common Q&A Answers

| Likely Question | Suggested Answer |
|----------------|-----------------|
| "Is this tested on real cars?" | "This is simulation-based proof-of-concept using highway-env. Real-world deployment would require hardware-in-the-loop testing, edge computing, and addressing network latency." |
| "Why RAG instead of fine-tuning?" | "Fine-tuning is static — if a law changes, you need to retrain. RAG allows real-time knowledge updates without retraining. It also reduced hallucination rate from 5.4% to 1.8%." |
| "Is 200ms fast enough?" | "At 100 km/h, a car travels about 5.5 meters in 200ms. Our deterministic safety fallback activates automatically if the AI doesn't respond in time — zero collisions in fallback mode during testing." |
| "Why did Claude beat GPT-5?" | "Claude Opus 4.5 showed the best balance of accuracy (96.8%) and latency (195ms). But the beauty of GRASP is it's vendor-agnostic — you can swap models with minimal code changes via MCP." |
| "What about adversarial attacks / malicious broadcasts?" | "Great question. We haven't evaluated robustness against malicious A2A messages — that's an important area of future work. Authentication and message verification would be needed." |
| "How is A2A different from existing V2X?" | "V2X standards like SAE J2735 transmit structured telemetry — position, speed, heading. A2A exchanges semantic intentions — planned actions, natural language reasoning, and confidence scores. It's like the difference between seeing brake lights versus hearing someone say 'I'm stopping for you.'" |
| "What does the Retry / Self-Correct node do exactly?" | "When the guardrails flag a violation — say the AI proposed exceeding the speed limit — the error message is appended to the original prompt and sent back to Chain-of-Thought. The model sees its mistake and re-reasons. In our tests, 94% of violations were corrected within one retry cycle." |
| "What is DSPy Teleprompter?" | "DSPy is a framework from Stanford that treats prompts as learnable parameters. Instead of hand-crafting the best prompt, MIPRO and Bootstrap algorithms search over prompt variations using fleet performance data as the objective — similar to hyperparameter tuning but for natural language instructions." |
| "How many parameters do the models have?" | "The exact parameter counts for GPT-5, Claude 4.5, and Gemini 3 are not publicly disclosed. Our evaluation focuses on observable performance metrics — accuracy, latency, collision avoidance — which matter more for deployment decisions." |
| "What about the cost of running premium models?" | "Claude Opus 4.5 costs about $3.45 per 1,000 decisions — roughly $0.003 per decision. That's trivial when the consequence of a wrong decision is a human life. Our adaptive model selection strategy reduces costs by 37% by routing only complex scenarios to premium models." |
| "What was the most surprising finding?" | "The biggest surprise was the tail-latency result. Mean latencies look fine for most models, but at P99 several premium models exceed 200ms — which would be dangerous at highway speeds. The literature often only reports mean latency, which is misleading for safety-critical systems." |
