// ============================================================
// GRASP Demo — Hardcoded Data Module
// All values are taken directly from the research paper.
// Nothing is random or API-dependent; the demo is 100% deterministic.
// ============================================================

const PAPER_DATA = {
  // ----------------------------------------------------------
  // Meta
  // ----------------------------------------------------------
  title: "GRASP",
  subtitle: "A Scalable RAG-Enhanced Multi-LLM Architecture for Intention-Aware Autonomous Vehicle Decision-Making",
  authors: ["Sudeep Aryan Gaddameedi", "Mohit Garg", "Eric Gyamfi"],
  institution: "School of Computing, National College of Ireland, Dublin, Ireland",
  keyStats: {
    collisionReduction: 91,
    bestWeightedScore: 0.945,
    regulatoryCompliance: 98.2,
    modelsEvaluated: 9,
    scenariosTested: 59,
    totalTrials: 2160,
    codeReuse: 92,
    integrationTimeReduction: 95,
    costReduction: 37,
    latencyThreshold: 200
  },

  // ----------------------------------------------------------
  // Table 1: Overall Model Performance (Section 5.1)
  // ----------------------------------------------------------
  models: [
    { id: "claude_opus",   name: "Claude Opus 4.5 + RAG",   family: "Anthropic", tier: "premium", hasRAG: true,  rt: 195, rtCI: 12, acc: 96.8, accCI: 1.0, car: 99.6, carCI: 0.4, ws: 0.945, wsCI: 0.010, cost: 3.45, valueScore: 2.81,  color: "#7c3aed" },
    { id: "claude_sonnet", name: "Claude Sonnet 4.0 + RAG",  family: "Anthropic", tier: "premium", hasRAG: true,  rt: 480, rtCI: 32, acc: 96.2, accCI: 1.1, car: 98.5, carCI: 0.7, ws: 0.932, wsCI: 0.011, cost: 2.80, valueScore: 3.44,  color: "#8b5cf6" },
    { id: "gpt5_pro",      name: "GPT-5 Pro + RAG",          family: "OpenAI",    tier: "premium", hasRAG: true,  rt: 380, rtCI: 26, acc: 95.8, accCI: 1.3, car: 97.8, carCI: 0.9, ws: 0.928, wsCI: 0.013, cost: 3.20, valueScore: 2.99,  color: "#10b981" },
    { id: "gemini_ultra",  name: "Gemini 3 Ultra + RAG",     family: "Google",    tier: "premium", hasRAG: true,  rt: 420, rtCI: 28, acc: 95.5, accCI: 1.4, car: 97.5, carCI: 1.0, ws: 0.925, wsCI: 0.014, cost: 2.90, valueScore: 3.29,  color: "#3b82f6" },
    { id: "gemini_pro",    name: "Gemini 3 Pro + RAG",       family: "Google",    tier: "mid",     hasRAG: true,  rt: 620, rtCI: 41, acc: 94.8, accCI: 1.4, car: 96.8, carCI: 1.0, ws: 0.918, wsCI: 0.015, cost: 1.50, valueScore: 6.32,  color: "#60a5fa" },
    { id: "gpt5_turbo",    name: "GPT-5 Turbo + RAG",        family: "OpenAI",    tier: "mid",     hasRAG: true,  rt: 280, rtCI: 19, acc: 94.2, accCI: 1.5, car: 96.2, carCI: 1.1, ws: 0.912, wsCI: 0.016, cost: 1.20, valueScore: 7.60,  color: "#34d399" },
    { id: "gemini_flash",  name: "Gemini 3 Flash",           family: "Google",    tier: "budget",  hasRAG: false, rt: 95,  rtCI: 8,  acc: 92.5, accCI: 1.7, car: 94.5, carCI: 1.4, ws: 0.905, wsCI: 0.018, cost: 0.22, valueScore: 42.05, color: "#93c5fd" },
    { id: "claude_haiku",  name: "Claude Haiku 4.0",         family: "Anthropic", tier: "budget",  hasRAG: false, rt: 165, rtCI: 12, acc: 91.8, accCI: 1.8, car: 93.2, carCI: 1.6, ws: 0.898, wsCI: 0.019, cost: 0.15, valueScore: 59.87, color: "#c4b5fd" },
    { id: "gpt5_mini",     name: "GPT-5 Mini",               family: "OpenAI",    tier: "budget",  hasRAG: false, rt: 220, rtCI: 15, acc: 90.5, accCI: 1.9, car: 92.0, carCI: 1.7, ws: 0.888, wsCI: 0.020, cost: 0.18, valueScore: 50.28, color: "#6ee7b7" }
  ],

  // ----------------------------------------------------------
  // Response time distribution (Figure 4)
  // min, mean, P95, P99 for each model
  // ----------------------------------------------------------
  responseTimeDistribution: [
    { id: "claude_opus",   min: 150, mean: 195, p95: 240, p99: 280 },
    { id: "claude_sonnet", min: 380, mean: 480, p95: 560, p99: 620 },
    { id: "gpt5_pro",      min: 300, mean: 380, p95: 450, p99: 510 },
    { id: "gemini_ultra",  min: 340, mean: 420, p95: 500, p99: 560 },
    { id: "gemini_pro",    min: 500, mean: 620, p95: 720, p99: 790 },
    { id: "gpt5_turbo",    min: 220, mean: 280, p95: 340, p99: 380 },
    { id: "gemini_flash",  min: 70,  mean: 95,  p95: 130, p99: 155 },
    { id: "claude_haiku",  min: 120, mean: 165, p95: 210, p99: 245 },
    { id: "gpt5_mini",     min: 170, mean: 220, p95: 275, p99: 310 }
  ],

  // ----------------------------------------------------------
  // Accuracy by scenario complexity (Figure 2)
  // ----------------------------------------------------------
  complexityLevels: ["Simple", "Moderate", "Complex", "Critical"],
  accuracyByComplexity: {
    "claude_opus":   [99.2, 98.0, 96.1, 95.2],
    "claude_sonnet": [98.8, 97.5, 95.5, 94.5],
    "gpt5_pro":      [98.5, 97.0, 95.0, 93.8],
    "gemini_ultra":  [98.2, 96.8, 94.8, 93.5],
    "gemini_pro":    [97.8, 96.2, 94.0, 92.5],
    "gpt5_turbo":    [97.5, 95.8, 93.5, 91.8],
    "gemini_flash":  [96.0, 94.0, 91.5, 89.5],
    "claude_haiku":  [95.5, 93.5, 90.8, 88.2],
    "gpt5_mini":     [95.0, 92.5, 89.5, 86.5]
  },

  // ----------------------------------------------------------
  // Intention sharing effectiveness (Figure 3)
  // Collision rate WITH vs WITHOUT intention sharing per scenario
  // ----------------------------------------------------------
  intentionSharing: {
    scenarios: [
      "2-Car\nIntersection",
      "3-Car\nIntersection",
      "4-Car\nIntersection",
      "Highway\nMerge",
      "T-Junction",
      "Pedestrian\nCrossing",
      "Aggressive\nDriver",
      "Emergency\nResponse"
    ],
    withoutA2A: [3.2, 5.8, 8.5, 4.1, 3.8, 2.5, 6.2, 4.5],
    withA2A:    [0.3, 0.5, 0.8, 0.4, 0.3, 0.2, 0.5, 0.4],
    avgReduction: 91.1
  },

  // ----------------------------------------------------------
  // Table 2: RAG Component Ablation Study (Section 5.4)
  // ----------------------------------------------------------
  ragAblation: [
    { config: "Baseline (No RAG)",      accuracy: 91.0, compliance: 89.2, collision: 4.2, latency: 150, ws: 0.878 },
    { config: "+ Traffic Regulations",   accuracy: 93.5, compliance: 95.8, collision: 2.8, latency: 168, ws: 0.901 },
    { config: "+ Historical Scenarios",  accuracy: 94.2, compliance: 94.1, collision: 2.1, latency: 175, ws: 0.912 },
    { config: "+ HD Map Context",        accuracy: 95.1, compliance: 96.3, collision: 1.5, latency: 182, ws: 0.928 },
    { config: "Full RAG Pipeline",       accuracy: 96.8, compliance: 98.2, collision: 0.4, latency: 195, ws: 0.945 }
  ],

  // ----------------------------------------------------------
  // Statistical significance (Section 5.7)
  // ----------------------------------------------------------
  statistics: {
    anova: { fStatistic: 45.23, pValue: 0.001, effectSize: 0.34, effectLabel: "Large" },
    tukeyHSD: [
      { pair: "Claude Opus 4.5 vs Claude Sonnet 4.0", pValue: 0.92, significant: false },
      { pair: "Claude Opus 4.5 vs GPT-5 Pro",         pValue: 0.04, significant: true },
      { pair: "Claude Opus 4.5 vs Gemini 3 Flash",    pValue: 0.001, significant: true },
      { pair: "Claude Sonnet 4.0 vs GPT-5 Pro",       pValue: 0.08, significant: false },
      { pair: "GPT-5 Pro vs Gemini 3 Ultra",           pValue: 0.15, significant: false },
      { pair: "Gemini 3 Ultra vs Gemini 3 Flash",      pValue: 0.001, significant: true }
    ]
  },

  // ----------------------------------------------------------
  // MCP integration benefits (Section 5.5)
  // ----------------------------------------------------------
  mcpBenefits: {
    codeReduction: { before: 1247, after: 98, percentage: 92 },
    integrationTime: { before: "3-8 weeks", after: "4-8 hours", percentage: 95 },
    costReduction: 37,
    accuracyMaintained: 96.2,
    codeReuse: 92
  },

  // ----------------------------------------------------------
  // Weighted Score formula (Section 4)
  // WS = 0.35 × DA + 0.30 × CAR + 0.20 × (1 − RT/RTmax) + 0.15 × IC
  // ----------------------------------------------------------
  wsWeights: { DA: 0.35, CAR: 0.30, RT: 0.20, IC: 0.15 },
  rtMax: 800,

  // ----------------------------------------------------------
  // 8 Test scenarios (Section 4)
  // ----------------------------------------------------------
  scenarios: [
    { id: 1, name: "2-Car Intersection",     complexity: "Simple",   vehicles: 2, description: "Two vehicles approach a four-way intersection from perpendicular directions." },
    { id: 2, name: "3-Car Intersection",     complexity: "Moderate", vehicles: 3, description: "Three vehicles converge at an intersection with contested right-of-way." },
    { id: 3, name: "4-Car Coordinated",      complexity: "Complex",  vehicles: 4, description: "Four vehicles navigate through an intersection simultaneously requiring coordinated intentions." },
    { id: 4, name: "Highway Merge",          complexity: "Moderate", vehicles: 3, description: "A vehicle merges onto a highway with traffic in the target lane." },
    { id: 5, name: "T-Junction Merge",       complexity: "Moderate", vehicles: 3, description: "Traffic merging from a side road into a main road T-junction." },
    { id: 6, name: "Pedestrian Crossing",    complexity: "Critical", vehicles: 2, description: "Vehicles approach a crosswalk with an active pedestrian crossing." },
    { id: 7, name: "Aggressive Driver",      complexity: "Critical", vehicles: 3, description: "An aggressive vehicle makes unpredictable manoeuvres near other traffic." },
    { id: 8, name: "Emergency Response",     complexity: "Critical", vehicles: 4, description: "An emergency vehicle with active sirens requires right-of-way from traffic." }
  ],

  // ----------------------------------------------------------
  // RAG Knowledge Base (traffic regulations for demo)
  // ----------------------------------------------------------
  trafficKnowledge: [
    { id: "REG-001", type: "regulation", title: "Right-of-Way at Intersections", content: "Vehicles arriving simultaneously at an uncontrolled intersection must yield to the vehicle on the right. First-arriving vehicle has priority.", similarity: 0.95, source: "Road Traffic Act 1961, Section 45" },
    { id: "REG-002", type: "regulation", title: "Pedestrian Crossing Priority", content: "Vehicles must yield to pedestrians at marked and unmarked crosswalks. Full stop required when pedestrian is within the crossing zone.", similarity: 0.92, source: "Road Safety Authority Guidelines, Chapter 7" },
    { id: "REG-003", type: "regulation", title: "Emergency Vehicle Protocol", content: "All vehicles must yield right-of-way to emergency vehicles with active sirens. Pull to the left side and stop until the emergency vehicle passes.", similarity: 0.91, source: "Road Traffic Act 1961, Section 23" },
    { id: "REG-004", type: "regulation", title: "Highway Merge Rules", content: "Merging vehicles must yield to traffic already on the highway. Use acceleration lane to match highway speed before merging.", similarity: 0.89, source: "Rules of the Road, Section 12.3" },
    { id: "REG-005", type: "regulation", title: "Speed Limit Compliance", content: "Maximum speed in urban areas is 50 km/h. School zones have a reduced limit of 30 km/h during school hours.", similarity: 0.87, source: "Speed Limits Regulations 2004" },
    { id: "REG-006", type: "regulation", title: "Lane Change Protocol", content: "Signal intent at least 3 seconds before lane change. Check mirrors and blind spots. Maintain safe following distance.", similarity: 0.85, source: "Rules of the Road, Section 8.2" },
    { id: "REG-007", type: "regulation", title: "Safe Following Distance", content: "Maintain a minimum 2-second gap to the vehicle ahead. Increase to 4 seconds in wet conditions.", similarity: 0.83, source: "RSA Safe Driving Guidelines" },
    { id: "REG-008", type: "historical", title: "Intersection Near-Miss Pattern", content: "Historical data shows 34% of intersection collisions occur due to simultaneous arrival with unclear priority. Intention sharing reduces this by 89%.", similarity: 0.88, source: "GRASP Historical DB" },
    { id: "REG-009", type: "map", title: "HD Map - Intersection Layout", content: "4-way intersection at coordinates (245, 312). Lane width: 3.5m. Speed limit: 50 km/h. No traffic signals. Yield signs on minor road.", similarity: 0.90, source: "HD Map Database v3.2" },
    { id: "REG-010", type: "historical", title: "Aggressive Driver Behavior Pattern", content: "Aggressive vehicles exhibit sudden lane changes, tailgating (<1s gap), and speed >20% above limit. Recommended: increase safety margin by 50%.", similarity: 0.86, source: "GRASP Historical DB" }
  ],

  // ----------------------------------------------------------
  // A2A Message examples
  // ----------------------------------------------------------
  a2aMessages: [
    {
      from: "Vehicle-A (Ego)",
      to: "Vehicle-B",
      message: {
        action: "YIELD",
        confidence: 0.94,
        reasoning: "Detected Vehicle-B approaching from right at intersection. Right-of-way rule applies. Decelerating to yield.",
        chainOfThought: ["Perception: Vehicle-B at 45m, speed 40km/h, heading 270°", "RAG: Right-of-way rule REG-001 applies", "Decision: YIELD with confidence 0.94"],
        spatialContext: { position: [120, 300], heading: 0, intendedTrajectory: "straight" },
        coordination: { type: "YIELD_REQUEST", priority: "HIGH" },
        safetyConstraints: { maxAcceleration: -3.5, minSafeDistance: 8.0, regulatoryCompliance: true }
      }
    },
    {
      from: "Vehicle-B",
      to: "Vehicle-A (Ego)",
      message: {
        action: "PROCEED",
        confidence: 0.97,
        reasoning: "Vehicle-A has confirmed yield. Proceeding through intersection with caution at reduced speed.",
        chainOfThought: ["Received YIELD from Vehicle-A", "Path clear, no additional conflicts", "Decision: PROCEED with confidence 0.97"],
        spatialContext: { position: [300, 120], heading: 270, intendedTrajectory: "straight" },
        coordination: { type: "ACKNOWLEDGE", priority: "NORMAL" },
        safetyConstraints: { maxAcceleration: 1.5, minSafeDistance: 10.0, regulatoryCompliance: true }
      }
    }
  ],

  // ----------------------------------------------------------
  // GRASP Pipeline Steps (Section 3)
  // ----------------------------------------------------------
  pipelineSteps: [
    { step: 1, name: "Perception & State Estimation", icon: "👁️", latency: 15, description: "Fuse LiDAR, camera, radar data into scene representation" },
    { step: 2, name: "RAG Knowledge Retrieval",       icon: "📚", latency: 45, description: "Retrieve traffic laws, HD maps, historical scenarios" },
    { step: 3, name: "MCP Resource Abstraction",       icon: "🔌", latency: 10, description: "Standardized access to sensor, map, traffic resources" },
    { step: 4, name: "DSPy Decision Program",          icon: "🧠", latency: 80, description: "Chain-of-thought reasoning with safety guardrails" },
    { step: 5, name: "A2A Intention Sharing",          icon: "📡", latency: 25, description: "Broadcast semantic intentions to neighboring vehicles" },
    { step: 6, name: "Multi-Layer Safety Validation",  icon: "🛡️", latency: 15, description: "Schema + regulatory + deterministic fallback checks" },
    { step: 7, name: "Offline Optimization Loop",      icon: "🔄", latency: 0,  description: "Asynchronous prompt optimization from fleet metrics" }
  ],

  // ----------------------------------------------------------
  // MCP Resources & Tools (Section 3.3)
  // ----------------------------------------------------------
  mcpResources: [
    { uri: "sensor://lidar",             type: "Resource", description: "Real-time LiDAR point cloud streams" },
    { uri: "map://hd_map",              type: "Resource", description: "HD map data with lane geometry & speed limits" },
    { uri: "traffic://state",           type: "Resource", description: "Current traffic conditions, density, signal states" },
    { uri: "regulations://jurisdiction", type: "Resource", description: "Location-specific traffic laws & right-of-way rules" }
  ],
  mcpTools: [
    { name: "predict_trajectory",        type: "Tool", description: "Multi-agent trajectory forecasting" },
    { name: "check_collision",           type: "Tool", description: "Collision risk assessment" },
    { name: "evaluate_safety",           type: "Tool", description: "Regulatory compliance validation" },
    { name: "retrieve_similar_scenarios", type: "Tool", description: "Historical scenario matching" }
  ],

  // ----------------------------------------------------------
  // Three-layer architecture novelty points
  // ----------------------------------------------------------
  architectureLayers: [
    { name: "Knowledge Base Layer (RAG)",    description: "Dynamic retrieval of traffic regulations, HD maps & historical scenarios", icon: "📚", color: "#00d4ff" },
    { name: "Communication Layer (A2A)",      description: "Semantic intention sharing — linguistic reasoning, not raw coordinates",  icon: "📡", color: "#00ff88" },
    { name: "Decision-Making Layer (LLM)",    description: "Model-agnostic — swap GPT-5, Claude 4.5, or Gemini 3 seamlessly",       icon: "🧠", color: "#ffaa00" }
  ],

  // ----------------------------------------------------------
  // Research questions addressed
  // ----------------------------------------------------------
  researchQuestions: [
    { id: "RQ1", question: "How does RAG-based knowledge grounding improve LLM decisions?",  answer: "5.8% accuracy improvement, 10x collision reduction" },
    { id: "RQ2", question: "How do GPT-5, Claude 4.5, Gemini 3 compare?",                    answer: "Claude Opus 4.5 leads with 0.945 WS; Gemini 3 Flash fastest at 95ms" },
    { id: "RQ3", question: "Does RAG + A2A + MCP reduce collision risk in real-time?",        answer: "91% reduction, sub-200ms latency" },
    { id: "RQ4", question: "What's the optimal model selection strategy?",                     answer: "Adaptive: fast models for routine, premium for safety-critical" }
  ]
};
