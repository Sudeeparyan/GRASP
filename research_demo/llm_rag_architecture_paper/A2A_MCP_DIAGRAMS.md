# A2A and MCP Protocol Architecture Diagrams

This document contains detailed architectural diagrams for the Agent-to-Agent (A2A) Communication Protocol and Model Context Protocol (MCP) integration in the LLM-RAG autonomous vehicle system.

---

## 1. Agent-to-Agent (A2A) Communication Protocol Architecture

```mermaid
graph TB
    %% Styling
    classDef vehicle fill:#dbeafe,stroke:#3b82f6,stroke-width:2px,color:black;
    classDef a2a fill:#fce7f3,stroke:#ec4899,stroke-width:2px,color:black;
    classDef security fill:#fee2e2,stroke:#ef4444,stroke-width:2px,color:black;
    classDef transport fill:#f3f4f6,stroke:#6b7280,stroke-width:2px,color:black;

    %% Vehicle Components
    subgraph Vehicle_A [Autonomous Vehicle A]
        direction TB
        
        LLM_A[LLM Decision Engine]:::vehicle
        INTENT_GEN_A[Intention Generator]:::a2a
        A2A_CLIENT_A[A2A Client]:::a2a
        
        subgraph Intent_Structure_A [Intention Message Structure]
            INTENT_TEXT_A[Natural Language Intent:<br/>'Merging left in 3 seconds<br/>after blue sedan passes']:::a2a
            REASONING_A[Reasoning Chain:<br/>'Current lane ending,<br/>safe gap detected,<br/>regulatory requirement']:::a2a
            CONFIDENCE_A[Confidence Score: 0.92]:::a2a
            CONSTRAINTS_A[Safety Constraints:<br/>Min distance: 15m,<br/>Max accel: 2.5 m/s²]:::a2a
            TRAJECTORY_A[Predicted Trajectory:<br/>[(x1,y1,t1), ..., (xN,yN,tN)]]:::a2a
        end
        
        LLM_A --> INTENT_GEN_A
        INTENT_GEN_A --> Intent_Structure_A
        Intent_Structure_A --> A2A_CLIENT_A
    end

    %% A2A Protocol Layer
    subgraph A2A_Protocol_Stack [A2A Protocol Stack]
        direction TB
        
        subgraph Application_Layer [Application Layer]
            INTENT_PARSER[Intention Parser]:::a2a
            SEMANTIC_VAL[Semantic Validator]:::a2a
            CONFLICT_RES[Conflict Resolver]:::a2a
            NEGO_MGR[Negotiation Manager]:::a2a
        end
        
        subgraph Protocol_Layer [Protocol Layer - JSON-RPC over MQTT]
            MSG_FORMATTER[Message Formatter]:::a2a
            QOS_MGR[QoS Manager<br/>QoS 2: Exactly Once]:::a2a
            TOPIC_MGR[Topic Manager<br/>/v2x/intentions/{region_id}]:::a2a
            SEQ_MGR[Sequence Manager]:::a2a
        end
        
        subgraph Security_Layer [Security Layer]
            ENCRYPTION[E2E Encryption<br/>AES-256-GCM]:::security
            AUTH[Authentication<br/>X.509 Certificates]:::security
            INTEGRITY[Integrity Check<br/>HMAC-SHA256]:::security
            PKI[PKI Infrastructure<br/>Certificate Authority]:::security
        end
        
        subgraph Transport_Layer [Transport Layer]
            V2X_STACK[V2X Stack<br/>IEEE 802.11p / C-V2X]:::transport
            NETWORK[Network Interface<br/>DSRC / 5G NR]:::transport
        end
        
        Application_Layer --> Protocol_Layer
        Protocol_Layer --> Security_Layer
        Security_Layer --> Transport_Layer
    end

    %% Neighboring Vehicles
    subgraph Vehicle_B [Neighboring Vehicle B]
        direction TB
        
        A2A_CLIENT_B[A2A Client]:::a2a
        INTENT_PROC_B[Intention Processor]:::a2a
        CONTEXT_INT_B[Context Integrator]:::a2a
        LLM_B[LLM Decision Engine]:::vehicle
        
        A2A_CLIENT_B --> INTENT_PROC_B
        INTENT_PROC_B --> CONTEXT_INT_B
        CONTEXT_INT_B --> LLM_B
    end

    subgraph Vehicle_C [Neighboring Vehicle C]
        direction TB
        
        A2A_CLIENT_C[A2A Client]:::a2a
        INTENT_PROC_C[Intention Processor]:::a2a
        CONTEXT_INT_C[Context Integrator]:::a2a
        LLM_C[LLM Decision Engine]:::vehicle
        
        A2A_CLIENT_C --> INTENT_PROC_C
        INTENT_PROC_C --> CONTEXT_INT_C
        CONTEXT_INT_C --> LLM_C
    end

    %% Roadside Unit (Optional)
    subgraph RSU [Roadside Unit - Optional Coordinator]
        RSU_BROKER[MQTT Broker]:::transport
        RSU_VALIDATOR[Intention Validator]:::a2a
        RSU_ARBITER[Conflict Arbiter]:::a2a
    end

    %% Connections
    A2A_CLIENT_A --> |Publish Intention| A2A_Protocol_Stack
    A2A_Protocol_Stack --> |Broadcast| RSU_BROKER
    RSU_BROKER --> |Subscribe| A2A_CLIENT_B
    RSU_BROKER --> |Subscribe| A2A_CLIENT_C
    A2A_CLIENT_B --> |Publish Own Intention| RSU_BROKER
    A2A_CLIENT_C --> |Publish Own Intention| RSU_BROKER
    
    RSU_BROKER --> RSU_VALIDATOR
    RSU_VALIDATOR --> RSU_ARBITER
    RSU_ARBITER -.->|Coordination Advice| RSU_BROKER
```

### A2A Message Format Specification

```json
{
  "message_id": "uuid-v4",
  "timestamp": "2026-01-13T14:30:45.123Z",
  "sender": {
    "vehicle_id": "AV-12345",
    "certificate_hash": "sha256:...",
    "location": {"lat": 37.7749, "lon": -122.4194}
  },
  "intention": {
    "action": "merge_left",
    "natural_language": "I intend to merge left in 3 seconds after the blue sedan passes",
    "reasoning_chain": [
      "Current lane is ending in 50 meters",
      "Safe gap detected in left lane: 25 meters",
      "Traffic regulation requires merge before lane end",
      "Blue sedan approaching at 65 mph, will pass in 2.1 seconds",
      "Merge maneuver can be safely executed after sedan passes"
    ],
    "confidence": 0.92,
    "time_horizon": 3.0,
    "planned_trajectory": [
      {"x": 0, "y": 0, "t": 0.0, "velocity": 60},
      {"x": 15, "y": -0.5, "t": 1.0, "velocity": 58},
      {"x": 30, "y": -1.8, "t": 2.0, "velocity": 57},
      {"x": 45, "y": -3.5, "t": 3.0, "velocity": 60}
    ]
  },
  "safety_constraints": {
    "min_distance_to_vehicles": 15.0,
    "max_acceleration": 2.5,
    "max_deceleration": -3.5,
    "min_time_to_collision": 5.0
  },
  "context": {
    "scenario_type": "highway_merge",
    "traffic_density": "moderate",
    "weather": "clear",
    "visibility": "excellent"
  },
  "signature": "base64-encoded-signature"
}
```

---

## 2. Model Context Protocol (MCP) Architecture

```mermaid
graph TB
    %% Styling
    classDef llm fill:#f3e8ff,stroke:#a855f7,stroke-width:2px,color:black;
    classDef mcp fill:#dbeafe,stroke:#3b82f6,stroke-width:2px,color:black;
    classDef resource fill:#dcfce7,stroke:#22c55e,stroke-width:2px,color:black;
    classDef tool fill:#ffedd5,stroke:#f97316,stroke-width:2px,color:black;
    classDef vehicle fill:#fef3c7,stroke:#f59e0b,stroke-width:2px,color:black;

    %% LLM Clients
    subgraph LLM_Clients [Multi-LLM Clients]
        GPT5[GPT-5 Client]:::llm
        CLAUDE[Claude 4.5 Client]:::llm
        GEMINI[Gemini 3 Client]:::llm
        DEEPSEEK[DeepSeek R1 Client]:::llm
    end

    %% MCP Server
    subgraph MCP_Server [MCP Server - Unified Interface]
        direction TB
        
        subgraph MCP_Core [MCP Core Components]
            PROTOCOL_HANDLER[Protocol Handler]:::mcp
            SESSION_MGR[Session Manager]:::mcp
            AUTH_MGR[Authentication Manager]:::mcp
            CAPABILITY_REG[Capability Registry]:::mcp
        end
        
        subgraph Resource_Layer [Resource Layer]
            direction LR
            
            RES_SENSOR[Sensor Data Resource:<br/>sensor://lidar/point_cloud<br/>sensor://camera/front<br/>sensor://radar/targets]:::resource
            
            RES_MAP[HD Map Resource:<br/>map://current_location<br/>map://route_geometry<br/>map://traffic_signs]:::resource
            
            RES_TRAFFIC[Traffic State Resource:<br/>traffic://nearby_vehicles<br/>traffic://density<br/>traffic://flow_speed]:::resource
            
            RES_RULES[Regulatory Resource:<br/>rules://speed_limits<br/>rules://right_of_way<br/>rules://lane_restrictions]:::resource
            
            RES_SCENARIO[Scenario Library:<br/>scenarios://similar_cases<br/>scenarios://best_practices]:::resource
        end
        
        subgraph Tool_Layer [Tool Layer]
            direction LR
            
            TOOL_PRED[Trajectory Predictor Tool:<br/>predict_trajectory(<br/>  vehicle_state,<br/>  intention,<br/>  time_horizon<br/>)]:::tool
            
            TOOL_COLL[Collision Checker Tool:<br/>check_collision(<br/>  ego_trajectory,<br/>  other_trajectories<br/>)]:::tool
            
            TOOL_ROUTE[Route Planner Tool:<br/>plan_route(<br/>  start, goal,<br/>  constraints<br/>)]:::tool
            
            TOOL_EVAL[Safety Evaluator Tool:<br/>evaluate_safety(<br/>  action,<br/>  context<br/>)]:::tool
            
            TOOL_SIM[Scenario Simulator Tool:<br/>simulate_outcome(<br/>  action_sequence,<br/>  world_state<br/>)]:::tool
        end
        
        subgraph Prompt_Layer [Prompt Template Layer]
            direction LR
            
            PROMPT_EMERGENCY[Emergency Response<br/>Template]:::mcp
            PROMPT_MERGE[Highway Merge<br/>Template]:::mcp
            PROMPT_INTERSECT[Intersection<br/>Template]:::mcp
            PROMPT_PEDESTRIAN[Pedestrian Interaction<br/>Template]:::mcp
        end
    end

    %% Vehicle System Integration
    subgraph Vehicle_Systems [Vehicle System Integrations]
        direction TB
        
        SENSOR_FUSION[Sensor Fusion Module]:::vehicle
        PERCEPTION[Perception Module]:::vehicle
        LOCALIZATION[Localization Module]:::vehicle
        HD_MAP_DB[(HD Map Database)]:::vehicle
        RULE_DB[(Regulatory Database)]:::vehicle
        SCENARIO_DB[(Scenario Database)]:::vehicle
        CONTROL[Control Module]:::vehicle
    end

    %% Connections: LLMs to MCP Server
    GPT5 <-->|MCP Protocol| MCP_Core
    CLAUDE <-->|MCP Protocol| MCP_Core
    GEMINI <-->|MCP Protocol| MCP_Core
    DEEPSEEK <-->|MCP Protocol| MCP_Core

    %% Connections: MCP Server to Resources
    MCP_Core --> Resource_Layer
    RES_SENSOR --> SENSOR_FUSION
    RES_MAP --> HD_MAP_DB
    RES_TRAFFIC --> PERCEPTION
    RES_RULES --> RULE_DB
    RES_SCENARIO --> SCENARIO_DB

    %% Connections: MCP Server to Tools
    MCP_Core --> Tool_Layer
    TOOL_PRED --> PERCEPTION
    TOOL_COLL --> PERCEPTION
    TOOL_ROUTE --> LOCALIZATION
    TOOL_EVAL --> CONTROL
    TOOL_SIM --> SENSOR_FUSION

    %% Connections: MCP Server to Prompts
    MCP_Core --> Prompt_Layer

    %% Example Request Flow
    GEMINI -.->|1. Request Resource<br/>'sensor://lidar'| PROTOCOL_HANDLER
    PROTOCOL_HANDLER -.->|2. Authenticate| AUTH_MGR
    AUTH_MGR -.->|3. Check Capability| CAPABILITY_REG
    CAPABILITY_REG -.->|4. Access Resource| RES_SENSOR
    RES_SENSOR -.->|5. Fetch Data| SENSOR_FUSION
    SENSOR_FUSION -.->|6. Return Point Cloud| RES_SENSOR
    RES_SENSOR -.->|7. Stream to LLM| GEMINI
```

---

## 3. MCP Message Exchange Sequence

```mermaid
sequenceDiagram
    participant LLM as LLM Client (Claude)
    participant MCP as MCP Server
    participant Resource as Resource Provider
    participant Tool as Tool Service
    participant Vehicle as Vehicle System

    %% Initialization
    LLM->>MCP: initialize(protocol_version='2024-11-05')
    MCP-->>LLM: initialized(capabilities, resources, tools, prompts)
    
    %% Resource Request
    Note over LLM: Decision needed for highway merge
    LLM->>MCP: resources/list(filter='traffic')
    MCP-->>LLM: [traffic://nearby_vehicles, traffic://density]
    
    LLM->>MCP: resources/read(uri='traffic://nearby_vehicles')
    MCP->>Resource: fetch_nearby_vehicles()
    Resource->>Vehicle: query_perception_data()
    Vehicle-->>Resource: vehicle_list = [{id, position, velocity, intention}, ...]
    Resource-->>MCP: resource_content(data=vehicle_list)
    MCP-->>LLM: resource_response(content, mime_type='application/json')
    
    %% Tool Invocation
    Note over LLM: Generate candidate merge trajectory
    LLM->>MCP: tools/list(filter='trajectory')
    MCP-->>LLM: [predict_trajectory, check_collision]
    
    LLM->>MCP: tools/call(<br/>  name='predict_trajectory',<br/>  arguments={<br/>    vehicle_state,<br/>    intention='merge_left',<br/>    time_horizon=5<br/>  }<br/>)
    MCP->>Tool: execute_predict_trajectory(args)
    Tool->>Vehicle: run_kinematic_model()
    Vehicle-->>Tool: trajectory_points
    Tool-->>MCP: tool_result(trajectory_points)
    MCP-->>LLM: tool_response(result)
    
    %% Collision Check
    LLM->>MCP: tools/call(<br/>  name='check_collision',<br/>  arguments={<br/>    ego_trajectory,<br/>    other_trajectories<br/>  }<br/>)
    MCP->>Tool: execute_collision_check(args)
    Tool-->>MCP: tool_result(collision_free=True, min_distance=18m)
    MCP-->>LLM: tool_response(result)
    
    %% Prompt Template Request
    LLM->>MCP: prompts/get(name='highway_merge_decision')
    MCP-->>LLM: prompt_template(<br/>  messages=[<br/>    {role:'system', content: template},<br/>    {role:'user', content: scenario}<br/>  ],<br/>  arguments=[vehicle_state, nearby_vehicles]<br/>)
    
    %% LLM Decision
    Note over LLM: Generate decision with augmented context
    LLM->>LLM: inference_with_prompt(augmented_context)
    
    %% Result Communication
    LLM->>MCP: notifications/decision_made(<br/>  action='merge_left',<br/>  confidence=0.94,<br/>  reasoning='Safe gap detected...'<br/>)
    MCP->>Vehicle: execute_action(action)
    Vehicle-->>MCP: ack
```

### MCP Resource Schema Example

```json
{
  "resources": [
    {
      "uri": "traffic://nearby_vehicles",
      "name": "Nearby Vehicles",
      "description": "Real-time information about vehicles within 100m radius",
      "mimeType": "application/json",
      "schema": {
        "type": "array",
        "items": {
          "type": "object",
          "properties": {
            "id": {"type": "string"},
            "position": {
              "type": "object",
              "properties": {
                "x": {"type": "number"},
                "y": {"type": "number"},
                "heading": {"type": "number"}
              }
            },
            "velocity": {"type": "number"},
            "acceleration": {"type": "number"},
            "intention": {"type": "string"},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1}
          }
        }
      }
    }
  ]
}
```

### MCP Tool Schema Example

```json
{
  "tools": [
    {
      "name": "predict_trajectory",
      "description": "Predicts vehicle trajectory given current state and intended action",
      "inputSchema": {
        "type": "object",
        "properties": {
          "vehicle_state": {
            "type": "object",
            "properties": {
              "position": {"type": "object"},
              "velocity": {"type": "number"},
              "heading": {"type": "number"}
            }
          },
          "intention": {"type": "string", "enum": ["accelerate", "brake", "merge_left", "merge_right", "maintain"]},
          "time_horizon": {"type": "number", "minimum": 0.1, "maximum": 10}
        },
        "required": ["vehicle_state", "intention", "time_horizon"]
      },
      "outputSchema": {
        "type": "array",
        "items": {
          "type": "object",
          "properties": {
            "x": {"type": "number"},
            "y": {"type": "number"},
            "t": {"type": "number"},
            "velocity": {"type": "number"}
          }
        }
      }
    }
  ]
}
```

---

## 4. Integrated Architecture: RAG + A2A + MCP

```mermaid
graph TB
    %% Styling
    classDef rag fill:#dcfce7,stroke:#22c55e,stroke-width:2px,color:black;
    classDef a2a fill:#fce7f3,stroke:#ec4899,stroke-width:2px,color:black;
    classDef mcp fill:#dbeafe,stroke:#3b82f6,stroke-width:2px,color:black;
    classDef llm fill:#f3e8ff,stroke:#a855f7,stroke-width:2px,color:black;

    %% RAG System
    subgraph RAG [RAG Knowledge System]
        VDB[(Vector Database:<br/>Traffic Rules,<br/>Scenarios,<br/>HD Maps)]:::rag
        RETRIEVER[Semantic Retriever]:::rag
        RERANKER[Context Re-ranker]:::rag
    end

    %% MCP Server
    subgraph MCP [MCP Server]
        RESOURCES[Resources:<br/>Sensors, Maps,<br/>Traffic State]:::mcp
        TOOLS[Tools:<br/>Trajectory Predictor,<br/>Collision Checker]:::mcp
        PROMPTS[Prompt Templates:<br/>Merge, Intersection,<br/>Emergency]:::mcp
    end

    %% A2A Protocol
    subgraph A2A [A2A Communication]
        INTENT_BROAD[Intention Broadcaster]:::a2a
        INTENT_RCV[Intention Receiver]:::a2a
        NEGO[Negotiation Manager]:::a2a
    end

    %% LLM Engine
    subgraph LLM_ENGINE [Multi-LLM Decision Engine]
        ROUTER[Adaptive Router]:::llm
        GPT[GPT-5]:::llm
        CLAUDE[Claude 4.5]:::llm
        GEMINI[Gemini 3]:::llm
        FUSION[Decision Fusion]:::llm
    end

    %% Flow
    INTENT_RCV -->|Neighbor Intentions| ROUTER
    MCP --> |Vehicle Context| ROUTER
    RAG --> |Domain Knowledge| ROUTER
    
    ROUTER --> GPT
    ROUTER --> CLAUDE
    ROUTER --> GEMINI
    
    GPT --> FUSION
    CLAUDE --> FUSION
    GEMINI --> FUSION
    
    FUSION --> INTENT_BROAD
    FUSION --> |Planned Action| TOOLS
    
    TOOLS --> |Validation| FUSION
```

### Key Integration Points

1. **RAG ↔ MCP**: Knowledge bases exposed as MCP resources (`rules://`, `scenarios://`)
2. **A2A ↔ RAG**: Neighbor intentions stored in vector DB for similarity search
3. **MCP ↔ LLM**: Standardized tool/resource access across all LLM providers
4. **A2A ↔ LLM**: Natural language intentions directly consumable by LLMs

---

## Architecture Benefits Summary

### 1. Modularity
- **RAG**: Independent knowledge management layer
- **MCP**: Decoupled vehicle interface
- **A2A**: Standardized inter-vehicle communication
- **LLM**: Hot-swappable model selection

### 2. Scalability
- RAG vector databases: Billions of embeddings
- MCP: Distributed server architecture
- A2A: MQTT pub/sub for broadcast efficiency
- LLM: Multi-model parallel inference

### 3. Reusability
- RAG pipelines: Transferable across AV platforms
- MCP resources/tools: Shared component library
- A2A protocol: Vendor-agnostic communication
- Prompts: Scenario templates for rapid deployment

### 4. Real-Time Performance
- RAG: Cached embeddings + HNSW search (<5ms)
- MCP: Local resource access (<10ms)
- A2A: QoS 2 MQTT (<50ms latency)
- LLM: Model routing (95ms-300ms based on urgency)

### 5. Safety & Compliance
- RAG: Auditable knowledge sources with citations
- MCP: Safety validator tools
- A2A: End-to-end encrypted intentions
- LLM: Multi-model consensus for critical decisions

---

*This architecture enables production-ready, scalable deployment of LLM-based autonomous vehicle systems with minimal vendor lock-in and maximum reusability.*
