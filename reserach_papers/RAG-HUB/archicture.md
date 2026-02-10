graph TB
    %% --- Styling Definitions ---
    classDef blue fill:#dbeafe,stroke:#3b82f6,stroke-width:1px,color:black;
    classDef orange fill:#ffedd5,stroke:#f97316,stroke-width:1px,color:black;
    classDef green fill:#dcfce7,stroke:#22c55e,stroke-width:1px,color:black;
    classDef purple fill:#f3e8ff,stroke:#a855f7,stroke-width:1px,color:black;
    classDef grey fill:#f3f4f6,stroke:#6b7280,stroke-width:1px,color:black;
    classDef icon fill:none,stroke:none,color:black,font-weight:bold;

    %% --- ROW 1: DATA INGESTION (Blue) ---
    subgraph Ingestion_Flow [Data Ingestion]
        direction LR
        DOC_ICON(Input Document):::icon
        SC(Source Connectors):::blue
        RF(Raw File):::blue
        SL(Source Loaders):::blue
        CH(Chunking):::blue
        EM(Embedding):::blue
        VEC(Vectors):::blue
        
        %% Connections
        DOC_ICON --> SC --> RF --> SL --> CH --> EM --> VEC
        
        %% Hanging Nodes (Attributes)
        EM_OFF(Offline):::blue --- EM
        EM_ON(Online):::blue --- EM
        VEC_SP(Sparse):::blue --- VEC
        VEC_DE(Dense):::blue --- VEC
    end

    %% --- ROW 2: RETRIEVAL (Orange) ---
    subgraph Retrieval_Flow [Retrieval]
        direction LR
        USER_ICON(User Query):::icon
        IN(Input)
        QO(Query Optimization):::orange
        EM_MOD(Embedding Model):::orange
        SEARCH(Searching):::orange
        VDB[(Vector Data Base)]:::grey
        RERANK(Re Ranking):::orange
        
        %% Connections
        USER_ICON --> IN --> QO --> EM_MOD --> SEARCH --> VDB --> RERANK
        
        %% Hanging Nodes (Attributes)
        QO_QR(Query Routing):::orange --- QO
        QO_QT(Query Transformation):::orange --- QO
        
        SEARCH_SEM(Semantic):::orange --- SEARCH
        SEARCH_KEY(Keyword):::orange --- SEARCH
        SEARCH_HYB(Hybrid):::orange --- SEARCH
        
        VDB_ON(Online):::orange --- VDB
        VDB_SH(Self Hosted):::orange --- VDB
        VDB_IM(In memory):::orange --- VDB
        
        RERANK_MB(Model based Re Ranking):::orange --- RERANK
        RERANK_LOG(Logical Ranking):::orange --- RERANK
    end

    %% Connecting Ingestion to Database
    VEC -->|Store| VDB

    %% --- ROW 3: AUGMENTATION & GENERATION (Green & Purple) ---
    %% Note: In the image, this flows right-to-left. 
    %% In Mermaid, we link them logically, and the layout engine handles placement.
    
    subgraph Gen_Flow [Augmentation & Generation]
        direction RL
        
        %% Augmentation (Green)
        PROMPT_REL(Prompt + Query Relevant Content):::green
        GROUND(Grounding):::green
        
        %% Generation (Purple)
        PT(Prompt Techniques):::purple
        LLM(Large Language Model):::purple
        SEC(Security):::purple
        OUT(Output):::purple
        EVAL(Evaluate):::purple
        
        %% Connections (Defined logically for flow)
        RERANK --> PROMPT_REL
        PROMPT_REL --> GROUND
        GROUND --> PT
        PT --> LLM
        LLM --> SEC
        SEC --> OUT
        OUT --> EVAL
        
        %% Hanging Nodes (Attributes)
        PT_COT(Chain of thoughts):::purple --- PT
        PT_TOT(Tree of thoughts):::purple --- PT
        PT_REA(React):::purple --- PT
        
        LLM_ON(Online):::purple --- LLM
        LLM_OFF(Offline):::purple --- LLM
        
        SEC_GR(Guardrails):::purple --- SEC
        
        EVAL_TRU(Trulens):::purple --- EVAL
    end













mix ofboth 


graph LR
    %% --- Styling Definitions ---
    classDef sensors fill:#ffe6cc,stroke:#d79b00,stroke-width:2px,color:black;
    classDef blue fill:#dae8fc,stroke:#6c8ebf,stroke-width:2px,color:black;
    classDef green fill:#d5e8d4,stroke:#82b366,stroke-width:2px,color:black;
    classDef purple fill:#e1d5e7,stroke:#9673a6,stroke-width:2px,color:black;
    classDef red fill:#f8cecc,stroke:#b85450,stroke-width:2px,color:black;
    classDef darkRed fill:#ea6b66,stroke:#b85450,stroke-width:2px,color:black;
    classDef external fill:#ffe6cc,stroke:#d79b00,stroke-width:2px,color:black;
    classDef cloud fill:#e1f5fe,stroke:#00acc1,stroke-width:2px,color:black;
    classDef container fill:none,stroke:#333,stroke-width:2px,color:black,stroke-dasharray: 0;

    %% --- MAIN CONTAINER: VEHICLE ONBOARD SYSTEM ---
    subgraph Vehicle_System [Vehicle Onboard System]
        direction TB

        %% -- Top Row: Comms & System Ops --
        subgraph Comms_Ops [Comms & System Operations]
            direction LR
            V2V_INT(V2V Intent Exchange MQTT<br/>Share Rate + Latent + QoS):::purple
            MODEL_MGR(Model Manager<br/>ONNX/TensorRT Runtime):::red
            FAILOVER(Failover & Fallback Manager):::red
            TELEMETRY(Telemetry Logger Local):::red
        end

        %% -- Middle Row: Main Pipeline --
        %% Note: We use a subgraph to force alignment, though edges define the flow
        subgraph Pipeline [Main Processing Pipeline]
            direction LR
            SENSORS(Sensors<br/>LiDAR + Radar + Camera<br/>+ GPS):::sensors
            PERCEPTION(Perception<br/>Object Detection + Map<br/>Fusion):::blue
            STATE_AUG(State Augmentation<br/>Delay + Last Action +<br/>Neighbor Info):::blue
            
            %% AI Core Subgraph
            subgraph AI_Core [AI Core]
                direction LR
                DT(Decision Transformer DT<br/>Predict Rate + Intent):::green
                SAMPLER(Distributional Sampler<br/>MCTS<br/>Generate Proposed Action):::green
            end

            SAFETY(Safety Shield CSP<br/>Validate or Correct Action):::red
            CONTROLS(Low-level Control &<br/>Actuators):::darkRed
        end
    end

    %% --- EXTERNAL SYSTEMS ---
    subgraph External_Systems [External Systems]
        direction TB
        NEIGHBOR(Neighbor Vehicles<br/>V2V Intent Exchange):::external
        EDGE_RSU(Edge RSU<br/>Time Sync & PKI):::external
        CLOUD(Cloud/MLOps<br/>Training + OTA Updates):::cloud
    end

    %% --- CONNECTIONS & FLOW ---

    %% Main Pipeline Flow
    SENSORS --> PERCEPTION
    PERCEPTION --> STATE_AUG
    STATE_AUG --> DT
    DT --> SAMPLER
    SAMPLER --> SAFETY
    SAFETY --> CONTROLS
    CONTROLS --> TELEMETRY

    %% Comms & Ops Interactions
    MODEL_MGR --> DT
    FAILOVER --> DT
    FAILOVER --> SAFETY
    V2V_INT --> STATE_AUG

    %% External Connections
    NEIGHBOR <-->|V2V MQTT Packets| V2V_INT
    EDGE_RSU <-->|Edge Sync / Updates| DT
    EDGE_RSU <-->|Internet Secure Link| CLOUD
    
    %% Telemetry/OTA (Dotted lines)
    CLOUD -.->|Telemetry Upload / OTA| VEHICLE_BOUNDARY_GHOST[ ] 
    %% (Styling trick: Connecting cloud to the system area generally)
    
    %% Specific links for clarity if ghost node is confusing
    CLOUD -.-> TELEMETRY

    %% Link adjustments to match the visual layout better
    linkStyle default stroke-width:1px,fill:none,stroke:black;