import { GoogleGenAI, Type } from "@google/genai";
import { CarState, AIResponse, CarId, TrafficLightPhase, VehicleType, Scenario, RoadLayout, MapData, SimulationLog } from "../types";
import { INTERSECTION_CENTER, BASE_SPEED, T_STEM_X, T_MAIN_Y } from "../constants";

const initGenAI = () => {
  if (!process.env.API_KEY) {
    throw new Error("API_KEY environment variable is missing.");
  }
  return new GoogleGenAI({ apiKey: process.env.API_KEY });
};

// --- CACHING SYSTEM ---
const decisionCache = new Map<string, AIResponse>();

// Context-aware distance calculation
const getConflictPoint = (scenario: Scenario) => {
  if (scenario === Scenario.T_JUNCTION_MERGE) {
    return { x: T_STEM_X, y: T_MAIN_Y };
  }
  if (scenario === Scenario.AI_VS_JAYWALKER) {
    return { x: 300, y: 305 };
  }
  return INTERSECTION_CENTER;
};

const dist = (c: CarState, center: { x: number, y: number }) =>
  Math.sqrt(Math.pow(c.position.x - center.x, 2) + Math.pow(c.position.y - center.y, 2));

interface VehicleTelemetry {
  id: CarId;
  type: VehicleType;
  axis: string;
  laneId: number;
  distance: number;
  speed: number;
  tti: number;
  intention: string;
  x: number;
  y: number;
}

// Calculate Collision Probability (Agent Observation)
const calculateCollisionRisk = (telemetry: VehicleTelemetry[], scenario: Scenario): string => {
  if (telemetry.length < 2) return "LOW";

  let minTimeGap = Infinity;
  let conflictingPairs = 0;
  let collisionCourse = false;
  let pedestrianAtRisk = false;

  for (let i = 0; i < telemetry.length; i++) {
    const t1 = telemetry[i];
    if (!t1) continue;

    // --- VRU (Pedestrian) Logic ---
    if (t1.type === VehicleType.PEDESTRIAN) {
      const car = telemetry.find(t => t.type === VehicleType.CAR);
      if (car) {
        const isClear = t1.y < (car.y - 30);
        if (!isClear && t1.distance < 150) {
          pedestrianAtRisk = true;
        }
      }
    }

    for (let j = i + 1; j < telemetry.length; j++) {
      const t2 = telemetry[j];
      if (!t2) continue;

      // 1. INTERSECTION/MERGE CONFLICT
      if (!scenario.includes('HIGHWAY')) {
        if (t1.axis !== t2.axis || t1.type === VehicleType.PEDESTRIAN || t2.type === VehicleType.PEDESTRIAN) {
          conflictingPairs++;
          const timeGap = Math.abs(t1.tti - t2.tti);
          if (timeGap < minTimeGap) minTimeGap = timeGap;

          const closeProximity = t1.distance < 400 && t2.distance < 400;
          const approaching = t1.tti < 200 && t2.tti < 200;

          if ((approaching || closeProximity) && timeGap < 30) collisionCourse = true;
        }
      }

      // 2. HIGHWAY CONFLICT
      if (scenario.includes('HIGHWAY') && t1.laneId > 0 && t1.laneId === t2.laneId) {
        const distDiff = Math.abs(t1.x - t2.x);
        if (distDiff < 200) return `CRITICAL_REAR_END (Lane ${t1.laneId})`;
      }
    }
  }

  if (pedestrianAtRisk) return "CRITICAL_VRU_PRESENCE";
  if (scenario.includes('HIGHWAY')) return "LOW (Highway Flow)";
  if (conflictingPairs === 0) return "LOW (Parallel)";
  if (collisionCourse) return `CRITICAL_COLLISION_COURSE (Gap: ${minTimeGap.toFixed(1)}f)`;
  return `MEDIUM (Gap: ${minTimeGap.toFixed(1)}f)`;
};

const getHeuristicDecision = (cars: CarState[], currentLightPhase: TrafficLightPhase, risk: string, scenario: Scenario): AIResponse => {
  // Determine optimal traffic light phase based on scenario and risk
  let newLightPhase = currentLightPhase;

  // 4-CAR AI INTERSECTION SCENARIO: Coordinate all 4 cars with priority system
  if (scenario === Scenario.WITH_AI_4_CARS) {
    const carA = cars.find(c => c.id === 'A'); // Horizontal (East)
    const carB = cars.find(c => c.id === 'B'); // Vertical (South)
    const carC = cars.find(c => c.id === 'C'); // Horizontal (West)
    const carD = cars.find(c => c.id === 'D'); // Vertical (North)
    
    if (carA && carB && carC && carD) {
      // Calculate distances and times to intersection for all 4 cars
      const distA = Math.abs(carA.position.x - INTERSECTION_CENTER.x);
      const distB = Math.abs(carB.position.y - INTERSECTION_CENTER.y);
      const distC = Math.abs(carC.position.x - INTERSECTION_CENTER.x);
      const distD = Math.abs(carD.position.y - INTERSECTION_CENTER.y);
      
      const speedA = Math.abs(carA.velocity.x) || BASE_SPEED;
      const speedB = Math.abs(carB.velocity.y) || BASE_SPEED;
      const speedC = Math.abs(carC.velocity.x) || BASE_SPEED;
      const speedD = Math.abs(carD.velocity.y) || BASE_SPEED;
      
      const timeA = distA / speedA;
      const timeB = distB / speedB;
      const timeC = distC / speedC;
      const timeD = distD / speedD;
      
      // Check which cars have passed the intersection
      const carAPassed = carA.position.x > INTERSECTION_CENTER.x + 100;
      const carBPassed = carB.position.y > INTERSECTION_CENTER.y + 100;
      const carCPassed = carC.position.x < INTERSECTION_CENTER.x - 100;
      const carDPassed = carD.position.y < INTERSECTION_CENTER.y - 100;
      
      // Create priority queue based on time-to-intersection (closer = higher priority)
      const carPriorities = [
        { id: 'A' as CarId, time: timeA, dist: distA, passed: carAPassed, isHorizontal: true },
        { id: 'B' as CarId, time: timeB, dist: distB, passed: carBPassed, isHorizontal: false },
        { id: 'C' as CarId, time: timeC, dist: distC, passed: carCPassed, isHorizontal: true },
        { id: 'D' as CarId, time: timeD, dist: distD, passed: carDPassed, isHorizontal: false },
      ].filter(c => !c.passed) // Only consider cars that haven't passed
       .sort((a, b) => a.time - b.time); // Sort by time (closest first)
      
      // If all cars have passed, maintain
      if (carPriorities.length === 0) {
        return {
          decisions: [
            { carId: 'A', action: 'maintain' },
            { carId: 'B', action: 'maintain' },
            { carId: 'C', action: 'maintain' },
            { carId: 'D', action: 'maintain' }
          ],
          trafficLightPhase: TrafficLightPhase.ALL_RED,
          reasoning: `✅ All cars cleared intersection safely.`
        };
      }
      
      // Get the priority car (first in queue)
      const priorityCar = carPriorities[0];
      
      // Determine traffic light phase based on priority car's direction
      const targetPhase = priorityCar.isHorizontal 
        ? TrafficLightPhase.HORIZONTAL_GREEN 
        : TrafficLightPhase.VERTICAL_GREEN;
      
      // Build decisions: priority car accelerates, others brake or maintain based on direction
      const decisions = [
        { 
          carId: 'A' as CarId, 
          action: carAPassed ? 'maintain' : (priorityCar.isHorizontal ? 'accelerate' : 'brake') 
        },
        { 
          carId: 'B' as CarId, 
          action: carBPassed ? 'maintain' : (!priorityCar.isHorizontal ? 'accelerate' : 'brake') 
        },
        { 
          carId: 'C' as CarId, 
          action: carCPassed ? 'maintain' : (priorityCar.isHorizontal ? 'accelerate' : 'brake') 
        },
        { 
          carId: 'D' as CarId, 
          action: carDPassed ? 'maintain' : (!priorityCar.isHorizontal ? 'accelerate' : 'brake') 
        },
      ];
      
      // Find which cars are in the priority direction but should wait (further away)
      const priorityDirection = priorityCar.isHorizontal ? 'horizontal' : 'vertical';
      const sameDirCars = carPriorities.filter(c => c.isHorizontal === priorityCar.isHorizontal);
      
      // If multiple cars in same direction, let only the closest one go
      if (sameDirCars.length > 1) {
        sameDirCars.slice(1).forEach(waitingCar => {
          const decisionIndex = decisions.findIndex(d => d.carId === waitingCar.id);
          if (decisionIndex !== -1 && waitingCar.dist > 100) {
            decisions[decisionIndex].action = 'maintain'; // Maintain safe distance
          }
        });
      }
      
      return {
        decisions,
        trafficLightPhase: targetPhase,
        reasoning: `🚗 4-Car AI: ${priorityCar.id} has priority (${priorityDirection}, dist: ${priorityCar.dist.toFixed(0)}px). Others coordinating.`
      };
    }
  }

  // INTERSECTION AI SCENARIO: Coordinate cars to avoid collision
  if (scenario === Scenario.WITH_AI_2_CARS || scenario === Scenario.REAL_WORLD_LOCATION_AI) {
    const carA = cars.find(c => c.id === 'A');
    const carB = cars.find(c => c.id === 'B');
    
    if (carA && carB) {
      const distA = Math.abs(carA.position.x - INTERSECTION_CENTER.x);
      const distB = Math.abs(carB.position.y - INTERSECTION_CENTER.y);
      
      // Check if Car A has passed the intersection
      const carAPassed = carA.position.x > INTERSECTION_CENTER.x + 100;
      // Check if Car B has passed the intersection
      const carBPassed = carB.position.y > INTERSECTION_CENTER.y + 100;
      
      // If Car A has passed, let Car B proceed
      if (carAPassed) {
        return {
          decisions: [
            { carId: 'A', action: 'maintain' },
            { carId: 'B', action: 'accelerate' }
          ],
          trafficLightPhase: TrafficLightPhase.VERTICAL_GREEN,
          reasoning: `✅ Car A cleared intersection. Car B safe to proceed.`
        };
      }
      
      // If Car B has passed, let Car A proceed
      if (carBPassed) {
        return {
          decisions: [
            { carId: 'A', action: 'accelerate' },
            { carId: 'B', action: 'maintain' }
          ],
          trafficLightPhase: TrafficLightPhase.HORIZONTAL_GREEN,
          reasoning: `✅ Car B cleared intersection. Car A safe to proceed.`
        };
      }
      
      // Both cars approaching - coordinate based on who will arrive first
      // Calculate time to intersection based on distance and speed
      const speedA = Math.abs(carA.velocity.x) || 3; // Default speed if stopped
      const speedB = Math.abs(carB.velocity.y) || 3;
      const timeA = distA / speedA;
      const timeB = distB / speedB;
      
      // Prioritize the car that will arrive first (or is closer)
      if (timeA < timeB || distA < distB) {
        // Car A arrives first - let A go, stop B
        return {
          decisions: [
            { carId: 'A', action: 'accelerate' },
            { carId: 'B', action: 'brake' }
          ],
          trafficLightPhase: TrafficLightPhase.HORIZONTAL_GREEN,
          reasoning: `🚗 AI Coordination: Car A has priority (dist: ${distA.toFixed(0)}px). Car B waiting.`
        };
      } else {
        // Car B arrives first - let B go, stop A
        return {
          decisions: [
            { carId: 'A', action: 'brake' },
            { carId: 'B', action: 'accelerate' }
          ],
          trafficLightPhase: TrafficLightPhase.VERTICAL_GREEN,
          reasoning: `🚗 AI Coordination: Car B has priority (dist: ${distB.toFixed(0)}px). Car A waiting.`
        };
      }
    }
  }

  // Smart traffic light phase selection for fallback
  if (!scenario.includes('HIGHWAY')) {
    // Count cars by direction
    const verticalCars = cars.filter(c => c.id === 'B' || c.id === 'D' || Math.abs(c.velocity.y) > 0.1);
    const horizontalCars = cars.filter(c => c.id === 'A' || c.id === 'C' || (Math.abs(c.velocity.x) > 0.1 && Math.abs(c.velocity.y) < 0.1));

    // Check distances to intersection
    const verticalClosest = Math.min(...verticalCars.map(c => Math.abs(c.position.y - INTERSECTION_CENTER.y)));
    const horizontalClosest = Math.min(...horizontalCars.map(c => Math.abs(c.position.x - INTERSECTION_CENTER.x)));

    // If critical risk, go to ALL_RED
    if (risk.includes('CRITICAL')) {
      newLightPhase = TrafficLightPhase.ALL_RED;
    }
    // Prioritize the direction with closer vehicles
    else if (verticalClosest < horizontalClosest && verticalClosest < 150) {
      newLightPhase = TrafficLightPhase.VERTICAL_GREEN;
    } else if (horizontalClosest < 150) {
      newLightPhase = TrafficLightPhase.HORIZONTAL_GREEN;
    }
    // Cycle if vehicles are far
    else if (currentLightPhase === TrafficLightPhase.ALL_RED) {
      newLightPhase = verticalCars.length >= horizontalCars.length
        ? TrafficLightPhase.VERTICAL_GREEN
        : TrafficLightPhase.HORIZONTAL_GREEN;
    }
  }

  const decisions = cars.map(car => {
    let action: any = 'maintain';
    const isVertical = car.id === 'B' || car.id === 'D' || Math.abs(car.velocity.y) > 0.1;

    if (scenario.includes('HIGHWAY')) {
      if (car.intention.includes('EMERGENCY')) return { carId: car.id, action: 'accelerate' };
      if (car.intention.includes('Slow Lane') && risk.includes('REAR_END')) return { carId: car.id, action: 'lane_right' };
      if (car.intention.includes('Overtake')) return { carId: car.id, action: 'lane_left' };
      return { carId: car.id, action: 'accelerate' };
    }

    if (car.intention.includes('Merging')) return { carId: car.id, action: risk.includes('CRITICAL') ? 'brake' : 'accelerate' };
    if (risk.includes('CRITICAL')) return { carId: car.id, action: 'brake' };

    // Signal Compliance
    if (newLightPhase === TrafficLightPhase.ALL_RED) action = 'brake';
    else if (isVertical && newLightPhase === TrafficLightPhase.HORIZONTAL_GREEN) action = 'brake';
    else if (!isVertical && newLightPhase === TrafficLightPhase.VERTICAL_GREEN) action = 'brake';
    else action = 'accelerate';

    return { carId: car.id, action };
  });

  return { decisions, trafficLightPhase: newLightPhase, reasoning: "⚠ QUOTA EXCEEDED. Using Smart Fallback." };
};

// --- REAL WORLD MAP INTEGRATION ---
export const fetchRealWorldContext = async (locationQuery: string): Promise<MapData> => {
  const ai = initGenAI();
  const systemInstruction = `
    You are a Traffic Simulation Engineer.
    Your goal is to configure a 2D simulation based on real-world map data.
    
    1. Use the 'googleMaps' tool to find the location.
    2. Analyze the road layout (Is it an intersection? A highway? A small street?).
    3. Analyze traffic and pedestrians (Is it crowded? Fast?).
    4. Map this to simulation parameters:
       - Layout: CROSSROAD (Default/Intersection), HIGHWAY (Freeway/Motorway), T_JUNCTION.
       - Speed: 1 (Congested/Slow) to 8 (Fast/Highway).
       - Pedestrians: true/false.

    Return strictly a JSON object with no markdown formatting.
    Format:
    {
        "locationName": "string",
        "description": "string",
        "detectedLayout": "CROSSROAD" | "HIGHWAY" | "T_JUNCTION",
        "recommendedSpeed": number,
        "hasPedestrians": boolean
    }
  `;

  try {
    const response = await ai.models.generateContent({
      model: "gemini-2.5-flash", // Sticking to Flash for robust tool usage
      contents: `Configure simulation for: "${locationQuery}"`,
      config: {
        systemInstruction,
        tools: [{ googleMaps: {} }],
        // responseMimeType and responseSchema removed to avoid 400 error with tools
      },
    });

    let jsonText = response.text || "{}";
    // Clean markdown code blocks manually
    jsonText = jsonText.replace(/```json/g, '').replace(/```/g, '').trim();

    const result = JSON.parse(jsonText);

    // Extract map URI from grounding if available
    const groundingChunk = response.candidates?.[0]?.groundingMetadata?.groundingChunks?.find(c => c.web?.uri || c.retrievedContext?.uri);
    const uri = groundingChunk?.web?.uri || groundingChunk?.retrievedContext?.uri;

    return {
      ...result,
      detectedLayout: result.detectedLayout as RoadLayout,
      googleMapUri: uri
    };
  } catch (error) {
    console.error("Map Fetch Error:", error);
    throw new Error("Failed to fetch map data");
  }
};

export const getTrafficDecision = async (
  cars: CarState[],
  currentLightPhase: TrafficLightPhase,
  scenario: Scenario
): Promise<AIResponse> => {
  const conflictPoint = getConflictPoint(scenario);

  // 1. Telemetry
  const telemetry: VehicleTelemetry[] = cars.map(c => {
    const d = dist(c, conflictPoint);
    const speed = Math.max(Math.hypot(c.velocity.x, c.velocity.y), 0.0);
    const effectiveSpeed = (speed < 0.1 && d < 400) ? BASE_SPEED : Math.max(speed, 0.1);
    const tti = Math.round(d / effectiveSpeed);

    let axis = 'Horizontal';
    if (c.id === 'B' || c.id === 'D' || (Math.abs(c.velocity.y) > 0.1) || c.id === 'P1') axis = 'Vertical';

    let laneId = 0;
    if (axis === 'Horizontal' && scenario.includes('HIGHWAY')) {
      if (c.position.y < 265) laneId = 1;
      else if (c.position.y < 335) laneId = 2;
      else laneId = 3;
    }

    return {
      id: c.id,
      type: c.type,
      axis,
      laneId,
      distance: Math.round(d),
      speed: parseFloat(speed.toFixed(1)),
      tti: tti,
      intention: c.intention,
      x: c.position.x,
      y: c.position.y
    };
  });

  const globalRisk = calculateCollisionRisk(telemetry, scenario);

  // 2. Cache
  const telemetryHash = telemetry
    .map(t => `${t.id}:${t.intention}:${Math.round(t.tti / 10) * 10}`)
    .sort()
    .join('|');
  const cacheKey = `${scenario}|${currentLightPhase}|${globalRisk}|${telemetryHash}`;

  if (decisionCache.has(cacheKey)) {
    const cached = decisionCache.get(cacheKey)!;
    return { ...cached, reasoning: `⚡ (Memory) ${cached.reasoning}` };
  }

  // 3. AI
  try {
    const ai = initGenAI();
    const systemInstruction = `
    You are the Multi-Agent Simulation Engine.
    
    PROTOCOLS:
    1. EMERGENCY YIELD (Priority 1):
       - IF rear car Intention="EMERGENCY" -> Front car MUST YIELD (lane_right/lane_left).
       - Emergency car ACCELERATES.
    
    2. VRU PROTECTION (Priority 0): 
       - Risk "CRITICAL_VRU_PRESENCE" -> BRAKE immediately.
       - VRU CLEARANCE: If Risk drops to "LOW" (Pedestrian cleared path) -> ACCELERATE/RESUME.
    
    3. HIGHWAY OVERTAKE:
       - If Risk="CRITICAL_REAR_END" -> Rear Car Overtakes (lane_left).
       
    4. T-JUNCTION MERGE:
       - If Risk CRITICAL (Main road car close) -> Merging car BRAKES.
       - Else -> Merging car ACCELERATES (Enter junction).

    5. PROACTIVE MERGE AVOIDANCE (Scenario: MERGE_WITH_AI):
       - Scenario: Leader (Ahead) is merging into Follower's lane and decelerating.
       - Follower Action: If Follower is fast enough to pass safely -> ACCELERATE (Proactive).
       - If Follower is too close -> BRAKE (Reactive).
       - Goal: Demonstrate proactive acceleration to avoid collision.

    6. INTERSECTION (COLLISION AVOIDANCE):
       - If Global Risk is CRITICAL_COLLISION_COURSE -> Force VERTICAL_GREEN.
       - Horizontal Cars -> BRAKE.
       - Vertical Cars -> ACCELERATE.

    SCENARIO: Jaywalker Clearance
    INPUT: Risk: LOW (VRU Cleared), Car A (Stopped)
    REASONING: Pedestrian has left the danger zone. Safe to proceed.
    OUTPUT: { "decisions": [{"carId":"A","action":"accelerate"}], ... }
    `;

    const prompt = `
    SCENARIO: ${scenario}
    CURRENT STATE:
    Traffic Light: ${currentLightPhase}
    Risk: ${globalRisk}
    Telemetry: ${JSON.stringify(telemetry)}
    
    Generate JSON actions.
    `;

    const response = await ai.models.generateContent({
      model: "gemini-2.5-flash-lite", // USE FLASH-LITE for low latency traffic decisions
      contents: prompt,
      config: {
        systemInstruction,
        temperature: 0.1,
        responseMimeType: "application/json",
        responseSchema: {
          type: Type.OBJECT,
          properties: {
            decisions: {
              type: Type.ARRAY,
              items: {
                type: Type.OBJECT,
                properties: {
                  carId: { type: Type.STRING },
                  action: { type: Type.STRING, enum: ["accelerate", "brake", "maintain", "lane_left", "lane_right"] }
                },
                required: ["carId", "action"]
              }
            },
            trafficLightPhase: { type: Type.STRING, enum: ["VERTICAL_GREEN", "HORIZONTAL_GREEN", "ALL_RED", "FLASHING_RED"] },
            reasoning: { type: Type.STRING },
          },
          required: ["decisions", "trafficLightPhase", "reasoning"],
        },
      },
    });

    const result = JSON.parse(response.text!) as AIResponse;
    decisionCache.set(cacheKey, result);
    return result;

  } catch (error: any) {
    console.warn("AI Unavailable:", error.message);
    return getHeuristicDecision(cars, currentLightPhase, globalRisk, scenario);
  }
};

// --- SAFETY ANALYSIS REPORT ---
export const analyzeSimulationLogs = async (logs: SimulationLog[], scenario: Scenario): Promise<string> => {
  const ai = initGenAI();
  const relevantLogs = logs.filter(l => l.source === 'AI' || l.message.includes('CRITICAL') || l.message.includes('Completed') || l.message.includes('Setting'));

  const systemInstruction = `
    You are a Senior Safety Analyst for Autonomous Vehicles.
    Your task is to review simulation logs and produce a 'Safety Impact Report'.
    
    Review Criteria:
    1. **Protocol Adherence**: Did the agents follow safety rules?
    2. **Critical Incidents**: Were there crashes or near-misses?
    3. **Efficiency**: Was traffic flow optimized?

    Output strictly in Markdown format.
  `;

  const prompt = `
    SCENARIO: ${scenario}
    LOGS:
    ${relevantLogs.map(l => `[${l.timestamp}] [${l.source}] ${l.message}`).join('\n')}
  `;

  try {
    const response = await ai.models.generateContent({
      model: "gemini-3-pro-preview", // USE PRO for complex reasoning
      contents: prompt,
      config: {
        systemInstruction,
        thinkingConfig: { thinkingBudget: 32768 } // ENABLE THINKING MODE
      }
    });

    return response.text || "Report generation failed.";
  } catch (error) {
    console.error("Analysis Error:", error);
    return "Failed to generate safety report.";
  }
};

// --- AI CHATBOT ---
export const getChatResponse = async (
  userMessage: string,
  history: { role: 'user' | 'model'; text: string }[],
  context: any
): Promise<string> => {
  const ai = initGenAI();

  // Format context for the model
  const contextString = `
      CURRENT SIMULATION STATE:
      Scenario: ${context.scenario}
      Traffic Light: ${context.trafficLight}
      Vehicles: ${JSON.stringify(context.cars.map((c: any) => ({
    id: c.id,
    type: c.type,
    pos: [Math.round(c.position.x), Math.round(c.position.y)],
    speed: Math.hypot(c.velocity.x, c.velocity.y).toFixed(1),
    intention: c.intention
  })))}
      Recent Logs: ${JSON.stringify(context.logs.slice(-5))}
    `;

  const systemInstruction = `You are the AutoDrive AI Assistant.
    Your goal is to help users understand the autonomous driving simulation, analyze vehicle behavior, and debug issues.
    You have access to the real-time simulation state provided above.
    
    Guidelines:
    - Be concise and technical but accessible.
    - Reference specific cars (e.g., Car A, Car B) and their intentions.
    - Explain *why* a collision happened or was avoided based on the logs and state.
    - If the user asks about general driving rules, answer generally.
    `;

  const contents = [
    ...history.map(msg => ({
      role: msg.role,
      parts: [{ text: msg.text }]
    })),
    {
      role: 'user',
      parts: [{ text: `[SYSTEM CONTEXT]\n${contextString}\n\n[USER QUESTION]\n${userMessage}` }]
    }
  ];

  try {
    const response = await ai.models.generateContent({
      model: "gemini-3-pro-preview", // USE PRO for smart chat
      contents: contents,
      config: {
        systemInstruction,
        thinkingConfig: { thinkingBudget: 32768 } // ENABLE THINKING MODE
      }
    });
    return response.text || "I couldn't process that.";
  } catch (e) {
    console.error("Chat Error", e);
    return "Error connecting to AI Assistant.";
  }
};