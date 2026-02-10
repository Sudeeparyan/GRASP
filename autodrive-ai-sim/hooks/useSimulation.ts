
import { useEffect, useRef, useCallback, useReducer } from 'react';
import { CarState, Scenario, SimulationLog, TrafficLightPhase, ViewOptions, CarId, MapData, VehicleType, RoadLayout } from '../types';
import { checkAllCollisions, updateCarPhysics } from '../utils/physics';
import { 
  CANVAS_WIDTH, 
  CANVAS_HEIGHT, 
  AI_INTERVAL_HIGHWAY, 
  AI_INTERVAL_INTERSECTION,
  BOUNDS_BUFFER,
  CAR_WIDTH,
  CAR_HEIGHT,
  INTERSECTION_CENTER,
  BASE_SPEED
} from '../constants';
import { getTrafficDecision, fetchRealWorldContext, analyzeSimulationLogs } from '../services/geminiService';
import { getScriptedDecision, scenarioRequiresLLM } from '../services/scriptedDecisionService';
import { getInitialScenarioState, getNextTrafficLightPhase, TrafficLightConfig, getTrafficLightConfig } from '../utils/scenarioHelper';
import { applyAgentBehavior } from '../utils/vehicleBehavior';
import { 
  simulateMergeScenario, 
  toCanvasCoords, 
  SIM_CONFIG, 
  SimulationResult as MergeResult,
  VehicleState as KinematicState
} from '../utils/mergeSimulation';
import { SelectedLocation } from '../components/LocationSelector';
import {
  applyAISafetyBehavior,
  applyHumanDriverBehavior,
  getTrafficSignalStatus,
  isApproachingIntersection,
  hasPassedIntersection,
  isGreenLight,
  isRedLight,
  detectPotentialCollision
} from '../utils/trafficSignalBehavior';

// --- STATE TYPES ---
interface SimulationState {
  cars: CarState[];
  scenario: Scenario;
  mapData: MapData | null;
  trafficLightConfig: TrafficLightConfig | null;
  isRunning: boolean;
  isProcessingAI: boolean;
  trafficLight: TrafficLightPhase;
  speed: number;
  logs: SimulationLog[];
  report: string | null;
  isAnalyzing: boolean;
  viewOptions: ViewOptions;
  selectedCarId: CarId | null;
  error: string | null;
  isLoading: boolean;
  // Merge simulation specific
  mergeResult: MergeResult | null;
  mergeStep: number;
  // Location-based simulation
  selectedLocation: SelectedLocation | null;
  comparisonMode: boolean;
}

// --- ACTION TYPES ---
type SimulationAction =
  | { type: 'SET_CARS'; payload: CarState[] }
  | { type: 'SET_SCENARIO'; payload: Scenario }
  | { type: 'SET_MAP_DATA'; payload: MapData | null }
  | { type: 'SET_RUNNING'; payload: boolean }
  | { type: 'SET_PROCESSING_AI'; payload: boolean }
  | { type: 'SET_TRAFFIC_LIGHT'; payload: TrafficLightPhase }
  | { type: 'SET_TRAFFIC_LIGHT_CONFIG'; payload: TrafficLightConfig | null }
  | { type: 'SET_SPEED'; payload: number }
  | { type: 'ADD_LOG'; payload: SimulationLog }
  | { type: 'CLEAR_LOGS' }
  | { type: 'SET_REPORT'; payload: string | null }
  | { type: 'SET_ANALYZING'; payload: boolean }
  | { type: 'SET_VIEW_OPTIONS'; payload: ViewOptions }
  | { type: 'TOGGLE_VIEW_OPTION'; payload: keyof ViewOptions }
  | { type: 'SET_SELECTED_CAR'; payload: CarId | null }
  | { type: 'SET_ERROR'; payload: string | null }
  | { type: 'SET_LOADING'; payload: boolean }
  | { type: 'RESET_SCENARIO'; payload: { cars: CarState[]; trafficLight: TrafficLightPhase; trafficLightConfig: TrafficLightConfig } }
  | { type: 'MARK_COLLISION'; payload: string[] }
  | { type: 'SET_MERGE_RESULT'; payload: MergeResult | null }
  | { type: 'SET_MERGE_STEP'; payload: number }
  | { type: 'SET_SELECTED_LOCATION'; payload: SelectedLocation | null }
  | { type: 'SET_COMPARISON_MODE'; payload: boolean };

// --- INITIAL STATE ---
const initialState: SimulationState = {
  cars: [],
  scenario: Scenario.NO_COMM_2_CARS,
  mapData: null,
  trafficLightConfig: null,
  isRunning: false,
  isProcessingAI: false,
  trafficLight: TrafficLightPhase.OFF,
  speed: 1,
  logs: [],
  report: null,
  isAnalyzing: false,
  viewOptions: { showSensors: true, showVectors: false, showSafetyRadius: false },
  selectedCarId: null,
  error: null,
  isLoading: false,
  mergeResult: null,
  mergeStep: 0,
  selectedLocation: null,
  comparisonMode: false,
};

// --- REDUCER ---
function simulationReducer(state: SimulationState, action: SimulationAction): SimulationState {
  switch (action.type) {
    case 'SET_CARS':
      return { ...state, cars: action.payload };
    case 'SET_SCENARIO':
      return { ...state, scenario: action.payload };
    case 'SET_MAP_DATA':
      return { ...state, mapData: action.payload };
    case 'SET_RUNNING':
      return { ...state, isRunning: action.payload };
    case 'SET_PROCESSING_AI':
      return { ...state, isProcessingAI: action.payload };
    case 'SET_TRAFFIC_LIGHT':
      return { ...state, trafficLight: action.payload };
    case 'SET_TRAFFIC_LIGHT_CONFIG':
      return { ...state, trafficLightConfig: action.payload };
    case 'SET_SPEED':
      return { ...state, speed: action.payload };
    case 'ADD_LOG':
      return { ...state, logs: [...state.logs, action.payload] };
    case 'CLEAR_LOGS':
      return { ...state, logs: [] };
    case 'SET_REPORT':
      return { ...state, report: action.payload };
    case 'SET_ANALYZING':
      return { ...state, isAnalyzing: action.payload };
    case 'SET_VIEW_OPTIONS':
      return { ...state, viewOptions: action.payload };
    case 'TOGGLE_VIEW_OPTION':
      return { 
        ...state, 
        viewOptions: { 
          ...state.viewOptions, 
          [action.payload]: !state.viewOptions[action.payload] 
        } 
      };
    case 'SET_SELECTED_CAR':
      return { ...state, selectedCarId: action.payload };
    case 'SET_ERROR':
      return { ...state, error: action.payload };
    case 'SET_LOADING':
      return { ...state, isLoading: action.payload };
    case 'RESET_SCENARIO':
      return { 
        ...state, 
        cars: action.payload.cars, 
        trafficLight: action.payload.trafficLight,
        trafficLightConfig: action.payload.trafficLightConfig,
        logs: [],
        report: null,
        selectedCarId: null,
        error: null,
        mergeResult: null,
        mergeStep: 0,
      };
    case 'MARK_COLLISION':
      return {
        ...state,
        cars: state.cars.map(car => 
          action.payload.includes(car.id) ? { ...car, crashed: true } : car
        ),
      };
    case 'SET_MERGE_RESULT':
      return { ...state, mergeResult: action.payload, mergeStep: 0 };
    case 'SET_MERGE_STEP':
      return { ...state, mergeStep: action.payload };
    case 'SET_SELECTED_LOCATION':
      return { ...state, selectedLocation: action.payload };
    case 'SET_COMPARISON_MODE':
      return { ...state, comparisonMode: action.payload };
    default:
      return state;
  }
}

// --- HELPER: Create log entry ---
const createLogEntry = (message: string, source: string = 'SYSTEM'): SimulationLog => {
  const now = new Date();
  const ts = `${now.getHours()}:${now.getMinutes()}:${now.getSeconds()}`;
  return { timestamp: ts, message, source };
};

// --- MAIN HOOK ---
export const useSimulation = () => {
  const [state, dispatch] = useReducer(simulationReducer, initialState);
  
  // Refs for loop state access (needed for requestAnimationFrame)
  const carsRef = useRef(state.cars);
  const isRunningRef = useRef(state.isRunning);
  const isProcessingAIRef = useRef(state.isProcessingAI);
  const speedRef = useRef(state.speed);
  const trafficLightRef = useRef(state.trafficLight);
  const scenarioRef = useRef(state.scenario);
  const trafficLightConfigRef = useRef<TrafficLightConfig | null>(state.trafficLightConfig);
  const lastAICheckRef = useRef<number>(0);
  const lastTrafficLightCycleRef = useRef<number>(0);
  const animationFrameRef = useRef<number>(0);
  const mergeResultRef = useRef<MergeResult | null>(null);
  const mergeStepRef = useRef<number>(0);
  const lastMergeFrameTimeRef = useRef<number>(0);
  const loopRef = useRef<(() => void) | null>(null); // Ref to hold loop function

  // Sync Refs with state
  useEffect(() => { carsRef.current = state.cars; }, [state.cars]);
  useEffect(() => { isRunningRef.current = state.isRunning; }, [state.isRunning]);
  useEffect(() => { isProcessingAIRef.current = state.isProcessingAI; }, [state.isProcessingAI]);
  useEffect(() => { speedRef.current = state.speed; }, [state.speed]);
  useEffect(() => { trafficLightRef.current = state.trafficLight; }, [state.trafficLight]);
  useEffect(() => { scenarioRef.current = state.scenario; }, [state.scenario]);
  useEffect(() => { trafficLightConfigRef.current = state.trafficLightConfig; }, [state.trafficLightConfig]);
  useEffect(() => { mergeResultRef.current = state.mergeResult; }, [state.mergeResult]);
  useEffect(() => { mergeStepRef.current = state.mergeStep; }, [state.mergeStep]);

  // --- ACTIONS ---
  const addLog = useCallback((message: string, source: string = 'SYSTEM') => {
    dispatch({ type: 'ADD_LOG', payload: createLogEntry(message, source) });
  }, []);

  const setScenario = useCallback((scenario: Scenario) => {
    dispatch({ type: 'SET_SCENARIO', payload: scenario });
  }, []);

  const setSpeed = useCallback((speed: number) => {
    dispatch({ type: 'SET_SPEED', payload: speed });
  }, []);

  const setViewOptions = useCallback((updater: ViewOptions | ((prev: ViewOptions) => ViewOptions)) => {
    if (typeof updater === 'function') {
      dispatch({ type: 'SET_VIEW_OPTIONS', payload: updater(state.viewOptions) });
    } else {
      dispatch({ type: 'SET_VIEW_OPTIONS', payload: updater });
    }
  }, [state.viewOptions]);

  const setSelectedCarId = useCallback((id: CarId | null) => {
    dispatch({ type: 'SET_SELECTED_CAR', payload: id });
  }, []);

  const clearReport = useCallback(() => {
    dispatch({ type: 'SET_REPORT', payload: null });
  }, []);

  // --- SCENARIO INITIALIZATION ---
  const initScenario = useCallback((s: Scenario) => {
    const { cars: initialCars, trafficLight: initialLight, trafficLightConfig: config } = getInitialScenarioState(s, state.mapData);
    dispatch({ type: 'RESET_SCENARIO', payload: { cars: initialCars, trafficLight: initialLight, trafficLightConfig: config } });
    carsRef.current = initialCars;
    trafficLightRef.current = initialLight;
    trafficLightConfigRef.current = config;
    lastAICheckRef.current = 0;
    lastTrafficLightCycleRef.current = 0;
  }, [state.mapData]);

  // Re-init when scenario or map data changes
  useEffect(() => { 
    initScenario(state.scenario); 
  }, [state.scenario, state.mapData, initScenario]);

  // --- HANDLERS ---
  const handleReset = useCallback(() => {
    dispatch({ type: 'SET_RUNNING', payload: false });
    isRunningRef.current = false;
    if (animationFrameRef.current) cancelAnimationFrame(animationFrameRef.current);
    initScenario(state.scenario);
  }, [state.scenario, initScenario]);

  const handleLocationSearch = useCallback(async (location: string) => {
    dispatch({ type: 'SET_PROCESSING_AI', payload: true });
    dispatch({ type: 'SET_ERROR', payload: null });
    addLog(`Connecting to Maps Satellite: "${location}"...`, 'SYSTEM');
    
    try {
      const data = await fetchRealWorldContext(location);
      dispatch({ type: 'SET_MAP_DATA', payload: data });
      addLog(`Map Data Loaded: ${data.detectedLayout} | Speed: ${data.recommendedSpeed}`, 'AI');
      addLog(`Context: ${data.description}`, 'AI');
    } catch (e) {
      const errorMsg = e instanceof Error ? e.message : 'Unknown error';
      dispatch({ type: 'SET_ERROR', payload: `Map Fetch Failed: ${errorMsg}` });
      addLog(`Map Fetch Failed. Using Default.`, 'SYSTEM');
    } finally {
      dispatch({ type: 'SET_PROCESSING_AI', payload: false });
    }
  }, [addLog]);

  // --- REAL WORLD LOCATION SELECTION ---
  const handleRealWorldLocationSelect = useCallback((location: SelectedLocation, comparisonMode: boolean) => {
    // Stop any running simulation first
    dispatch({ type: 'SET_RUNNING', payload: false });
    isRunningRef.current = false;
    if (animationFrameRef.current) cancelAnimationFrame(animationFrameRef.current);
    
    dispatch({ type: 'SET_SELECTED_LOCATION', payload: location });
    dispatch({ type: 'SET_COMPARISON_MODE', payload: comparisonMode });
    
    // Convert street type to road layout
    let detectedLayout: RoadLayout = RoadLayout.CROSSROAD;
    if (location.street.type === 'highway' || location.street.type === 'merge') {
      detectedLayout = RoadLayout.HIGHWAY;
    } else if (location.street.type === 't-junction') {
      detectedLayout = RoadLayout.T_JUNCTION;
    }
    
    // Create map data from selected location
    const newMapData: MapData = {
      locationName: location.fullPath,
      description: location.street.description,
      detectedLayout,
      recommendedSpeed: location.street.speedLimit / 10, // Convert km/h to simulation speed
      hasPedestrians: location.street.hasPedestrians,
      selectedLocation: {
        country: location.country.name,
        city: location.city.name,
        area: location.area.name,
        street: location.street.name,
        streetType: location.street.type,
        lanes: location.street.lanes,
        trafficDensity: location.street.trafficDensity,
        specialFeatures: location.street.specialFeatures || [],
        coordinates: location.street.coordinates,
        drivingSide: location.country.drivingSide,
      },
    };
    
    // Set the appropriate scenario based on comparison mode
    const newScenario = comparisonMode 
      ? Scenario.REAL_WORLD_LOCATION_NO_AI  // Start with non-AI to show collision
      : Scenario.REAL_WORLD_LOCATION_AI;
    
    // Clear logs first
    dispatch({ type: 'CLEAR_LOGS' });
    
    // Log location info
    addLog(`📍 Location Loaded: ${location.fullPath}`, 'SYSTEM');
    addLog(`Road Type: ${location.street.type.toUpperCase()} | Lanes: ${location.street.lanes} | Traffic: ${location.street.trafficDensity}`, 'SYSTEM');
    addLog(`Speed Limit: ${location.street.speedLimit} km/h | Driving Side: ${location.country.drivingSide.toUpperCase()}`, 'SYSTEM');
    
    if (location.street.specialFeatures && location.street.specialFeatures.length > 0) {
      addLog(`Special Features: ${location.street.specialFeatures.join(', ')}`, 'SYSTEM');
    }
    
    if (comparisonMode) {
      addLog(`⚠️ NON-AI MODE: Vehicles operate independently (collisions likely)`, 'SYSTEM');
    } else {
      addLog(`✅ AI MODE: Vehicles will coordinate to avoid collisions`, 'AI');
    }
    
    // Initialize scenario with the new map data and start immediately
    const { cars: initialCars, trafficLight: initialLight, trafficLightConfig: config } = getInitialScenarioState(newScenario, newMapData);
    
    // Update refs
    carsRef.current = initialCars;
    trafficLightRef.current = initialLight;
    trafficLightConfigRef.current = config;
    lastAICheckRef.current = 0;
    lastTrafficLightCycleRef.current = Date.now();
    
    // Reset merge simulation state
    mergeResultRef.current = null;
    mergeStepRef.current = 0;
    lastMergeFrameTimeRef.current = 0;
    
    // Dispatch all state updates
    dispatch({ type: 'SET_MAP_DATA', payload: newMapData });
    dispatch({ type: 'SET_SCENARIO', payload: newScenario });
    dispatch({ type: 'SET_CARS', payload: initialCars });
    dispatch({ type: 'SET_TRAFFIC_LIGHT', payload: initialLight });
    dispatch({ type: 'SET_TRAFFIC_LIGHT_CONFIG', payload: config });
    dispatch({ type: 'SET_MERGE_RESULT', payload: null });
    dispatch({ type: 'SET_MERGE_STEP', payload: 0 });
    dispatch({ type: 'SET_ERROR', payload: null });
    
    addLog(`🚗 Simulation Started! ${initialCars.length} vehicles on road`, 'SYSTEM');
    
    // Auto-start the simulation
    dispatch({ type: 'SET_RUNNING', payload: true });
    isRunningRef.current = true;
    
    // Start animation loop (delayed slightly to ensure state is set)
    setTimeout(() => {
      if (isRunningRef.current && loopRef.current) {
        loopRef.current();
      }
    }, 50);
  }, [addLog]);

  const handleAnalyze = useCallback(async () => {
    if (state.logs.length === 0) return;
    dispatch({ type: 'SET_ANALYZING', payload: true });
    
    try {
      const result = await analyzeSimulationLogs(state.logs, state.scenario);
      dispatch({ type: 'SET_REPORT', payload: result });
    } catch (e) {
      dispatch({ type: 'SET_REPORT', payload: "Analysis failed. Please try again." });
    } finally {
      dispatch({ type: 'SET_ANALYZING', payload: false });
    }
  }, [state.logs, state.scenario]);

  // --- AI CHECK ---
  const performAICheck = useCallback(async () => {
    const currentCars = carsRef.current;
    const currentScenario = scenarioRef.current;
    const config = trafficLightConfigRef.current;
    const hasApiKey = !!process.env.API_KEY;
    
    dispatch({ type: 'SET_PROCESSING_AI', payload: true });
    isProcessingAIRef.current = true;
    addLog(`Multi-Agent Cycle: Reading Sensors...`, 'SYSTEM');

    let aiResponse;
    let usedFallback = false;

    try {
      // STRATEGY: Try LLM first, fallback to scripted if it fails
      if (hasApiKey && scenarioRequiresLLM(currentScenario)) {
        try {
          // Attempt LLM-based decisions
          aiResponse = await getTrafficDecision(currentCars, trafficLightRef.current, currentScenario);
          addLog(`🧠 LLM Mode: AI coordination active`, 'AI');
        } catch (llmError) {
          // LLM failed - fallback to scripted
          console.warn('LLM decision failed, falling back to scripted:', llmError);
          addLog(`⚠️ LLM unavailable - activating fallback...`, 'SYSTEM');
          aiResponse = getScriptedDecision(currentCars, trafficLightRef.current, currentScenario);
          usedFallback = true;
          addLog(`🤖 Fallback: Scripted rule-based coordination active`, 'SYSTEM');
        }
      } else {
        // No API key or scenario doesn't need LLM - use scripted directly
        aiResponse = getScriptedDecision(currentCars, trafficLightRef.current, currentScenario);
        addLog(`🤖 Scripted Mode: Rule-based coordination active`, 'SYSTEM');
      }
      
      addLog(`Infra Agent: Setting ${aiResponse.trafficLightPhase}`, 'AI');
      addLog(`Reasoning: ${aiResponse.reasoning}`, 'AI');

      // Update traffic light based on AI decision for scenarios with AI-controlled lights
      if (config?.hasTrafficLight && config?.aiControlled) {
        dispatch({ type: 'SET_TRAFFIC_LIGHT', payload: aiResponse.trafficLightPhase });
        trafficLightRef.current = aiResponse.trafficLightPhase;
      }

      const nextCars = currentCars.map(car => {
        const decision = aiResponse.decisions.find(d => d.carId === car.id);
        return applyAgentBehavior(car, decision?.action || 'maintain');
      });
      
      dispatch({ type: 'SET_CARS', payload: nextCars });
      carsRef.current = nextCars;

    } catch (e) {
      // Even scripted failed - this shouldn't happen, but handle it
      console.error('Critical error in AI check:', e);
      addLog(`❌ Critical Error: All decision systems failed`, 'SYSTEM');
      
      // Last resort: maintain all vehicles (safe stop)
      const safeCars = currentCars.map(car => applyAgentBehavior(car, 'maintain'));
      dispatch({ type: 'SET_CARS', payload: safeCars });
      carsRef.current = safeCars;
      addLog(`🛑 Emergency: All vehicles maintaining safe state`, 'SYSTEM');
    } finally {
      dispatch({ type: 'SET_PROCESSING_AI', payload: false });
      isProcessingAIRef.current = false;
      animationFrameRef.current = requestAnimationFrame(loop);
    }
  }, [addLog]);

  // --- GAME LOOP ---
  const loop = useCallback(() => {
    if (!isRunningRef.current) return;
    if (isProcessingAIRef.current) return;

    const scenario = scenarioRef.current;
    
    // --- MERGE SCENARIO HANDLING ---
    if (scenario === Scenario.MERGE_NO_INTENT || scenario === Scenario.MERGE_WITH_INTENT) {
      const mergeResult = mergeResultRef.current;
      
      if (!mergeResult) {
        // First frame: run the simulation
        const scenarioType = scenario === Scenario.MERGE_WITH_INTENT ? 'intent' : 'no_intent';
        
        // Log explaining the scenario for demo purposes
        if (scenario === Scenario.MERGE_WITH_INTENT) {
          addLog(`🚀 SCENARIO: Merge WITH Intention Sharing`, 'SYSTEM');
          addLog(`📡 Merging car will BROADCAST intent BEFORE merging`, 'AI');
          addLog(`✅ Proactive car will RECEIVE intent and create gap`, 'AI');
        } else {
          addLog(`⚠️ SCENARIO: Merge WITHOUT Intention Sharing`, 'SYSTEM');
          addLog(`🚫 Merging car will NOT broadcast - no communication!`, 'SYSTEM');
          addLog(`💥 Proactive car will be UNAWARE until too late`, 'SYSTEM');
        }
        
        const result = simulateMergeScenario(scenarioType);
        
        dispatch({ type: 'SET_MERGE_RESULT', payload: result });
        mergeResultRef.current = result;
        mergeStepRef.current = 0;
        lastMergeFrameTimeRef.current = Date.now();
        
        const lastStep = result.trajectory[result.trajectory.length - 1];
        if (lastStep) {
          if (result.collision_flag) {
            addLog(`💥 RESULT: COLLISION at t=${result.time_of_collision?.toFixed(2)}s`, 'SYSTEM');
            addLog(`❌ Without intention sharing, vehicles couldn't coordinate`, 'SYSTEM');
          } else {
            addLog(`✅ RESULT: Safe passage achieved!`, 'AI');
            addLog(`✅ Intention sharing enabled proactive coordination`, 'AI');
          }
          addLog(`Min distance: ${result.min_distance.toFixed(2)}m | Min TTC: ${result.min_ttc.toFixed(2)}s`, 'AI');
        }
        
        animationFrameRef.current = requestAnimationFrame(loop);
        return;
      }
      
      // Animation loop: step through the pre-computed trajectory
      const now = Date.now();
      const elapsed = now - lastMergeFrameTimeRef.current;
      const FRAME_DURATION = 100 / speedRef.current; // ~100ms per step at speed 1 (dt=0.1s)
      
      if (elapsed >= FRAME_DURATION) {
        lastMergeFrameTimeRef.current = now;
        const step = mergeStepRef.current;
        
        if (step >= mergeResult.trajectory.length - 1) {
          // Animation complete
          addLog(mergeResult.collision_flag ? 'CRITICAL: Collision occurred during merge' : 'SUCCESS: Merge completed safely', 'SYSTEM');
          dispatch({ type: 'SET_RUNNING', payload: false });
          isRunningRef.current = false;
          return;
        }
        
        // Get current simulation step
        const simStep = mergeResult.trajectory[step];
        if (!simStep) {
          animationFrameRef.current = requestAnimationFrame(loop);
          return;
        }
        
        const scaleFactor = 8; // Convert meters to canvas pixels
        const offsetX = 50; // Canvas offset
        const centerY = 300; // Canvas center Y
        
        // Determine intentions based on time and scenario
        // These messages explain what's happening for the demo
        const t = simStep.t;
        let mergingIntention = 'Obstacle Ahead!';
        let proactiveIntention = 'Cruising';
        
        if (scenario === Scenario.MERGE_WITH_INTENT) {
          // ============================================================
          // WITH INTENTION SHARING - Safe Scenario
          // Shows how broadcasting intent enables coordination
          // ============================================================
          if (t < 0.3) {
            mergingIntention = '🚧 Obstacle Detected! Preparing merge...';
            proactiveIntention = '🚗 Cruising normally';
          } else if (t < 0.8) {
            mergingIntention = '📡 BROADCASTING: "Need to merge right!"';
            proactiveIntention = '📨 INTENT RECEIVED → Accelerating to clear!';
          } else if (t < 2.0) {
            mergingIntention = '✅ MERGING: Gap created by coordination';
            proactiveIntention = '✅ PASSING AHEAD: Making room!';
          } else {
            mergingIntention = '✅ Merge Successful! AI Coordination Works!';
            proactiveIntention = '✅ Safe Distance Maintained';
          }
        } else {
          // ============================================================
          // WITHOUT INTENTION SHARING - Collision Scenario
          // Shows the danger of no communication
          // ============================================================
          if (t < 0.8) {
            mergingIntention = '🚧 Obstacle! Must merge (NO BROADCAST!)';
            proactiveIntention = '⚠️ NO WARNING: Completely unaware!';
          } else if (t < 1.2) {
            mergingIntention = '⚠️ MERGING BLINDLY (No coordination!)';
            proactiveIntention = '⚠️ DANGER! Just noticed - TOO LATE!';
          } else {
            mergingIntention = '💥 COLLISION IMMINENT!';
            proactiveIntention = '💥 BRAKING TOO LATE!';
          }
        }
        
        if (simStep.collision) {
          mergingIntention = 'COLLISION!';
          proactiveIntention = 'COLLISION!';
        }
        
        // Convert simulation coordinates to canvas coordinates
        // Use proper lane Y positions: 230 (top), 300 (middle), 370 (bottom)
        // Simulation: leader.y = 1.75 (top) to -1.75 (bottom)
        // Canvas: y = 265 - (simY * 20) maps 1.75->230, -1.75->300
        const canvasOffsetY = 265;
        const yScale = 20;
        
        const updatedCars: CarState[] = [
          {
            id: 'car-1' as CarId,
            type: VehicleType.CAR,
            position: { 
              x: simStep.leader.x * scaleFactor + offsetX, 
              y: canvasOffsetY - simStep.leader.y * yScale 
            },
            velocity: { x: simStep.leader.v * 0.1, y: 0 },
            width: CAR_WIDTH,
            height: CAR_HEIGHT,
            intention: mergingIntention,
            crashed: simStep.collision,
            color: '#f59e0b', // Amber - merging car
          },
          {
            id: 'car-2' as CarId,
            type: VehicleType.CAR,
            position: { 
              x: simStep.follower.x * scaleFactor + offsetX, 
              y: canvasOffsetY - simStep.follower.y * yScale
            },
            velocity: { x: simStep.follower.v * 0.1, y: 0 },
            width: CAR_WIDTH,
            height: CAR_HEIGHT,
            intention: proactiveIntention,
            crashed: simStep.collision,
            color: scenario === Scenario.MERGE_WITH_INTENT ? '#10b981' : '#ef4444', // Green if intent (safe), Red if not (danger)
          },
        ];
        
        dispatch({ type: 'SET_CARS', payload: updatedCars });
        carsRef.current = updatedCars;
        
        const nextStep = step + 1;
        dispatch({ type: 'SET_MERGE_STEP', payload: nextStep });
        mergeStepRef.current = nextStep;
      }
      
      animationFrameRef.current = requestAnimationFrame(loop);
      return;
    }

    // --- STANDARD GAME LOOP ---
    let currentCars = [...carsRef.current];
    const cycles = speedRef.current;
    let outOfBounds = false;
    const currentTrafficLight = trafficLightRef.current;

    // Determine scenario type for behavior differentiation
    // AI scenarios: Vehicles share intentions and coordinate
    // Non-AI scenarios: Vehicles operate blindly, leading to collisions
    const isAIScenario = scenario.includes('AI') && !scenario.includes('NO_COMM') && 
                         scenario !== Scenario.REAL_WORLD_LOCATION_NO_AI;
    const isNonAIScenario = scenario === Scenario.NO_COMM_2_CARS ||
                            scenario === Scenario.NO_COMM_4_CARS ||
                            scenario === Scenario.REAL_WORLD_LOCATION_NO_AI;
    const isHumanScenario = scenario === Scenario.AI_VS_HUMAN_DRIVER;

    for (let i = 0; i < cycles; i++) {
      // Apply traffic signal behavior based on scenario type
      currentCars = currentCars.map(car => {
        // First apply physics update
        let updatedCar = updateCarPhysics(car);
        
        // Skip pedestrians and crashed cars
        if (car.type === VehicleType.PEDESTRIAN || car.crashed) {
          return updatedCar;
        }

        // Check if approaching intersection or if car has passed through
        const approaching = isApproachingIntersection(car);
        const hasPassed = hasPassedIntersection(car);
        
        // If car has passed through the intersection, let it continue without signal control
        if (hasPassed) {
          // Restore velocity if somehow stopped after passing
          const isStopped = updatedCar.velocity.x === 0 && updatedCar.velocity.y === 0;
          if (isStopped) {
            const isHorizontalCar = car.width > car.height;
            if (isHorizontalCar) {
              const direction = car.position.x < INTERSECTION_CENTER.x ? 1 : -1;
              updatedCar.velocity = { x: BASE_SPEED * direction, y: 0 };
            } else {
              const direction = car.position.y < INTERSECTION_CENTER.y ? 1 : -1;
              updatedCar.velocity = { x: 0, y: BASE_SPEED * direction };
            }
          }
          updatedCar.intention = '✅ AI: Passed intersection - Cruising';
          return updatedCar;
        }
        
        // ============================================================
        // NON-AI SCENARIOS: No intention sharing → Vehicles proceed blindly
        // This leads to COLLISIONS because there's no coordination
        // ============================================================
        if (isNonAIScenario) {
          // Vehicles in non-AI mode DON'T coordinate
          // They proceed regardless of other vehicles → COLLISION
          if (approaching) {
            // Non-AI vehicles ignore or misunderstand traffic signals
            if (currentTrafficLight === TrafficLightPhase.FLASHING_RED) {
              // Might slow down slightly but won't coordinate
              updatedCar.intention = '⚠️ NO COMM: Flashing red - proceeding anyway';
            } else {
              updatedCar.intention = '⚠️ NO COMM: Blind to other vehicles';
            }
            // NO collision avoidance - this is the key difference!
            // Vehicle continues at same speed, unaware of others
          }
          return updatedCar;
        }
        
        // ============================================================
        // AI SCENARIOS: With intention sharing → Vehicles coordinate
        // This leads to SAFE PASSAGE through communication
        // ============================================================
        if (approaching) {
          // For AI-controlled scenarios - AI strictly follows traffic rules
          if (isAIScenario) {
            // AI follows traffic rules strictly
            if (isRedLight(car, currentTrafficLight)) {
              // AI STOPS at red light
              updatedCar.velocity = { x: 0, y: 0 };
              updatedCar.intention = '🛑 AI: RED LIGHT - STOPPED';
            } else if (isGreenLight(car, currentTrafficLight)) {
              // AI proceeds on green - restore velocity if stopped
              // Determine original direction from car dimensions:
              // Horizontal cars: width > height, Vertical cars: height > width
              const isHorizontalCar = car.width > car.height;
              const isStopped = car.velocity.x === 0 && car.velocity.y === 0;
              
              if (isStopped) {
                // Restore velocity in the correct direction based on car orientation and position
                if (isHorizontalCar) {
                  // Horizontal car - restore X velocity (determine direction from position)
                  // If car is on left side of intersection, it should move right (positive X)
                  // If car is on right side, it should move left (negative X)
                  const direction = car.position.x < INTERSECTION_CENTER.x ? 1 : -1;
                  updatedCar.velocity = { x: BASE_SPEED * direction, y: 0 };
                } else {
                  // Vertical car - restore Y velocity
                  // If car is above intersection (y < center), it should move down (positive Y)
                  // If car is below intersection (y > center), it should move up (negative Y)
                  const direction = car.position.y < INTERSECTION_CENTER.y ? 1 : -1;
                  updatedCar.velocity = { x: 0, y: BASE_SPEED * direction };
                }
              }
              updatedCar.intention = '✅ AI: GREEN LIGHT - GO';
            } else if (currentTrafficLight === TrafficLightPhase.ALL_RED) {
              // AI waits on all red
              updatedCar.velocity = { x: 0, y: 0 };
              updatedCar.intention = '⏸️ AI: ALL RED - WAITING';
            }
            
            // AI collision avoidance - detect if other cars are violating rules
            const collisionCheck = detectPotentialCollision(updatedCar, currentCars);
            if (collisionCheck.willCollide && collisionCheck.timeToCollision < 25) {
              // Emergency brake to avoid collision from rule violators
              updatedCar.velocity = { x: updatedCar.velocity.x * 0.1, y: updatedCar.velocity.y * 0.1 };
              updatedCar.intention = `🚨 AI: EMERGENCY BRAKE - Avoiding collision!`;
              addLog(`AI ${car.id}: Emergency brake - avoiding ${collisionCheck.collidingCar?.id}`, 'AI');
            }
          }
          // For human/non-AI scenarios - humans may violate traffic rules
          else if (isHumanScenario) {
            // Check if this car is a "human driver" (marked by color or intention)
            const isHumanDriver = car.intention.toLowerCase().includes('human') || 
                                  car.intention.toLowerCase().includes('reckless') ||
                                  car.color === '#f43f5e' || // Rose/Red color for human
                                  car.color === '#ef4444' || // Red color
                                  !car.intention.toLowerCase().includes('ai');
            
            if (isHumanDriver) {
              // Human drivers have a chance to run red lights
              if (isRedLight(car, currentTrafficLight)) {
                // Use car position to create a stable decision (not random each frame)
                // Human drivers marked as "reckless" will always run red lights
                const isReckless = car.intention.toLowerCase().includes('reckless') || 
                                   car.intention.toLowerCase().includes('running');
                
                if (isReckless) {
                  // Reckless human RUNS the red light!
                  updatedCar.intention = '⚠️ HUMAN: RUNNING RED LIGHT!';
                  // Keep moving through the intersection - use car dimensions to determine direction
                  const isHorizontalCar = car.width > car.height;
                  const originalSpeed = Math.sqrt(car.velocity.x * car.velocity.x + car.velocity.y * car.velocity.y);
                  const speed = Math.max(originalSpeed, 3);
                  
                  if (isHorizontalCar) {
                    // Horizontal car - determine direction from position
                    const direction = car.position.x < INTERSECTION_CENTER.x ? 1 : -1;
                    updatedCar.velocity = { x: speed * direction, y: 0 };
                  } else {
                    // Vertical car - determine direction from position
                    const direction = car.position.y < INTERSECTION_CENTER.y ? 1 : -1;
                    updatedCar.velocity = { x: 0, y: speed * direction };
                  }
                } else {
                  // Non-reckless human stops at red
                  updatedCar.velocity = { x: 0, y: 0 };
                  updatedCar.intention = 'Human: Red Light - Stopped';
                }
              } else if (isGreenLight(car, currentTrafficLight)) {
                // Human driver proceeds on green - restore velocity if stopped
                const isHorizontalCar = car.width > car.height;
                const isStopped = car.velocity.x === 0 && car.velocity.y === 0;
                
                if (isStopped) {
                  if (isHorizontalCar) {
                    const direction = car.position.x < INTERSECTION_CENTER.x ? 1 : -1;
                    updatedCar.velocity = { x: BASE_SPEED * direction, y: 0 };
                  } else {
                    const direction = car.position.y < INTERSECTION_CENTER.y ? 1 : -1;
                    updatedCar.velocity = { x: 0, y: BASE_SPEED * direction };
                  }
                }
                updatedCar.intention = 'Human: Green - Go';
              }
            } else {
              // AI car in mixed scenario - follows rules strictly
              if (isRedLight(car, currentTrafficLight)) {
                updatedCar.velocity = { x: 0, y: 0 };
                updatedCar.intention = '🛑 AI: RED - STOPPED';
              } else if (isGreenLight(car, currentTrafficLight)) {
                // AI proceeds on green - restore velocity if stopped
                const isHorizontalCar = car.width > car.height;
                const isStopped = car.velocity.x === 0 && car.velocity.y === 0;
                
                if (isStopped) {
                  if (isHorizontalCar) {
                    const direction = car.position.x < INTERSECTION_CENTER.x ? 1 : -1;
                    updatedCar.velocity = { x: BASE_SPEED * direction, y: 0 };
                  } else {
                    const direction = car.position.y < INTERSECTION_CENTER.y ? 1 : -1;
                    updatedCar.velocity = { x: 0, y: BASE_SPEED * direction };
                  }
                }
                updatedCar.intention = '✅ AI: GREEN - GO';
              }
              
              // AI collision avoidance
              const collisionCheck = detectPotentialCollision(updatedCar, currentCars);
              if (collisionCheck.willCollide && collisionCheck.timeToCollision < 25) {
                updatedCar.velocity = { x: updatedCar.velocity.x * 0.1, y: updatedCar.velocity.y * 0.1 };
                updatedCar.intention = `🚨 AI: AVOIDING RULE BREAKER!`;
                addLog(`AI ${car.id}: Emergency brake - human ${collisionCheck.collidingCar?.id} running red!`, 'AI');
              }
            }
          }
        }
        
        return updatedCar;
      });

      const collisionPairs = checkAllCollisions(currentCars);
      
      if (collisionPairs.length > 0) {
        // Extract car IDs from collision pairs
        const crashedIds = new Set(collisionPairs.flatMap(([c1, c2]) => [c1.id, c2.id]));
        currentCars.forEach(c => { 
          if (crashedIds.has(c.id)) c.crashed = true; 
        });
        
        // Log collision with context about why it happened
        addLog('💥 COLLISION DETECTED!', 'SYSTEM');
        
        // Explain the collision based on scenario type
        if (isNonAIScenario) {
          addLog('❌ ROOT CAUSE: No intention sharing between vehicles', 'SYSTEM');
          addLog('❌ Without communication, vehicles could not coordinate', 'SYSTEM');
        } else if (isHumanScenario) {
          addLog('❌ ROOT CAUSE: Human driver violated traffic rules', 'SYSTEM');
        }
        
        // Log which cars were involved and their behaviors
        collisionPairs.forEach(([c1, c2]) => {
          addLog(`Collision: ${c1.id} (${c1.intention}) ↔ ${c2.id} (${c2.intention})`, 'SYSTEM');
        });
        
        dispatch({ type: 'SET_RUNNING', payload: false });
        isRunningRef.current = false;
        break;
      }
      
      // Loop Highway Cars
      if (scenario.includes('HIGHWAY')) {
        currentCars.forEach(c => {
          if (c.position.x > CANVAS_WIDTH + 100) {
            c.position.x = -100;
          }
        });
      } else {
        if (currentCars.every(c => 
          (c.velocity.x === 0 && c.velocity.y === 0 && c.intention.includes('Yield')) ||
          (c.position.x > CANVAS_WIDTH + BOUNDS_BUFFER || 
           c.position.x < -BOUNDS_BUFFER ||
           c.position.y > CANVAS_HEIGHT + BOUNDS_BUFFER ||
           c.position.y < -BOUNDS_BUFFER)
        )) {
          const someoneLeft = currentCars.some(c => 
            c.position.x > CANVAS_WIDTH + BOUNDS_BUFFER || 
            c.position.x < -BOUNDS_BUFFER ||
            c.position.y > CANVAS_HEIGHT + BOUNDS_BUFFER ||
            c.position.y < -BOUNDS_BUFFER
          );
          
          if (someoneLeft) {
            outOfBounds = true;
            break;
          }
        }
      }
    }

    if (outOfBounds) {
      addLog('Scenario Completed: Area Cleared Safely', 'SYSTEM');
      dispatch({ type: 'SET_RUNNING', payload: false });
      isRunningRef.current = false;
      dispatch({ type: 'SET_CARS', payload: currentCars });
      return;
    }
    
    const now = Date.now();
    const config = trafficLightConfigRef.current;
    
    // --- DYNAMIC TRAFFIC LIGHT CYCLING (5 seconds per phase) ---
    // Cycle traffic lights for all scenarios with traffic lights
    if (config?.hasTrafficLight && config.cycleDuration > 0) {
      if (now - lastTrafficLightCycleRef.current > config.cycleDuration) {
        lastTrafficLightCycleRef.current = now;
        const nextPhase = getNextTrafficLightPhase(trafficLightRef.current, config);
        dispatch({ type: 'SET_TRAFFIC_LIGHT', payload: nextPhase });
        trafficLightRef.current = nextPhase;
        
        // Log traffic signal change
        const signalStatus = getTrafficSignalStatus(nextPhase);
        addLog(`🚦 SIGNAL CHANGE: ${signalStatus}`, 'SYSTEM');
      }
    }
    
    const interval = (scenario.includes('HIGHWAY') || scenario.includes('T_JUNCTION')) 
      ? AI_INTERVAL_HIGHWAY 
      : AI_INTERVAL_INTERSECTION;
    
    // Determine if AI should be active for this scenario
    const needsAI = scenario.includes('AI') || 
                    scenario.includes('HIGHWAY') || 
                    scenario.includes('T_JUNCTION') || 
                    scenario === Scenario.REAL_WORLD ||
                    scenario === Scenario.REAL_WORLD_LOCATION_AI;  // Only AI mode, not NO_AI mode
    
    // For non-AI location mode, vehicles operate independently (no AI coordination)
    const isNonAILocationMode = scenario === Scenario.REAL_WORLD_LOCATION_NO_AI;
    
    if (needsAI && !isNonAILocationMode && now - lastAICheckRef.current > interval) {
      if (isRunningRef.current) {
        lastAICheckRef.current = now;
        performAICheck();
        return;
      }
    }

    dispatch({ type: 'SET_CARS', payload: currentCars });
    carsRef.current = currentCars;
    
    if (isRunningRef.current) {
      animationFrameRef.current = requestAnimationFrame(loop);
    }
  }, [performAICheck, addLog]);

  // Update loopRef when loop changes
  useEffect(() => {
    loopRef.current = loop;
  }, [loop]);

  // --- START HANDLER ---
  const handleStart = useCallback(() => {
    if (state.isRunning) return;
    dispatch({ type: 'SET_RUNNING', payload: true });
    dispatch({ type: 'SET_ERROR', payload: null });
    isRunningRef.current = true;
    lastAICheckRef.current = 0;
    lastTrafficLightCycleRef.current = Date.now(); // Initialize traffic light cycle timer
    
    // Reset merge simulation state for fresh start
    dispatch({ type: 'SET_MERGE_RESULT', payload: null });
    mergeResultRef.current = null;
    mergeStepRef.current = 0;
    lastMergeFrameTimeRef.current = 0;
    
    loop();
  }, [state.isRunning, loop]);

  // --- RETURN ---
  return {
    // State
    cars: state.cars,
    scenario: state.scenario,
    mapData: state.mapData,
    isRunning: state.isRunning,
    isProcessingAI: state.isProcessingAI,
    trafficLight: state.trafficLight,
    logs: state.logs,
    speed: state.speed,
    viewOptions: state.viewOptions,
    selectedCarId: state.selectedCarId,
    report: state.report,
    isAnalyzing: state.isAnalyzing,
    error: state.error,
    isLoading: state.isLoading,
    hasApiKey: !!process.env.API_KEY,
    mergeResult: state.mergeResult,
    mergeStep: state.mergeStep,
    selectedLocation: state.selectedLocation,
    comparisonMode: state.comparisonMode,
    
    // Actions
    setScenario,
    setSpeed,
    setViewOptions,
    setSelectedCarId,
    handleLocationSearch,
    handleRealWorldLocationSelect,
    handleStart,
    handleReset,
    handleAnalyze,
    clearReport,
  };
};
