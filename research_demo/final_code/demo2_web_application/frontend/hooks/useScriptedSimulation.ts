// Hook for scripted scenario playback (emergency demo mode)
// Uses pre-computed JSON scenarios for deterministic behavior without AI API calls

import { useState, useRef, useCallback, useEffect } from 'react';
import { CarState, Scenario, TrafficLightPhase, SimulationLog, ViewOptions, CarId, MapData } from '../types';
import {
  loadScenarioJSON,
  getCarsForStep,
  getInitialStateFromJSON,
  hasScenarioJSON,
  getScenarioOutcome,
  interpolateStep,
  ScenarioJSON
} from '../services/scriptedScenarioService';

interface ScriptedSimulationState {
  cars: CarState[];
  scenario: Scenario;
  isRunning: boolean;
  trafficLight: TrafficLightPhase;
  speed: number;
  logs: SimulationLog[];
  viewOptions: ViewOptions;
  selectedCarId: CarId | null;
  error: string | null;
  currentStep: number;
  totalSteps: number;
  outcome: {
    collision: boolean;
    safety_score: number;
  } | null;
  scenarioData: ScenarioJSON | null;
  isLoading: boolean;
}

const createLogEntry = (message: string, source: string = 'SYSTEM'): SimulationLog => {
  const now = new Date();
  const ts = `${now.getHours().toString().padStart(2, '0')}:${now.getMinutes().toString().padStart(2, '0')}:${now.getSeconds().toString().padStart(2, '0')}`;
  return { timestamp: ts, message, source };
};

export const useScriptedSimulation = () => {
  const [state, setState] = useState<ScriptedSimulationState>({
    cars: [],
    scenario: Scenario.NO_COMM_2_CARS,
    isRunning: false,
    trafficLight: TrafficLightPhase.OFF,
    speed: 1,
    logs: [],
    viewOptions: { showSensors: true, showVectors: false, showSafetyRadius: false },
    selectedCarId: null,
    error: null,
    currentStep: 0,
    totalSteps: 0,
    outcome: null,
    scenarioData: null,
    isLoading: false
  });

  const animationRef = useRef<number>(0);
  const lastFrameTimeRef = useRef<number>(0);
  const currentStepRef = useRef<number>(0);
  const isRunningRef = useRef<boolean>(false);
  const scenarioDataRef = useRef<ScenarioJSON | null>(null);
  const speedRef = useRef<number>(1);

  // Sync refs
  useEffect(() => { isRunningRef.current = state.isRunning; }, [state.isRunning]);
  useEffect(() => { scenarioDataRef.current = state.scenarioData; }, [state.scenarioData]);
  useEffect(() => { speedRef.current = state.speed; }, [state.speed]);

  // Add log
  const addLog = useCallback((message: string, source: string = 'SYSTEM') => {
    setState(prev => ({
      ...prev,
      logs: [...prev.logs, createLogEntry(message, source)]
    }));
  }, []);

  // Load scenario
  const loadScenario = useCallback(async (scenario: Scenario) => {
    setState(prev => ({ ...prev, isLoading: true, error: null }));
    
    if (!hasScenarioJSON(scenario)) {
      setState(prev => ({
        ...prev,
        isLoading: false,
        error: `No scripted data available for scenario: ${scenario}`
      }));
      return;
    }

    try {
      const data = await loadScenarioJSON(scenario);
      
      if (!data) {
        throw new Error('Failed to load scenario data');
      }

      const { cars, trafficLight } = getInitialStateFromJSON(data);
      const outcome = getScenarioOutcome(data);
      
      setState(prev => ({
        ...prev,
        scenario,
        scenarioData: data,
        cars,
        trafficLight,
        currentStep: 0,
        totalSteps: data.total_steps,
        outcome: {
          collision: outcome.collision,
          safety_score: outcome.safety_score
        },
        logs: [],
        isLoading: false,
        isRunning: false,
        error: null
      }));

      scenarioDataRef.current = data;
      currentStepRef.current = 0;

      // Log scenario info
      addLog(`📋 Scenario: ${data.scenario} (${data.mode.toUpperCase()})`, 'SYSTEM');
      addLog(`📝 ${data.description}`, 'SYSTEM');
      
      if (data.mode === 'with_ai') {
        addLog(`✅ AI COORDINATION ENABLED - Vehicles will share intentions`, 'AI');
      } else {
        addLog(`⚠️ NO AI - Vehicles operate independently (collision likely)`, 'SYSTEM');
      }

    } catch (error) {
      setState(prev => ({
        ...prev,
        isLoading: false,
        error: error instanceof Error ? error.message : 'Unknown error loading scenario'
      }));
    }
  }, [addLog]);

  // Animation loop
  const loop = useCallback(() => {
    if (!isRunningRef.current || !scenarioDataRef.current) return;

    const now = Date.now();
    const elapsed = now - lastFrameTimeRef.current;
    const FRAME_DURATION = 100 / speedRef.current; // 100ms per step at speed 1

    if (elapsed >= FRAME_DURATION) {
      lastFrameTimeRef.current = now;
      const data = scenarioDataRef.current;
      const step = currentStepRef.current;

      // Check if simulation complete
      if (step >= data.total_steps) {
        const outcome = getScenarioOutcome(data);
        
        if (outcome.collision) {
          addLog(`💥 COLLISION OCCURRED at step ${outcome.collision_step || step}`, 'SYSTEM');
          addLog(`❌ Safety Score: ${outcome.safety_score}%`, 'SYSTEM');
          if (data.analysis?.collision_cause) {
            addLog(`📊 Cause: ${data.analysis.collision_cause}`, 'SYSTEM');
          }
        } else {
          addLog(`✅ SCENARIO COMPLETE - No collision!`, 'AI');
          addLog(`🏆 Safety Score: ${outcome.safety_score}%`, 'AI');
          if (data.analysis?.success_reason) {
            addLog(`📊 Success: ${data.analysis.success_reason}`, 'AI');
          }
        }

        setState(prev => ({ ...prev, isRunning: false }));
        isRunningRef.current = false;
        return;
      }

      // Get interpolated state for smooth animation
      const progress = (step % 5) / 5; // Interpolate between logged steps
      const { cars, trafficLight, log } = interpolateStep(data, step, progress);

      // Log any step-specific messages
      if (log && step % 5 === 0) {
        const source = log.includes('AI') ? 'AI' : 'SYSTEM';
        addLog(log, source);
      }

      setState(prev => ({
        ...prev,
        cars,
        trafficLight,
        currentStep: step
      }));

      currentStepRef.current = step + 1;
    }

    animationRef.current = requestAnimationFrame(loop);
  }, [addLog]);

  // Start simulation
  const handleStart = useCallback(() => {
    if (state.isRunning || !state.scenarioData) return;
    
    setState(prev => ({ ...prev, isRunning: true }));
    isRunningRef.current = true;
    lastFrameTimeRef.current = Date.now();
    
    addLog(`🚀 Simulation STARTED`, 'SYSTEM');
    loop();
  }, [state.isRunning, state.scenarioData, addLog, loop]);

  // Reset simulation
  const handleReset = useCallback(() => {
    if (animationRef.current) {
      cancelAnimationFrame(animationRef.current);
    }

    isRunningRef.current = false;
    currentStepRef.current = 0;

    if (state.scenarioData) {
      const { cars, trafficLight } = getInitialStateFromJSON(state.scenarioData);
      setState(prev => ({
        ...prev,
        cars,
        trafficLight,
        currentStep: 0,
        isRunning: false,
        logs: []
      }));
      addLog(`🔄 Simulation RESET`, 'SYSTEM');
    }
  }, [state.scenarioData, addLog]);

  // Set scenario
  const setScenario = useCallback((scenario: Scenario) => {
    handleReset();
    loadScenario(scenario);
  }, [handleReset, loadScenario]);

  // Set speed
  const setSpeed = useCallback((speed: number) => {
    setState(prev => ({ ...prev, speed }));
  }, []);

  // Set view options
  const setViewOptions = useCallback((updater: ViewOptions | ((prev: ViewOptions) => ViewOptions)) => {
    setState(prev => ({
      ...prev,
      viewOptions: typeof updater === 'function' ? updater(prev.viewOptions) : updater
    }));
  }, []);

  // Set selected car
  const setSelectedCarId = useCallback((id: CarId | null) => {
    setState(prev => ({ ...prev, selectedCarId: id }));
  }, []);

  // Load initial scenario on mount
  useEffect(() => {
    loadScenario(state.scenario);
  }, []); // Only on mount

  // Cleanup on unmount
  useEffect(() => {
    return () => {
      if (animationRef.current) {
        cancelAnimationFrame(animationRef.current);
      }
    };
  }, []);

  return {
    // State
    cars: state.cars,
    scenario: state.scenario,
    isRunning: state.isRunning,
    trafficLight: state.trafficLight,
    logs: state.logs,
    speed: state.speed,
    viewOptions: state.viewOptions,
    selectedCarId: state.selectedCarId,
    error: state.error,
    currentStep: state.currentStep,
    totalSteps: state.totalSteps,
    outcome: state.outcome,
    isLoading: state.isLoading,
    
    // Compatibility props (unused in scripted mode)
    mapData: null as MapData | null,
    isProcessingAI: false,
    report: null as string | null,
    isAnalyzing: false,
    hasApiKey: false,
    mergeResult: null,
    mergeStep: 0,
    selectedLocation: null,
    comparisonMode: false,

    // Actions
    setScenario,
    setSpeed,
    setViewOptions,
    setSelectedCarId,
    handleStart,
    handleReset,
    
    // Stubs for compatibility
    handleLocationSearch: async () => {},
    handleRealWorldLocationSelect: () => {},
    handleAnalyze: async () => {},
    clearReport: () => {}
  };
};

export default useScriptedSimulation;
