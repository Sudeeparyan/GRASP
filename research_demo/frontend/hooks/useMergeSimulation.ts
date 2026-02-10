/**
 * Custom hook for kinematic bicycle model merge simulation
 * Integrates with existing simulation framework
 */

import { useCallback, useRef, useState } from 'react';
import { CarState, CarId, VehicleType, Scenario, SimulationLog, MergeSimulationResult } from '../types';
import { 
  simulateMergeScenario, 
  toCanvasCoords, 
  SIM_CONFIG,
  LANE_LEFT_Y,
  LANE_RIGHT_Y,
  VehicleState
} from '../utils/mergeSimulation';
import { CANVAS_WIDTH, CANVAS_HEIGHT, CAR_WIDTH, CAR_HEIGHT } from '../constants';

export interface MergeSimulationState {
  isRunning: boolean;
  currentStep: number;
  totalSteps: number;
  result: MergeSimulationResult | null;
  cars: CarState[];
  logs: SimulationLog[];
  metrics: {
    collision: boolean;
    collisionTime: number | null;
    minDistance: number;
    minTTC: number;
  } | null;
}

const createLogEntry = (message: string, source: string = 'SYSTEM'): SimulationLog => {
  const now = new Date();
  const ts = `${now.getHours()}:${now.getMinutes()}:${now.getSeconds()}`;
  return { timestamp: ts, message, source };
};

// Convert kinematic state to CarState for rendering
const kinematicToCarState = (
  state: VehicleState,
  id: CarId,
  color: string,
  intention: string,
  crashed: boolean = false
): CarState => {
  const canvas = toCanvasCoords(state, CANVAS_WIDTH, CANVAS_HEIGHT);
  
  return {
    id,
    type: VehicleType.CAR,
    position: { x: canvas.x - CAR_HEIGHT / 2, y: canvas.y - CAR_WIDTH / 2 },
    velocity: { 
      x: state.v * Math.cos(state.psi) * 0.5, // Scale for visualization
      y: -state.v * Math.sin(state.psi) * 0.5 
    },
    width: CAR_HEIGHT, // Swapped for horizontal orientation
    height: CAR_WIDTH,
    color,
    intention,
    crashed,
  };
};

export const useMergeSimulation = () => {
  const [state, setState] = useState<MergeSimulationState>({
    isRunning: false,
    currentStep: 0,
    totalSteps: 0,
    result: null,
    cars: [],
    logs: [],
    metrics: null,
  });

  const animationRef = useRef<number>(0);
  const stepRef = useRef<number>(0);
  const resultRef = useRef<MergeSimulationResult | null>(null);

  // Run simulation and get full result
  const runSimulation = useCallback((scenario: 'no_intent' | 'intent') => {
    // Run the kinematic simulation
    const result = simulateMergeScenario(scenario);
    resultRef.current = result;
    
    const totalSteps = result.trajectory.length;
    stepRef.current = 0;
    
    // Initial log
    const logs: SimulationLog[] = [
      createLogEntry(`Starting Merge Scenario: ${scenario === 'no_intent' ? 'NO Intention Sharing' : 'WITH Intention Sharing'}`, 'SYSTEM'),
      createLogEntry(`Leader: x=40m, y=${LANE_LEFT_Y.toFixed(2)}m, v=20m/s`, 'SYSTEM'),
      createLogEntry(`Follower: x=28m, y=${LANE_RIGHT_Y.toFixed(2)}m, v=22m/s`, 'SYSTEM'),
    ];
    
    // Convert initial state to cars
    const step = result.trajectory[0];
    if (!step) {
      console.error('Empty trajectory');
      return;
    }
    
    const leaderColor = scenario === 'no_intent' ? '#f59e0b' : '#10b981';
    const followerColor = scenario === 'no_intent' ? '#ef4444' : '#6366f1';
    
    const cars: CarState[] = [
      kinematicToCarState(
        step.leader, 
        CarId.A, 
        leaderColor, 
        scenario === 'no_intent' ? 'Merging (No Comm)' : 'Merging (Broadcasting)'
      ),
      kinematicToCarState(
        step.follower, 
        CarId.B, 
        followerColor, 
        scenario === 'no_intent' ? 'Cruising (Reactive)' : 'Proactive Avoidance'
      ),
    ];
    
    setState({
      isRunning: true,
      currentStep: 0,
      totalSteps,
      result,
      cars,
      logs,
      metrics: {
        collision: result.collision_flag,
        collisionTime: result.time_of_collision,
        minDistance: result.min_distance,
        minTTC: result.min_ttc,
      },
    });
    
    return result;
  }, []);

  // Step through the simulation for animation
  const stepSimulation = useCallback(() => {
    if (!resultRef.current) return false;
    
    const result = resultRef.current;
    const nextStep = stepRef.current + 1;
    
    if (nextStep >= result.trajectory.length) {
      // Simulation complete
      setState(prev => ({
        ...prev,
        isRunning: false,
        logs: [
          ...prev.logs,
          createLogEntry(
            result.collision_flag 
              ? `COLLISION at t=${result.time_of_collision?.toFixed(2)}s! Min distance: ${result.min_distance.toFixed(2)}m`
              : `SUCCESS! Collision avoided. Min distance: ${result.min_distance.toFixed(2)}m`,
            result.collision_flag ? 'SYSTEM' : 'AI'
          ),
        ],
      }));
      return false;
    }
    
    stepRef.current = nextStep;
    const step = result.trajectory[nextStep];
    if (!step) {
      return false;
    }
    
    const scenario = result.scenario;
    
    const leaderColor = scenario === 'no_intent' ? '#f59e0b' : '#10b981';
    const followerColor = scenario === 'no_intent' ? '#ef4444' : '#6366f1';
    
    // Check for collision state
    const collision = step.collision;
    
    const cars: CarState[] = [
      kinematicToCarState(
        step.leader, 
        CarId.A, 
        leaderColor, 
        scenario === 'no_intent' ? 'Merging (No Comm)' : 'Merging (Broadcasting)',
        collision
      ),
      kinematicToCarState(
        step.follower, 
        CarId.B, 
        followerColor, 
        scenario === 'no_intent' ? 'Cruising (Reactive)' : 'Proactive Avoidance',
        collision
      ),
    ];
    
    // Add logs at key moments
    const newLogs: SimulationLog[] = [];
    const t = step.t;
    
    if (Math.abs(t - SIM_CONFIG.T_INTENT_BROADCAST) < SIM_CONFIG.dt) {
      newLogs.push(createLogEntry(`T=${t.toFixed(1)}s: Approaching obstacle`, 'SYSTEM'));
      if (scenario === 'intent') {
        newLogs.push(createLogEntry(`📡 INTENT BROADCAST: Merging car signals need to merge`, 'AI'));
      }
    }
    
    if (Math.abs(t - SIM_CONFIG.T_MERGE_START) < SIM_CONFIG.dt) {
      newLogs.push(createLogEntry(`T=${t.toFixed(1)}s: Merging car starts lane change`, 'SYSTEM'));
      if (scenario === 'intent') {
        newLogs.push(createLogEntry(`✅ Proactive car: Accelerating to clear merge zone`, 'AI'));
      } else {
        newLogs.push(createLogEntry(`⚠️ Proactive car: No warning - still unaware!`, 'SYSTEM'));
      }
    }
    
    if (collision && !state.cars.some(c => c.crashed)) {
      newLogs.push(createLogEntry(`COLLISION DETECTED at t=${t.toFixed(2)}s!`, 'SYSTEM'));
    }
    
    setState(prev => ({
      ...prev,
      currentStep: nextStep,
      cars,
      logs: newLogs.length > 0 ? [...prev.logs, ...newLogs] : prev.logs,
    }));
    
    return !collision; // Continue if no collision
  }, [state.cars]);

  // Animation loop
  const startAnimation = useCallback((scenario: 'no_intent' | 'intent', speed: number = 1) => {
    runSimulation(scenario);
    
    const animate = () => {
      const shouldContinue = stepSimulation();
      
      if (shouldContinue && resultRef.current) {
        animationRef.current = window.setTimeout(() => {
          requestAnimationFrame(animate);
        }, (SIM_CONFIG.dt * 1000) / speed);
      }
    };
    
    // Start animation after a brief delay
    animationRef.current = window.setTimeout(animate, 500);
  }, [runSimulation, stepSimulation]);

  // Stop animation
  const stopAnimation = useCallback(() => {
    if (animationRef.current) {
      clearTimeout(animationRef.current);
      cancelAnimationFrame(animationRef.current);
    }
    setState(prev => ({ ...prev, isRunning: false }));
  }, []);

  // Reset
  const reset = useCallback(() => {
    stopAnimation();
    stepRef.current = 0;
    resultRef.current = null;
    setState({
      isRunning: false,
      currentStep: 0,
      totalSteps: 0,
      result: null,
      cars: [],
      logs: [],
      metrics: null,
    });
  }, [stopAnimation]);

  // Get comparison results
  const runComparison = useCallback(() => {
    const noIntentResult = simulateMergeScenario('no_intent');
    const intentResult = simulateMergeScenario('intent');
    
    return {
      no_intent: noIntentResult,
      intent: intentResult,
    };
  }, []);

  return {
    state,
    runSimulation,
    startAnimation,
    stopAnimation,
    stepSimulation,
    reset,
    runComparison,
  };
};

export default useMergeSimulation;
