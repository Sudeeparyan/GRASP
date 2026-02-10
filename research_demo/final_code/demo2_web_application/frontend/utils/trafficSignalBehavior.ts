/**
 * Traffic Signal Behavior Module
 * Handles traffic signal compliance for AI and human drivers
 * AI strictly follows traffic rules, human drivers may violate them
 */

import { CarState, TrafficLightPhase, VehicleType } from '../types';
import { INTERSECTION_CENTER, T_MAIN_Y, T_STEM_X } from '../constants';

// Distance from intersection where vehicles should check traffic lights
export const TRAFFIC_LIGHT_CHECK_DISTANCE = 150;
// Distance from intersection where vehicles must stop if red
export const TRAFFIC_LIGHT_STOP_DISTANCE = 80;
// Human driver red light violation probability (30% chance to run red)
export const HUMAN_RED_LIGHT_VIOLATION_RATE = 0.3;

/**
 * Determines if a vehicle is approaching or at an intersection
 * This includes vehicles that are waiting at the stop line
 */
export const isApproachingIntersection = (
  car: CarState,
  intersectionCenter: { x: number; y: number } = INTERSECTION_CENTER
): boolean => {
  const dx = Math.abs(car.position.x - intersectionCenter.x);
  const dy = Math.abs(car.position.y - intersectionCenter.y);
  const distance = Math.sqrt(dx * dx + dy * dy);
  // Include cars that are approaching OR waiting at the intersection (stopped)
  // Only exclude cars that have passed through the intersection center
  return distance < TRAFFIC_LIGHT_CHECK_DISTANCE;
};

/**
 * Determines if a vehicle has passed through the intersection center
 * based on its position relative to the center and its movement direction
 */
export const hasPassedIntersection = (
  car: CarState,
  intersectionCenter: { x: number; y: number } = INTERSECTION_CENTER
): boolean => {
  const isHorizontal = car.width > car.height;
  
  if (isHorizontal) {
    // For horizontal cars, check if they've passed the center X
    // Car moving right (vx > 0) has passed if x > center.x + margin
    // Car moving left (vx < 0) has passed if x < center.x - margin
    const margin = 60; // Past center by this amount
    if (car.velocity.x > 0) {
      return car.position.x > intersectionCenter.x + margin;
    } else if (car.velocity.x < 0) {
      return car.position.x < intersectionCenter.x - margin;
    }
  } else {
    // For vertical cars, check if they've passed the center Y
    const margin = 60;
    if (car.velocity.y > 0) {
      return car.position.y > intersectionCenter.y + margin;
    } else if (car.velocity.y < 0) {
      return car.position.y < intersectionCenter.y - margin;
    }
  }
  
  return false;
};

/**
 * Determines if a vehicle is at the stop line
 */
export const isAtStopLine = (
  car: CarState,
  intersectionCenter: { x: number; y: number } = INTERSECTION_CENTER
): boolean => {
  const dx = Math.abs(car.position.x - intersectionCenter.x);
  const dy = Math.abs(car.position.y - intersectionCenter.y);
  const distance = Math.sqrt(dx * dx + dy * dy);
  return distance <= TRAFFIC_LIGHT_STOP_DISTANCE && distance > 40;
};

/**
 * Determines if a vehicle is moving horizontally or vertically
 * When velocity is zero (stopped), uses car dimensions to determine original direction:
 * Horizontal cars have width > height, vertical cars have height > width
 */
export const getVehicleDirection = (car: CarState): 'horizontal' | 'vertical' => {
  const isVelocityZero = car.velocity.x === 0 && car.velocity.y === 0;
  
  if (isVelocityZero) {
    // Use car dimensions to determine direction when stopped
    return car.width > car.height ? 'horizontal' : 'vertical';
  }
  
  return Math.abs(car.velocity.x) > Math.abs(car.velocity.y) ? 'horizontal' : 'vertical';
};

/**
 * Checks if the traffic light allows the vehicle to proceed
 */
export const canProceed = (
  car: CarState,
  trafficLightPhase: TrafficLightPhase
): boolean => {
  const direction = getVehicleDirection(car);
  
  switch (trafficLightPhase) {
    case TrafficLightPhase.VERTICAL_GREEN:
      return direction === 'vertical';
    case TrafficLightPhase.HORIZONTAL_GREEN:
      return direction === 'horizontal';
    case TrafficLightPhase.ALL_RED:
      return false;
    case TrafficLightPhase.FLASHING_RED:
      return false; // Should stop and proceed with caution
    case TrafficLightPhase.OFF:
      return true;
    default:
      return true;
  }
};

/**
 * Checks if traffic light shows red for this vehicle's direction
 */
export const isRedLight = (
  car: CarState,
  trafficLightPhase: TrafficLightPhase
): boolean => {
  const direction = getVehicleDirection(car);
  
  switch (trafficLightPhase) {
    case TrafficLightPhase.VERTICAL_GREEN:
      return direction === 'horizontal';
    case TrafficLightPhase.HORIZONTAL_GREEN:
      return direction === 'vertical';
    case TrafficLightPhase.ALL_RED:
      return true;
    case TrafficLightPhase.FLASHING_RED:
      return true;
    default:
      return false;
  }
};

/**
 * Checks if traffic light shows green for this vehicle's direction
 */
export const isGreenLight = (
  car: CarState,
  trafficLightPhase: TrafficLightPhase
): boolean => {
  const direction = getVehicleDirection(car);
  
  switch (trafficLightPhase) {
    case TrafficLightPhase.VERTICAL_GREEN:
      return direction === 'vertical';
    case TrafficLightPhase.HORIZONTAL_GREEN:
      return direction === 'horizontal';
    default:
      return false;
  }
};

/**
 * AI Vehicle Behavior: Strictly follows traffic rules
 * Returns the action the AI vehicle should take based on traffic signal
 */
export const getAITrafficBehavior = (
  car: CarState,
  trafficLightPhase: TrafficLightPhase,
  intersectionCenter: { x: number; y: number } = INTERSECTION_CENTER
): { action: 'proceed' | 'stop' | 'caution'; intention: string } => {
  // Skip if pedestrian
  if (car.type === VehicleType.PEDESTRIAN) {
    return { action: 'proceed', intention: 'Pedestrian Crossing' };
  }

  const approaching = isApproachingIntersection(car, intersectionCenter);
  const atStopLine = isAtStopLine(car, intersectionCenter);
  
  if (!approaching && !atStopLine) {
    return { action: 'proceed', intention: 'AI: Cruising' };
  }

  // Check traffic light
  if (isGreenLight(car, trafficLightPhase)) {
    return { action: 'proceed', intention: 'AI: Green Light - Proceeding' };
  }
  
  if (isRedLight(car, trafficLightPhase)) {
    if (atStopLine || approaching) {
      return { action: 'stop', intention: 'AI: Red Light - STOPPED' };
    }
  }
  
  if (trafficLightPhase === TrafficLightPhase.FLASHING_RED) {
    return { action: 'caution', intention: 'AI: Flashing Red - Caution' };
  }
  
  if (trafficLightPhase === TrafficLightPhase.ALL_RED) {
    return { action: 'stop', intention: 'AI: All Red - Waiting' };
  }

  return { action: 'proceed', intention: 'AI: Proceeding' };
};

/**
 * Human Driver Behavior: May violate traffic rules
 * Has a chance to run red lights, causing potential collisions
 */
export const getHumanTrafficBehavior = (
  car: CarState,
  trafficLightPhase: TrafficLightPhase,
  violationSeed?: number, // Optional seed for deterministic behavior
  intersectionCenter: { x: number; y: number } = INTERSECTION_CENTER
): { action: 'proceed' | 'stop' | 'violation'; intention: string; willViolate: boolean } => {
  // Skip if pedestrian
  if (car.type === VehicleType.PEDESTRIAN) {
    return { action: 'proceed', intention: 'Pedestrian', willViolate: false };
  }

  const approaching = isApproachingIntersection(car, intersectionCenter);
  const atStopLine = isAtStopLine(car, intersectionCenter);
  
  if (!approaching && !atStopLine) {
    return { action: 'proceed', intention: 'Human: Driving', willViolate: false };
  }

  // Check traffic light
  if (isGreenLight(car, trafficLightPhase)) {
    return { action: 'proceed', intention: 'Human: Green - Go', willViolate: false };
  }
  
  if (isRedLight(car, trafficLightPhase)) {
    // Human drivers might run red lights!
    const random = violationSeed !== undefined ? violationSeed : Math.random();
    const willViolate = random < HUMAN_RED_LIGHT_VIOLATION_RATE;
    
    if (willViolate) {
      return { 
        action: 'violation', 
        intention: '⚠️ Human: RUNNING RED LIGHT!', 
        willViolate: true 
      };
    } else {
      return { 
        action: 'stop', 
        intention: 'Human: Red - Stopped', 
        willViolate: false 
      };
    }
  }

  return { action: 'proceed', intention: 'Human: Proceeding', willViolate: false };
};

/**
 * AI Collision Avoidance: Detects and avoids collisions even when other drivers violate rules
 */
export const detectPotentialCollision = (
  aiCar: CarState,
  otherCars: CarState[],
  predictionTime: number = 30 // frames to predict ahead
): { 
  willCollide: boolean; 
  collidingCar: CarState | null; 
  timeToCollision: number;
  avoidanceAction: 'brake' | 'none';
} => {
  // Predict AI car's future position
  const aiPredictedX = aiCar.position.x + aiCar.velocity.x * predictionTime;
  const aiPredictedY = aiCar.position.y + aiCar.velocity.y * predictionTime;
  
  let closestCollision = Infinity;
  let collidingCar: CarState | null = null;
  
  for (const other of otherCars) {
    if (other.id === aiCar.id || other.crashed) continue;
    
    // Predict other car's future position
    const otherPredictedX = other.position.x + other.velocity.x * predictionTime;
    const otherPredictedY = other.position.y + other.velocity.y * predictionTime;
    
    // Check for potential collision
    const dx = Math.abs(aiPredictedX - otherPredictedX);
    const dy = Math.abs(aiPredictedY - otherPredictedY);
    
    // Collision box check (with safety margin)
    const collisionMargin = 40;
    if (dx < (aiCar.width + other.width) / 2 + collisionMargin && 
        dy < (aiCar.height + other.height) / 2 + collisionMargin) {
      
      // Calculate time to collision more precisely
      const currentDist = Math.sqrt(
        Math.pow(aiCar.position.x - other.position.x, 2) + 
        Math.pow(aiCar.position.y - other.position.y, 2)
      );
      
      const relVelX = aiCar.velocity.x - other.velocity.x;
      const relVelY = aiCar.velocity.y - other.velocity.y;
      const relSpeed = Math.sqrt(relVelX * relVelX + relVelY * relVelY);
      
      const ttc = relSpeed > 0 ? currentDist / relSpeed : Infinity;
      
      if (ttc < closestCollision) {
        closestCollision = ttc;
        collidingCar = other;
      }
    }
  }
  
  const willCollide = closestCollision < predictionTime;
  
  return {
    willCollide,
    collidingCar,
    timeToCollision: closestCollision,
    avoidanceAction: willCollide ? 'brake' : 'none'
  };
};

/**
 * Apply AI safety behavior - emergency braking when detecting rule violators
 */
export const applyAISafetyBehavior = (
  car: CarState,
  allCars: CarState[],
  trafficLightPhase: TrafficLightPhase
): CarState => {
  const updatedCar = { ...car };
  
  // Get AI traffic behavior first
  const trafficBehavior = getAITrafficBehavior(car, trafficLightPhase);
  
  // Check for potential collisions from rule violators
  const collisionCheck = detectPotentialCollision(car, allCars);
  
  // If collision detected, emergency brake
  if (collisionCheck.willCollide && collisionCheck.timeToCollision < 20) {
    updatedCar.velocity = { x: car.velocity.x * 0.3, y: car.velocity.y * 0.3 };
    updatedCar.intention = `AI: EMERGENCY BRAKE - Avoiding ${collisionCheck.collidingCar?.id}!`;
    return updatedCar;
  }
  
  // Apply traffic light behavior
  if (trafficBehavior.action === 'stop') {
    updatedCar.velocity = { x: 0, y: 0 };
    updatedCar.intention = trafficBehavior.intention;
  } else if (trafficBehavior.action === 'caution') {
    updatedCar.velocity = { x: car.velocity.x * 0.5, y: car.velocity.y * 0.5 };
    updatedCar.intention = trafficBehavior.intention;
  } else {
    updatedCar.intention = trafficBehavior.intention;
  }
  
  return updatedCar;
};

/**
 * Apply Human driver behavior - may violate traffic rules
 */
export const applyHumanDriverBehavior = (
  car: CarState,
  trafficLightPhase: TrafficLightPhase,
  violationSeed?: number
): CarState => {
  const updatedCar = { ...car };
  
  const behavior = getHumanTrafficBehavior(car, trafficLightPhase, violationSeed);
  
  if (behavior.action === 'stop') {
    updatedCar.velocity = { x: 0, y: 0 };
    updatedCar.intention = behavior.intention;
  } else if (behavior.action === 'violation') {
    // Running red light - keep moving, possibly faster (rushing through)
    updatedCar.velocity = { x: car.velocity.x * 1.2, y: car.velocity.y * 1.2 };
    updatedCar.intention = behavior.intention;
  } else {
    updatedCar.intention = behavior.intention;
  }
  
  return updatedCar;
};

/**
 * Get the current traffic signal status as a display string
 */
export const getTrafficSignalStatus = (phase: TrafficLightPhase): string => {
  switch (phase) {
    case TrafficLightPhase.VERTICAL_GREEN:
      return '🟢 Vertical: GO | 🔴 Horizontal: STOP';
    case TrafficLightPhase.HORIZONTAL_GREEN:
      return '🔴 Vertical: STOP | 🟢 Horizontal: GO';
    case TrafficLightPhase.ALL_RED:
      return '🔴 ALL DIRECTIONS: STOP';
    case TrafficLightPhase.FLASHING_RED:
      return '🔴 FLASHING RED: STOP & PROCEED WITH CAUTION';
    case TrafficLightPhase.OFF:
      return '⚫ SIGNALS OFF';
    default:
      return 'Unknown';
  }
};
