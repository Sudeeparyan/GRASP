/**
 * Vehicle Behavior Module
 * Handles AI-driven vehicle behavior and decision application
 */

import { CarState, CarAction, VehicleType } from '../types';
import {
  BASE_SPEED,
  MAX_SPEED,
  BRAKE_MULTIPLIER,
  ACCELERATE_MULTIPLIER,
  LANE_CHANGE_SPEED,
  LANE_CHANGE_SNAP_THRESHOLD,
  HIGHWAY_Y_TOP,
  HIGHWAY_Y_MID,
  HIGHWAY_Y_BOT,
  HIGHWAY_LANE_HEIGHT,
  VELOCITY_THRESHOLD,
} from '../constants';

/**
 * Get lane Y position by lane index (0 = top, 1 = mid, 2 = bottom)
 */
export const getLaneY = (laneIndex: number): number => {
  switch (laneIndex) {
    case 0:
      return HIGHWAY_Y_TOP;
    case 1:
      return HIGHWAY_Y_MID;
    case 2:
      return HIGHWAY_Y_BOT;
    default:
      return HIGHWAY_Y_MID;
  }
};

/**
 * Get current lane index from Y position
 */
export const getCurrentLane = (y: number): number => {
  const lanes = [HIGHWAY_Y_TOP, HIGHWAY_Y_MID, HIGHWAY_Y_BOT];
  let closestLane = 1;
  let minDistance = Infinity;

  lanes.forEach((laneY, index) => {
    const distance = Math.abs(y - laneY);
    if (distance < minDistance) {
      minDistance = distance;
      closestLane = index;
    }
  });

  return closestLane;
};

/**
 * Apply AI-driven behavior to a vehicle
 */
export const applyAgentBehavior = (
  car: CarState,
  action: CarAction['action']
): CarState => {
  const updatedCar = { ...car };

  // Don't update crashed cars or pedestrians
  if (car.crashed || car.type === VehicleType.PEDESTRIAN) {
    return updatedCar;
  }

  // Get current speed
  const currentSpeed = Math.sqrt(
    car.velocity.x * car.velocity.x + car.velocity.y * car.velocity.y
  );

  // Determine primary direction of movement
  // When velocity is zero (stopped), use car dimensions to determine original direction:
  // Horizontal cars have width > height, vertical cars have height > width
  const isVelocityZero = currentSpeed < VELOCITY_THRESHOLD;
  const isHorizontal = isVelocityZero 
    ? car.width > car.height  // Use dimensions when stopped
    : Math.abs(car.velocity.x) > Math.abs(car.velocity.y);  // Use velocity when moving
  const primaryAxis = isHorizontal ? 'x' : 'y';
  const primarySign = isHorizontal
    ? Math.sign(car.velocity.x) || 1
    : Math.sign(car.velocity.y) || 1;

  let newSpeed = currentSpeed;

  switch (action) {
    case 'accelerate':
      newSpeed = Math.min(
        Math.max(currentSpeed, BASE_SPEED) * ACCELERATE_MULTIPLIER,
        MAX_SPEED
      );
      updatedCar.intention = 'Accelerating';
      break;

    case 'brake':
      newSpeed = currentSpeed * BRAKE_MULTIPLIER;
      if (newSpeed < VELOCITY_THRESHOLD) newSpeed = 0;
      updatedCar.intention = 'Braking';
      break;

    case 'maintain':
      // Keep current speed
      updatedCar.intention = 'Cruising';
      break;

    case 'lane_left':
      // Move to the left lane (decrease Y for horizontal movement)
      const currentLaneL = getCurrentLane(car.position.y);
      if (currentLaneL > 0) {
        updatedCar.targetLaneY = getLaneY(currentLaneL - 1);
        updatedCar.intention = 'Lane Change Left';
      }
      break;

    case 'lane_right':
      // Move to the right lane (increase Y for horizontal movement)
      const currentLaneR = getCurrentLane(car.position.y);
      if (currentLaneR < 2) {
        updatedCar.targetLaneY = getLaneY(currentLaneR + 1);
        updatedCar.intention = 'Lane Change Right';
      }
      break;
  }

  // Apply speed changes
  if (primaryAxis === 'x') {
    updatedCar.velocity.x = primarySign * newSpeed;
  } else {
    updatedCar.velocity.y = primarySign * newSpeed;
  }

  // Handle smooth lane change
  if (updatedCar.targetLaneY !== undefined) {
    const diff = updatedCar.targetLaneY - car.position.y;
    if (Math.abs(diff) > LANE_CHANGE_SNAP_THRESHOLD) {
      // Move towards target lane
      updatedCar.position.y += Math.sign(diff) * LANE_CHANGE_SPEED;
    } else {
      // Snap to lane and clear target
      updatedCar.position.y = updatedCar.targetLaneY;
      updatedCar.targetLaneY = undefined;
      updatedCar.intention = 'Cruising';
    }
  }

  // Update position based on velocity
  updatedCar.position = {
    x: car.position.x + updatedCar.velocity.x,
    y: updatedCar.position.y + updatedCar.velocity.y,
  };

  return updatedCar;
};

/**
 * Apply emergency braking
 */
export const applyEmergencyBrake = (car: CarState): CarState => {
  return {
    ...car,
    velocity: { x: 0, y: 0 },
    intention: 'Emergency Stop',
  };
};

/**
 * Check if vehicle is changing lanes
 */
export const isChangingLanes = (car: CarState): boolean => {
  return car.targetLaneY !== undefined;
};

/**
 * Get recommended action based on distance to obstacle
 */
export const getRecommendedAction = (
  distanceToObstacle: number,
  currentSpeed: number
): CarAction['action'] => {
  const stoppingDistance = (currentSpeed * currentSpeed) / (2 * BRAKE_MULTIPLIER * 10);

  if (distanceToObstacle < stoppingDistance * 0.5) {
    return 'brake';
  } else if (distanceToObstacle < stoppingDistance) {
    return 'maintain';
  } else {
    return 'accelerate';
  }
};
