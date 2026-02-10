/**
 * Physics Engine for Autodrive Simulation
 * Handles collision detection, physics updates, and distance calculations
 */

import { CarState } from '../types';
import {
  BASE_SPEED,
  MAX_SPEED,
  BRAKE_MULTIPLIER,
  ACCELERATE_MULTIPLIER,
  VELOCITY_THRESHOLD,
  CAR_WIDTH,
  CAR_HEIGHT,
  CANVAS_WIDTH,
  CANVAS_HEIGHT,
  BOUNDS_BUFFER,
} from '../constants';

/**
 * Calculate Euclidean distance between two points
 */
export const getDistanceFromPoints = (p1: { x: number; y: number }, p2: { x: number; y: number }): number => {
  const dx = p1.x - p2.x;
  const dy = p1.y - p2.y;
  return Math.sqrt(dx * dx + dy * dy);
};

/**
 * Calculate Euclidean distance between two car positions
 */
export const getDistance = (car1: CarState | { x: number; y: number }, car2: CarState | { x: number; y: number }): number => {
  const p1 = 'position' in car1 ? car1.position : car1;
  const p2 = 'position' in car2 ? car2.position : car2;
  return getDistanceFromPoints(p1, p2);
};

/**
 * Check for collision between two cars using AABB (Axis-Aligned Bounding Box)
 */
export const checkCollision = (car1: CarState, car2: CarState): boolean => {
  // Get bounding box corners
  const left1 = car1.position.x - car1.width / 2;
  const right1 = car1.position.x + car1.width / 2;
  const top1 = car1.position.y - car1.height / 2;
  const bottom1 = car1.position.y + car1.height / 2;

  const left2 = car2.position.x - car2.width / 2;
  const right2 = car2.position.x + car2.width / 2;
  const top2 = car2.position.y - car2.height / 2;
  const bottom2 = car2.position.y + car2.height / 2;

  // Check for overlap
  return !(left1 > right2 || right1 < left2 || top1 > bottom2 || bottom1 < top2);
};

/**
 * Check for collisions between all cars in the array
 * Returns array of collision pairs
 */
export const checkAllCollisions = (cars: CarState[]): Array<[CarState, CarState]> => {
  const collisions: Array<[CarState, CarState]> = [];

  for (let i = 0; i < cars.length; i++) {
    for (let j = i + 1; j < cars.length; j++) {
      const car1 = cars[i];
      const car2 = cars[j];
      if (car1 && car2 && checkCollision(car1, car2)) {
        collisions.push([car1, car2]);
      }
    }
  }

  return collisions;
};

/**
 * Update car physics based on action
 */
export const updateCarPhysics = (
  car: CarState,
  action: 'accelerate' | 'brake' | 'maintain' | 'lane_left' | 'lane_right' = 'maintain'
): CarState => {
  const updatedCar = { ...car };

  // Don't update crashed cars
  if (car.crashed) {
    updatedCar.velocity = { x: 0, y: 0 };
    return updatedCar;
  }

  // Get current speed magnitude
  const currentSpeed = Math.sqrt(
    car.velocity.x * car.velocity.x + car.velocity.y * car.velocity.y
  );

  // Determine dominant direction
  // When velocity is zero, use car dimensions to determine original direction:
  // Horizontal cars have width > height, vertical cars have height > width
  const isVelocityZero = currentSpeed < VELOCITY_THRESHOLD;
  const isHorizontal = isVelocityZero 
    ? car.width > car.height  // Use dimensions when stopped
    : Math.abs(car.velocity.x) > Math.abs(car.velocity.y);  // Use velocity when moving
  
  // When velocity is zero, determine direction from car's position relative to intersection
  // For 4-way intersection at center (400, 300):
  // - Car on left (x < 400) moves right (+x)
  // - Car on right (x > 400) moves left (-x)
  // - Car on top (y < 300) moves down (+y)
  // - Car on bottom (y > 300) moves up (-y)
  const INTERSECTION_CENTER_X = 400;
  const INTERSECTION_CENTER_Y = 300;
  
  let directionX = Math.sign(car.velocity.x);
  let directionY = Math.sign(car.velocity.y);
  
  // If velocity is zero, infer direction from position
  if (isVelocityZero || (directionX === 0 && directionY === 0)) {
    if (isHorizontal) {
      directionX = car.position.x < INTERSECTION_CENTER_X ? 1 : -1;
      directionY = 0;
    } else {
      directionX = 0;
      directionY = car.position.y < INTERSECTION_CENTER_Y ? 1 : -1;
    }
  }
  
  const direction = isHorizontal
    ? { x: directionX || 1, y: 0 }
    : { x: 0, y: directionY || 1 };

  let newSpeed = currentSpeed;

  switch (action) {
    case 'accelerate':
      newSpeed = Math.min(currentSpeed * ACCELERATE_MULTIPLIER, MAX_SPEED);
      if (newSpeed < BASE_SPEED) newSpeed = BASE_SPEED;
      break;

    case 'brake':
      newSpeed = currentSpeed * BRAKE_MULTIPLIER;
      if (newSpeed < VELOCITY_THRESHOLD) newSpeed = 0;
      break;

    case 'maintain':
      // Maintain current velocity
      break;

    case 'lane_left':
    case 'lane_right':
      // Lane changes are handled separately in the simulation loop
      break;
  }

  // Apply new velocity
  if (isHorizontal || Math.abs(car.velocity.x) > VELOCITY_THRESHOLD) {
    updatedCar.velocity.x = direction.x * newSpeed;
  }
  if (!isHorizontal || Math.abs(car.velocity.y) > VELOCITY_THRESHOLD) {
    updatedCar.velocity.y = direction.y * newSpeed;
  }

  // Update position
  updatedCar.position = {
    x: car.position.x + updatedCar.velocity.x,
    y: car.position.y + updatedCar.velocity.y,
  };

  return updatedCar;
};

/**
 * Check if car is out of bounds
 */
export const isOutOfBounds = (car: CarState): boolean => {
  return (
    car.position.x < -BOUNDS_BUFFER ||
    car.position.x > CANVAS_WIDTH + BOUNDS_BUFFER ||
    car.position.y < -BOUNDS_BUFFER ||
    car.position.y > CANVAS_HEIGHT + BOUNDS_BUFFER
  );
};

/**
 * Calculate Time to Collision (TTC) between two cars
 */
export const calculateTTC = (car1: CarState, car2: CarState): number => {
  const relativeVx = car1.velocity.x - car2.velocity.x;
  const relativeVy = car1.velocity.y - car2.velocity.y;
  const relativeSpeed = Math.sqrt(relativeVx * relativeVx + relativeVy * relativeVy);

  if (relativeSpeed < VELOCITY_THRESHOLD) {
    return Infinity; // Cars not approaching each other
  }

  const distance = getDistance(car1, car2);
  return distance / relativeSpeed;
};

/**
 * Calculate safety distance based on speed
 */
export const calculateSafetyDistance = (speed: number): number => {
  // 2-second rule: safe distance = 2 * speed
  return Math.max(CAR_HEIGHT * 1.5, speed * 2 * 60); // Convert to pixels (60 fps)
};
