/**
 * Unit Tests for Physics Engine
 * Tests collision detection, physics updates, and distance calculations
 */

import { describe, it, expect, beforeEach } from 'vitest';
import { checkCollision, checkAllCollisions, getDistance, updateCarPhysics } from '../utils/physics';
import { CarState, CarId, VehicleType } from '../types';

// Helper to create a test car
const createTestCar = (
  id: CarId,
  x: number,
  y: number,
  vx: number = 0,
  vy: number = 0,
  width: number = 40,
  height: number = 60
): CarState => ({
  id,
  type: VehicleType.CAR,
  position: { x, y },
  velocity: { x: vx, y: vy },
  width,
  height,
  color: '#6366f1',
  intention: 'Cruising',
  crashed: false,
});

describe('Physics Engine', () => {
  describe('checkCollision', () => {
    it('should detect collision between overlapping cars', () => {
      const car1 = createTestCar(CarId.A, 100, 100);
      const car2 = createTestCar(CarId.B, 120, 120); // Overlapping

      expect(checkCollision(car1, car2)).toBe(true);
    });

    it('should not detect collision between non-overlapping cars', () => {
      const car1 = createTestCar(CarId.A, 100, 100);
      const car2 = createTestCar(CarId.B, 300, 300); // Far apart

      expect(checkCollision(car1, car2)).toBe(false);
    });

    it('should detect collision when cars touch edges', () => {
      const car1 = createTestCar(CarId.A, 100, 100, 0, 0, 40, 60);
      const car2 = createTestCar(CarId.B, 139, 100); // Just touching

      expect(checkCollision(car1, car2)).toBe(true);
    });

    it('should not detect collision when cars are adjacent but not touching', () => {
      const car1 = createTestCar(CarId.A, 100, 100, 0, 0, 40, 60);
      const car2 = createTestCar(CarId.B, 141, 100); // Just past touching

      expect(checkCollision(car1, car2)).toBe(false);
    });

    it('should handle vertical adjacency', () => {
      const car1 = createTestCar(CarId.A, 100, 100, 0, 0, 40, 60);
      const car2 = createTestCar(CarId.B, 100, 159); // Below, just touching

      expect(checkCollision(car1, car2)).toBe(true);
    });
  });

  describe('checkAllCollisions', () => {
    it('should return empty array when no collisions', () => {
      const cars = [
        createTestCar(CarId.A, 100, 100),
        createTestCar(CarId.B, 300, 300),
        createTestCar(CarId.C, 500, 500),
      ];

      expect(checkAllCollisions(cars)).toEqual([]);
    });

    it('should return IDs of colliding cars', () => {
      const cars = [
        createTestCar(CarId.A, 100, 100),
        createTestCar(CarId.B, 120, 120), // Collides with A
        createTestCar(CarId.C, 500, 500),
      ];

      const result = checkAllCollisions(cars);
      expect(result).toContain(CarId.A);
      expect(result).toContain(CarId.B);
      expect(result).not.toContain(CarId.C);
    });

    it('should handle multiple collisions', () => {
      const cars = [
        createTestCar(CarId.A, 100, 100),
        createTestCar(CarId.B, 120, 120), // Collides with A
        createTestCar(CarId.C, 110, 110), // Collides with A and B
      ];

      const result = checkAllCollisions(cars);
      expect(result).toContain(CarId.A);
      expect(result).toContain(CarId.B);
      expect(result).toContain(CarId.C);
    });

    it('should handle empty array', () => {
      expect(checkAllCollisions([])).toEqual([]);
    });

    it('should handle single car', () => {
      const cars = [createTestCar(CarId.A, 100, 100)];
      expect(checkAllCollisions(cars)).toEqual([]);
    });
  });

  describe('getDistance', () => {
    it('should calculate distance between two points', () => {
      const p1 = { x: 0, y: 0 };
      const p2 = { x: 3, y: 4 };

      expect(getDistance(p1, p2)).toBe(5); // 3-4-5 triangle
    });

    it('should return 0 for same point', () => {
      const p1 = { x: 100, y: 200 };
      expect(getDistance(p1, p1)).toBe(0);
    });

    it('should handle negative coordinates', () => {
      const p1 = { x: -10, y: -10 };
      const p2 = { x: 10, y: 10 };

      const expected = Math.sqrt(800); // sqrt(20^2 + 20^2)
      expect(getDistance(p1, p2)).toBeCloseTo(expected);
    });

    it('should be symmetric', () => {
      const p1 = { x: 100, y: 200 };
      const p2 = { x: 300, y: 400 };

      expect(getDistance(p1, p2)).toBe(getDistance(p2, p1));
    });
  });

  describe('updateCarPhysics', () => {
    it('should update position based on velocity', () => {
      const car = createTestCar(CarId.A, 100, 100, 5, 3);
      const updated = updateCarPhysics(car);

      expect(updated.position.x).toBe(105);
      expect(updated.position.y).toBe(103);
    });

    it('should not move crashed cars', () => {
      const car = createTestCar(CarId.A, 100, 100, 5, 3);
      car.crashed = true;
      const updated = updateCarPhysics(car);

      expect(updated.position.x).toBe(100);
      expect(updated.position.y).toBe(100);
    });

    it('should handle zero velocity', () => {
      const car = createTestCar(CarId.A, 100, 100, 0, 0);
      const updated = updateCarPhysics(car);

      expect(updated.position.x).toBe(100);
      expect(updated.position.y).toBe(100);
    });

    it('should handle negative velocity', () => {
      const car = createTestCar(CarId.A, 100, 100, -5, -3);
      const updated = updateCarPhysics(car);

      expect(updated.position.x).toBe(95);
      expect(updated.position.y).toBe(97);
    });

    it('should handle lane change with targetLaneY', () => {
      const car = createTestCar(CarId.A, 100, 100, 5, 0);
      car.targetLaneY = 120; // Target lane below current
      
      const updated = updateCarPhysics(car);

      // Should move towards target lane
      expect(updated.position.y).toBeGreaterThan(100);
      expect(updated.position.x).toBe(105); // X should still update
    });

    it('should snap to target lane when close enough', () => {
      const car = createTestCar(CarId.A, 100, 119, 5, 0);
      car.targetLaneY = 120; // Very close to target
      
      const updated = updateCarPhysics(car);

      // Should snap to target
      expect(updated.position.y).toBe(120);
      // targetLaneY should be removed
      expect(updated.targetLaneY).toBeUndefined();
    });

    it('should preserve other car properties', () => {
      const car = createTestCar(CarId.A, 100, 100, 5, 3);
      car.intention = 'Accelerating';
      car.lastAIUpdate = Date.now();

      const updated = updateCarPhysics(car);

      expect(updated.id).toBe(CarId.A);
      expect(updated.intention).toBe('Accelerating');
      expect(updated.color).toBe('#6366f1');
      expect(updated.lastAIUpdate).toBe(car.lastAIUpdate);
    });
  });
});

describe('Edge Cases', () => {
  it('should handle very high velocities', () => {
    const car = createTestCar(CarId.A, 0, 0, 1000, 1000);
    const updated = updateCarPhysics(car);

    expect(updated.position.x).toBe(1000);
    expect(updated.position.y).toBe(1000);
  });

  it('should handle fractional velocities', () => {
    const car = createTestCar(CarId.A, 100, 100, 0.5, 0.3);
    const updated = updateCarPhysics(car);

    expect(updated.position.x).toBeCloseTo(100.5);
    expect(updated.position.y).toBeCloseTo(100.3);
  });

  it('should handle cars at canvas boundaries', () => {
    const car1 = createTestCar(CarId.A, 0, 0); // Top-left corner
    const car2 = createTestCar(CarId.B, 760, 540); // Near bottom-right

    expect(checkCollision(car1, car2)).toBe(false);
  });
});
