import React, { useRef, useEffect, useState } from "react";
import {
  CarState,
  TrafficLightPhase,
  ViewOptions,
  CarId,
  RoadLayout,
  Scenario,
  VehicleType,
  MapData,
} from "../types";
import {
  CANVAS_WIDTH,
  CANVAS_HEIGHT,
  INTERSECTION_CENTER,
  CAR_WIDTH,
  HIGHWAY_Y_TOP,
  HIGHWAY_Y_MID,
  HIGHWAY_LANE_HEIGHT,
  T_MAIN_Y,
  T_STEM_X,
  SENSOR_MAX_RANGE,
  SENSOR_DANGER_RANGE,
} from "../constants";
import { getDistance } from "../utils/physics";

interface ContainerSize {
  width: number;
  height: number;
  scale: number;
}

interface SimulationCanvasProps {
  cars: CarState[];
  scenarioType: Scenario;
  isProcessingAI?: boolean;
  trafficLightPhase?: TrafficLightPhase;
  viewOptions: ViewOptions;
  selectedCarId: CarId | null;
  onSelectCar: (id: CarId | null) => void;
  containerSize?: ContainerSize;
  mapData?: MapData | null;
}

const SimulationCanvas: React.FC<SimulationCanvasProps> = ({
  cars,
  scenarioType,
  isProcessingAI,
  trafficLightPhase = TrafficLightPhase.OFF,
  viewOptions,
  selectedCarId,
  onSelectCar,
  containerSize = { width: CANVAS_WIDTH, height: CANVAS_HEIGHT, scale: 1 },
  mapData,
}) => {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const pulseRef = useRef(0);

  // Store last known rotation to prevent snapping when velocity is 0
  const carRotationsRef = useRef<Map<string, number>>(new Map());

  // Determine Layout based on Scenario
  let layout = RoadLayout.CROSSROAD;
  if (scenarioType.includes("HIGHWAY") || scenarioType.includes("MERGE"))
    layout = RoadLayout.HIGHWAY;
  if (scenarioType.includes("T_JUNCTION")) layout = RoadLayout.T_JUNCTION;

  // For location-based scenarios, use the map data
  if (
    (scenarioType === Scenario.REAL_WORLD_LOCATION_AI ||
      scenarioType === Scenario.REAL_WORLD_LOCATION_NO_AI) &&
    mapData?.selectedLocation
  ) {
    const streetType = mapData.selectedLocation.streetType;
    if (streetType === "highway" || streetType === "merge") {
      layout = RoadLayout.HIGHWAY;
    } else if (streetType === "t-junction") {
      layout = RoadLayout.T_JUNCTION;
    } else {
      layout = RoadLayout.CROSSROAD;
    }
  }

  // Check if this is a location-based scenario
  const isLocationBased =
    scenarioType === Scenario.REAL_WORLD_LOCATION_AI ||
    scenarioType === Scenario.REAL_WORLD_LOCATION_NO_AI;
  const isAIMode = scenarioType === Scenario.REAL_WORLD_LOCATION_AI;

  const explosionsRef = useRef<{ id: string; startTime: number }[]>([]);
  const handledCrashesRef = useRef<Set<string>>(new Set());

  const [mousePos, setMousePos] = useState({ x: 0, y: 0 });

  const handleCanvasClick = (e: React.MouseEvent) => {
    const rect = canvasRef.current?.getBoundingClientRect();
    if (!rect) return;
    // Scale click coordinates to canvas space
    const scaleX = CANVAS_WIDTH / rect.width;
    const scaleY = CANVAS_HEIGHT / rect.height;
    const x = (e.clientX - rect.left) * scaleX;
    const y = (e.clientY - rect.top) * scaleY;

    // Position is center-based, so check if click is within car bounds
    const clickedCar = cars.find(
      (car) =>
        x >= car.position.x - car.width / 2 &&
        x <= car.position.x + car.width / 2 &&
        y >= car.position.y - car.height / 2 &&
        y <= car.position.y + car.height / 2
    );
    onSelectCar(clickedCar ? clickedCar.id : null);
  };

  const handleMouseMove = (e: React.MouseEvent) => {
    const rect = canvasRef.current?.getBoundingClientRect();
    if (!rect) return;
    setMousePos({ x: e.clientX - rect.left, y: e.clientY - rect.top });
  };

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    let animationFrameId: number;

    const render = () => {
      pulseRef.current += 0.05;
      const now = Date.now();
      const blink = Math.sin(pulseRef.current * 10) > 0;
      const turnSignalBlink = Math.floor(now / 300) % 2 === 0;
      const sirenPhase = Math.floor(now / 100) % 2; // 0 or 1 for Red/Blue toggle

      // Explosion State Logic
      cars.forEach((car) => {
        if (car.crashed && !handledCrashesRef.current.has(car.id)) {
          handledCrashesRef.current.add(car.id);
          explosionsRef.current.push({ id: car.id, startTime: now });
        }
      });
      if (!cars.some((c) => c.crashed) && handledCrashesRef.current.size > 0) {
        handledCrashesRef.current.clear();
        explosionsRef.current = [];
      }
      explosionsRef.current = explosionsRef.current.filter(
        (e) => now - e.startTime < 2000
      );
      const activeExplosions = explosionsRef.current;

      ctx.save();

      if (activeExplosions.length > 0) {
        const shakeIntensity = 8;
        ctx.translate(
          (Math.random() - 0.5) * shakeIntensity,
          (Math.random() - 0.5) * shakeIntensity
        );
      }

      // Background
      ctx.clearRect(-20, -20, CANVAS_WIDTH + 40, CANVAS_HEIGHT + 40);
      ctx.fillStyle = "#0f172a";
      ctx.fillRect(0, 0, CANVAS_WIDTH, CANVAS_HEIGHT);

      // Grid
      ctx.strokeStyle = "rgba(255, 255, 255, 0.05)";
      ctx.lineWidth = 1;
      const gridSize = 50;
      ctx.beginPath();
      for (let x = 0; x <= CANVAS_WIDTH; x += gridSize) {
        ctx.moveTo(x, 0);
        ctx.lineTo(x, CANVAS_HEIGHT);
      }
      for (let y = 0; y <= CANVAS_HEIGHT; y += gridSize) {
        ctx.moveTo(0, y);
        ctx.lineTo(CANVAS_WIDTH, y);
      }
      ctx.stroke();

      // --- DYNAMIC ROAD RENDERING ---
      if (layout === RoadLayout.CROSSROAD) {
        // Roads
        ctx.fillStyle = "#1e293b";
        ctx.fillRect(0, 300 - 50, CANVAS_WIDTH, 100);
        ctx.fillRect(400 - 50, 0, 100, CANVAS_HEIGHT);

        // Markings
        ctx.save();
        ctx.strokeStyle = "#475569";
        ctx.lineWidth = 2;
        ctx.setLineDash([25, 25]);
        ctx.beginPath();
        ctx.moveTo(0, 300);
        ctx.lineTo(CANVAS_WIDTH, 300);
        ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(400, 0);
        ctx.lineTo(400, CANVAS_HEIGHT);
        ctx.stroke();
        ctx.setLineDash([]);
        // Stop lines
        ctx.lineWidth = 4;
        ctx.strokeStyle = "#cbd5e1";
        ctx.beginPath();
        ctx.moveTo(350, 240);
        ctx.lineTo(450, 240);
        ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(350, 360);
        ctx.lineTo(450, 360);
        ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(240, 250);
        ctx.lineTo(240, 350);
        ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(560, 250);
        ctx.lineTo(560, 350);
        ctx.stroke();
        ctx.restore();
      } else if (layout === RoadLayout.HIGHWAY) {
        const roadTopY = HIGHWAY_Y_TOP - HIGHWAY_LANE_HEIGHT / 2;
        const totalRoadHeight = HIGHWAY_LANE_HEIGHT * 3;

        ctx.fillStyle = "#1e293b";
        ctx.fillRect(0, roadTopY, CANVAS_WIDTH, totalRoadHeight);

        ctx.save();
        ctx.lineWidth = 4;
        ctx.strokeStyle = "#f59e0b"; // Amber
        ctx.beginPath();
        ctx.moveTo(0, roadTopY + 2);
        ctx.lineTo(CANVAS_WIDTH, roadTopY + 2);
        ctx.moveTo(0, roadTopY + totalRoadHeight - 2);
        ctx.lineTo(CANVAS_WIDTH, roadTopY + totalRoadHeight - 2);
        ctx.stroke();

        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 2;
        ctx.setLineDash([40, 40]);
        const div1 = HIGHWAY_Y_TOP + HIGHWAY_LANE_HEIGHT / 2;
        ctx.beginPath();
        ctx.moveTo(0, div1);
        ctx.lineTo(CANVAS_WIDTH, div1);
        ctx.stroke();
        const div2 = HIGHWAY_Y_MID + HIGHWAY_LANE_HEIGHT / 2;
        ctx.beginPath();
        ctx.moveTo(0, div2);
        ctx.lineTo(CANVAS_WIDTH, div2);
        ctx.stroke();
        ctx.restore();

        // Draw obstacle for MERGE scenarios
        if (scenarioType.includes("MERGE")) {
          // Obstacle in FRONT of merging car in top lane
          // Merging car starts at x=20m, merges around x=25-35m
          // Obstacle at x=45m ahead (well in front so car sees it and merges)
          // Canvas: offsetX=200, scale=10, so x=200+45*10=650
          const obstacleX = 580; // Ahead of the merging car path
          const obstacleY = HIGHWAY_Y_TOP; // Top lane (same lane as merging car starts)
          const obstacleWidth = 60;
          const obstacleHeight = 35;

          // Obstacle body (construction barrier style with glow)
          ctx.save();

          // Danger glow effect
          ctx.shadowColor = "#dc2626";
          ctx.shadowBlur = 20;

          // Main obstacle body
          ctx.fillStyle = "#dc2626"; // Red
          ctx.beginPath();
          ctx.roundRect(
            obstacleX,
            obstacleY - obstacleHeight / 2,
            obstacleWidth,
            obstacleHeight,
            4
          );
          ctx.fill();
          ctx.shadowBlur = 0;

          // Warning stripes (diagonal pattern)
          ctx.strokeStyle = "#fbbf24"; // Yellow
          ctx.lineWidth = 4;
          for (let i = 0; i < 5; i++) {
            ctx.beginPath();
            ctx.moveTo(obstacleX + i * 12 + 5, obstacleY - obstacleHeight / 2);
            ctx.lineTo(obstacleX + i * 12 + 12, obstacleY + obstacleHeight / 2);
            ctx.stroke();
          }

          // Border
          ctx.strokeStyle = "#fbbf24";
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.roundRect(
            obstacleX,
            obstacleY - obstacleHeight / 2,
            obstacleWidth,
            obstacleHeight,
            4
          );
          ctx.stroke();

          // Obstacle label with background
          ctx.fillStyle = "rgba(220, 38, 38, 0.9)";
          const labelWidth = 80;
          const labelHeight = 18;
          ctx.beginPath();
          ctx.roundRect(
            obstacleX + obstacleWidth / 2 - labelWidth / 2,
            obstacleY - obstacleHeight / 2 - labelHeight - 8,
            labelWidth,
            labelHeight,
            4
          );
          ctx.fill();

          ctx.fillStyle = "#ffffff";
          ctx.font = "bold 11px Inter, sans-serif";
          ctx.textAlign = "center";
          ctx.fillText(
            "⚠ OBSTACLE",
            obstacleX + obstacleWidth / 2,
            obstacleY - obstacleHeight / 2 - 13
          );
          ctx.restore();
        }
      } else if (layout === RoadLayout.T_JUNCTION) {
        const mainTop = T_MAIN_Y - 50;
        ctx.fillStyle = "#1e293b";
        ctx.fillRect(0, mainTop, CANVAS_WIDTH, 100);
        ctx.fillRect(T_STEM_X - 50, 0, 100, mainTop);

        ctx.save();
        ctx.strokeStyle = "#cbd5e1";
        ctx.lineWidth = 4;
        ctx.beginPath();
        ctx.moveTo(T_STEM_X - 45, mainTop - 2);
        ctx.lineTo(T_STEM_X + 45, mainTop - 2);
        ctx.stroke();

        ctx.strokeStyle = "#475569";
        ctx.lineWidth = 2;
        ctx.setLineDash([25, 25]);
        ctx.beginPath();
        ctx.moveTo(0, T_MAIN_Y);
        ctx.lineTo(CANVAS_WIDTH, T_MAIN_Y);
        ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(T_STEM_X, 0);
        ctx.lineTo(T_STEM_X, mainTop);
        ctx.stroke();
        ctx.restore();
      }

      // 4. Sensors & Debug Layers
      if (viewOptions.showSensors) {
        ctx.save();
        cars.forEach((c1) => {
          if (c1.crashed) return;
          cars.forEach((c2) => {
            if (c1.id === c2.id || c2.crashed) return;
            // Position is already center-based
            const dist = getDistance(
              { x: c1.position.x, y: c1.position.y },
              { x: c2.position.x, y: c2.position.y }
            );

            if (dist < 300) {
              const alpha = Math.max(0, 1 - dist / 300);
              ctx.strokeStyle =
                dist < 100
                  ? `rgba(239, 68, 68, ${alpha})`
                  : `rgba(16, 185, 129, ${alpha})`;
              ctx.lineWidth = 1;
              ctx.setLineDash([4, 4]);
              ctx.beginPath();
              ctx.moveTo(c1.position.x, c1.position.y);
              ctx.lineTo(c2.position.x, c2.position.y);
              ctx.stroke();
            }
          });
        });
        ctx.restore();
      }

      // 5. Cars - positions are now center-based
      cars.forEach((car) => {
        ctx.save();
        // Car position IS the center point
        const centerX = car.position.x;
        const centerY = car.position.y;
        ctx.translate(centerX, centerY);

        // --- Improved Heading Logic ---
        let rotation = 0;
        if (Math.abs(car.velocity.x) > 0.1 || Math.abs(car.velocity.y) > 0.1) {
          rotation = Math.atan2(car.velocity.y, car.velocity.x);
          carRotationsRef.current.set(car.id, rotation);
        } else {
          // Retrieve last known rotation to prevent snapping
          if (carRotationsRef.current.has(car.id)) {
            rotation = carRotationsRef.current.get(car.id)!;
          } else {
            // Fallback for initial state
            if (layout === RoadLayout.HIGHWAY) rotation = 0;
            else if (layout === RoadLayout.T_JUNCTION && car.id === "B")
              rotation = Math.PI / 2;
            else if (car.id === "C" || car.id === "D") rotation = Math.PI; // West/North rough default

            carRotationsRef.current.set(car.id, rotation);
          }
        }
        ctx.rotate(rotation);

        const explosion = activeExplosions.find((e) => e.id === car.id);
        const isExploding = !!explosion;
        const isWreck = car.crashed && !isExploding;

        if (viewOptions.showSafetyRadius) {
          ctx.beginPath();
          ctx.arc(0, 0, 60, 0, Math.PI * 2);
          ctx.strokeStyle =
            car.id === selectedCarId
              ? "rgba(255, 255, 255, 0.5)"
              : "rgba(255, 255, 255, 0.1)";
          ctx.lineWidth = 1;
          ctx.setLineDash([5, 5]);
          ctx.stroke();
          ctx.setLineDash([]);
        }

        if (car.type === VehicleType.PEDESTRIAN) {
          ctx.fillStyle = car.crashed ? "#ef4444" : "#ffffff";
          ctx.beginPath();
          ctx.arc(0, 0, 8, 0, Math.PI * 2);
          ctx.fill();
          ctx.fillStyle = "#0f172a"; // Head
          ctx.beginPath();
          ctx.arc(0, 0, 4, 0, Math.PI * 2);
          ctx.fill();
        } else {
          // --- ENHANCED CAR RENDERING ---
          const isBraking =
            car.intention.includes("Yielding") ||
            car.intention.includes("brake") ||
            car.intention.includes("Slowing");
          const isTurningLeft =
            car.intention.includes("Left") ||
            (car.targetLaneY !== undefined && car.targetLaneY < car.position.y);
          const isTurningRight =
            car.intention.includes("Right") ||
            (car.targetLaneY !== undefined && car.targetLaneY > car.position.y);

          // 1. Wheels (Protruding slightly)
          ctx.fillStyle = "#0f172a"; // Black tires
          ctx.beginPath();
          ctx.roundRect(-22, -13, 10, 5, 2); // FL
          ctx.roundRect(-22, 8, 10, 5, 2); // FR
          ctx.roundRect(12, -13, 10, 5, 2); // RL
          ctx.roundRect(12, 8, 10, 5, 2); // RR
          ctx.fill();

          // 2. Car Body
          ctx.fillStyle = isWreck ? "#475569" : car.color;
          ctx.beginPath();
          // Main Chassis
          ctx.roundRect(-20, -10, 40, 20, 4);
          ctx.fill();

          // Roof Gradient (Pseudo-3D)
          if (!isWreck) {
            const roofGrad = ctx.createLinearGradient(0, -10, 0, 10);
            roofGrad.addColorStop(0, "rgba(255,255,255,0.05)");
            roofGrad.addColorStop(0.5, "rgba(255,255,255,0.2)");
            roofGrad.addColorStop(1, "rgba(0,0,0,0.1)");
            ctx.fillStyle = roofGrad;
            ctx.fill();
          }

          // 3. Siren Lights (Emergency Only)
          if (car.intention.includes("EMERGENCY") && !car.crashed) {
            ctx.shadowBlur = 15;
            ctx.shadowColor = sirenPhase === 0 ? "#ef4444" : "transparent";
            ctx.fillStyle = sirenPhase === 0 ? "#ff0000" : "#550000";
            ctx.fillRect(-5, -6, 10, 5); // Red bar

            ctx.shadowColor = sirenPhase === 1 ? "#3b82f6" : "transparent";
            ctx.fillStyle = sirenPhase === 1 ? "#0000ff" : "#000055";
            ctx.fillRect(-5, 1, 10, 5); // Blue bar
            ctx.shadowBlur = 0;
          }

          // 4. Turn Signals
          if (turnSignalBlink && !car.crashed) {
            ctx.fillStyle = "#fbbf24"; // Amber
            if (isTurningLeft) {
              ctx.fillRect(16, -11, 3, 2);
              ctx.fillRect(-19, -11, 3, 2);
            }
            if (isTurningRight) {
              ctx.fillRect(16, 9, 3, 2);
              ctx.fillRect(-19, 9, 3, 2);
            }
          }

          // 5. Windows (Interior View)
          ctx.fillStyle = "#1e293b"; // Dark glass
          // Front Windshield
          ctx.beginPath();
          ctx.moveTo(-10, -8);
          ctx.lineTo(-10, 8);
          ctx.lineTo(-16, 7);
          ctx.lineTo(-16, -7);
          ctx.fill();
          // Rear Window
          ctx.beginPath();
          ctx.moveTo(12, -8);
          ctx.lineTo(12, 8);
          ctx.lineTo(16, 7);
          ctx.lineTo(16, -7);
          ctx.fill();

          // 6. Lights
          // Brake Lights (Tail)
          if (isBraking) {
            ctx.shadowColor = "#ef4444";
            ctx.shadowBlur = 12;
            ctx.fillStyle = "#ff2222";
          } else {
            ctx.fillStyle = "#7f1d1d"; // Dim red
          }
          ctx.fillRect(-20, -9, 2, 4);
          ctx.fillRect(-20, 5, 2, 4);
          ctx.shadowBlur = 0;

          // Headlights (Front)
          if (!car.crashed) {
            // Light Fixture (The bulb itself)
            ctx.fillStyle = "#fef3c7"; // Yellowish white
            ctx.beginPath();
            ctx.ellipse(19, -8, 2, 3, 0, 0, Math.PI * 2);
            ctx.fill();
            ctx.beginPath();
            ctx.ellipse(19, 8, 2, 3, 0, 0, Math.PI * 2);
            ctx.fill();

            // Volumetric Beam
            ctx.save();
            ctx.globalCompositeOperation = "screen";
            const headlightGrad = ctx.createLinearGradient(18, 0, 160, 0);
            headlightGrad.addColorStop(0, "rgba(255, 255, 220, 0.5)"); // Bright core
            headlightGrad.addColorStop(1, "rgba(255, 255, 220, 0)"); // Fade out
            ctx.fillStyle = headlightGrad;
            ctx.beginPath();
            // Left beam
            ctx.moveTo(20, -8);
            ctx.lineTo(160, -50);
            ctx.lineTo(160, -5);
            ctx.lineTo(20, -5);
            // Right beam
            ctx.moveTo(20, 8);
            ctx.lineTo(160, 50);
            ctx.lineTo(160, 5);
            ctx.lineTo(20, 5);
            ctx.fill();
            ctx.restore();
          }

          // AI Flash
          if (car.lastAIUpdate && now - car.lastAIUpdate < 1000) {
            const age = now - car.lastAIUpdate;
            const opacity = 1 - age / 1000;
            ctx.strokeStyle = `rgba(6, 182, 212, ${opacity})`;
            ctx.lineWidth = 2;
            ctx.beginPath();
            ctx.roundRect(-24, -14, 48, 28, 6);
            ctx.stroke();
            ctx.fillStyle = `rgba(34, 211, 238, ${opacity})`;
            ctx.beginPath();
            ctx.arc(0, 0, 3, 0, Math.PI * 2);
            ctx.fill();
          }
        }

        ctx.restore();

        // Labels - car.position is now the center
        if (!viewOptions.showSafetyRadius) {
          ctx.save();
          ctx.font = "10px Inter";
          ctx.textAlign = "center";
          const bubbleY = car.position.y - car.height / 2 - 15;
          ctx.fillStyle = "rgba(15, 23, 42, 0.85)";
          ctx.strokeStyle = car.color;
          const text = car.intention.includes("HUMAN")
            ? "HUMAN"
            : car.intention.split(" ")[0] ?? "Unknown";
          const textWidth = ctx.measureText(text).width + 20;
          ctx.beginPath();
          ctx.roundRect(
            car.position.x - textWidth / 2,
            bubbleY - 10,
            textWidth,
            14,
            4
          );
          ctx.fill();
          ctx.stroke();
          ctx.fillStyle = "#e2e8f0";
          if (
            car.intention.includes("HUMAN") ||
            car.intention.includes("EMERGENCY")
          )
            ctx.fillStyle = "#fca5a5";
          ctx.fillText(text, car.position.x, bubbleY);
          ctx.restore();
        }

        // Explosions and Collision Effects
        if (isExploding) {
          ctx.save();
          ctx.translate(centerX, centerY);
          const age = now - explosion.startTime;
          const progress = age / 2000;

          // Impact shockwave ring (appears first)
          if (progress < 0.3) {
            const ringProgress = progress / 0.3;
            const ringRadius = 20 + ringProgress * 100;
            ctx.strokeStyle = `rgba(255, 100, 50, ${1 - ringProgress})`;
            ctx.lineWidth = 4 - ringProgress * 3;
            ctx.beginPath();
            ctx.arc(0, 0, ringRadius, 0, Math.PI * 2);
            ctx.stroke();
          }

          // Fire effect
          if (progress < 0.8) {
            ctx.globalCompositeOperation = "lighter";
            const fireRadius = 30 + progress * 40;
            ctx.beginPath();
            for (let i = 0; i < 16; i++) {
              const angle = ((Math.PI * 2) / 16) * i;
              const r = fireRadius + Math.random() * 15 * (1 - progress);
              ctx.lineTo(Math.cos(angle) * r, Math.sin(angle) * r);
            }
            ctx.closePath();
            const fireGrad = ctx.createRadialGradient(
              0,
              0,
              0,
              0,
              0,
              fireRadius
            );
            fireGrad.addColorStop(0, "#ffff00");
            fireGrad.addColorStop(0.4, "#ff8800");
            fireGrad.addColorStop(1, "#ff0000");
            ctx.fillStyle = fireGrad;
            ctx.globalAlpha = Math.max(0, 1 - progress * 1.2);
            ctx.fill();
          }

          // Smoke
          if (progress > 0.2) {
            ctx.globalCompositeOperation = "source-over";
            const smokeRadius = 20 + progress * 60;
            const smokeAlpha = Math.max(0, 1 - progress);
            ctx.fillStyle = `rgba(50, 50, 50, ${smokeAlpha})`;
            ctx.beginPath();
            ctx.arc(0, -10 - progress * 20, smokeRadius, 0, Math.PI * 2);
            ctx.fill();
          }
          ctx.restore();
        }

        // Crashed car visual indicator (wreck state)
        if (isWreck && !isExploding) {
          ctx.save();
          // Red danger ring around crashed cars
          ctx.strokeStyle = blink ? "#ef4444" : "#991b1b";
          ctx.lineWidth = 3;
          ctx.setLineDash([5, 5]);
          ctx.beginPath();
          ctx.arc(centerX, centerY, 35, 0, Math.PI * 2);
          ctx.stroke();
          ctx.setLineDash([]);
          ctx.restore();
        }
      });

      // Draw COLLISION banner if any car is crashed
      const crashedCars = cars.filter((c) => c.crashed);
      if (crashedCars.length > 0) {
        ctx.save();

        // Calculate collision center point - positions are now center-based
        let collisionX = 0,
          collisionY = 0;
        crashedCars.forEach((car) => {
          collisionX += car.position.x;
          collisionY += car.position.y;
        });
        collisionX /= crashedCars.length;
        collisionY /= crashedCars.length;

        // Banner above collision point
        const bannerY = Math.max(collisionY - 80, 40);
        const bannerWidth = 140;
        const bannerHeight = 32;
        const bannerX = collisionX - bannerWidth / 2;

        // Pulsing glow effect
        const pulseAlpha = 0.7 + Math.sin(pulseRef.current * 3) * 0.3;
        ctx.shadowColor = "#ef4444";
        ctx.shadowBlur = 20 * pulseAlpha;

        // Banner background
        ctx.fillStyle = `rgba(220, 38, 38, ${pulseAlpha})`;
        ctx.beginPath();
        ctx.roundRect(bannerX, bannerY, bannerWidth, bannerHeight, 6);
        ctx.fill();

        // Banner border
        ctx.shadowBlur = 0;
        ctx.strokeStyle = "#fbbf24";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.roundRect(bannerX, bannerY, bannerWidth, bannerHeight, 6);
        ctx.stroke();

        // Collision text
        ctx.fillStyle = "#ffffff";
        ctx.font = "bold 14px Inter, sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText("💥 COLLISION", collisionX, bannerY + bannerHeight / 2);

        // Arrow pointing to collision
        ctx.fillStyle = "#ef4444";
        ctx.beginPath();
        ctx.moveTo(collisionX, bannerY + bannerHeight + 2);
        ctx.lineTo(collisionX - 8, bannerY + bannerHeight + 12);
        ctx.lineTo(collisionX + 8, bannerY + bannerHeight + 12);
        ctx.closePath();
        ctx.fill();

        ctx.restore();
      }

      // Traffic Light Drawing Helper Functions
      const drawTrafficLight = (
        centerX: number,
        centerY: number,
        vColor: string,
        hColor: string,
        vActive: boolean,
        hActive: boolean,
        showVertical: boolean = true,
        showHorizontal: boolean = true
      ) => {
        ctx.save();
        ctx.translate(centerX, centerY);

        const drawCone = (angle: number, color: string) => {
          ctx.save();
          ctx.rotate(angle);
          const grad = ctx.createLinearGradient(0, 20, 0, 100);
          grad.addColorStop(0, color + "66");
          grad.addColorStop(1, color + "00");
          ctx.fillStyle = grad;
          ctx.beginPath();
          ctx.moveTo(-5, 25);
          ctx.lineTo(5, 25);
          ctx.lineTo(30, 130);
          ctx.lineTo(-30, 130);
          ctx.closePath();
          ctx.fill();
          ctx.restore();
        };

        if (showVertical && vColor === "#10b981") {
          drawCone(0, vColor);
          drawCone(Math.PI, vColor);
        }
        if (showHorizontal && hColor === "#10b981") {
          drawCone(-Math.PI / 2, hColor);
          drawCone(Math.PI / 2, hColor);
        }

        ctx.fillStyle = "#0f172a";
        ctx.shadowColor = "black";
        ctx.shadowBlur = 10;
        ctx.beginPath();
        ctx.roundRect(-28, -28, 56, 56, 12);
        ctx.fill();
        ctx.strokeStyle = "#475569";
        ctx.lineWidth = 2;
        ctx.stroke();

        const drawLight = (
          x: number,
          y: number,
          color: string,
          active: boolean
        ) => {
          ctx.fillStyle = active ? color : "#334155";
          ctx.shadowColor = active ? color : "transparent";
          ctx.shadowBlur = active ? 15 : 0;
          ctx.beginPath();
          ctx.arc(x, y, 7, 0, Math.PI * 2);
          ctx.fill();
          ctx.shadowBlur = 0;
          ctx.strokeStyle = "#1e293b";
          ctx.lineWidth = 1;
          ctx.stroke();
        };

        if (showVertical) {
          drawLight(0, -20, vColor, vActive);
          drawLight(0, 20, vColor, vActive);
        }
        if (showHorizontal) {
          drawLight(-20, 0, hColor, hActive);
          drawLight(20, 0, hColor, hActive);
        }
        ctx.restore();
      };

      // Traffic Lights (Crossroad and T-Junction)
      if (
        (layout === RoadLayout.CROSSROAD || layout === RoadLayout.T_JUNCTION) &&
        trafficLightPhase !== TrafficLightPhase.OFF
      ) {
        const vGreen = "#10b981";
        const vRed = "#ef4444";
        const hGreen = "#10b981";
        const hRed = "#ef4444";
        let vColor = vRed,
          hColor = hRed,
          vActive = true,
          hActive = true;
        if (trafficLightPhase === TrafficLightPhase.VERTICAL_GREEN) {
          vColor = vGreen;
          hColor = hRed;
        } else if (trafficLightPhase === TrafficLightPhase.HORIZONTAL_GREEN) {
          vColor = vRed;
          hColor = hGreen;
        } else if (trafficLightPhase === TrafficLightPhase.FLASHING_RED) {
          vActive = blink;
          hActive = blink;
        } else if (trafficLightPhase === TrafficLightPhase.ALL_RED) {
          vColor = vRed;
          hColor = hRed;
        }

        if (layout === RoadLayout.CROSSROAD) {
          // Standard crossroad traffic light at intersection center
          drawTrafficLight(
            INTERSECTION_CENTER.x,
            INTERSECTION_CENTER.y,
            vColor,
            hColor,
            vActive,
            hActive,
            true,
            true
          );

          // Draw traffic signal status display
          ctx.save();
          ctx.fillStyle = "rgba(15, 23, 42, 0.9)";
          ctx.strokeStyle = "#475569";
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.roundRect(10, 10, 220, 60, 8);
          ctx.fill();
          ctx.stroke();

          ctx.font = "bold 12px Inter, sans-serif";
          ctx.fillStyle = "#e2e8f0";
          ctx.textAlign = "left";
          ctx.fillText("🚦 TRAFFIC SIGNAL (5s cycle)", 20, 30);

          ctx.font = "11px Inter, sans-serif";
          if (trafficLightPhase === TrafficLightPhase.VERTICAL_GREEN) {
            ctx.fillStyle = "#10b981";
            ctx.fillText("↕ VERTICAL: GO", 20, 48);
            ctx.fillStyle = "#ef4444";
            ctx.fillText("↔ HORIZONTAL: STOP", 120, 48);
          } else if (trafficLightPhase === TrafficLightPhase.HORIZONTAL_GREEN) {
            ctx.fillStyle = "#ef4444";
            ctx.fillText("↕ VERTICAL: STOP", 20, 48);
            ctx.fillStyle = "#10b981";
            ctx.fillText("↔ HORIZONTAL: GO", 120, 48);
          } else if (trafficLightPhase === TrafficLightPhase.ALL_RED) {
            ctx.fillStyle = "#ef4444";
            ctx.fillText("↕ VERTICAL: STOP", 20, 48);
            ctx.fillStyle = "#ef4444";
            ctx.fillText("↔ HORIZONTAL: STOP", 120, 48);
          } else if (trafficLightPhase === TrafficLightPhase.FLASHING_RED) {
            ctx.fillStyle = blink ? "#ef4444" : "#7f1d1d";
            ctx.fillText("⚠ FLASHING RED - CAUTION", 20, 48);
          }
          ctx.restore();
        } else if (layout === RoadLayout.T_JUNCTION) {
          // T-Junction: traffic light at merge point
          // Position at the junction of stem and main road
          drawTrafficLight(
            T_STEM_X,
            T_MAIN_Y - 50, // Position above the main road
            vColor,
            hColor,
            vActive,
            hActive,
            true, // Show vertical (for stem road)
            true // Show horizontal (for main road)
          );
        }
      }

      // Scenario Legend for AI vs Human scenarios
      if (
        scenarioType === Scenario.AI_VS_HUMAN_DRIVER ||
        scenarioType === Scenario.REAL_WORLD_LOCATION_NO_AI ||
        scenarioType === Scenario.NO_COMM_2_CARS ||
        scenarioType === Scenario.NO_COMM_4_CARS
      ) {
        ctx.save();
        ctx.fillStyle = "rgba(15, 23, 42, 0.9)";
        ctx.strokeStyle = "#475569";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.roundRect(CANVAS_WIDTH - 200, 10, 190, 80, 8);
        ctx.fill();
        ctx.stroke();

        ctx.font = "bold 11px Inter, sans-serif";
        ctx.fillStyle = "#e2e8f0";
        ctx.textAlign = "left";
        ctx.fillText("📋 SCENARIO INFO", CANVAS_WIDTH - 190, 28);

        ctx.font = "10px Inter, sans-serif";
        ctx.fillStyle = "#10b981";
        ctx.fillText("🟢 AI: Follows traffic rules", CANVAS_WIDTH - 190, 45);
        ctx.fillStyle = "#ef4444";
        ctx.fillText("🔴 Human: May run red lights!", CANVAS_WIDTH - 190, 60);
        ctx.fillStyle = "#f59e0b";
        ctx.fillText("⚠️ AI avoids collisions", CANVAS_WIDTH - 190, 75);
        ctx.restore();
      }

      // Vehicle Type Legend (bottom left)
      ctx.save();
      ctx.fillStyle = "rgba(15, 23, 42, 0.85)";
      ctx.strokeStyle = "#334155";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(10, CANVAS_HEIGHT - 85, 160, 75, 6);
      ctx.fill();
      ctx.stroke();

      ctx.font = "bold 10px Inter, sans-serif";
      ctx.fillStyle = "#94a3b8";
      ctx.textAlign = "left";
      ctx.fillText("Vehicle Types", 20, CANVAS_HEIGHT - 68);

      // CAV indicator
      ctx.fillStyle = "#3b82f6";
      ctx.fillRect(20, CANVAS_HEIGHT - 58, 12, 8);
      ctx.fillStyle = "#e2e8f0";
      ctx.font = "9px Inter, sans-serif";
      ctx.fillText("CAV (AI Controlled)", 38, CANVAS_HEIGHT - 51);

      // HDV indicator
      ctx.fillStyle = "#f59e0b";
      ctx.fillRect(20, CANVAS_HEIGHT - 43, 12, 8);
      ctx.fillStyle = "#e2e8f0";
      ctx.fillText("HDV (Human Driven)", 38, CANVAS_HEIGHT - 36);

      // Intention broadcast indicator
      ctx.strokeStyle = "#10b981";
      ctx.lineWidth = 2;
      ctx.setLineDash([4, 2]);
      ctx.beginPath();
      ctx.moveTo(20, CANVAS_HEIGHT - 23);
      ctx.lineTo(32, CANVAS_HEIGHT - 23);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = "#e2e8f0";
      ctx.fillText("Intention Broadcast", 38, CANVAS_HEIGHT - 19);
      ctx.restore();

      // HUD - car.position is now center-based
      if (selectedCarId) {
        const car = cars.find((c) => c.id === selectedCarId);
        if (car) {
          const hudX = Math.min(car.position.x + 50, CANVAS_WIDTH - 150);
          const hudY = Math.max(car.position.y - 50, 50);
          ctx.save();
          ctx.strokeStyle = "#fff";
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(car.position.x, car.position.y);
          ctx.lineTo(hudX, hudY + 20);
          ctx.stroke();
          ctx.fillStyle = "rgba(15, 23, 42, 0.9)";
          ctx.strokeStyle = "#64748b";
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.roundRect(hudX, hudY, 140, 90, 4);
          ctx.fill();
          ctx.stroke();
          ctx.fillStyle = "#38bdf8";
          ctx.font = "bold 11px monospace";
          ctx.textAlign = "left";
          ctx.fillText(`ID: ${car.id}`, hudX + 10, hudY + 20);
          ctx.fillStyle = "#94a3b8";
          ctx.font = "10px monospace";
          const speed = Math.hypot(car.velocity.x, car.velocity.y).toFixed(1);
          ctx.fillText(`SPD: ${speed}`, hudX + 10, hudY + 35);
          ctx.fillText(`ACT: ${car.intention}`, hudX + 10, hudY + 50);
          if (scenarioType.includes("AI")) {
            ctx.fillStyle = "#10b981";
            ctx.fillText(`AI: ACTIVE`, hudX + 10, hudY + 65);
          }
          ctx.restore();
        }
      }

      if (activeExplosions.length > 0) ctx.restore();
      animationFrameId = requestAnimationFrame(render);
    };

    render();
    return () => cancelAnimationFrame(animationFrameId);
  }, [
    cars,
    scenarioType,
    isProcessingAI,
    trafficLightPhase,
    viewOptions,
    selectedCarId,
  ]);

  return (
    <div
      className="w-full h-full relative cursor-crosshair"
      onClick={handleCanvasClick}
      onMouseMove={handleMouseMove}
    >
      <canvas
        ref={canvasRef}
        width={CANVAS_WIDTH}
        height={CANVAS_HEIGHT}
        className="w-full h-full object-contain"
      />

      {/* Location Info Overlay for Real World Location Scenarios */}
      {isLocationBased && mapData?.selectedLocation && (
        <div className="absolute top-3 left-3 pointer-events-none">
          <div
            className={`px-3 py-2 rounded-lg backdrop-blur-md border ${
              isAIMode
                ? "bg-emerald-900/80 border-emerald-500/50"
                : "bg-orange-900/80 border-orange-500/50"
            }`}
          >
            <div className="flex items-center gap-2 mb-1">
              <div
                className={`w-2 h-2 rounded-full animate-pulse ${
                  isAIMode ? "bg-emerald-400" : "bg-orange-400"
                }`}
              />
              <span
                className={`text-[10px] font-bold uppercase tracking-wider ${
                  isAIMode ? "text-emerald-300" : "text-orange-300"
                }`}
              >
                {isAIMode
                  ? "🤖 AI Communication Active"
                  : "⚠️ No AI - Collision Risk"}
              </span>
            </div>
            <div className="text-[9px] text-slate-300 font-medium">
              📍 {mapData.selectedLocation.street}
            </div>
            <div className="text-[8px] text-slate-400">
              {mapData.selectedLocation.city},{" "}
              {mapData.selectedLocation.country}
            </div>
            <div className="flex gap-2 mt-1.5">
              <span className="text-[8px] px-1.5 py-0.5 bg-slate-800/50 rounded text-slate-400">
                {mapData.selectedLocation.streetType.toUpperCase()}
              </span>
              <span className="text-[8px] px-1.5 py-0.5 bg-slate-800/50 rounded text-slate-400">
                {mapData.selectedLocation.lanes} lanes
              </span>
              <span
                className={`text-[8px] px-1.5 py-0.5 rounded ${
                  mapData.selectedLocation.trafficDensity === "high"
                    ? "bg-red-500/30 text-red-300"
                    : mapData.selectedLocation.trafficDensity === "medium"
                    ? "bg-amber-500/30 text-amber-300"
                    : "bg-green-500/30 text-green-300"
                }`}
              >
                {mapData.selectedLocation.trafficDensity} traffic
              </span>
            </div>
          </div>
        </div>
      )}

      {/* Driving Side Indicator for Location-Based Scenarios */}
      {isLocationBased && mapData?.selectedLocation && (
        <div className="absolute top-3 right-3 pointer-events-none">
          <div className="px-2 py-1 rounded bg-slate-900/80 border border-slate-700 backdrop-blur-md">
            <div className="text-[8px] text-slate-500 mb-0.5">DRIVING SIDE</div>
            <div className="text-[10px] font-bold text-slate-300">
              {mapData.selectedLocation.drivingSide === "left"
                ? "🚗← LEFT"
                : "→🚗 RIGHT"}
            </div>
          </div>
        </div>
      )}

      {/* Collision Warning for Non-AI Mode */}
      {isLocationBased && !isAIMode && cars.some((c) => c.crashed) && (
        <div className="absolute inset-0 flex items-center justify-center pointer-events-none">
          <div className="px-6 py-4 bg-red-900/90 border-2 border-red-500 rounded-xl backdrop-blur-md animate-pulse">
            <div className="text-xl font-bold text-red-300 text-center">
              ⚠️ COLLISION DETECTED
            </div>
            <div className="text-xs text-red-200 text-center mt-1">
              Without AI communication, vehicles cannot coordinate
            </div>
            <div className="text-[10px] text-red-300/70 text-center mt-2">
              Switch to AI Mode to see collision avoidance
            </div>
          </div>
        </div>
      )}

      <div className="absolute bottom-4 right-4 text-[10px] text-slate-500 font-mono pointer-events-none">
        CLICK VEHICLE TO INSPECT
      </div>
    </div>
  );
};

export default SimulationCanvas;
