// ============================================================
// GRASP Demo — Traffic Simulation Engine
// 100% deterministic canvas-based 2D traffic simulation.
// All vehicle paths are hard-scripted for reliable demo recording.
// ============================================================

class TrafficSimulation {
  constructor(canvasId) {
    this.canvas = document.getElementById(canvasId);
    this.ctx = this.canvas.getContext('2d');
    this.canvas.width = 800;
    this.canvas.height = 560;
    this.vehicles = [];
    this.messages = [];  // A2A intention messages
    this.time = 0;
    this.running = false;
    this.scenario = null;
    this.ragEnabled = true;
    this.a2aEnabled = true;
    this.mcpEnabled = true;
    this.collisionDetected = false;
    this.collisionPoint = null;
    this.metrics = { responseTime: 0, accuracy: 0, collisionRate: 0, compliance: 0 };
    this.onMetricsUpdate = null;
    this.onIntentionMessage = null;
    this.onPipelineStep = null;
    this.animFrameId = null;
    this.pipelineStep = -1;
    this.pipelineTimer = 0;
  }

  // ── Vehicle Factory ─────────────────────────────────
  createVehicle(id, type, x, y, vx, vy, heading, color, path) {
    return {
      id, type, x, y, vx, vy,
      heading: heading * Math.PI / 180,
      color,
      path,        // Array of {x, y, time} waypoints
      pathIndex: 0,
      width: type === 'PEDESTRIAN' ? 10 : (type === 'TRUCK' ? 48 : 36),
      height: type === 'PEDESTRIAN' ? 10 : (type === 'TRUCK' ? 22 : 18),
      intention: null,
      confidence: 0,
      yielding: false,
      trail: [],
      alpha: 1
    };
  }

  // ── Scenario Definitions (all paths hardcoded) ──────
  loadScenario(scenarioId) {
    this.stop();
    this.vehicles = [];
    this.messages = [];
    this.time = 0;
    this.collisionDetected = false;
    this.collisionPoint = null;
    this.collisionTime = 0;
    this.particles = [];
    this.pipelineStep = -1;
    this.pipelineTimer = 0;
    this.scenario = scenarioId;

    const cx = 400, cy = 280;
    const safe = this.a2aEnabled;

    switch (scenarioId) {
      case 1: // 2-Car Intersection
        this.vehicles = [
          this.createVehicle('EGO', 'CAR', 100, cy+10, 2, 0, 0, '#00d4ff',
            safe ? this._pathYieldAt(100, cy+10, 330, 70) : this._pathStraightRight(100, cy+10, 3)),
          this.createVehicle('V-B', 'CAR', cx+10, 80, 0, 2, 90, '#ff6b6b',
            this._pathStraightDown(cx+10, 80, 2))
        ];
        break;

      case 2: // 3-Car Intersection
        this.vehicles = [
          this.createVehicle('EGO', 'CAR', 100, cy+10, 2, 0, 0, '#00d4ff',
            safe ? this._pathYieldAt(100, cy+10, 330, 80) : this._pathStraightRight(100, cy+10, 2.8)),
          this.createVehicle('V-B', 'CAR', cx+10, 80, 0, 2, 90, '#ff6b6b',
            this._pathStraightDown(cx+10, 80, 2)),
          this.createVehicle('V-C', 'CAR', 700, cy-10, -2, 0, 180, '#ffa502',
            this._pathStraightLeft(700, cy-10, 2))
        ];
        break;

      case 3: // 4-Car Coordinated
        this.vehicles = [
          this.createVehicle('EGO', 'CAR', 100, cy+10, 2, 0, 0, '#00d4ff',
            safe ? this._pathYieldAt(100, cy+10, 330, 90) : this._pathStraightRight(100, cy+10, 2.6)),
          this.createVehicle('V-B', 'CAR', cx+10, 80, 0, 2, 90, '#ff6b6b',
            this._pathStraightDown(cx+10, 80, 1.9)),
          this.createVehicle('V-C', 'CAR', 700, cy-10, -2, 0, 180, '#ffa502',
            safe ? this._pathStraightLeft(700, cy-10, 1.8) : this._pathStraightLeft(700, cy-10, 2.5)),
          this.createVehicle('V-D', 'CAR', cx-10, 480, 0, -2, 270, '#7c3aed',
            this._pathStraightUp(cx-10, 480, 1.8))
        ];
        break;

      case 4: // Highway Merge
        this.vehicles = [
          this.createVehicle('EGO', 'CAR', 100, 280, 2.5, 0, 0, '#00d4ff',
            safe ? this._pathYieldHighway(100, 280) : this._pathStraightRight(100, 280, 2.5)),
          this.createVehicle('V-B', 'CAR', 50, 330, 3, 0, 0, '#ff6b6b',
            this._pathMerge(50, 330, 280)),
          this.createVehicle('V-C', 'CAR', 400, 280, 2.3, 0, 0, '#ffa502',
            this._pathStraightRight(400, 280, 2.3))
        ];
        break;

      case 5: // T-Junction
        this.vehicles = [
          this.createVehicle('EGO', 'CAR', cx-10, 480, 0, -2, 270, '#00d4ff',
            safe ? this._pathTjunctionSafe(cx-10, 480) : this._pathTjunction(cx-10, 480)),
          this.createVehicle('V-B', 'CAR', 100, cy+10, safe ? 2.2 : 3.0, 0, 0, '#ff6b6b',
            safe ? this._pathStraightRight(100, cy+10, 2.2) : this._pathStraightRight(100, cy+10, 3.0)),
          this.createVehicle('V-C', 'CAR', 700, cy-10, -2.2, 0, 180, '#ffa502',
            this._pathStraightLeft(700, cy-10, 2.2))
        ];
        break;

      case 6: // Pedestrian Crossing
        this.vehicles = [
          this.createVehicle('EGO', 'CAR', 100, cy+10, 2.5, 0, 0, '#00d4ff',
            safe ? this._pathYieldPedestrian(100, cy+10) : this._pathStraightRight(100, cy+10, 2.5)),
          this.createVehicle('V-B', 'CAR', 550, cy+10, 1.8, 0, 0, '#ff6b6b',
            this._pathStraightRight(550, cy+10, 1.8)),
          this.createVehicle('PED', 'PEDESTRIAN', cx, cy+80, 0, -0.8, 270, '#00ff88',
            this._pathPedestrian(cx, cy+80))
        ];
        break;

      case 7: // Aggressive Driver
        this.vehicles = [
          this.createVehicle('EGO', 'CAR', 100, 280, 2, 0, 0, '#00d4ff',
            safe ? this._pathEvadeAggressive(100, 280) : this._pathStraightRight(100, 280, 2)),
          this.createVehicle('AGG', 'CAR', 200, 330, 3.5, 0, 0, '#ff4757',
            this._pathAggressive(200, 330)),
          this.createVehicle('V-C', 'CAR', 400, 280, 2, 0, 0, '#ffa502',
            this._pathStraightRight(400, 280, 2))
        ];
        break;

      case 8: // Emergency Response
        this.vehicles = [
          this.createVehicle('EGO', 'CAR', 200, 280, 2, 0, 0, '#00d4ff',
            safe ? this._pathYieldEmergency(200, 280) : this._pathStraightRight(200, 280, 2)),
          this.createVehicle('V-B', 'CAR', 350, 280, 2, 0, 0, '#ff6b6b',
            safe ? this._pathYieldEmergency(350, 280) : this._pathStraightRight(350, 280, 2)),
          this.createVehicle('V-C', 'CAR', 500, 280, 2, 0, 0, '#ffa502',
            safe ? this._pathYieldEmergency(500, 280) : this._pathStraightRight(500, 280, 2)),
          this.createVehicle('EMG', 'EMERGENCY', 50, 280, 4, 0, 0, '#ff0040',
            this._pathEmergency(50, 280))
        ];
        break;
    }

    this.render();
  }

  // ── Hardcoded paths ─────────────────────────────────
  _pathStraightRight(sx, sy, speed) {
    const pts = [];
    for (let t = 0; t < 400; t++) pts.push({ x: sx + speed * t, y: sy, time: t });
    return pts;
  }
  _pathStraightLeft(sx, sy, speed) {
    const pts = [];
    for (let t = 0; t < 400; t++) pts.push({ x: sx - speed * t, y: sy, time: t });
    return pts;
  }
  _pathStraightDown(sx, sy, speed) {
    const pts = [];
    for (let t = 0; t < 400; t++) pts.push({ x: sx, y: sy + speed * t, time: t });
    return pts;
  }
  _pathStraightUp(sx, sy, speed) {
    const pts = [];
    for (let t = 0; t < 400; t++) pts.push({ x: sx, y: sy - speed * t, time: t });
    return pts;
  }
  _pathMerge(sx, sy, targetY) {
    const pts = [];
    for (let t = 0; t < 400; t++) {
      const progress = Math.min(1, t / 120);
      const y = sy + (targetY - sy) * this._easeInOut(progress);
      pts.push({ x: sx + 2.5 * t, y, time: t });
    }
    return pts;
  }
  _pathTjunction(sx, sy) {
    const pts = [];
    for (let t = 0; t < 120; t++) pts.push({ x: sx, y: sy - 2 * t, time: t });
    // Turn right at junction
    for (let t = 120; t < 400; t++) pts.push({ x: sx + 2 * (t - 120), y: sy - 240, time: t });
    return pts;
  }
  _pathYieldPedestrian(sx, sy) {
    const pts = [];
    // Approach, then slow down and stop, then resume
    for (let t = 0; t < 80; t++) pts.push({ x: sx + 2.5 * t, y: sy, time: t });
    for (let t = 80; t < 180; t++) pts.push({ x: sx + 200, y: sy, time: t }); // Stopped
    for (let t = 180; t < 400; t++) pts.push({ x: sx + 200 + 2.5 * (t - 180), y: sy, time: t });
    return pts;
  }
  _pathPedestrian(sx, sy) {
    const pts = [];
    for (let t = 0; t < 250; t++) pts.push({ x: sx, y: sy - 0.8 * t, time: t });
    return pts;
  }
  _pathAggressive(sx, sy) {
    const pts = [];
    for (let t = 0; t < 60; t++) pts.push({ x: sx + 3.5 * t, y: sy, time: t });
    // Sudden lane change
    for (let t = 60; t < 90; t++) {
      const progress = (t - 60) / 30;
      pts.push({ x: sx + 210 + 3.5 * (t - 60), y: sy + (280 - sy) * this._easeInOut(progress), time: t });
    }
    for (let t = 90; t < 400; t++) pts.push({ x: sx + 315 + 3.5 * (t - 90), y: 280, time: t });
    return pts;
  }
  _pathYieldEmergency(sx, sy) {
    const pts = [];
    // Move then pull over
    for (let t = 0; t < 50; t++) pts.push({ x: sx + 1.5 * t, y: sy, time: t });
    for (let t = 50; t < 90; t++) {
      const progress = (t - 50) / 40;
      pts.push({ x: sx + 75 + 0.5 * (t - 50), y: sy + 50 * this._easeInOut(progress), time: t });
    }
    for (let t = 90; t < 400; t++) pts.push({ x: sx + 95, y: sy + 50, time: t }); // Stopped
    return pts;
  }
  _pathEmergency(sx, sy) {
    const pts = [];
    for (let t = 0; t < 400; t++) pts.push({ x: sx + 3.5 * t, y: sy, time: t });
    return pts;
  }
  _easeInOut(t) { return t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2; }

  // ── Safe paths (A2A ON — vehicles yield) ──────────
  _pathYieldAt(sx, sy, stopX, waitFrames) {
    const pts = [];
    const speed = 2;
    let t = 0;
    // Approach
    for (; t < 400 && sx + speed * t < stopX; t++) pts.push({ x: sx + speed * t, y: sy, time: t });
    const xStop = pts.length > 0 ? pts[pts.length - 1].x : sx;
    const tStop = t;
    // Wait (yielding)
    for (; t < tStop + waitFrames && t < 400; t++) pts.push({ x: xStop, y: sy, time: t });
    // Resume
    for (; t < 400; t++) pts.push({ x: xStop + speed * (t - tStop - waitFrames), y: sy, time: t });
    return pts;
  }
  _pathMergeSafe(sx, sy, targetY) {
    const pts = [];
    // Wait first, then merge after traffic passes
    for (let t = 0; t < 80; t++) pts.push({ x: sx + 1.5 * t, y: sy, time: t });
    // Hold position
    for (let t = 80; t < 150; t++) pts.push({ x: sx + 120, y: sy, time: t });
    // Now merge
    for (let t = 150; t < 400; t++) {
      const progress = Math.min(1, (t - 150) / 80);
      const y = sy + (targetY - sy) * this._easeInOut(progress);
      pts.push({ x: sx + 120 + 2.5 * (t - 150), y, time: t });
    }
    return pts;
  }
  _pathYieldHighway(sx, sy) {
    const pts = [];
    const slowDur = 100, slowSpeed = 1.2, fullSpeed = 2.5;
    const slowDist = slowSpeed * slowDur;
    for (let t = 0; t < slowDur; t++) pts.push({ x: sx + slowSpeed * t, y: sy, time: t });
    for (let t = slowDur; t < 400; t++) pts.push({ x: sx + slowDist + fullSpeed * (t - slowDur), y: sy, time: t });
    return pts;
  }
  _pathTjunctionSafe(sx, sy) {
    const pts = [];
    // Approach junction
    for (let t = 0; t < 90; t++) pts.push({ x: sx, y: sy - 2 * t, time: t });
    // Stop and wait for traffic
    for (let t = 90; t < 170; t++) pts.push({ x: sx, y: sy - 180, time: t });
    // Turn right
    for (let t = 170; t < 400; t++) pts.push({ x: sx + 2 * (t - 170), y: sy - 180, time: t });
    return pts;
  }
  _pathEvadeAggressive(sx, sy) {
    const pts = [];
    // Drive normally, then detect aggressive intent and brake/move
    for (let t = 0; t < 70; t++) pts.push({ x: sx + 2 * t, y: sy, time: t });
    // Brake and change lane up to avoid
    for (let t = 70; t < 100; t++) {
      const progress = (t - 70) / 30;
      pts.push({ x: sx + 140 + 0.5 * (t - 70), y: sy - 50 * this._easeInOut(progress), time: t });
    }
    // Continue in new lane
    for (let t = 100; t < 400; t++) pts.push({ x: sx + 155 + 2 * (t - 100), y: sy - 50, time: t });
    return pts;
  }

  // ── Start / Stop ────────────────────────────────────
  start() {
    if (this.running) return;
    this.running = true;
    this._loop();
  }
  stop() {
    this.running = false;
    if (this.animFrameId) cancelAnimationFrame(this.animFrameId);
  }

  _loop() {
    if (!this.running) return;
    this.update();
    this.render();
    this.animFrameId = requestAnimationFrame(() => this._loop());
  }


  // ── Update ──────────────────────────────────────────
  update() {
    this.time++;

    // Animate pipeline steps
    this.pipelineTimer++;
    if (this.pipelineTimer % 30 === 0) {
      this.pipelineStep = (this.pipelineStep + 1) % 7;
      if (this.onPipelineStep) this.onPipelineStep(this.pipelineStep);
    }

    // If collision detected, freeze then auto-restart after delay
    if (this.collisionDetected) {
      // Update particles
      this.particles.forEach(p => { p.x += p.vx; p.y += p.vy; p.life--; p.vy += 0.1; });
      this.particles = this.particles.filter(p => p.life > 0);
      if (this.time - this.collisionTime > 120) {
        const s = this.scenario;
        this.loadScenario(s);
        this.start();
        return;
      }
      this._updateMetrics();
      return; // Freeze vehicles
    }

    // Check if all vehicles have finished their paths — auto-loop
    const allDone = this.vehicles.every(v => this.time >= v.path.length);
    if (allDone && this.vehicles.length > 0) {
      if (this.time > this.vehicles[0].path.length + 20) {
        const s = this.scenario;
        this.loadScenario(s);
        this.start();
        return;
      }
    }

    // Move vehicles along paths
    for (const v of this.vehicles) {
      if (this.time < v.path.length) {
        const wp = v.path[this.time];
        const prev = v.path[Math.max(0, this.time - 1)];
        v.trail.push({ x: v.x, y: v.y });
        if (v.trail.length > 30) v.trail.shift();
        v.x = wp.x;
        v.y = wp.y;
        const dx = wp.x - prev.x;
        const dy = wp.y - prev.y;
        if (Math.abs(dx) > 0.01 || Math.abs(dy) > 0.01) {
          v.heading = Math.atan2(dy, dx);
        }
      }
    }

    // Collision detection (only when A2A is OFF)
    if (!this.a2aEnabled && !this.collisionDetected) {
      for (let i = 0; i < this.vehicles.length; i++) {
        for (let j = i + 1; j < this.vehicles.length; j++) {
          const a = this.vehicles[i], b = this.vehicles[j];
          const dist = Math.hypot(a.x - b.x, a.y - b.y);
          if (dist < 28) {
            this.collisionDetected = true;
            this.collisionTime = this.time;
            this.collisionPoint = { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
            // Spawn explosion particles
            for (let k = 0; k < 24; k++) {
              const angle = (k / 24) * Math.PI * 2;
              const speed = 1.5 + Math.random() * 3;
              this.particles.push({
                x: this.collisionPoint.x, y: this.collisionPoint.y,
                vx: Math.cos(angle) * speed, vy: Math.sin(angle) * speed - 1,
                life: 40 + Math.random() * 30,
                color: ['#ff4757', '#ffaa00', '#fff', '#ff6b6b'][k % 4]
              });
            }
            break;
          }
        }
        if (this.collisionDetected) break;
      }
    }

    // Trigger A2A messages at key moments
    if (this.a2aEnabled && this.time === 60) {
      this._emitIntention(0);
    }
    if (this.a2aEnabled && this.time === 80) {
      this._emitIntention(1);
    }

    // Update live metrics
    this._updateMetrics();
  }

  _emitIntention(idx) {
    if (idx < PAPER_DATA.a2aMessages.length && this.onIntentionMessage) {
      this.onIntentionMessage(PAPER_DATA.a2aMessages[idx]);
    }
  }

  _updateMetrics() {
    const model = PAPER_DATA.models[0]; // Claude Opus 4.5 baseline
    const ragBonus = this.ragEnabled ? 0 : -5.8;
    const a2aBonus = this.a2aEnabled ? 0 : -3.5;

    this.metrics = {
      responseTime: this.ragEnabled ? model.rt : 150,
      accuracy: Math.max(85, model.acc + ragBonus + a2aBonus + (Math.sin(this.time * 0.02) * 0.3)),
      collisionRate: this.a2aEnabled ? 0.4 : 4.5,
      compliance: this.ragEnabled ? 98.2 : 89.2
    };
    if (this.onMetricsUpdate) this.onMetricsUpdate(this.metrics);
  }

  // ── Render ──────────────────────────────────────────
  render() {
    const ctx = this.ctx;
    const w = this.canvas.width;
    const h = this.canvas.height;
    const cx = 400, cy = 280;

    // Clear
    ctx.fillStyle = '#0a0f1e';
    ctx.fillRect(0, 0, w, h);

    // Draw roads based on scenario
    if (this.scenario >= 1 && this.scenario <= 3 || this.scenario === 5 || this.scenario === 6) {
      this._drawIntersection(ctx, cx, cy);
    } else if (this.scenario === 4 || this.scenario === 7 || this.scenario === 8) {
      this._drawHighway(ctx);
    }

    // Draw pedestrian crossing if scenario 6
    if (this.scenario === 6) {
      this._drawCrosswalk(ctx, cx, cy);
    }

    // Draw A2A intention lines
    if (this.a2aEnabled && this.vehicles.length >= 2 && this.time > 50) {
      this._drawIntentionLines(ctx);
    }

    // Draw vehicles
    for (const v of this.vehicles) {
      this._drawVehicle(ctx, v);
    }

    // Draw collision effects
    if (this.collisionDetected && this.collisionPoint) {
      const cp = this.collisionPoint;
      const elapsed = this.time - this.collisionTime;
      const flash = Math.sin(elapsed * 0.4);

      // Red screen flash
      ctx.fillStyle = `rgba(255, 0, 0, ${Math.max(0, 0.12 * Math.abs(flash))})`;
      ctx.fillRect(0, 0, w, h);

      // Explosion glow
      const glowR = 30 + Math.sin(elapsed * 0.2) * 10;
      const grad = ctx.createRadialGradient(cp.x, cp.y, 0, cp.x, cp.y, glowR);
      grad.addColorStop(0, 'rgba(255, 71, 87, 0.8)');
      grad.addColorStop(0.5, 'rgba(255, 170, 0, 0.3)');
      grad.addColorStop(1, 'rgba(255, 71, 87, 0)');
      ctx.fillStyle = grad;
      ctx.beginPath(); ctx.arc(cp.x, cp.y, glowR, 0, Math.PI * 2); ctx.fill();

      // Particles
      for (const p of this.particles) {
        ctx.fillStyle = p.color;
        ctx.globalAlpha = Math.min(1, p.life / 20);
        ctx.beginPath(); ctx.arc(p.x, p.y, 2.5, 0, Math.PI * 2); ctx.fill();
      }
      ctx.globalAlpha = 1;

      // Warning text
      ctx.fillStyle = '#ff4757';
      ctx.font = 'bold 20px Inter, sans-serif';
      ctx.textAlign = 'center';
      ctx.shadowColor = '#ff0000'; ctx.shadowBlur = 15;
      ctx.fillText('⚠ COLLISION DETECTED', cp.x, cp.y - 40);
      ctx.shadowBlur = 0;
      ctx.fillStyle = '#fff';
      ctx.font = '13px Inter, sans-serif';
      ctx.fillText('A2A Intention Sharing: OFF', cp.x, cp.y - 20);
      ctx.fillStyle = '#ffaa00';
      ctx.font = '11px Inter, sans-serif';
      ctx.fillText('Enable A2A to prevent this collision →', cp.x, cp.y + glowR + 18);
    }

    // Safe status banner (A2A ON)
    if (this.a2aEnabled && this.time > 60 && !this.collisionDetected) {
      ctx.fillStyle = 'rgba(0, 255, 136, 0.08)';
      ctx.fillRect(w / 2 - 120, h - 36, 240, 28);
      ctx.strokeStyle = 'rgba(0, 255, 136, 0.3)';
      ctx.strokeRect(w / 2 - 120, h - 36, 240, 28);
      ctx.fillStyle = '#00ff88';
      ctx.font = 'bold 11px Inter, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('✓ SAFE — A2A Intention Sharing Active', w / 2, h - 18);
    }

    // Draw HUD overlay
    this._drawHUD(ctx);
  }

  _drawIntersection(ctx, cx, cy) {
    const roadW = 60;
    ctx.fillStyle = '#1a1f35';
    // Horizontal road
    ctx.fillRect(0, cy - roadW / 2, 800, roadW);
    // Vertical road
    ctx.fillRect(cx - roadW / 2, 0, roadW, 560);

    // Lane markings (dashed)
    ctx.setLineDash([12, 8]);
    ctx.strokeStyle = '#2a3050';
    ctx.lineWidth = 1.5;
    // Horizontal center line
    ctx.beginPath(); ctx.moveTo(0, cy); ctx.lineTo(cx - roadW / 2, cy); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(cx + roadW / 2, cy); ctx.lineTo(800, cy); ctx.stroke();
    // Vertical center line
    ctx.beginPath(); ctx.moveTo(cx, 0); ctx.lineTo(cx, cy - roadW / 2); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(cx, cy + roadW / 2); ctx.lineTo(cx, 560); ctx.stroke();
    ctx.setLineDash([]);

    // Road edges
    ctx.strokeStyle = '#3a4060';
    ctx.lineWidth = 1;
    [cy - roadW / 2, cy + roadW / 2].forEach(y => {
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(cx - roadW / 2, y); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(cx + roadW / 2, y); ctx.lineTo(800, y); ctx.stroke();
    });
    [cx - roadW / 2, cx + roadW / 2].forEach(x => {
      ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, cy - roadW / 2); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(x, cy + roadW / 2); ctx.lineTo(x, 560); ctx.stroke();
    });
  }

  _drawHighway(ctx) {
    const lanes = [230, 280, 330];
    const roadTop = 210;
    const roadBot = 350;

    ctx.fillStyle = '#1a1f35';
    ctx.fillRect(0, roadTop, 800, roadBot - roadTop);

    // Lane markings
    ctx.setLineDash([16, 10]);
    ctx.strokeStyle = '#2a3050';
    ctx.lineWidth = 1.5;
    lanes.forEach(y => {
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(800, y); ctx.stroke();
    });
    ctx.setLineDash([]);

    // Road edges
    ctx.strokeStyle = '#3a4060';
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(0, roadTop); ctx.lineTo(800, roadTop); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(0, roadBot); ctx.lineTo(800, roadBot); ctx.stroke();

    // Merge lane ramp (scenarios 4)
    if (this.scenario === 4) {
      ctx.fillStyle = '#1a1f35';
      ctx.beginPath();
      ctx.moveTo(0, roadBot);
      ctx.lineTo(0, roadBot + 60);
      ctx.lineTo(300, roadBot);
      ctx.closePath();
      ctx.fill();
      ctx.strokeStyle = '#3a4060';
      ctx.stroke();
    }
  }

  _drawCrosswalk(ctx, cx, cy) {
    const stripeW = 8;
    const gapW = 6;
    ctx.fillStyle = 'rgba(255,255,255,0.25)';
    for (let y = cy - 30; y < cy + 30; y += stripeW + gapW) {
      ctx.fillRect(cx - 5, y, 10, stripeW);
    }
    // Crossing signs
    ctx.fillStyle = '#ffaa00';
    ctx.beginPath();
    ctx.arc(cx, cy - 40, 6, 0, Math.PI * 2);
    ctx.fill();
    ctx.beginPath();
    ctx.arc(cx, cy + 40, 6, 0, Math.PI * 2);
    ctx.fill();
  }

  _drawVehicle(ctx, v) {
    ctx.save();
    ctx.translate(v.x, v.y);
    ctx.rotate(v.heading);

    // Trail
    if (v.trail.length > 2) {
      ctx.save();
      ctx.rotate(-v.heading);
      ctx.translate(-v.x, -v.y);
      for (let i = 0; i < v.trail.length; i++) {
        const alpha = (i / v.trail.length) * 0.2;
        ctx.fillStyle = v.color + Math.floor(alpha * 255).toString(16).padStart(2, '0');
        ctx.beginPath();
        ctx.arc(v.trail[i].x, v.trail[i].y, 2, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();
    }

    // Body
    const hw = v.width / 2;
    const hh = v.height / 2;
    ctx.fillStyle = v.color;
    ctx.shadowColor = v.color;
    ctx.shadowBlur = 12;

    if (v.type === 'PEDESTRIAN') {
      ctx.beginPath();
      ctx.arc(0, 0, 6, 0, Math.PI * 2);
      ctx.fill();
      // Head
      ctx.fillStyle = '#fff';
      ctx.beginPath();
      ctx.arc(0, -3, 3, 0, Math.PI * 2);
      ctx.fill();
    } else {
      // Car body rounded rect
      const r = 4;
      ctx.beginPath();
      ctx.moveTo(-hw + r, -hh);
      ctx.lineTo(hw - r, -hh);
      ctx.quadraticCurveTo(hw, -hh, hw, -hh + r);
      ctx.lineTo(hw, hh - r);
      ctx.quadraticCurveTo(hw, hh, hw - r, hh);
      ctx.lineTo(-hw + r, hh);
      ctx.quadraticCurveTo(-hw, hh, -hw, hh - r);
      ctx.lineTo(-hw, -hh + r);
      ctx.quadraticCurveTo(-hw, -hh, -hw + r, -hh);
      ctx.closePath();
      ctx.fill();

      // Windshield
      ctx.fillStyle = 'rgba(0,0,0,0.4)';
      ctx.fillRect(hw - 10, -hh + 3, 7, hh * 2 - 6);

      // Headlights
      ctx.fillStyle = '#fff';
      ctx.shadowColor = '#fff';
      ctx.shadowBlur = 6;
      ctx.fillRect(hw - 2, -hh + 2, 3, 4);
      ctx.fillRect(hw - 2, hh - 6, 3, 4);

      // Emergency lights
      if (v.type === 'EMERGENCY') {
        const flash = Math.sin(this.time * 0.3) > 0;
        ctx.fillStyle = flash ? '#ff0040' : '#0066ff';
        ctx.shadowColor = flash ? '#ff0040' : '#0066ff';
        ctx.shadowBlur = 20;
        ctx.fillRect(-5, -hh - 3, 10, 3);
      }
    }

    ctx.shadowBlur = 0;

    // Label
    ctx.rotate(-v.heading);
    ctx.fillStyle = '#fff';
    ctx.font = 'bold 9px Inter, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText(v.id, 0, -hh - 8);

    // Intention indicator
    if (this.a2aEnabled && this.time > 50 && v.type !== 'PEDESTRIAN') {
      const actions = ['YIELD', 'PROCEED', 'BRAKE', 'PROCEED'];
      const action = actions[this.vehicles.indexOf(v) % actions.length];
      ctx.fillStyle = action === 'YIELD' ? '#ffaa00' : (action === 'BRAKE' ? '#ff4757' : '#00ff88');
      ctx.font = 'bold 8px JetBrains Mono, monospace';
      ctx.fillText(action, 0, -hh - 18);
    }

    ctx.restore();
  }

  _drawIntentionLines(ctx) {
    for (let i = 0; i < this.vehicles.length; i++) {
      for (let j = i + 1; j < this.vehicles.length; j++) {
        const a = this.vehicles[i];
        const b = this.vehicles[j];
        const dist = Math.hypot(a.x - b.x, a.y - b.y);
        if (dist < 250 && a.type !== 'PEDESTRIAN' && b.type !== 'PEDESTRIAN') {
          const alpha = Math.max(0, 1 - dist / 250) * 0.5;
          ctx.strokeStyle = `rgba(0, 212, 255, ${alpha})`;
          ctx.lineWidth = 1.5;
          ctx.setLineDash([4, 4]);
          ctx.beginPath();
          ctx.moveTo(a.x, a.y);
          ctx.lineTo(b.x, b.y);
          ctx.stroke();
          ctx.setLineDash([]);

          // Pulse at midpoint
          const mx = (a.x + b.x) / 2;
          const my = (a.y + b.y) / 2;
          const pulse = Math.sin(this.time * 0.1) * 4 + 6;
          ctx.beginPath();
          ctx.arc(mx, my, pulse, 0, Math.PI * 2);
          ctx.fillStyle = `rgba(0, 212, 255, ${alpha * 0.5})`;
          ctx.fill();
          ctx.fillStyle = `rgba(0, 212, 255, ${alpha})`;
          ctx.font = '7px JetBrains Mono';
          ctx.textAlign = 'center';
          ctx.fillText('A2A', mx, my - pulse - 4);
        }
      }
    }
  }

  _drawHUD(ctx) {
    // Top-left: Scenario info
    ctx.fillStyle = 'rgba(6, 10, 24, 0.8)';
    ctx.fillRect(8, 8, 200, 40);
    ctx.strokeStyle = 'rgba(0, 212, 255, 0.3)';
    ctx.strokeRect(8, 8, 200, 40);
    ctx.fillStyle = '#00d4ff';
    ctx.font = 'bold 11px Inter';
    ctx.textAlign = 'left';
    const scn = PAPER_DATA.scenarios.find(s => s.id === this.scenario);
    ctx.fillText(scn ? scn.name : 'Select Scenario', 16, 25);
    ctx.fillStyle = '#8892a8';
    ctx.font = '9px JetBrains Mono';
    ctx.fillText(`T=${this.time} | Vehicles: ${this.vehicles.length}`, 16, 40);

    // Top-right: GRASP status
    const statusX = 800 - 208;
    ctx.fillStyle = 'rgba(6, 10, 24, 0.8)';
    ctx.fillRect(statusX, 8, 200, 56);
    ctx.strokeStyle = 'rgba(0, 212, 255, 0.3)';
    ctx.strokeRect(statusX, 8, 200, 56);
    ctx.font = 'bold 10px Inter';
    ctx.textAlign = 'left';
    const drawStatus = (label, enabled, y, color) => {
      ctx.fillStyle = enabled ? color : '#4a5270';
      ctx.beginPath();
      ctx.arc(statusX + 12, y, 4, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = enabled ? '#e8ecf4' : '#4a5270';
      ctx.fillText(`${label}: ${enabled ? 'ON' : 'OFF'}`, statusX + 22, y + 4);
    };
    drawStatus('RAG', this.ragEnabled, 22, '#00ff88');
    drawStatus('A2A', this.a2aEnabled, 38, '#00d4ff');
    drawStatus('MCP', this.mcpEnabled, 54, '#ffaa00');
  }
}
