// ============================================================
// GRASP Demo — Chart Rendering System
// Pure Canvas-based charts — no external libraries.
// All data is hardcoded from the paper.
// ============================================================

class ChartRenderer {
  constructor() {
    this.colors = {
      blue: '#00d4ff', green: '#00ff88', amber: '#ffaa00',
      red: '#ff4757', purple: '#7c3aed', bg: '#0a0f1e',
      grid: 'rgba(255,255,255,0.06)', text: '#8892a8', textBright: '#e8ecf4'
    };
  }

  // ── Helper: Setup Canvas ────────────────────────────
  _setup(canvasId, padL = 60, padR = 30, padT = 20, padB = 50) {
    const canvas = document.getElementById(canvasId);
    if (!canvas) return null;
    const ctx = canvas.getContext('2d');
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.parentElement.getBoundingClientRect();
    canvas.width = rect.width * dpr;
    canvas.height = 300 * dpr;
    canvas.style.width = rect.width + 'px';
    canvas.style.height = '300px';
    ctx.scale(dpr, dpr);
    const w = rect.width, h = 300;
    ctx.fillStyle = 'transparent';
    ctx.fillRect(0, 0, w, h);
    return { ctx, w, h, padL, padR, padT, padB, plotW: w - padL - padR, plotH: h - padT - padB };
  }

  // ── Helper: Draw grid ───────────────────────────────
  _drawGrid(ctx, x, y, w, h, rows, cols) {
    ctx.strokeStyle = this.colors.grid;
    ctx.lineWidth = 1;
    for (let i = 0; i <= rows; i++) {
      const yy = y + (h / rows) * i;
      ctx.beginPath(); ctx.moveTo(x, yy); ctx.lineTo(x + w, yy); ctx.stroke();
    }
  }

  // ── Helper: Y-axis labels ──────────────────────────
  _drawYAxis(ctx, x, y, h, min, max, steps, suffix = '') {
    ctx.fillStyle = this.colors.text;
    ctx.font = '10px JetBrains Mono, monospace';
    ctx.textAlign = 'right';
    for (let i = 0; i <= steps; i++) {
      const val = min + (max - min) * (1 - i / steps);
      const yy = y + (h / steps) * i;
      ctx.fillText(val.toFixed(val < 10 ? 1 : 0) + suffix, x - 8, yy + 3);
    }
  }

  // ── Figure 1: Overview 4-Panel Bar Chart ────────────
  drawOverview(canvasId) {
    const s = this._setup(canvasId, 70, 20, 10, 60);
    if (!s) return;
    const { ctx, w, h } = s;
    const models = PAPER_DATA.models;
    const metrics = [
      { key: 'rt', label: 'Response Time (ms)', max: 700, suffix: 'ms', lowerBetter: true },
      { key: 'acc', label: 'Decision Accuracy (%)', max: 100, min: 88, suffix: '%' },
      { key: 'car', label: 'Collision Avoidance (%)', max: 100, min: 88, suffix: '%' },
      { key: 'ws', label: 'Weighted Score', max: 1.0, min: 0.85, suffix: '' }
    ];

    const panelW = (w - 20) / 2;
    const panelH = (h - 20) / 2;

    metrics.forEach((metric, mi) => {
      const px = 10 + (mi % 2) * panelW;
      const py = 10 + Math.floor(mi / 2) * panelH;
      const plotX = px + 50;
      const plotY = py + 15;
      const plotW = panelW - 60;
      const plotH = panelH - 35;

      // Panel label
      ctx.fillStyle = this.colors.blue;
      ctx.font = 'bold 10px Inter, sans-serif';
      ctx.textAlign = 'left';
      ctx.fillText(`(${String.fromCharCode(65 + mi)}) ${metric.label}`, px + 5, py + 10);

      // Panel border
      ctx.strokeStyle = 'rgba(255,255,255,0.05)';
      ctx.strokeRect(px, py, panelW - 5, panelH - 5);

      const min = metric.min || 0;
      const max = metric.max;
      const barW = plotW / models.length - 3;

      models.forEach((m, i) => {
        let val = m[metric.key];
        const norm = (val - min) / (max - min);
        const barH = norm * plotH;
        const bx = plotX + i * (barW + 3);
        const by = plotY + plotH - barH;

        // Bar gradient
        const grad = ctx.createLinearGradient(bx, by, bx, by + barH);
        grad.addColorStop(0, m.color);
        grad.addColorStop(1, m.color + '44');
        ctx.fillStyle = grad;
        ctx.fillRect(bx, by, barW, barH);

        // Value label
        ctx.fillStyle = this.colors.textBright;
        ctx.font = '7px JetBrains Mono';
        ctx.textAlign = 'center';
        const displayVal = metric.key === 'ws' ? val.toFixed(3) : val.toFixed(metric.key === 'rt' ? 0 : 1);
        ctx.fillText(displayVal, bx + barW / 2, by - 3);
      });

      // 200ms threshold line for response time
      if (metric.key === 'rt') {
        const threshY = plotY + plotH - (200 / max) * plotH;
        ctx.strokeStyle = this.colors.red;
        ctx.setLineDash([4, 3]);
        ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(plotX, threshY); ctx.lineTo(plotX + plotW, threshY); ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = this.colors.red;
        ctx.font = '7px Inter';
        ctx.textAlign = 'left';
        ctx.fillText('200ms threshold', plotX + plotW - 70, threshY - 3);
      }
    });
  }

  // ── Figure 2: Accuracy by Complexity Line Chart ─────
  drawComplexity(canvasId) {
    const s = this._setup(canvasId);
    if (!s) return;
    const { ctx, padL, padT, plotW, plotH } = s;
    const levels = PAPER_DATA.complexityLevels;
    const data = PAPER_DATA.accuracyByComplexity;
    const models = PAPER_DATA.models;
    const min = 84, max = 100;

    // Grid
    this._drawGrid(ctx, padL, padT, plotW, plotH, 4, levels.length - 1);
    this._drawYAxis(ctx, padL, padT, plotH, min, max, 4, '%');

    // X-axis labels
    ctx.fillStyle = this.colors.text;
    ctx.font = '10px Inter';
    ctx.textAlign = 'center';
    levels.forEach((l, i) => {
      const x = padL + (i / (levels.length - 1)) * plotW;
      ctx.fillText(l, x, padT + plotH + 18);
    });

    // Lines for each model
    models.forEach((m) => {
      const vals = data[m.id];
      if (!vals) return;
      ctx.strokeStyle = m.color;
      ctx.lineWidth = 2;
      ctx.beginPath();
      vals.forEach((v, i) => {
        const x = padL + (i / (levels.length - 1)) * plotW;
        const y = padT + plotH - ((v - min) / (max - min)) * plotH;
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.stroke();

      // Dots
      vals.forEach((v, i) => {
        const x = padL + (i / (levels.length - 1)) * plotW;
        const y = padT + plotH - ((v - min) / (max - min)) * plotH;
        ctx.fillStyle = m.color;
        ctx.beginPath(); ctx.arc(x, y, 3, 0, Math.PI * 2); ctx.fill();
      });
    });

    // Legend (compact)
    const legX = padL + plotW - 200;
    const legY = padT + 10;
    ctx.fillStyle = 'rgba(6,10,24,0.85)';
    ctx.fillRect(legX - 5, legY - 5, 205, models.length * 14 + 10);
    models.forEach((m, i) => {
      ctx.fillStyle = m.color;
      ctx.fillRect(legX, legY + i * 14, 10, 8);
      ctx.fillStyle = this.colors.text;
      ctx.font = '8px Inter';
      ctx.textAlign = 'left';
      ctx.fillText(m.name, legX + 14, legY + i * 14 + 7);
    });
  }

  // ── Figure 3: Intention Sharing Grouped Bar ─────────
  drawIntentionSharing(canvasId) {
    const s = this._setup(canvasId, 60, 20, 20, 70);
    if (!s) return;
    const { ctx, padL, padT, plotW, plotH } = s;
    const data = PAPER_DATA.intentionSharing;
    const n = data.scenarios.length;
    const max = 10;
    const groupW = plotW / n;
    const barW = groupW * 0.35;

    // Grid
    this._drawGrid(ctx, padL, padT, plotW, plotH, 5, n);
    this._drawYAxis(ctx, padL, padT, plotH, 0, max, 5, '%');

    // Y-axis title
    ctx.save();
    ctx.translate(15, padT + plotH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillStyle = this.colors.text;
    ctx.font = '10px Inter';
    ctx.textAlign = 'center';
    ctx.fillText('Collision Rate (%)', 0, 0);
    ctx.restore();

    data.scenarios.forEach((label, i) => {
      const gx = padL + i * groupW + groupW * 0.1;

      // Without A2A
      const h1 = (data.withoutA2A[i] / max) * plotH;
      const grad1 = ctx.createLinearGradient(gx, padT + plotH - h1, gx, padT + plotH);
      grad1.addColorStop(0, this.colors.red);
      grad1.addColorStop(1, this.colors.red + '44');
      ctx.fillStyle = grad1;
      ctx.fillRect(gx, padT + plotH - h1, barW, h1);

      // With A2A
      const h2 = (data.withA2A[i] / max) * plotH;
      const grad2 = ctx.createLinearGradient(gx + barW + 2, padT + plotH - h2, gx + barW + 2, padT + plotH);
      grad2.addColorStop(0, this.colors.green);
      grad2.addColorStop(1, this.colors.green + '44');
      ctx.fillStyle = grad2;
      ctx.fillRect(gx + barW + 2, padT + plotH - h2, barW, h2);

      // Value labels
      ctx.fillStyle = this.colors.textBright;
      ctx.font = '8px JetBrains Mono';
      ctx.textAlign = 'center';
      ctx.fillText(data.withoutA2A[i] + '%', gx + barW / 2, padT + plotH - h1 - 4);
      ctx.fillText(data.withA2A[i] + '%', gx + barW + 2 + barW / 2, padT + plotH - h2 - 4);

      // X-axis label (multi-line)
      ctx.fillStyle = this.colors.text;
      ctx.font = '8px Inter';
      const lines = label.split('\n');
      lines.forEach((line, li) => {
        ctx.fillText(line, gx + barW + 1, padT + plotH + 14 + li * 11);
      });
    });

    // Legend
    const lx = padL + 10;
    const ly = padT + 8;
    ctx.fillStyle = this.colors.red;
    ctx.fillRect(lx, ly, 10, 8);
    ctx.fillStyle = this.colors.text;
    ctx.font = '9px Inter';
    ctx.textAlign = 'left';
    ctx.fillText('Without A2A', lx + 14, ly + 8);

    ctx.fillStyle = this.colors.green;
    ctx.fillRect(lx + 110, ly, 10, 8);
    ctx.fillStyle = this.colors.text;
    ctx.fillText('With A2A', lx + 124, ly + 8);

    // Avg reduction annotation
    ctx.fillStyle = this.colors.blue;
    ctx.font = 'bold 11px Inter';
    ctx.textAlign = 'right';
    ctx.fillText(`Average Reduction: ${data.avgReduction}%`, padL + plotW, padT + 18);
  }

  // ── Figure 4: Response Time Distribution Box Plot ───
  drawResponseTime(canvasId) {
    const s = this._setup(canvasId, 60, 20, 20, 60);
    if (!s) return;
    const { ctx, padL, padT, plotW, plotH } = s;
    const dist = PAPER_DATA.responseTimeDistribution;
    const models = PAPER_DATA.models;
    const max = 850;
    const n = dist.length;
    const barW = plotW / n;

    // Grid
    this._drawGrid(ctx, padL, padT, plotW, plotH, 4, n);
    this._drawYAxis(ctx, padL, padT, plotH, 0, max, 4, 'ms');

    // 200ms threshold
    const threshY = padT + plotH - (200 / max) * plotH;
    ctx.strokeStyle = this.colors.red;
    ctx.setLineDash([5, 3]);
    ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(padL, threshY); ctx.lineTo(padL + plotW, threshY); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = this.colors.red;
    ctx.font = '9px Inter';
    ctx.textAlign = 'left';
    ctx.fillText('200ms Real-Time Threshold', padL + 5, threshY - 5);

    dist.forEach((d, i) => {
      const m = models.find(m => m.id === d.id);
      const cx = padL + i * barW + barW / 2;
      const w = barW * 0.4;

      const yMin = padT + plotH - (d.min / max) * plotH;
      const yMean = padT + plotH - (d.mean / max) * plotH;
      const yP95 = padT + plotH - (d.p95 / max) * plotH;
      const yP99 = padT + plotH - (d.p99 / max) * plotH;

      // Whisker line (min to p99)
      ctx.strokeStyle = m.color;
      ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.moveTo(cx, yMin); ctx.lineTo(cx, yP99); ctx.stroke();

      // Box (mean to p95)
      const boxTop = yP95;
      const boxBot = yMean;
      ctx.fillStyle = m.color + '33';
      ctx.fillRect(cx - w / 2, boxTop, w, boxBot - boxTop);
      ctx.strokeStyle = m.color;
      ctx.strokeRect(cx - w / 2, boxTop, w, boxBot - boxTop);

      // Mean line
      ctx.fillStyle = m.color;
      ctx.fillRect(cx - w / 2, yMean - 1, w, 2);

      // Caps
      ctx.beginPath(); ctx.moveTo(cx - w / 3, yMin); ctx.lineTo(cx + w / 3, yMin); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(cx - w / 3, yP99); ctx.lineTo(cx + w / 3, yP99); ctx.stroke();

      // Label
      ctx.fillStyle = this.colors.text;
      ctx.font = '7px Inter';
      ctx.textAlign = 'center';
      const shortName = m.name.replace(' + RAG', '').replace('Gemini 3 ', 'G3 ').replace('Claude ', 'C. ').replace('GPT-5 ', 'G5 ');
      ctx.fillText(shortName, cx, padT + plotH + 14);
      ctx.fillText(d.mean + 'ms', cx, padT + plotH + 26);
    });
  }

  // ── Figure 5: Cost vs Performance Bubble Chart ──────
  drawCostPerformance(canvasId) {
    const s = this._setup(canvasId, 60, 30, 20, 50);
    if (!s) return;
    const { ctx, padL, padT, plotW, plotH } = s;
    const models = PAPER_DATA.models;
    const maxCost = 4.0;
    const minAcc = 88, maxAcc = 98;

    // Grid
    this._drawGrid(ctx, padL, padT, plotW, plotH, 5, 5);
    this._drawYAxis(ctx, padL, padT, plotH, minAcc, maxAcc, 5, '%');

    // X-axis labels
    ctx.fillStyle = this.colors.text;
    ctx.font = '10px Inter';
    ctx.textAlign = 'center';
    for (let i = 0; i <= 4; i++) {
      const val = (maxCost / 4) * i;
      const x = padL + (i / 4) * plotW;
      ctx.fillText('$' + val.toFixed(1), x, padT + plotH + 18);
    }
    ctx.fillText('Cost per 1000 Decisions ($)', padL + plotW / 2, padT + plotH + 38);

    // Y-axis title
    ctx.save();
    ctx.translate(15, padT + plotH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillStyle = this.colors.text;
    ctx.font = '10px Inter';
    ctx.textAlign = 'center';
    ctx.fillText('Decision Accuracy (%)', 0, 0);
    ctx.restore();

    // Bubbles
    models.forEach(m => {
      const x = padL + (m.cost / maxCost) * plotW;
      const y = padT + plotH - ((m.acc - minAcc) / (maxAcc - minAcc)) * plotH;
      const r = ((m.car - 88) / 12) * 20 + 8; // Bubble size based on CAR

      // Glow
      ctx.beginPath(); ctx.arc(x, y, r + 4, 0, Math.PI * 2);
      ctx.fillStyle = m.color + '22';
      ctx.fill();

      // Bubble
      ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2);
      ctx.fillStyle = m.color + '66';
      ctx.fill();
      ctx.strokeStyle = m.color;
      ctx.lineWidth = 1.5;
      ctx.stroke();

      // Label
      ctx.fillStyle = this.colors.textBright;
      ctx.font = '8px Inter';
      ctx.textAlign = 'center';
      const shortName = m.name.replace(' + RAG', '').split(' ').slice(-1)[0];
      ctx.fillText(shortName, x, y - r - 6);
    });

    // Annotation
    ctx.fillStyle = this.colors.text;
    ctx.font = '8px Inter';
    ctx.textAlign = 'left';
    ctx.fillText('Bubble size = Collision Avoidance Rate', padL + 5, padT + 12);
  }

  // ── RAG Ablation Bar Chart ──────────────────────────
  drawRagAblation(canvasId) {
    const s = this._setup(canvasId, 60, 20, 20, 80);
    if (!s) return;
    const { ctx, padL, padT, plotW, plotH } = s;
    const data = PAPER_DATA.ragAblation;
    const n = data.length;
    const barW = plotW / n - 10;
    const max = 100;

    this._drawGrid(ctx, padL, padT, plotW, plotH, 5, n);
    this._drawYAxis(ctx, padL, padT, plotH, 0, max, 5, '%');

    const barColors = ['#4a5270', '#3b82f6', '#8b5cf6', '#f59e0b', '#00ff88'];

    data.forEach((d, i) => {
      const bx = padL + i * (barW + 10) + 5;

      // Accuracy bar
      const h = (d.accuracy / max) * plotH;
      const grad = ctx.createLinearGradient(bx, padT + plotH - h, bx, padT + plotH);
      grad.addColorStop(0, barColors[i]);
      grad.addColorStop(1, barColors[i] + '44');
      ctx.fillStyle = grad;
      ctx.fillRect(bx, padT + plotH - h, barW * 0.45, h);

      // Compliance bar
      const h2 = (d.compliance / max) * plotH;
      ctx.fillStyle = barColors[i] + '88';
      ctx.fillRect(bx + barW * 0.5, padT + plotH - h2, barW * 0.45, h2);

      // Values
      ctx.fillStyle = this.colors.textBright;
      ctx.font = '8px JetBrains Mono';
      ctx.textAlign = 'center';
      ctx.fillText(d.accuracy + '%', bx + barW * 0.22, padT + plotH - h - 4);
      ctx.fillText(d.compliance + '%', bx + barW * 0.72, padT + plotH - h2 - 4);

      // Collision rate annotation
      ctx.fillStyle = this.colors.red;
      ctx.fillText('⚠ ' + d.collision + '%', bx + barW / 2, padT + plotH - h - 16);

      // Label
      ctx.fillStyle = this.colors.text;
      ctx.font = '7px Inter';
      ctx.textAlign = 'center';
      const lines = d.config.split(/[()]/);
      ctx.fillText(lines[0].trim(), bx + barW / 2, padT + plotH + 14);
      if (lines[1]) ctx.fillText('(' + lines[1] + ')', bx + barW / 2, padT + plotH + 26);
    });

    // Legend
    ctx.fillStyle = this.colors.blue;
    ctx.fillRect(padL + 5, padT + 5, 10, 8);
    ctx.fillStyle = this.colors.text;
    ctx.font = '9px Inter';
    ctx.textAlign = 'left';
    ctx.fillText('Accuracy', padL + 18, padT + 12);
    ctx.fillStyle = this.colors.blue + '88';
    ctx.fillRect(padL + 80, padT + 5, 10, 8);
    ctx.fillStyle = this.colors.text;
    ctx.fillText('Compliance', padL + 93, padT + 12);
  }

  // ── Statistical Significance Heatmap ────────────────
  drawStatistics(canvasId) {
    const s = this._setup(canvasId, 20, 20, 20, 20);
    if (!s) return;
    const { ctx, w, h } = s;
    const stats = PAPER_DATA.statistics;

    // ANOVA box
    const boxW = w - 40;
    ctx.fillStyle = 'rgba(0, 212, 255, 0.05)';
    ctx.fillRect(20, 20, boxW, 60);
    ctx.strokeStyle = 'rgba(0, 212, 255, 0.2)';
    ctx.strokeRect(20, 20, boxW, 60);

    ctx.fillStyle = this.colors.blue;
    ctx.font = 'bold 12px Inter';
    ctx.textAlign = 'left';
    ctx.fillText('ANOVA Analysis', 30, 42);

    ctx.fillStyle = this.colors.textBright;
    ctx.font = '11px JetBrains Mono';
    ctx.fillText(`F = ${stats.anova.fStatistic}    p < ${stats.anova.pValue}    η² = ${stats.anova.effectSize} (${stats.anova.effectLabel} Effect)`, 30, 65);

    // Tukey HSD results
    ctx.fillStyle = this.colors.blue;
    ctx.font = 'bold 11px Inter';
    ctx.fillText('Tukey HSD Pairwise Comparisons', 20, 105);

    stats.tukeyHSD.forEach((t, i) => {
      const y = 120 + i * 28;
      const isSignificant = t.significant;

      ctx.fillStyle = isSignificant ? 'rgba(0, 255, 136, 0.06)' : 'rgba(255, 170, 0, 0.06)';
      ctx.fillRect(20, y, boxW, 24);

      ctx.fillStyle = this.colors.textBright;
      ctx.font = '10px Inter';
      ctx.textAlign = 'left';
      ctx.fillText(t.pair, 30, y + 16);

      ctx.fillStyle = isSignificant ? this.colors.green : this.colors.amber;
      ctx.font = '10px JetBrains Mono';
      ctx.textAlign = 'right';
      ctx.fillText(`p = ${t.pValue}  ${isSignificant ? '✓ Significant' : '○ Not Significant'}`, 20 + boxW - 10, y + 16);
    });
  }

  // ── Render all charts ───────────────────────────────
  renderAll() {
    this.drawOverview('chart-overview');
    this.drawComplexity('chart-complexity');
    this.drawIntentionSharing('chart-intention');
    this.drawResponseTime('chart-response-time');
    this.drawCostPerformance('chart-cost');
    this.drawRagAblation('chart-rag-ablation');
    this.drawStatistics('chart-statistics');
  }
}
