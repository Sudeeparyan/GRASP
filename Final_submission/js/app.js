// ============================================================
// GRASP Demo — Main Application Controller
// Orchestrates navigation, simulation, RAG demo, A2A display,
// MCP panel, pipeline animation, and all interactive elements.
// ============================================================

document.addEventListener('DOMContentLoaded', () => {
  // ── Instances ─────────────────────────────────────
  const sim = new TrafficSimulation('simCanvas');
  const charts = new ChartRenderer();

  // ── Navigation ────────────────────────────────────
  const navLinks = document.querySelectorAll('#main-nav .nav-links a');
  const sections = document.querySelectorAll('section[id]');

  function updateActiveNav() {
    let current = '';
    sections.forEach(s => {
      const top = s.offsetTop - 100;
      if (window.scrollY >= top) current = s.id;
    });
    navLinks.forEach(a => {
      a.classList.toggle('active', a.getAttribute('href') === '#' + current);
    });
  }
  window.addEventListener('scroll', updateActiveNav);
  updateActiveNav();

  // ── Animate stats on scroll ───────────────────────
  const heroStats = document.querySelectorAll('.hero-stat .value');
  let statsAnimated = false;

  function animateValue(el, target, suffix = '', duration = 1500, decimals = null) {
    // Auto-detect decimal places from the target value
    const decStr = target.toString().split('.');
    const dp = decimals !== null ? decimals : (decStr[1] ? decStr[1].length : 0);
    const start = 0;
    const startTime = performance.now();
    function update(now) {
      const elapsed = now - startTime;
      const progress = Math.min(elapsed / duration, 1);
      const eased = 1 - Math.pow(1 - progress, 3);
      const current = start + (target - start) * eased;
      el.textContent = (dp > 0 ? current.toFixed(dp) : Math.round(current)) + suffix;
      if (progress < 1) requestAnimationFrame(update);
    }
    requestAnimationFrame(update);
  }

  const observer = new IntersectionObserver(entries => {
    entries.forEach(e => {
      if (e.isIntersecting && !statsAnimated) {
        statsAnimated = true;
        animateValue(heroStats[0], 91, '%');
        animateValue(heroStats[1], 0.945, '');
        animateValue(heroStats[2], 98.2, '%');
        animateValue(heroStats[3], 9, '');
      }
    });
  }, { threshold: 0.5 });

  const heroSection = document.getElementById('hero');
  if (heroSection) observer.observe(heroSection);

  // ── Pipeline Animation ────────────────────────────
  const pipelineSteps = document.querySelectorAll('.pipeline-step');
  let pipelineInterval = null;
  let currentPipelineStep = -1;

  function animatePipeline() {
    currentPipelineStep = (currentPipelineStep + 1) % 7;
    pipelineSteps.forEach((step, i) => {
      step.classList.toggle('active', i === currentPipelineStep);
    });
  }

  // Start pipeline animation when architecture section is visible
  const archObserver = new IntersectionObserver(entries => {
    entries.forEach(e => {
      if (e.isIntersecting) {
        if (!pipelineInterval) pipelineInterval = setInterval(animatePipeline, 1200);
      } else {
        if (pipelineInterval) { clearInterval(pipelineInterval); pipelineInterval = null; }
      }
    });
  }, { threshold: 0.3 });

  const archSection = document.getElementById('architecture');
  if (archSection) archObserver.observe(archSection);

  // ── Scenario Buttons ──────────────────────────────
  const scenarioBtns = document.querySelectorAll('.scenario-btn');
  let selectedScenarioId = 1; // Track selected scenario

  scenarioBtns.forEach(btn => {
    btn.addEventListener('click', () => {
      scenarioBtns.forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      selectedScenarioId = parseInt(btn.dataset.scenario);
      // Don't auto-start anymore; wait for Run Simulation button
    });
  });

  // ── Run Simulation Button ──────────────────────────
  const runSimBtn = document.getElementById('run-simulation-btn');
  if (runSimBtn) {
    runSimBtn.addEventListener('click', () => {
      sim.loadScenario(selectedScenarioId);
      sim.start();
      updateIntentionPanel(selectedScenarioId);
    });
  }

  // Select first scenario by default (but don't start)
  if (scenarioBtns.length > 0) {
    scenarioBtns[0].classList.add('active');
    selectedScenarioId = 1;
  }

  // ── Toggle Switches ──────────────────────────────
  document.querySelectorAll('.toggle-switch').forEach(toggle => {
    toggle.addEventListener('click', () => {
      toggle.classList.toggle('on');
      const key = toggle.dataset.key;
      if (key === 'rag') sim.ragEnabled = toggle.classList.contains('on');
      if (key === 'a2a') {
        sim.a2aEnabled = toggle.classList.contains('on');
        // Reload scenario with new A2A state (safe vs unsafe paths)
        if (sim.scenario) {
          const intentionPanel = document.getElementById('intention-panel');
          if (intentionPanel) intentionPanel.innerHTML = '';
          sim.loadScenario(sim.scenario);
          sim.start();
        }
      }
      if (key === 'mcp') sim.mcpEnabled = toggle.classList.contains('on');
    });
  });

  // ── Live Metrics Update (elements removed from UI) ───────────────────────
  // Metrics are still calculated but no longer displayed
  sim.onMetricsUpdate = (metrics) => {
    // Metrics callback is kept for future use or analytics
    // Previously displayed: Response Time, Accuracy, Collision Rate, Compliance
  };

  // ── Pipeline step callback ────────────────────────
  sim.onPipelineStep = (step) => {
    pipelineSteps.forEach((s, i) => s.classList.toggle('active', i === step));
  };

  // ── Intention Messages Display ────────────────────
  const intentionPanel = document.getElementById('intention-panel');

  function updateIntentionPanel(scenarioId) {
    if (!intentionPanel) return;
    intentionPanel.innerHTML = '';
    // Add messages after a delay for visual effect
    setTimeout(() => addIntentionMessage(PAPER_DATA.a2aMessages[0]), 800);
    setTimeout(() => addIntentionMessage(PAPER_DATA.a2aMessages[1]), 2000);
  }

  function addIntentionMessage(msg) {
    if (!intentionPanel || !msg) return;
    const div = document.createElement('div');
    div.className = 'intention-msg';
    div.innerHTML = `
      <div class="msg-header">
        <span>${msg.from} → ${msg.to}</span>
        <span class="msg-confidence">Confidence: ${(msg.message.confidence * 100).toFixed(0)}%</span>
      </div>
      <div class="msg-action">${msg.message.action}</div>
      <div class="msg-reasoning">${msg.message.reasoning}</div>
      <div class="cot-steps">
        ${msg.message.chainOfThought.map(s => `<div>${s}</div>`).join('')}
      </div>
    `;
    intentionPanel.appendChild(div);
    intentionPanel.scrollTop = intentionPanel.scrollHeight;
  }

  sim.onIntentionMessage = addIntentionMessage;

  // ── RAG Demo ──────────────────────────────────────
  const ragQueryBtn = document.getElementById('rag-query-btn');
  const ragResultsEl = document.getElementById('rag-results');
  const ragQueryInput = document.getElementById('rag-query-input');

  // Predefined queries for demo reliability
  const predefinedQueries = [
    "Vehicle approaching intersection from right side",
    "Pedestrian detected at crosswalk ahead",
    "Emergency vehicle with sirens approaching",
    "Vehicle attempting aggressive lane change",
    "Highway merge with traffic in target lane"
  ];

  let queryIndex = 0;

  if (ragQueryBtn) {
    ragQueryBtn.addEventListener('click', () => {
      performRAGQuery();
    });
  }

  // Also trigger on predefined query buttons
  document.querySelectorAll('.rag-preset-btn').forEach((btn, i) => {
    btn.addEventListener('click', () => {
      if (ragQueryInput) ragQueryInput.value = predefinedQueries[i] || predefinedQueries[0];
      performRAGQuery();
    });
  });

  function performRAGQuery() {
    if (!ragResultsEl) return;
    ragResultsEl.innerHTML = '<div style="text-align:center; padding:20px; color:#00d4ff;">Retrieving knowledge...</div>';

    // Simulate retrieval pipeline
    setTimeout(() => {
      ragResultsEl.innerHTML = '<div style="text-align:center; padding:20px; color:#00d4ff;">🔍 Hybrid Search: Dense + Sparse...</div>';
    }, 300);
    setTimeout(() => {
      ragResultsEl.innerHTML = '<div style="text-align:center; padding:20px; color:#00d4ff;">📊 Cross-Encoder Re-ranking...</div>';
    }, 700);
    setTimeout(() => {
      renderRAGResults();
    }, 1200);
  }

  function renderRAGResults() {
    if (!ragResultsEl) return;
    // Get relevant knowledge items (cycle through different sets)
    const query = ragQueryInput ? ragQueryInput.value.toLowerCase() : '';
    let results;

    if (query.includes('intersection') || query.includes('right')) {
      results = [PAPER_DATA.trafficKnowledge[0], PAPER_DATA.trafficKnowledge[7], PAPER_DATA.trafficKnowledge[8]];
    } else if (query.includes('pedestrian') || query.includes('crosswalk')) {
      results = [PAPER_DATA.trafficKnowledge[1], PAPER_DATA.trafficKnowledge[6], PAPER_DATA.trafficKnowledge[4]];
    } else if (query.includes('emergency') || query.includes('siren')) {
      results = [PAPER_DATA.trafficKnowledge[2], PAPER_DATA.trafficKnowledge[0], PAPER_DATA.trafficKnowledge[6]];
    } else if (query.includes('aggressive') || query.includes('lane change')) {
      results = [PAPER_DATA.trafficKnowledge[9], PAPER_DATA.trafficKnowledge[5], PAPER_DATA.trafficKnowledge[6]];
    } else if (query.includes('merge') || query.includes('highway')) {
      results = [PAPER_DATA.trafficKnowledge[3], PAPER_DATA.trafficKnowledge[5], PAPER_DATA.trafficKnowledge[6]];
    } else {
      results = [PAPER_DATA.trafficKnowledge[0], PAPER_DATA.trafficKnowledge[1], PAPER_DATA.trafficKnowledge[2]];
    }

    ragResultsEl.innerHTML = results.map((r, i) => `
      <div class="rag-result-item animate-in" style="animation-delay: ${i * 0.15}s">
        <div class="result-header">
          <span class="result-title">${r.title}</span>
          <span class="result-score">δ = ${r.similarity.toFixed(2)}</span>
        </div>
        <div class="result-content">${r.content}</div>
        <div class="result-source">Source: ${r.source}</div>
        <div class="similarity-bar"><div class="fill" style="width: ${r.similarity * 100}%"></div></div>
      </div>
    `).join('');
  }

  // ── Results Tab Navigation ────────────────────────
  document.querySelectorAll('.tab-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      const target = btn.dataset.tab;
      const parent = btn.closest('section') || document.body;
      parent.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      parent.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
      btn.classList.add('active');
      const panel = document.getElementById(target);
      if (panel) panel.classList.add('active');

      // Re-render charts when panel becomes visible
      setTimeout(() => charts.renderAll(), 100);
    });
  });

  // ── Render Charts ─────────────────────────────────
  // Use IntersectionObserver to render charts when visible
  let chartsRendered = false;
  const resultsObserver = new IntersectionObserver(entries => {
    entries.forEach(e => {
      if (e.isIntersecting && !chartsRendered) {
        chartsRendered = true;
        setTimeout(() => charts.renderAll(), 200);
      }
    });
  }, { threshold: 0.1 });

  const resultsSection = document.getElementById('results');
  if (resultsSection) resultsObserver.observe(resultsSection);

  // Also render on resize
  let resizeTimer;
  window.addEventListener('resize', () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => {
      if (chartsRendered) charts.renderAll();
    }, 250);
  });

  // ── MCP Resource Animation ────────────────────────
  const mcpItems = document.querySelectorAll('.mcp-item');
  let mcpIndex = 0;
  setInterval(() => {
    mcpItems.forEach((item, i) => {
      item.style.borderColor = i === mcpIndex ? 'rgba(0,212,255,0.4)' : 'rgba(255,255,255,0.06)';
      item.style.background = i === mcpIndex ? 'rgba(0,212,255,0.05)' : '';
    });
    mcpIndex = (mcpIndex + 1) % mcpItems.length;
  }, 2000);

  // ── Scroll animations ────────────────────────────
  const animateOnScroll = new IntersectionObserver(entries => {
    entries.forEach(e => {
      if (e.isIntersecting) {
        e.target.classList.add('animate-in');
      }
    });
  }, { threshold: 0.1 });

  document.querySelectorAll('.glass-card, .arch-layer, .stat-card').forEach(el => {
    animateOnScroll.observe(el);
  });

  // ── Populate Performance Table ────────────────────
  const perfTableBody = document.getElementById('perf-table-body');
  if (perfTableBody) {
    PAPER_DATA.models.forEach((m, i) => {
      const isTop = i === 0;
      const row = document.createElement('tr');
      row.className = isTop ? 'highlight-row' : '';
      row.innerHTML = `
        <td>
          <span class="status-dot ${m.tier === 'premium' ? 'green' : m.tier === 'mid' ? 'blue' : 'amber'}"></span>
          ${m.name}
        </td>
        <td class="mono-cell">${m.rt} ± ${m.rtCI}</td>
        <td class="mono-cell">${m.acc} ± ${m.accCI}%</td>
        <td class="mono-cell">${m.car} ± ${m.carCI}%</td>
        <td class="mono-cell" style="font-weight:700; color: ${isTop ? '#00ff88' : '#e8ecf4'}">${m.ws.toFixed(3)} ± ${m.wsCI.toFixed(3)}</td>
      `;
      perfTableBody.appendChild(row);
    });
  }

  // ── Populate Ablation Table ───────────────────────
  const ablTableBody = document.getElementById('abl-table-body');
  if (ablTableBody) {
    PAPER_DATA.ragAblation.forEach((r, i) => {
      const isLast = i === PAPER_DATA.ragAblation.length - 1;
      const row = document.createElement('tr');
      row.className = isLast ? 'highlight-row' : '';
      row.innerHTML = `
        <td>${r.config}</td>
        <td class="mono-cell">${r.accuracy}%</td>
        <td class="mono-cell">${r.compliance}%</td>
        <td class="mono-cell" style="color: ${r.collision <= 1 ? '#00ff88' : r.collision <= 3 ? '#ffaa00' : '#ff4757'}">${r.collision}%</td>
        <td class="mono-cell">${r.latency}ms</td>
        <td class="mono-cell" style="font-weight:700">${r.ws.toFixed(3)}</td>
      `;
      ablTableBody.appendChild(row);
    });
  }

  // ── Force initial chart render if already visible ─
  setTimeout(() => {
    if (!chartsRendered) {
      charts.renderAll();
      chartsRendered = true;
    }
  }, 2000);

  console.log('%c GRASP Demo Loaded Successfully ✓ ', 'background: #00d4ff; color: #060a18; font-weight: bold; padding: 4px 12px; border-radius: 4px;');
});
