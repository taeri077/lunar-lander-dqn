/**
 * LUNAR LANDER // MISSION CONTROL CONTROLLER
 * High-reliability 60FPS Canvas Renderer, WebSockets & REST Fallback
 */

// Global State
const state = {
  ws: null,
  connected: false,
  status: 'IDLE',
  mode: 'TRAINING',
  speedMultiplier: 1,
  
  telemetry: {
    x: 0, y: 1.4, vx: 0, vy: 0, angle: 0, avel: 0,
    leftLeg: 0, rightLeg: 0, action: 0, reward: 0, totalReward: 0,
    episode: 0, step: 0, epsilon: 1.0, loss: 0,
    mode: 'TRAINING'
  },
  
  episodes: [],
  rewards: [],
  movingAvgs: [],
  epsilons: [],
  losses: [],
  
  bestReward: -Infinity,
  successfulLandings: 0,
  
  trajectory: [],
  particles: []
};

// Charts reference
let rewardChart = null;
let epsilonChart = null;
let lossChart = null;

// Initialize on DOMContentLoaded
document.addEventListener('DOMContentLoaded', () => {
  initDOMReferences();
  initChartsSafe();
  initEventListeners();
  connectWebSocket();
  startPollingFallback();
  requestAnimationFrame(renderCanvasLoop);
});

let DOM = {};

function initDOMReferences() {
  DOM = {
    flightCanvas: document.getElementById('flightCanvas'),
    badgeConnection: document.getElementById('badge-connection'),
    stateText: document.getElementById('state-text'),
    headerEpsilon: document.getElementById('header-epsilon'),
    flightModeText: document.getElementById('flight-mode-text'),

    hudAlt: document.getElementById('hud-alt'),
    hudSpd: document.getElementById('hud-spd'),
    hudTilt: document.getElementById('hud-tilt'),
    hudAction: document.getElementById('hud-action'),

    valX: document.getElementById('val-x'),
    valY: document.getElementById('val-y'),
    valVx: document.getElementById('val-vx'),
    valVy: document.getElementById('val-vy'),
    valAngle: document.getElementById('val-angle'),
    valAvel: document.getElementById('val-avel'),

    barX: document.getElementById('bar-x'),
    barY: document.getElementById('bar-y'),
    barVx: document.getElementById('bar-vx'),
    barVy: document.getElementById('bar-vy'),
    barAngle: document.getElementById('bar-angle'),
    barAvel: document.getElementById('bar-avel'),

    thrusterLeft: document.getElementById('thruster-left'),
    thrusterMain: document.getElementById('thruster-main'),
    thrusterRight: document.getElementById('thruster-right'),

    gearLeft: document.getElementById('gear-left'),
    gearRight: document.getElementById('gear-right'),

    kpiEpisode: document.getElementById('kpi-episode'),
    kpiProgressBar: document.getElementById('kpi-progress-bar'),
    kpiCurrentReward: document.getElementById('kpi-current-reward'),
    kpiStep: document.getElementById('kpi-step'),
    kpiBestReward: document.getElementById('kpi-best-reward'),
    kpiAvgReward: document.getElementById('kpi-avg-reward'),
    kpiSuccessRate: document.getElementById('kpi-success-rate'),

    btnStart: document.getElementById('btn-start'),
    btnPause: document.getElementById('btn-pause'),
    btnEval: document.getElementById('btn-eval'),
    btnReset: document.getElementById('btn-reset'),
    speedButtons: document.querySelectorAll('.btn-speed'),

    logConsole: document.getElementById('logConsole'),
    tabButtons: document.querySelectorAll('.tab-btn'),
    tabPanels: document.querySelectorAll('.tab-panel')
  };
}

// Chart.js Safe Init
function initChartsSafe() {
  if (typeof Chart === 'undefined') {
    console.warn('Chart.js not loaded, skipping charts.');
    return;
  }

  try {
    Chart.defaults.color = '#94a3b8';
    Chart.defaults.font.family = "'JetBrains Mono', monospace";

    const chartConfigBase = {
      responsive: true,
      maintainAspectRatio: false,
      animation: { duration: 0 },
      plugins: {
        legend: { labels: { color: '#f1f5f9', font: { size: 11 } } }
      },
      scales: {
        x: { grid: { color: 'rgba(255, 255, 255, 0.05)' } },
        y: { grid: { color: 'rgba(255, 255, 255, 0.05)' } }
      }
    };

    rewardChart = new Chart(document.getElementById('rewardChart'), {
      type: 'line',
      data: {
        labels: [],
        datasets: [
          {
            label: 'Episode Reward',
            data: [],
            borderColor: 'rgba(0, 242, 255, 0.4)',
            backgroundColor: 'rgba(0, 242, 255, 0.1)',
            borderWidth: 1,
            pointRadius: 2
          },
          {
            label: '100-MA Reward (목표 200+)',
            data: [],
            borderColor: '#00ffaa',
            borderWidth: 2.5,
            pointRadius: 0
          }
        ]
      },
      options: {
        ...chartConfigBase,
        scales: {
          ...chartConfigBase.scales,
          y: { ...chartConfigBase.scales.y, suggestedMin: -300, suggestedMax: 280 }
        }
      }
    });

    epsilonChart = new Chart(document.getElementById('epsilonChart'), {
      type: 'line',
      data: {
        labels: [],
        datasets: [
          {
            label: 'Epsilon (100% -> 5%)',
            data: [],
            borderColor: '#ffb700',
            backgroundColor: 'rgba(255, 183, 0, 0.1)',
            borderWidth: 2,
            pointRadius: 0,
            fill: true
          }
        ]
      },
      options: {
        ...chartConfigBase,
        scales: {
          ...chartConfigBase.scales,
          y: { min: 0.0, max: 1.0, ticks: { callback: (v) => `${(v * 100).toFixed(0)}%` } }
        }
      }
    });

    lossChart = new Chart(document.getElementById('lossChart'), {
      type: 'line',
      data: {
        labels: [],
        datasets: [
          {
            label: 'DQN Loss',
            data: [],
            borderColor: '#a855f7',
            backgroundColor: 'rgba(168, 85, 247, 0.1)',
            borderWidth: 1.5,
            pointRadius: 0
          }
        ]
      },
      options: chartConfigBase
    });
  } catch (err) {
    console.error('Failed to init charts:', err);
  }
}

// WebSocket Setup
function connectWebSocket() {
  const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  const host = window.location.host || 'localhost:8000';
  const wsUrl = `${protocol}//${host}/ws`;

  try {
    state.ws = new WebSocket(wsUrl);

    state.ws.onopen = () => {
      state.connected = true;
      if (DOM.badgeConnection) {
        DOM.badgeConnection.innerHTML = '<span class="status-dot active"></span><span class="status-label">WS: CONNECTED</span>';
      }
      addLog('[SYSTEM] WebSocket 통신 채널 활성화됨.', 'system');
    };

    state.ws.onclose = () => {
      state.connected = false;
      if (DOM.badgeConnection) {
        DOM.badgeConnection.innerHTML = '<span class="status-dot"></span><span class="status-label">WS: RECONNECTING</span>';
      }
      setTimeout(connectWebSocket, 2000);
    };

    state.ws.onerror = (e) => {
      console.warn('WebSocket error, falling back to HTTP:', e);
    };

    state.ws.onmessage = (event) => {
      try {
        const msg = JSON.parse(event.data);
        handleServerMessage(msg);
      } catch (err) {
        console.error('Parse error:', err);
      }
    };
  } catch (err) {
    console.error('WebSocket connection failed:', err);
  }
}

// Dual Action Sender (WebSocket + HTTP API)
async function sendCommand(action, payload = {}) {
  // 1. Try WebSocket
  if (state.ws && state.ws.readyState === WebSocket.OPEN) {
    state.ws.send(JSON.stringify({ action, ...payload }));
  }

  // 2. HTTP Fallback
  try {
    if (action === 'start') await fetch('/api/start', { method: 'POST' });
    else if (action === 'pause') await fetch('/api/pause', { method: 'POST' });
    else if (action === 'resume') await fetch('/api/resume', { method: 'POST' });
    else if (action === 'reset') await fetch('/api/reset', { method: 'POST' });
    else if (action === 'eval_mode') await fetch('/api/eval', { method: 'POST' });
    else if (action === 'set_speed') await fetch(`/api/speed/${payload.speed}`, { method: 'POST' });
  } catch (e) {
    console.warn('HTTP fallback call error:', e);
  }
}

function handleServerMessage(msg) {
  switch (msg.type) {
    case 'STATE_SYNC':
      updateStateSync(msg);
      break;
    case 'STEP':
      handleStepTelemetry(msg);
      break;
    case 'EPISODE_END':
      handleEpisodeEnd(msg);
      break;
    case 'LOG':
      addLog(msg.message, msg.level || 'system');
      break;
  }
}

function updateStateSync(msg) {
  state.status = msg.status;
  if (DOM.stateText) DOM.stateText.textContent = `STATUS: ${msg.status}`;

  if (DOM.btnStart && DOM.btnPause) {
    if (msg.status === 'TRAINING') {
      DOM.btnStart.disabled = true;
      DOM.btnPause.disabled = false;
      DOM.btnPause.innerHTML = '<svg viewBox="0 0 24 24" width="16" height="16" fill="currentColor"><path d="M6 19h4V5H6v14zm8-14v14h4V5h-4z"/></svg> 일시정지 (Pause)';
    } else if (msg.status === 'PAUSED') {
      DOM.btnStart.disabled = true;
      DOM.btnPause.disabled = false;
      DOM.btnPause.innerHTML = '<svg viewBox="0 0 24 24" width="16" height="16" fill="currentColor"><path d="M8 5v14l11-7z"/></svg> 재개 (Resume)';
    } else {
      DOM.btnStart.disabled = false;
      DOM.btnPause.disabled = true;
    }
  }

  if (msg.mode && DOM.flightModeText) {
    DOM.flightModeText.textContent = msg.mode;
    DOM.flightModeText.className = msg.mode === 'EVAL' ? 'accent-gold' : 'accent-mode';
  }
}

function handleStepTelemetry(data) {
  state.telemetry = { ...state.telemetry, ...data };

  state.trajectory.push({ x: data.x, y: data.y });
  if (state.trajectory.length > 200) state.trajectory.shift();

  spawnParticles(data);
  updateHUD(data);
}

function handleEpisodeEnd(data) {
  state.trajectory = [];

  const ep = data.episode;
  const rew = data.reward;
  const avg = data.avg_reward;
  const eps = data.epsilon;
  const loss = data.loss || 0;
  const isLanded = data.landed || false;

  state.episodes.push(ep);
  state.rewards.push(rew);
  state.movingAvgs.push(avg);
  state.epsilons.push(eps);
  state.losses.push(loss);

  if (rew > state.bestReward) {
    state.bestReward = rew;
    if (DOM.kpiBestReward) DOM.kpiBestReward.textContent = rew.toFixed(1);
  }

  if (isLanded) {
    state.successfulLandings++;
  }

  const successRate = ((state.successfulLandings / ep) * 100).toFixed(1);
  if (DOM.kpiSuccessRate) DOM.kpiSuccessRate.textContent = `${successRate}%`;
  if (DOM.kpiAvgReward) DOM.kpiAvgReward.textContent = avg.toFixed(1);

  if (DOM.kpiProgressBar) {
    const progressPercent = Math.min(100, (ep / 1000) * 100);
    DOM.kpiProgressBar.style.width = `${progressPercent}%`;
  }
  if (DOM.kpiEpisode) DOM.kpiEpisode.textContent = ep;

  updateCharts();

  const landedTag = isLanded ? '🚀 [착륙 성공! PERFECT LANDING]' : (rew > 100 ? '✨ [안정적 착지 접근]' : '💥 [지면 충돌/추락]');
  const logType = isLanded ? 'success' : (rew > 100 ? 'eval' : 'system');
  addLog(`[EP ${ep}/1000] 보상: ${rew.toFixed(1)} | 100-MA: ${avg.toFixed(1)} | ε: ${(eps * 100).toFixed(1)}% | ${landedTag}`, logType);
}

function updateHUD(t) {
  if (!DOM.hudAlt) return;

  DOM.hudAlt.textContent = `${(t.y * 100).toFixed(1)} m`;
  const speed = Math.sqrt(t.vx * t.vx + t.vy * t.vy) * 50;
  DOM.hudSpd.textContent = `${speed.toFixed(1)} m/s`;
  DOM.hudTilt.textContent = `${(t.angle * (180 / Math.PI)).toFixed(1)}°`;

  const actions = ['IDLE (관성 비행)', 'LEFT RCS (좌측 분사)', 'MAIN THRUST (주엔진 분사)', 'RIGHT RCS (우측 분사)'];
  DOM.hudAction.textContent = actions[t.action] || 'IDLE';

  if (DOM.headerEpsilon) DOM.headerEpsilon.textContent = `${(t.epsilon * 100).toFixed(1)}%`;

  if (DOM.valX) DOM.valX.textContent = t.x.toFixed(3);
  if (DOM.valY) DOM.valY.textContent = t.y.toFixed(3);
  if (DOM.valVx) DOM.valVx.textContent = t.vx.toFixed(3);
  if (DOM.valVy) DOM.valVy.textContent = t.vy.toFixed(3);
  if (DOM.valAngle) DOM.valAngle.textContent = `${(t.angle * (180 / Math.PI)).toFixed(2)}°`;
  if (DOM.valAvel) DOM.valAvel.textContent = t.avel.toFixed(3);

  if (DOM.barX) DOM.barX.style.width = `${Math.min(100, Math.max(0, (t.x + 1) * 50))}%`;
  if (DOM.barY) DOM.barY.style.width = `${Math.min(100, Math.max(0, (t.y / 1.5) * 100))}%`;
  if (DOM.barVx) DOM.barVx.style.width = `${Math.min(100, Math.max(0, (t.vx + 1) * 50))}%`;
  if (DOM.barVy) DOM.barVy.style.width = `${Math.min(100, Math.max(0, (t.vy + 1.5) * (100 / 3))}%`;
  if (DOM.barAngle) DOM.barAngle.style.width = `${Math.min(100, Math.max(0, (t.angle + 0.5) * 100))}%`;
  if (DOM.barAvel) DOM.barAvel.style.width = `${Math.min(100, Math.max(0, (t.avel + 1) * 50))}%`;

  if (DOM.thrusterLeft) DOM.thrusterLeft.className = t.action === 1 ? 'thruster-box active' : 'thruster-box';
  if (DOM.thrusterMain) DOM.thrusterMain.className = t.action === 2 ? 'thruster-box main active' : 'thruster-box main';
  if (DOM.thrusterRight) DOM.thrusterRight.className = t.action === 3 ? 'thruster-box active' : 'thruster-box';

  if (DOM.gearLeft) DOM.gearLeft.className = t.leftLeg > 0.5 ? 'gear-box contact' : 'gear-box';
  if (DOM.gearRight) DOM.gearRight.className = t.rightLeg > 0.5 ? 'gear-box contact' : 'gear-box';

  if (DOM.kpiCurrentReward) DOM.kpiCurrentReward.textContent = t.totalReward ? t.totalReward.toFixed(1) : '0.0';
  if (DOM.kpiStep) DOM.kpiStep.textContent = t.step;
}

function updateCharts() {
  const maxPoints = 200;
  const startIdx = Math.max(0, state.episodes.length - maxPoints);

  const epsSlice = state.episodes.slice(startIdx);
  const rewSlice = state.rewards.slice(startIdx);
  const maSlice = state.movingAvgs.slice(startIdx);
  const epsilonSlice = state.epsilons.slice(startIdx);
  const lossSlice = state.losses.slice(startIdx);

  if (rewardChart) {
    rewardChart.data.labels = epsSlice;
    rewardChart.data.datasets[0].data = rewSlice;
    rewardChart.data.datasets[1].data = maSlice;
    rewardChart.update('none');
  }

  if (epsilonChart) {
    epsilonChart.data.labels = epsSlice;
    epsilonChart.data.datasets[0].data = epsilonSlice;
    epsilonChart.update('none');
  }

  if (lossChart) {
    lossChart.data.labels = epsSlice;
    lossChart.data.datasets[0].data = lossSlice;
    lossChart.update('none');
  }
}

function addLog(msg, type = 'system') {
  if (!DOM.logConsole) return;
  const entry = document.createElement('div');
  entry.className = `log-entry ${type}`;
  const timestamp = new Date().toLocaleTimeString('ko-KR', { hour12: false });
  entry.textContent = `[${timestamp}] ${msg}`;
  DOM.logConsole.appendChild(entry);
  DOM.logConsole.scrollTop = DOM.logConsole.scrollHeight;
}

// Particles
function spawnParticles(t) {
  const canvas = DOM.flightCanvas;
  if (!canvas) return;

  const w = canvas.width;
  const h = canvas.height;
  const screenX = (t.x + 1.0) * (w / 2.0);
  const screenY = h - 60 - (t.y * (h * 0.55));

  if (t.action === 2) {
    for (let i = 0; i < 4; i++) {
      const spread = (Math.random() - 0.5) * 6;
      state.particles.push({
        x: screenX + Math.sin(t.angle) * 16 + spread,
        y: screenY + Math.cos(t.angle) * 16,
        vx: Math.sin(t.angle) * (6 + Math.random() * 8) + (Math.random() - 0.5) * 3,
        vy: Math.cos(t.angle) * (6 + Math.random() * 8) + (Math.random() - 0.5) * 3,
        life: 1.0,
        decay: 0.06,
        color: Math.random() > 0.3 ? '#ff3b5c' : '#ffb700',
        size: 3 + Math.random() * 3
      });
    }
  } else if (t.action === 1) {
    for (let i = 0; i < 2; i++) {
      state.particles.push({
        x: screenX - Math.cos(t.angle) * 12,
        y: screenY - Math.sin(t.angle) * 12,
        vx: -Math.cos(t.angle) * (4 + Math.random() * 4),
        vy: -Math.sin(t.angle) * (4 + Math.random() * 4),
        life: 1.0,
        decay: 0.08,
        color: '#00f2ff',
        size: 2.5
      });
    }
  } else if (t.action === 3) {
    for (let i = 0; i < 2; i++) {
      state.particles.push({
        x: screenX + Math.cos(t.angle) * 12,
        y: screenY + Math.sin(t.angle) * 12,
        vx: Math.cos(t.angle) * (4 + Math.random() * 4),
        vy: Math.sin(t.angle) * (4 + Math.random() * 4),
        life: 1.0,
        decay: 0.08,
        color: '#00f2ff',
        size: 2.5
      });
    }
  }
}

// 60FPS Canvas Render Loop
function renderCanvasLoop() {
  const canvas = DOM.flightCanvas;
  if (!canvas) {
    requestAnimationFrame(renderCanvasLoop);
    return;
  }
  const ctx = canvas.getContext('2d');
  const w = canvas.width;
  const h = canvas.height;

  ctx.clearRect(0, 0, w, h);

  // Background
  ctx.fillStyle = '#030712';
  ctx.fillRect(0, 0, w, h);

  // Radar Grid
  ctx.strokeStyle = 'rgba(0, 242, 255, 0.05)';
  ctx.lineWidth = 1;
  for (let x = 0; x < w; x += 50) {
    ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke();
  }
  for (let y = 0; y < h; y += 50) {
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
  }

  // Lunar Surface
  const groundY = h - 60;
  ctx.fillStyle = '#0b1329';
  ctx.beginPath();
  ctx.moveTo(0, groundY + 15);
  ctx.lineTo(w * 0.2, groundY - 15);
  ctx.lineTo(w * 0.35, groundY);
  ctx.lineTo(w * 0.42, groundY);
  ctx.lineTo(w * 0.58, groundY);
  ctx.lineTo(w * 0.65, groundY);
  ctx.lineTo(w * 0.8, groundY - 25);
  ctx.lineTo(w, groundY + 10);
  ctx.lineTo(w, h);
  ctx.lineTo(0, h);
  ctx.closePath();
  ctx.fill();

  ctx.strokeStyle = '#1e293b';
  ctx.lineWidth = 2;
  ctx.stroke();

  // Landing Pad
  const lzLeft = w * 0.42;
  const lzRight = w * 0.58;
  ctx.fillStyle = 'rgba(0, 242, 255, 0.15)';
  ctx.fillRect(lzLeft, groundY - 4, lzRight - lzLeft, 8);

  ctx.strokeStyle = '#00f2ff';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(lzLeft, groundY);
  ctx.lineTo(lzRight, groundY);
  ctx.stroke();

  drawFlag(ctx, lzLeft, groundY, '#ffb700');
  drawFlag(ctx, lzRight, groundY, '#ffb700');

  // Trajectory
  if (state.trajectory.length > 1) {
    ctx.strokeStyle = 'rgba(0, 242, 255, 0.35)';
    ctx.lineWidth = 1.5;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    state.trajectory.forEach((pt, i) => {
      const tx = (pt.x + 1.0) * (w / 2.0);
      const ty = groundY - (pt.y * (h * 0.55));
      if (i === 0) ctx.moveTo(tx, ty);
      else ctx.lineTo(tx, ty);
    });
    ctx.stroke();
    ctx.setLineDash([]);
  }

  // Particles
  for (let i = state.particles.length - 1; i >= 0; i--) {
    const p = state.particles[i];
    p.x += p.vx;
    p.y += p.vy;
    p.life -= p.decay;

    if (p.life <= 0) {
      state.particles.splice(i, 1);
      continue;
    }

    ctx.fillStyle = p.color;
    ctx.globalAlpha = Math.max(0, p.life);
    ctx.beginPath();
    ctx.arc(p.x, p.y, p.size * p.life, 0, Math.PI * 2);
    ctx.fill();
    ctx.globalAlpha = 1.0;
  }

  // Ship
  const t = state.telemetry;
  const shipX = (t.x + 1.0) * (w / 2.0);
  const shipY = groundY - (t.y * (h * 0.55));
  drawLander(ctx, shipX, shipY, t.angle, t.leftLeg, t.rightLeg, t.action);

  requestAnimationFrame(renderCanvasLoop);
}

function drawFlag(ctx, x, y, color) {
  ctx.strokeStyle = '#94a3b8';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(x, y);
  ctx.lineTo(x, y - 22);
  ctx.stroke();

  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.moveTo(x, y - 22);
  ctx.lineTo(x + 12, y - 16);
  ctx.lineTo(x, y - 10);
  ctx.closePath();
  ctx.fill();
}

function drawLander(ctx, x, y, angle, leftLeg, rightLeg, action) {
  ctx.save();
  ctx.translate(x, y);
  ctx.rotate(-angle);

  ctx.fillStyle = '#1e293b';
  ctx.strokeStyle = '#00f2ff';
  ctx.lineWidth = 1.8;

  ctx.beginPath();
  ctx.moveTo(-14, -10);
  ctx.lineTo(14, -10);
  ctx.lineTo(18, 4);
  ctx.lineTo(12, 14);
  ctx.lineTo(-12, 14);
  ctx.lineTo(-18, 4);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = 'rgba(0, 242, 255, 0.6)';
  ctx.beginPath();
  ctx.arc(0, -2, 7, 0, Math.PI, true);
  ctx.closePath();
  ctx.fill();

  ctx.strokeStyle = '#94a3b8';
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(0, -10);
  ctx.lineTo(0, -20);
  ctx.stroke();
  ctx.fillStyle = '#ff3b5c';
  ctx.beginPath();
  ctx.arc(0, -20, 2.5, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = '#475569';
  ctx.beginPath();
  ctx.moveTo(-6, 14);
  ctx.lineTo(6, 14);
  ctx.lineTo(8, 20);
  ctx.lineTo(-8, 20);
  ctx.closePath();
  ctx.fill();

  ctx.strokeStyle = leftLeg > 0.5 ? '#00ffaa' : '#cbd5e1';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(-12, 10);
  ctx.lineTo(-22, 24);
  ctx.lineTo(-27, 24);
  ctx.stroke();

  ctx.strokeStyle = rightLeg > 0.5 ? '#00ffaa' : '#cbd5e1';
  ctx.beginPath();
  ctx.moveTo(12, 10);
  ctx.lineTo(22, 24);
  ctx.lineTo(27, 24);
  ctx.stroke();

  ctx.fillStyle = '#64748b';
  ctx.fillRect(-19, 0, 3, 6);
  ctx.fillRect(16, 0, 3, 6);

  ctx.restore();
}

function initEventListeners() {
  if (DOM.btnStart) {
    DOM.btnStart.addEventListener('click', () => {
      sendCommand('start');
      addLog('[COMMAND] 학습 시작 명령 전달', 'system');
    });
  }

  if (DOM.btnPause) {
    DOM.btnPause.addEventListener('click', () => {
      if (state.status === 'TRAINING') {
        sendCommand('pause');
        addLog('[COMMAND] 학습 일시정지 명령 전달', 'system');
      } else if (state.status === 'PAUSED') {
        sendCommand('resume');
        addLog('[COMMAND] 학습 재개 명령 전달', 'system');
      }
    });
  }

  if (DOM.btnEval) {
    DOM.btnEval.addEventListener('click', () => {
      sendCommand('eval_mode');
      addLog('[COMMAND] 간지 착륙 평가(Eval) 모드 실행 (ε=0.0)', 'eval');
    });
  }

  if (DOM.btnReset) {
    DOM.btnReset.addEventListener('click', () => {
      if (confirm('학습 상태 및 차트를 초기화하시겠습니까?')) {
        sendCommand('reset');
        state.episodes = [];
        state.rewards = [];
        state.movingAvgs = [];
        state.epsilons = [];
        state.losses = [];
        state.bestReward = -Infinity;
        state.successfulLandings = 0;
        if (DOM.kpiBestReward) DOM.kpiBestReward.textContent = '-∞';
        if (DOM.kpiSuccessRate) DOM.kpiSuccessRate.textContent = '0.0%';
        if (DOM.kpiProgressBar) DOM.kpiProgressBar.style.width = '0%';
        if (DOM.kpiEpisode) DOM.kpiEpisode.textContent = '0';
        updateCharts();
        addLog('[COMMAND] 시뮬레이터 초기화 완료', 'system');
      }
    });
  }

  DOM.speedButtons.forEach(btn => {
    btn.addEventListener('click', () => {
      DOM.speedButtons.forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      const speed = parseInt(btn.dataset.speed, 10);
      state.speedMultiplier = speed;
      sendCommand('set_speed', { speed });
      addLog(`[COMMAND] 배속 설정: ${speed}x`, 'system');
    });
  });

  DOM.tabButtons.forEach(btn => {
    btn.addEventListener('click', () => {
      DOM.tabButtons.forEach(b => b.classList.remove('active'));
      DOM.tabPanels.forEach(p => p.classList.remove('active'));

      btn.classList.add('active');
      const target = document.getElementById(btn.dataset.tab);
      if (target) target.classList.add('active');
    });
  });
}

// Polling fallback to keep UI updated even if WebSocket is disconnected
function startPollingFallback() {
  setInterval(async () => {
    if (!state.connected) {
      try {
        const res = await fetch('/api/state');
        if (res.ok) {
          const data = await res.json();
          if (data.status && data.status !== state.status) {
            updateStateSync(data);
          }
          if (data.latestTelemetry && data.latestTelemetry.x !== undefined) {
            handleStepTelemetry(data.latestTelemetry);
          }
        }
      } catch (e) {}
    }
  }, 500);
}
