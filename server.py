# -*- coding: utf-8 -*-
"""
Lunar Lander DQN Mission Control Server
High-Reliability Single Server with SSE (Server-Sent Events), WebSocket, and REST API
Runs on Port 8080 & 8000 to completely bypass browser caching issues.
"""

import asyncio
import json
import math
import os
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Set

import gymnasium as gym
import numpy as np
import uvicorn
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse

from dqn_agent import DQNAgent

BASE_DIR = Path(__file__).resolve().parent
CHECKPOINT_DIR = BASE_DIR / "checkpoints"
CHECKPOINT_DIR.mkdir(exist_ok=True)

def safe_float(val, default=0.0):
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return default
        return round(f, 4)
    except Exception:
        return default


class MissionController:
    def __init__(self):
        self.active_websockets: Set[WebSocket] = set()
        self.sse_queues: Set[asyncio.Queue] = set()
        
        # RL Environment
        self.env = gym.make("LunarLander-v3")
        self.state_size = self.env.observation_space.shape[0]
        self.action_size = self.env.action_space.n
        
        self.total_episodes = 1000
        self.agent = DQNAgent(
            state_size=self.state_size,
            action_size=self.action_size,
            lr=5e-4,
            gamma=0.99,
            tau=1e-3,
            batch_size=64,
            memory_size=100000,
            eps_start=1.0,
            eps_end=0.05,
            total_episodes=self.total_episodes
        )
        
        self.status = "TRAINING"
        self.mode = "TRAINING"
        self.speed_multiplier = 1
        self.current_episode = 0
        self.best_reward = -9999.0
        self.reward_history = []
        self.recent_100_rewards = deque(maxlen=100)
        self.latest_telemetry = {
            "x": 0.0, "y": 1.4, "vx": 0.0, "vy": 0.0, "angle": 0.0, "avel": 0.0,
            "leftLeg": 0.0, "rightLeg": 0.0, "action": 0, "step": 0, "reward": 0.0,
            "totalReward": 0.0, "epsilon": 1.0, "loss": 0.0
        }
        
        self._pause_event = asyncio.Event()
        self._pause_event.set()
        self._stop_event = asyncio.Event()
        self.training_task = None

    def start_background_loop(self):
        if self.training_task is None or self.training_task.done():
            self.status = "TRAINING"
            self._pause_event.set()
            self._stop_event.clear()
            self.training_task = asyncio.create_task(self.training_loop())

    async def broadcast(self, message: dict):
        payload = json.dumps(message)
        
        dead_queues = set()
        for q in list(self.sse_queues):
            try:
                if q.qsize() < 50:
                    q.put_nowait(payload)
            except Exception:
                dead_queues.add(q)
        for q in dead_queues:
            self.sse_queues.discard(q)

        dead_sockets = set()
        for ws in list(self.active_websockets):
            try:
                await ws.send_text(payload)
            except Exception:
                dead_sockets.add(ws)
        for ws in dead_sockets:
            self.active_websockets.discard(ws)

    def pause(self):
        self.status = "PAUSED"
        self._pause_event.clear()

    def resume(self):
        self.status = "TRAINING"
        self._pause_event.set()

    def reset(self):
        self.status = "IDLE"
        self._stop_event.set()
        self._pause_event.set()
        self.current_episode = 0
        self.best_reward = -9999.0
        self.reward_history.clear()
        self.recent_100_rewards.clear()
        self.agent = DQNAgent(
            state_size=self.state_size,
            action_size=self.action_size,
            lr=5e-4,
            gamma=0.99,
            tau=1e-3,
            batch_size=64,
            memory_size=100000,
            eps_start=1.0,
            eps_end=0.05,
            total_episodes=self.total_episodes
        )

    def set_speed(self, speed: int):
        self.speed_multiplier = max(1, speed)

    async def run_evaluation(self):
        prev_status = self.status
        self.status = "EVALUATING"
        self.mode = "EVAL"
        await self.broadcast({"type": "STATE_SYNC", "status": self.status, "mode": self.mode})

        try:
            state, info = self.env.reset()
            total_reward = 0.0
            step = 0
            done = False

            while not done and step < 600:
                action = self.agent.select_action(state, evaluate=True)
                next_state, reward, terminated, truncated, info = self.env.step(action)
                done = terminated or truncated
                total_reward += float(reward)
                step += 1

                pkt = {
                    "type": "STEP",
                    "x": safe_float(state[0]),
                    "y": safe_float(state[1]),
                    "vx": safe_float(state[2]),
                    "vy": safe_float(state[3]),
                    "angle": safe_float(state[4]),
                    "avel": safe_float(state[5]),
                    "leftLeg": safe_float(state[6]),
                    "rightLeg": safe_float(state[7]),
                    "action": int(action),
                    "step": step,
                    "reward": safe_float(reward),
                    "totalReward": safe_float(total_reward),
                    "epsilon": 0.0,
                    "loss": safe_float(self.agent.last_loss)
                }
                self.latest_telemetry = pkt
                await self.broadcast(pkt)

                state = next_state
                delay = 0.02 / self.speed_multiplier if self.speed_multiplier < 20 else 0.001
                await asyncio.sleep(delay)

        finally:
            self.mode = "TRAINING"
            self.status = prev_status if prev_status != "IDLE" else "TRAINING"
            await self.broadcast({"type": "STATE_SYNC", "status": self.status, "mode": self.mode})

    async def training_loop(self):
        print("🚀 [RL ENGINE] DQN Training loop started automatically.")
        while self.current_episode < self.total_episodes and not self._stop_event.is_set():
            await self._pause_event.wait()
            if self._stop_event.is_set():
                break

            self.current_episode += 1
            state, info = self.env.reset()
            total_reward = 0.0
            step = 0
            done = False

            while not done and step < 500 and not self._stop_event.is_set():
                await self._pause_event.wait()
                if self._stop_event.is_set():
                    break

                action = self.agent.select_action(state, evaluate=False)
                next_state, reward, terminated, truncated, info = self.env.step(action)
                done = terminated or truncated

                self.agent.step(state, action, reward, next_state, done)
                total_reward += float(reward)
                step += 1

                send_telemetry = True
                if self.speed_multiplier >= 20 and (step % 3 != 0 and not done):
                    send_telemetry = False

                pkt = {
                    "type": "STEP",
                    "x": safe_float(state[0]),
                    "y": safe_float(state[1]),
                    "vx": safe_float(state[2]),
                    "vy": safe_float(state[3]),
                    "angle": safe_float(state[4]),
                    "avel": safe_float(state[5]),
                    "leftLeg": safe_float(state[6]),
                    "rightLeg": safe_float(state[7]),
                    "action": int(action),
                    "step": step,
                    "reward": safe_float(reward),
                    "totalReward": safe_float(total_reward),
                    "epsilon": safe_float(self.agent.epsilon),
                    "loss": safe_float(self.agent.last_loss)
                }
                self.latest_telemetry = pkt

                if send_telemetry:
                    await self.broadcast(pkt)

                state = next_state

                if self.speed_multiplier == 1:
                    await asyncio.sleep(0.016)
                elif self.speed_multiplier == 2:
                    await asyncio.sleep(0.007)
                elif self.speed_multiplier == 5:
                    await asyncio.sleep(0.002)
                else:
                    if step % 25 == 0:
                        await asyncio.sleep(0)

            self.agent.decay_epsilon()
            self.reward_history.append(total_reward)
            self.recent_100_rewards.append(total_reward)
            avg_100 = float(np.mean(self.recent_100_rewards))

            if total_reward > self.best_reward:
                self.best_reward = total_reward
                self.agent.save_checkpoint(str(CHECKPOINT_DIR / "best_model.pth"))

            is_landed = total_reward >= 200.0 or (state[6] > 0.5 and state[7] > 0.5 and abs(state[0]) < 0.2)

            await self.broadcast({
                "type": "EPISODE_END",
                "episode": self.current_episode,
                "reward": safe_float(total_reward),
                "avg_reward": safe_float(avg_100),
                "epsilon": safe_float(self.agent.epsilon),
                "loss": safe_float(self.agent.last_loss),
                "landed": bool(is_landed)
            })

        print("🏁 [RL ENGINE] 1000 Episodes Completed.")
        self.status = "COMPLETED"
        await self.broadcast({"type": "STATE_SYNC", "status": self.status, "mode": self.mode})


controller = MissionController()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: auto-start training loop
    controller.start_background_loop()
    yield
    # Shutdown
    controller._stop_event.set()


app = FastAPI(title="Lunar Lander Mission Control", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/stream")
async def sse_stream(request: Request):
    queue = asyncio.Queue()
    controller.sse_queues.add(queue)
    
    init_msg = json.dumps({
        "type": "STATE_SYNC",
        "status": controller.status,
        "mode": controller.mode,
        "speed": controller.speed_multiplier,
        "episode": controller.current_episode,
        "epsilon": safe_float(controller.agent.epsilon, 1.0)
    })
    await queue.put(init_msg)

    async def event_generator():
        try:
            while True:
                if await request.is_disconnected():
                    break
                try:
                    data = await asyncio.wait_for(queue.get(), timeout=1.0)
                    yield f"data: {data}\n\n"
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
        finally:
            controller.sse_queues.discard(queue)

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.get("/api/state")
async def get_state():
    return {
        "status": controller.status,
        "mode": controller.mode,
        "speed": controller.speed_multiplier,
        "episode": controller.current_episode,
        "epsilon": safe_float(controller.agent.epsilon, 1.0),
        "bestReward": safe_float(controller.best_reward, -9999.0),
        "latestTelemetry": controller.latest_telemetry
    }

@app.post("/api/start")
async def api_start():
    controller.start_background_loop()
    controller.resume()
    await controller.broadcast({"type": "STATE_SYNC", "status": controller.status, "mode": controller.mode})
    return {"status": controller.status}

@app.post("/api/pause")
async def api_pause():
    controller.pause()
    await controller.broadcast({"type": "STATE_SYNC", "status": controller.status, "mode": controller.mode})
    return {"status": controller.status}

@app.post("/api/resume")
async def api_resume():
    controller.resume()
    await controller.broadcast({"type": "STATE_SYNC", "status": controller.status, "mode": controller.mode})
    return {"status": controller.status}

@app.post("/api/reset")
async def api_reset():
    controller.reset()
    await controller.broadcast({"type": "STATE_SYNC", "status": controller.status, "mode": controller.mode})
    return {"status": controller.status}

@app.post("/api/speed/{speed}")
async def api_speed(speed: int):
    controller.set_speed(speed)
    return {"speed": controller.speed_multiplier}

@app.post("/api/eval")
async def api_eval():
    asyncio.create_task(controller.run_evaluation())
    return {"mode": "EVAL"}

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    controller.active_websockets.add(websocket)
    await websocket.send_text(json.dumps({
        "type": "STATE_SYNC",
        "status": controller.status,
        "mode": controller.mode,
        "speed": controller.speed_multiplier,
        "episode": controller.current_episode,
        "epsilon": safe_float(controller.agent.epsilon, 1.0)
    }))
    try:
        while True:
            text = await websocket.receive_text()
            data = json.loads(text)
            action = data.get("action")
            if action == "start":
                controller.start_background_loop()
                controller.resume()
            elif action == "pause":
                controller.pause()
            elif action == "resume":
                controller.resume()
            elif action == "reset":
                controller.reset()
            elif action == "set_speed":
                controller.set_speed(data.get("speed", 1))
            elif action == "eval_mode":
                asyncio.create_task(controller.run_evaluation())
            await controller.broadcast({"type": "STATE_SYNC", "status": controller.status, "mode": controller.mode})
    except WebSocketDisconnect:
        controller.active_websockets.discard(websocket)
    except Exception:
        controller.active_websockets.discard(websocket)


# HTML Document
HTML_PAGE = """<!DOCTYPE html>
<html lang="ko">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>LUNAR LANDER // DQN MISSION CONTROL</title>
  <style>
    :root {
      --bg: #06090e;
      --card: rgba(13, 20, 36, 0.9);
      --border: rgba(0, 242, 255, 0.25);
      --cyan: #00f2ff;
      --green: #00ffaa;
      --gold: #ffb700;
      --red: #ff3b5c;
      --text: #f1f5f9;
      --muted: #94a3b8;
    }
    * { margin: 0; padding: 0; box-sizing: border-box; }
    body {
      background: var(--bg);
      color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
      padding: 16px;
      display: flex;
      flex-direction: column;
      gap: 16px;
      min-height: 100vh;
    }
    header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 14px 20px;
    }
    .brand h1 { font-size: 1.25rem; color: var(--cyan); letter-spacing: 1px; }
    .badges { display: flex; gap: 10px; align-items: center; }
    .badge {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 6px 12px;
      border-radius: 6px;
      background: rgba(0,0,0,0.6);
      border: 1px solid var(--border);
      font-size: 0.85rem;
      font-family: monospace;
    }
    .dot { width: 10px; height: 10px; border-radius: 50%; background: var(--red); }
    .dot.on { background: var(--green); box-shadow: 0 0 10px var(--green); }

    .grid {
      display: grid;
      grid-template-columns: 1.25fr 0.75fr;
      gap: 16px;
    }
    @media(max-width: 1050px) { .grid { grid-template-columns: 1fr; } }

    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 16px;
      display: flex;
      flex-direction: column;
      gap: 12px;
    }
    .title {
      font-size: 0.9rem;
      font-weight: 700;
      color: var(--cyan);
      letter-spacing: 0.5px;
      display: flex;
      justify-content: space-between;
      border-bottom: 1px solid rgba(255,255,255,0.08);
      padding-bottom: 8px;
    }
    .canvas-wrap {
      background: #020408;
      border: 1px solid var(--border);
      border-radius: 8px;
      overflow: hidden;
      position: relative;
    }
    canvas { display: block; width: 100%; height: auto; aspect-ratio: 700 / 420; }

    .controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
    button {
      padding: 9px 16px;
      border-radius: 6px;
      border: 1px solid var(--border);
      background: rgba(0, 242, 255, 0.12);
      color: var(--text);
      font-size: 0.88rem;
      font-weight: 600;
      cursor: pointer;
      transition: 0.15s;
    }
    button:hover { background: var(--cyan); color: #000; }
    button.active { background: var(--green); color: #000; border-color: var(--green); }
    button.eval-btn { border-color: var(--gold); color: var(--gold); }
    button.eval-btn:hover { background: var(--gold); color: #000; }

    .hud-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px; }
    .hud-item {
      background: rgba(0,0,0,0.4);
      border: 1px solid rgba(255,255,255,0.06);
      border-radius: 6px;
      padding: 8px 12px;
    }
    .hud-lbl { font-size: 0.72rem; color: var(--muted); }
    .hud-val { font-size: 1.2rem; font-family: monospace; font-weight: bold; color: var(--cyan); }

    .thrusters { display: flex; gap: 6px; }
    .t-box {
      flex: 1;
      text-align: center;
      padding: 10px 4px;
      background: rgba(0,0,0,0.4);
      border: 1px solid rgba(255,255,255,0.06);
      border-radius: 6px;
      font-size: 0.75rem;
      font-family: monospace;
      color: var(--muted);
      transition: 0.08s;
    }
    .t-box.active { background: var(--gold); color: #000; font-weight: bold; box-shadow: 0 0 12px var(--gold); }
    .t-box.main.active { background: var(--red); color: #fff; box-shadow: 0 0 14px var(--red); }
    .t-box.leg.active { background: var(--green); color: #000; font-weight: bold; box-shadow: 0 0 10px var(--green); }

    .charts-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; }
    @media(max-width: 900px) { .charts-grid { grid-template-columns: 1fr; } }
    .chart-box {
      background: #020408;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px;
    }
    .chart-box canvas { aspect-ratio: 400 / 200; }
    .chart-title { font-size: 0.75rem; font-family: monospace; color: var(--muted); margin-bottom: 6px; font-weight: bold; }
  </style>
</head>
<body>

  <header>
    <div class="brand">
      <h1>🚀 LUNAR LANDER // MISSION CONTROL (DQN 1000 EPISODES)</h1>
    </div>
    <div class="badges">
      <div class="badge"><span class="dot on" id="conn-dot"></span><span id="conn-txt">STREAM ACTIVE</span></div>
      <div class="badge">상태: <strong id="status-txt" style="color: var(--green);">TRAINING</strong></div>
      <div class="badge">탐험율(ε): <strong id="eps-txt" style="color: var(--gold);">100.0%</strong></div>
    </div>
  </header>

  <main class="grid">
    <!-- Flight Simulator -->
    <section class="card">
      <div class="title">
        <span>실시간 비행 시뮬레이터 (60 FPS Native Canvas)</span>
        <span id="speed-lbl">속도: 1x</span>
      </div>

      <div class="canvas-wrap">
        <canvas id="flightCanvas" width="700" height="420"></canvas>
      </div>

      <div class="controls">
        <button id="btn-start" class="active">▶️ 학습 시작</button>
        <button id="btn-pause">⏸️ 일시정지</button>
        <button id="btn-eval" class="eval-btn">✨ 간지 착륙 시연 (Eval)</button>
        <button id="btn-reset" style="border-color: var(--red); color: var(--red);">🔄 초기화</button>
        <div style="margin-left: auto; display: flex; gap: 4px;">
          <button class="btn-spd active" data-s="1">1x</button>
          <button class="btn-spd" data-s="2">2x</button>
          <button class="btn-spd" data-s="5">5x</button>
          <button class="btn-spd" data-s="20">터보 MAX</button>
        </div>
      </div>
    </section>

    <!-- Telemetry HUD -->
    <section class="card">
      <div class="title">기체 텔레메트리 계측 (8-DOF)</div>

      <div class="hud-grid">
        <div class="hud-item"><div class="hud-lbl">수평 위치 (X)</div><div class="hud-val" id="val-x">0.000</div></div>
        <div class="hud-item"><div class="hud-lbl">고도 (Y)</div><div class="hud-val" id="val-y">0.000</div></div>
        <div class="hud-item"><div class="hud-lbl">수평 속도 (Vx)</div><div class="hud-val" id="val-vx">0.000</div></div>
        <div class="hud-item"><div class="hud-lbl">수직 속도 (Vy)</div><div class="hud-val" id="val-vy">0.000</div></div>
        <div class="hud-item"><div class="hud-lbl">기체 기울기 (Angle)</div><div class="hud-val" id="val-ang">0.0°</div></div>
        <div class="hud-item"><div class="hud-lbl">각속도 (Angular Vel)</div><div class="hud-val" id="val-av">0.000</div></div>
      </div>

      <div class="title" style="margin-top: 4px;">추력기 점화 상태 (THRUSTERS)</div>
      <div class="thrusters">
        <div class="t-box" id="thr-left">LEFT RCS</div>
        <div class="t-box main" id="thr-main">MAIN ENGINE</div>
        <div class="t-box" id="thr-right">RIGHT RCS</div>
      </div>

      <div class="title" style="margin-top: 4px;">착륙 다리 센서 (LANDING GEAR)</div>
      <div class="thrusters">
        <div class="t-box leg" id="leg-l">좌측 다리 (LEFT)</div>
        <div class="t-box leg" id="leg-r">우측 다리 (RIGHT)</div>
      </div>

      <div class="title" style="margin-top: 4px;">훈련 성과 지표 (KPI)</div>
      <div class="hud-grid">
        <div class="hud-item"><div class="hud-lbl">에피소드 진행</div><div class="hud-val" id="kpi-ep">0 / 1000</div></div>
        <div class="hud-item"><div class="hud-lbl">현재 보상 (Reward)</div><div class="hud-val" style="color: var(--green);" id="kpi-rew">0.0</div></div>
        <div class="hud-item"><div class="hud-lbl">최고 점수 (Best)</div><div class="hud-val" style="color: var(--gold);" id="kpi-best">-∞</div></div>
        <div class="hud-item"><div class="hud-lbl">100회 평균 보상</div><div class="hud-val" style="color: var(--cyan);" id="kpi-avg">0.0</div></div>
      </div>
    </section>
  </main>

  <section class="card">
    <div class="title">실시간 학습 분석 그래프 (전과정 모니터링)</div>
    <div class="charts-grid">
      <div class="chart-box">
        <div class="chart-title">📊 에피소드 보상 (Reward & 100-MA)</div>
        <canvas id="cReward" width="400" height="200"></canvas>
      </div>
      <div class="chart-box">
        <div class="chart-title">📉 Epsilon 탐험율 감쇠 (100% → 5%)</div>
        <canvas id="cEps" width="400" height="200"></canvas>
      </div>
      <div class="chart-box">
        <div class="chart-title">⚡ DQN 손실 추이 (Huber Loss)</div>
        <canvas id="cLoss" width="400" height="200"></canvas>
      </div>
    </div>
  </section>

  <script>
    const S = {
      t: { x: 0, y: 1.4, vx: 0, vy: 0, angle: 0, avel: 0, leftLeg: 0, rightLeg: 0, action: 0, reward: 0, totalReward: 0, epsilon: 1.0, loss: 0 },
      episodes: [],
      rewards: [],
      movingAvgs: [],
      epsilons: [],
      losses: [],
      best: -9999,
      particles: [],
      traj: []
    };

    const cv = document.getElementById('flightCanvas');
    const cx = cv.getContext('2d');

    const cReward = document.getElementById('cReward');
    const cEps = document.getElementById('cEps');
    const cLoss = document.getElementById('cLoss');

    // Dual Stream: SSE first, Poll fallback
    function startSSE() {
      const ev = new EventSource('/stream');
      ev.onopen = () => {
        document.getElementById('conn-dot').className = 'dot on';
        document.getElementById('conn-txt').textContent = 'LIVE SSE';
      };
      ev.onerror = () => {
        document.getElementById('conn-dot').className = 'dot';
        document.getElementById('conn-txt').textContent = 'RECONNECTING';
      };
      ev.onmessage = (e) => {
        try {
          const msg = JSON.parse(e.data);
          handleMsg(msg);
        } catch (err) {}
      };
    }

    // Polling backup
    setInterval(async () => {
      try {
        const r = await fetch('/api/state');
        if (r.ok) {
          const d = await r.json();
          if (d.latestTelemetry && d.latestTelemetry.x !== undefined) {
            handleMsg(d.latestTelemetry);
          }
        }
      } catch(e) {}
    }, 400);

    function handleMsg(msg) {
      if (msg.type === 'STEP') {
        S.t = msg;
        updateHUD(msg);
        spawnParticles(msg);
        S.traj.push({ x: msg.x, y: msg.y });
        if (S.traj.length > 150) S.traj.shift();
      } else if (msg.type === 'EPISODE_END') {
        S.traj = [];
        S.episodes.push(msg.episode);
        S.rewards.push(msg.reward);
        S.movingAvgs.push(msg.avg_reward);
        S.epsilons.push(msg.epsilon);
        S.losses.push(msg.loss || 0);

        if (msg.reward > S.best) {
          S.best = msg.reward;
          document.getElementById('kpi-best').textContent = msg.reward.toFixed(1);
        }
        document.getElementById('kpi-ep').textContent = `${msg.episode} / 1000`;
        document.getElementById('kpi-avg').textContent = msg.avg_reward.toFixed(1);

        drawCharts();
      } else if (msg.type === 'STATE_SYNC') {
        document.getElementById('status-txt').textContent = msg.status;
        if (msg.epsilon !== undefined) {
          document.getElementById('eps-txt').textContent = `${(msg.epsilon * 100).toFixed(1)}%`;
        }
      }
    }

    function updateHUD(t) {
      document.getElementById('val-x').textContent = t.x.toFixed(3);
      document.getElementById('val-y').textContent = t.y.toFixed(3);
      document.getElementById('val-vx').textContent = t.vx.toFixed(3);
      document.getElementById('val-vy').textContent = t.vy.toFixed(3);
      document.getElementById('val-ang').textContent = `${(t.angle * (180 / Math.PI)).toFixed(1)}°`;
      document.getElementById('val-av').textContent = t.avel.toFixed(3);

      document.getElementById('kpi-rew').textContent = t.totalReward.toFixed(1);
      document.getElementById('eps-txt').textContent = `${(t.epsilon * 100).toFixed(1)}%`;

      document.getElementById('thr-left').className = t.action === 1 ? 't-box active' : 't-box';
      document.getElementById('thr-main').className = t.action === 2 ? 't-box main active' : 't-box main';
      document.getElementById('thr-right').className = t.action === 3 ? 't-box active' : 't-box';

      document.getElementById('leg-l').className = t.leftLeg > 0.5 ? 't-box leg active' : 't-box leg';
      document.getElementById('leg-r').className = t.rightLeg > 0.5 ? 't-box leg active' : 't-box leg';
    }

    function spawnParticles(t) {
      const w = cv.width, h = cv.height;
      const sx = (t.x + 1.0) * (w / 2.0);
      const sy = h - 60 - (t.y * (h * 0.55));

      if (t.action === 2) {
        for (let i = 0; i < 4; i++) {
          S.particles.push({
            x: sx + (Math.random() - 0.5) * 6,
            y: sy + 14,
            vx: (Math.random() - 0.5) * 4,
            vy: 4 + Math.random() * 6,
            life: 1.0,
            color: Math.random() > 0.3 ? '#ff3b5c' : '#ffb700'
          });
        }
      } else if (t.action === 1) {
        S.particles.push({ x: sx - 16, y: sy, vx: -4, vy: 0, life: 1.0, color: '#00f2ff' });
      } else if (t.action === 3) {
        S.particles.push({ x: sx + 16, y: sy, vx: 4, vy: 0, life: 1.0, color: '#00f2ff' });
      }
    }

    function render() {
      const w = cv.width, h = cv.height;
      cx.clearRect(0, 0, w, h);

      // Sky
      cx.fillStyle = '#020408';
      cx.fillRect(0, 0, w, h);

      // Background stars
      cx.fillStyle = 'rgba(255,255,255,0.5)';
      cx.fillRect(50, 40, 2, 2);
      cx.fillRect(180, 110, 1.5, 1.5);
      cx.fillRect(340, 50, 2, 2);
      cx.fillRect(510, 80, 1.5, 1.5);
      cx.fillRect(620, 140, 2, 2);

      // Ground
      const gy = h - 60;
      cx.fillStyle = '#0f172a';
      cx.beginPath();
      cx.moveTo(0, gy + 10);
      cx.lineTo(w * 0.2, gy - 15);
      cx.lineTo(w * 0.4, gy);
      cx.lineTo(w * 0.6, gy);
      cx.lineTo(w * 0.8, gy - 20);
      cx.lineTo(w, gy + 15);
      cx.lineTo(w, h);
      cx.lineTo(0, h);
      cx.closePath();
      cx.fill();

      // Pad
      cx.fillStyle = 'rgba(0, 242, 255, 0.35)';
      cx.fillRect(w * 0.4, gy - 4, w * 0.2, 8);
      cx.strokeStyle = '#00f2ff';
      cx.lineWidth = 2;
      cx.strokeRect(w * 0.4, gy - 4, w * 0.2, 8);

      // Target LZ Tag
      cx.fillStyle = '#ffb700';
      cx.font = '11px monospace';
      cx.fillText('TARGET LZ (0.00, 0.00)', w * 0.42, gy + 22);

      // Trajectory
      if (S.traj.length > 1) {
        cx.strokeStyle = 'rgba(0, 242, 255, 0.4)';
        cx.lineWidth = 1.5;
        cx.setLineDash([4, 4]);
        cx.beginPath();
        S.traj.forEach((p, i) => {
          const tx = (p.x + 1.0) * (w / 2.0);
          const ty = gy - (p.y * (h * 0.55));
          if (i === 0) cx.moveTo(tx, ty);
          else cx.lineTo(tx, ty);
        });
        cx.stroke();
        cx.setLineDash([]);
      }

      // Particles
      for (let i = S.particles.length - 1; i >= 0; i--) {
        const p = S.particles[i];
        p.x += p.vx;
        p.y += p.vy;
        p.life -= 0.06;
        if (p.life <= 0) {
          S.particles.splice(i, 1);
          continue;
        }
        cx.fillStyle = p.color;
        cx.globalAlpha = p.life;
        cx.beginPath();
        cx.arc(p.x, p.y, 3.5 * p.life, 0, Math.PI * 2);
        cx.fill();
        cx.globalAlpha = 1.0;
      }

      // Lander
      const t = S.t;
      const lx = (t.x + 1.0) * (w / 2.0);
      const ly = gy - (t.y * (h * 0.55));

      cx.save();
      cx.translate(lx, ly);
      cx.rotate(-t.angle);

      // Fuselage
      cx.fillStyle = '#1e293b';
      cx.strokeStyle = '#00f2ff';
      cx.lineWidth = 2;
      cx.beginPath();
      cx.moveTo(-14, -10);
      cx.lineTo(14, -10);
      cx.lineTo(18, 6);
      cx.lineTo(12, 14);
      cx.lineTo(-12, 14);
      cx.lineTo(-18, 6);
      cx.closePath();
      cx.fill();
      cx.stroke();

      // Cockpit
      cx.fillStyle = '#00f2ff';
      cx.beginPath();
      cx.arc(0, -2, 6, 0, Math.PI, true);
      cx.fill();

      // Legs
      cx.strokeStyle = t.leftLeg > 0.5 ? '#00ffaa' : '#cbd5e1';
      cx.lineWidth = 2;
      cx.beginPath();
      cx.moveTo(-12, 10);
      cx.lineTo(-22, 22);
      cx.lineTo(-27, 22);
      cx.stroke();

      cx.strokeStyle = t.rightLeg > 0.5 ? '#00ffaa' : '#cbd5e1';
      cx.beginPath();
      cx.moveTo(12, 10);
      cx.lineTo(22, 22);
      cx.lineTo(27, 22);
      cx.stroke();

      cx.restore();

      requestAnimationFrame(render);
    }

    function drawPlot(c, data, color, minV, maxV) {
      const ctx = c.getContext('2d');
      const w = c.width, h = c.height;
      ctx.clearRect(0, 0, w, h);

      ctx.strokeStyle = 'rgba(255,255,255,0.06)';
      ctx.lineWidth = 1;
      for (let y = 20; y < h; y += 35) {
        ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
      }

      if (!data || data.length < 2) return;
      const slice = data.slice(-100);
      const step = w / (slice.length - 1);

      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.beginPath();
      slice.forEach((v, i) => {
        const ny = (v - minV) / (maxV - minV);
        const y = h - (ny * (h - 20) + 10);
        const x = i * step;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
    }

    function drawCharts() {
      drawPlot(cReward, S.rewards, '#00f2ff', -300, 280);
      drawPlot(cEps, S.epsilons, '#ffb700', 0, 1.0);
      drawPlot(cLoss, S.losses, '#a855f7', 0, Math.max(1.0, ...S.losses.slice(-100)));
    }

    // Button actions
    document.getElementById('btn-start').onclick = () => { fetch('/api/start', { method: 'POST' }); };
    document.getElementById('btn-pause').onclick = () => { fetch('/api/pause', { method: 'POST' }); };
    document.getElementById('btn-eval').onclick = () => { fetch('/api/eval', { method: 'POST' }); };
    document.getElementById('btn-reset').onclick = () => {
      if (confirm('데이터를 초기화하시겠습니까?')) {
        fetch('/api/reset', { method: 'POST' });
        S.rewards = []; S.epsilons = []; S.losses = []; S.best = -9999;
        document.getElementById('kpi-best').textContent = '-∞';
        drawCharts();
      }
    };

    document.querySelectorAll('.btn-spd').forEach(b => {
      b.onclick = () => {
        document.querySelectorAll('.btn-spd').forEach(x => x.classList.remove('active'));
        b.classList.add('active');
        const s = parseInt(b.dataset.s, 10);
        fetch(`/api/speed/${s}`, { method: 'POST' });
        document.getElementById('speed-lbl').textContent = `속도: ${s}x`;
      };
    });

    startSSE();
    requestAnimationFrame(render);
  </script>
</body>
</html>
"""

@app.get("/", response_class=HTMLResponse)
async def serve_dashboard():
    return HTMLResponse(content=HTML_PAGE)


def main():
    uvicorn.run(app, host="0.0.0.0", port=8080, log_level="info")

if __name__ == "__main__":
    main()
