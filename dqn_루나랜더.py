# -*- coding: utf-8 -*-
"""
DQN_루나랜더.py (LunarLander-v3 DQN Reinforcement Learning)

[주요 사양]
1. 학습방법: Double / Dueling DQN (PyTorch)
2. 탐험율(Epsilon): 100% (1.0) -> 5% (0.05) 지수 감쇠 스케줄링
3. 학습 에피소드: 1,000 에피소드
4. 목표: 부드럽고 정확한 중심 착륙 패드 안착(간지나는 착륙)
5. 실시간 관제 웹 대시보드 연동 지원 (`python3 server.py`)
"""

import sys
import os
import argparse
from pathlib import Path
import numpy as np
import gymnasium as gym
import torch

from dqn_agent import DQNAgent

def run_cli_training(num_episodes: int = 1000, render: bool = False):
    """CLI 모드 1,000 에피소드 DQN 훈련 실행 함수"""
    render_mode = "human" if render else None
    env = gym.make("LunarLander-v3", render_mode=render_mode)
    
    state_size = env.observation_space.shape[0]
    action_size = env.action_space.n
    
    agent = DQNAgent(
        state_size=state_size,
        action_size=action_size,
        lr=5e-4,
        gamma=0.99,
        tau=1e-3,
        batch_size=64,
        memory_size=100000,
        eps_start=1.0,
        eps_end=0.05,
        total_episodes=num_episodes
    )
    
    print("=" * 65)
    print("🚀 [LUNAR LANDER DQN REINFORCEMENT LEARNING]")
    print(f"• 학습 알고리즘: Double & Dueling Deep Q-Network")
    print(f"• 탐험율(Epsilon): {agent.eps_start*100:.0f}% -> {agent.eps_end*100:.0f}% (1000 에피소드 감쇠)")
    print(f"• 총 학습 에피소드: {num_episodes} 회")
    print("=" * 65)

    recent_rewards = []
    best_reward = -float("inf")
    
    checkpoint_dir = Path("./checkpoints")
    checkpoint_dir.mkdir(exist_ok=True)

    for episode in range(1, num_episodes + 1):
        state, info = env.reset()
        total_reward = 0.0
        step = 0
        done = False

        while not done and step < 500:
            action = agent.select_action(state, evaluate=False)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            agent.step(state, action, reward, next_state, done)
            state = next_state
            total_reward += reward
            step += 1

        agent.decay_epsilon()
        recent_rewards.append(total_reward)
        if len(recent_rewards) > 100:
            recent_rewards.pop(0)

        avg_reward = np.mean(recent_rewards)

        if total_reward > best_reward:
            best_reward = total_reward
            agent.save_checkpoint(str(checkpoint_dir / "best_model.pth"))

        if episode % 10 == 0 or episode == 1:
            print(f"Episode {episode:4d}/{num_episodes} | Step: {step:3d} | "
                  f"Reward: {total_reward:7.2f} | 100-MA: {avg_reward:7.2f} | "
                  f"Epsilon: {agent.epsilon*100:5.1f}% | Loss: {agent.last_loss:.4f}")

    env.close()
    print("\n🎉 1,000 에피소드 학습 완료! 최고 점수 모델 저장됨.")


def run_web_dashboard():
    """실시간 웹 관제 대시보드 서버 구동"""
    import uvicorn
    from server import app
    print("=" * 65)
    print("🌐 [LUNAR LANDER MISSION CONTROL WEB DASHBOARD]")
    print("웹 브라우저 접속 주소: http://localhost:8000")
    print("=" * 65)
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LunarLander DQN Trainer & Web Dashboard")
    parser.add_argument("--web", action="store_true", default=True, help="실시간 웹 대시보드 서버 실행 (기본값)")
    parser.add_argument("--cli", action="store_true", help="CLI 터미널 전용 학습 실행")
    parser.add_argument("--episodes", type=int, default=1000, help="학습 에피소드 수 (기본: 1000)")
    args = parser.parse_args()

    if args.cli:
        run_cli_training(num_episodes=args.episodes)
    else:
        run_web_dashboard()