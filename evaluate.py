# -*- coding: utf-8 -*-
"""
LunarLander-v3 DQN Evaluation Script
Loads trained weights from Hugging Face or local checkpoint and tests smooth landing.
"""

import argparse
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

class DuelingQNetwork(nn.Module):
    def __init__(self, state_size: int = 8, action_size: int = 4, hidden_size: int = 128):
        super(DuelingQNetwork, self).__init__()
        self.feature_layer = nn.Sequential(
            nn.Linear(state_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU()
        )
        self.value_stream = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        self.advantage_stream = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Linear(64, action_size)
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        features = self.feature_layer(state)
        values = self.value_stream(features)
        advantages = self.advantage_stream(features)
        return values + (advantages - advantages.mean(dim=-1, keepdim=True))


def evaluate(model_path: str = "best_model.pth", episodes: int = 5, render: bool = True):
    render_mode = "human" if render else None
    env = gym.make("LunarLander-v3", render_mode=render_mode)
    
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    policy_net = DuelingQNetwork(state_size=8, action_size=4).to(device)
    
    checkpoint = torch.load(model_path, map_location=device)
    if "policy_net" in checkpoint:
        policy_net.load_state_dict(checkpoint["policy_net"])
    else:
        policy_net.load_state_dict(checkpoint)
    policy_net.eval()
    
    print("=" * 60)
    print(f"🚀 Evaluating LunarLander-v3 DQN Model: {model_path}")
    print(f"• Device: {device} | Total Episodes: {episodes}")
    print("=" * 60)
    
    rewards = []
    for ep in range(1, episodes + 1):
        state, info = env.reset(seed=42 + ep)
        total_reward = 0.0
        step = 0
        done = False
        
        while not done:
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
            with torch.no_grad():
                action = int(policy_net(state_tensor).argmax(dim=-1).item())
            
            next_state, reward, term, trunc, info = env.step(action)
            done = term or trunc
            total_reward += reward
            state = next_state
            step += 1
            
        rewards.append(total_reward)
        is_landed = total_reward >= 200.0 or (state[6] > 0.5 and state[7] > 0.5)
        print(f"Episode {ep}/{episodes} | Steps: {step:3d} | Total Reward: {total_reward:6.2f} | Status: {'Landing Success 🚀' if is_landed else 'Completed'}")
        
    env.close()
    print("=" * 60)
    print(f"🎉 Evaluation Complete! Mean Reward: {np.mean(rewards):.2f} +/- {np.std(rewards):.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="best_model.pth", help="Path to checkpoint .pth file")
    parser.add_argument("--episodes", type=int, default=5, help="Number of evaluation episodes")
    parser.add_argument("--no-render", action="store_true", help="Disable graphical rendering")
    args = parser.parse_args()
    
    evaluate(model_path=args.model, episodes=args.episodes, render=not args.no_render)
