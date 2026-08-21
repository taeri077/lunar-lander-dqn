# -*- coding: utf-8 -*-
"""
DQN Agent Implementation for LunarLander-v3
Features:
- Dueling Q-Network Architecture
- Double DQN Target Estimation
- Soft Target Updates (Polyak Averaging)
- Huber Loss (Smooth L1) with Gradient Clipping
- Epsilon-Greedy Scheduling (100% -> 5%)
"""

import random
from collections import deque
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

class DuelingQNetwork(nn.Module):
    """
    Dueling DQN Network:
    Separates state-value V(s) and advantage A(s, a) streams
    Q(s, a) = V(s) + (A(s, a) - mean(A(s, a')))
    """
    def __init__(self, state_size: int, action_size: int, hidden_size: int = 128):
        super(DuelingQNetwork, self).__init__()
        
        # 공통 특징 추출층
        self.feature_layer = nn.Sequential(
            nn.Linear(state_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU()
        )
        
        # 상태 가치 스트림 V(s)
        self.value_stream = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        
        # 행동 이점 스트림 A(s, a)
        self.advantage_stream = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Linear(64, action_size)
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        features = self.feature_layer(state)
        values = self.value_stream(features)
        advantages = self.advantage_stream(features)
        
        # Q(s, a) = V(s) + (A(s, a) - mean(A(s, :)))
        q_values = values + (advantages - advantages.mean(dim=-1, keepdim=True))
        return q_values


class ReplayBuffer:
    """Experience Replay Buffer for storing and sampling transitions"""
    def __init__(self, capacity: int = 100000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states, dtype=np.float32),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones, dtype=np.float32)
        )

    def __len__(self):
        return len(self.buffer)


class DQNAgent:
    """
    LunarLander DQN Agent
    - Double DQN update logic
    - Epsilon exploration schedule (1.0 -> 0.05 across 1000 episodes)
    - Soft target network update
    """
    def __init__(
        self,
        state_size: int = 8,
        action_size: int = 4,
        lr: float = 5e-4,
        gamma: float = 0.99,
        tau: float = 1e-3,
        batch_size: int = 64,
        memory_size: int = 100000,
        eps_start: float = 1.0,
        eps_end: float = 0.05,
        total_episodes: int = 1000,
        device: str = None
    ):
        self.state_size = state_size
        self.action_size = action_size
        self.gamma = gamma
        self.tau = tau
        self.batch_size = batch_size
        
        # 디바이스 자동 설정 (MPS / CUDA / CPU)
        if device is None:
            if torch.backends.mps.is_available():
                self.device = torch.device("mps")
            elif torch.cuda.is_available():
                self.device = torch.device("cuda")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)
            
        # 정책망 & 타겟망 초기화
        self.policy_net = DuelingQNetwork(state_size, action_size).to(self.device)
        self.target_net = DuelingQNetwork(state_size, action_size).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.loss_fn = nn.SmoothL1Loss()  # Huber Loss
        
        self.memory = ReplayBuffer(memory_size)
        
        # 탐험율(Epsilon) 스케줄링: 1.0(100%)에서 0.05(5%)까지 1000 에피소드에 걸쳐 감소
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.epsilon = eps_start
        self.total_episodes = total_episodes
        # 지수 감쇠율 계산: eps_start * (decay ** total_episodes) = eps_end
        self.eps_decay = (eps_end / eps_start) ** (1.0 / max(1, total_episodes))
        
        self.last_loss = 0.0

    def select_action(self, state: np.ndarray, evaluate: bool = False) -> int:
        """Epsilon-greedy action selection (evaluate=True 시 순수 greedy 탐색)"""
        current_eps = 0.0 if evaluate else self.epsilon
        if random.random() > current_eps:
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
                q_values = self.policy_net(state_tensor)
                return int(q_values.argmax(dim=-1).item())
        else:
            return random.randrange(self.action_size)

    def step(self, state, action, reward, next_state, done):
        """경험 저장 및 학습 스텝 진행"""
        self.memory.push(state, action, reward, next_state, done)
        
        # 메모리가 충분히 쌓였을 때 학습 수행
        if len(self.memory) >= self.batch_size:
            loss = self.train_step()
            self.last_loss = loss
            self.soft_update()

    def train_step(self) -> float:
        """Double DQN 손실 계산 및 역전파"""
        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)
        
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).unsqueeze(1).to(self.device)
        rewards = torch.FloatTensor(rewards).unsqueeze(1).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).unsqueeze(1).to(self.device)
        
        # 현재 Q값: Q_policy(s, a)
        curr_q = self.policy_net(states).gather(1, actions)
        
        with torch.no_grad():
            # Double DQN: Policy Net으로 최적 행동 선택 -> Target Net으로 가치 계산
            next_actions = self.policy_net(next_states).argmax(dim=1, keepdim=True)
            next_q = self.target_net(next_states).gather(1, next_actions)
            # 타겟 Q값: R + gamma * Q_target(s', argmax_a Q_policy(s', a)) * (1 - done)
            target_q = rewards + (self.gamma * next_q * (1.0 - dones))
            
        loss = self.loss_fn(curr_q, target_q)
        
        self.optimizer.zero_grad()
        loss.backward()
        # Gradient Clipping으로 안정성 확보
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=10.0)
        self.optimizer.step()
        
        return float(loss.item())

    def soft_update(self):
        """Soft update target network: theta_target = tau * theta_policy + (1 - tau) * theta_target"""
        for target_param, policy_param in zip(self.target_net.parameters(), self.policy_net.parameters()):
            target_param.data.copy_(self.tau * policy_param.data + (1.0 - self.tau) * target_param.data)

    def decay_epsilon(self):
        """에피소드 종료 시 Epsilon 감소 (하한선 eps_end 준수)"""
        self.epsilon = max(self.eps_end, self.epsilon * self.eps_decay)

    def save_checkpoint(self, path: str):
        """모델 가중치 저장"""
        torch.save({
            'policy_net': self.policy_net.state_dict(),
            'target_net': self.target_net.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'epsilon': self.epsilon
        }, path)

    def load_checkpoint(self, path: str):
        """모델 가중치 로드"""
        checkpoint = torch.load(path, map_location=self.device)
        self.policy_net.load_state_dict(checkpoint['policy_net'])
        self.target_net.load_state_dict(checkpoint['target_net'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.epsilon = checkpoint.get('epsilon', self.eps_end)
