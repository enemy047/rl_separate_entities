from __future__ import annotations

import os
import random
from collections import deque
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from environment import Role


# ==============================
# NEURAL NETWORK (Q-Network)
# ==============================
class DQNNetwork(nn.Module):
    """
    Standard feedforward neural network used to approximate Q-values.

    Input: state vector (e.g., inventory, backlog, pipeline, role)
    Output: Q-values for each possible action (order quantity)
    """

    def __init__(self, state_size: int, action_size: int, hidden: int = 256) -> None:
        super().__init__()

        # WHY 2 hidden layers?
        # → Enough capacity to learn nonlinear dynamics (Beer Game is complex)
        # → Not too deep to slow training
        self.model = nn.Sequential(
            nn.Linear(state_size, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, action_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


# ==============================
# DQN AGENT
# ==============================
class DQNAgent:
    """
    Deep Q-Learning Agent with:
    - Experience Replay
    - Target Network (Double DQN style)
    - Epsilon-greedy exploration
    - Optional action smoothing (stability heuristic)
    """

    def __init__(
        self,
        role: Role,
        state_size: int,
        action_size: int = 21,
        hidden: int = 256,
        gamma: float = 0.99,
        lr: float = 1e-3,
        epsilon_start: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.995,
        batch_size: int = 64,
        buffer_size: int = 50_000,
        target_update_freq: int = 50,
    ) -> None:

        # ==============================
        # BASIC SETTINGS
        # ==============================
        self.role = role
        self.state_size = int(state_size)
        self.action_size = action_size

        # ==============================
        # RL HYPERPARAMETERS
        # ==============================

        # Discount factor (future importance)
        self.gamma = gamma

        # Exploration parameters
        self.epsilon = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        # Training parameters
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq

        # ==============================
        # ACTION SMOOTHING (IMPORTANT)
        # ==============================

        # WHY?
        # Beer Game is highly unstable → agents overreact → bullwhip explodes
        # This introduces inertia to actions (like real managers)

        self.use_action_smoothing = True

        # 0.7 = weight of previous action
        # 0.3 = weight of new decision
        # NOT theoretically derived → will be validated experimentally
        self.smoothing_alpha = 0.7

        # Track last action for smoothing
        self.last_action = None

        # ==============================
        # DEVICE (GPU / CPU)
        # ==============================
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # ==============================
        # NETWORKS
        # ==============================

        # Online network (learning)
        self.online = DQNNetwork(self.state_size, self.action_size, hidden).to(self.device)

        # Target network (stabilization)
        self.target = DQNNetwork(self.state_size, self.action_size, hidden).to(self.device)

        # Copy weights initially
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()

        # ==============================
        # OPTIMIZER
        # ==============================
        self.optimizer = optim.Adam(self.online.parameters(), lr=lr)

        # ==============================
        # REPLAY BUFFER
        # ==============================
        # WHY?
        # Breaks correlation in sequential data → stabilizes training
        self.memory: deque = deque(maxlen=buffer_size)

        self.step_count = 0

    # ==============================
    # ACTION SELECTION
    # ==============================
    def act(self, state: np.ndarray, context: Optional[dict] = None) -> float:

        # Exploration vs exploitation
        if random.random() < self.epsilon:
            return float(random.randint(0, self.action_size - 1))

        # Convert state → tensor → GPU
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)

        # Forward pass
        with torch.no_grad():
            q_values = self.online(state_tensor)

        action = torch.argmax(q_values, dim=1).item()

        # ==============================
        # ACTION SMOOTHING
        # ==============================
        if self.use_action_smoothing and self.last_action is not None:
            action = (
                self.smoothing_alpha * self.last_action
                + (1 - self.smoothing_alpha) * action
            )

        # Store for next step
        self.last_action = action

        # Clip to valid range
        action = max(0, min(self.action_size - 1, action))

        return float(action)

    # ==============================
    # MEMORY STORAGE
    # ==============================
    def remember(self, state, action, reward, next_state, done) -> None:
        self.memory.append(
            (
                np.asarray(state, dtype=np.float32),
                int(action),
                float(reward),
                np.asarray(next_state, dtype=np.float32),
                bool(done),
            )
        )

    # ==============================
    # TRAINING STEP
    # ==============================
    def replay(self) -> Optional[float]:

        # Not enough data → skip
        if len(self.memory) < self.batch_size:
            return None

        batch = random.sample(self.memory, self.batch_size)

        states, actions, rewards, next_states, dones = zip(*batch)

        # Convert to tensors (GPU)
        state_tensor = torch.tensor(np.stack(states), dtype=torch.float32).to(self.device)
        next_state_tensor = torch.tensor(np.stack(next_states), dtype=torch.float32).to(self.device)
        action_tensor = torch.tensor(actions, dtype=torch.long).unsqueeze(1).to(self.device)
        reward_tensor = torch.tensor(rewards, dtype=torch.float32).to(self.device)
        done_tensor = torch.tensor(dones, dtype=torch.float32).to(self.device)

        # Current Q values
        current_q = self.online(state_tensor).gather(1, action_tensor).squeeze(1)

        # ==============================
        # DOUBLE DQN
        # ==============================
        with torch.no_grad():
            next_actions = self.online(next_state_tensor).argmax(dim=1, keepdim=True)
            next_q = self.target(next_state_tensor).gather(1, next_actions).squeeze(1)

            target_q = reward_tensor + self.gamma * next_q * (1.0 - done_tensor)

        # ==============================
        # LOSS FUNCTION
        # ==============================
        loss = nn.SmoothL1Loss()(current_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()

        # WHY?
        # Prevent exploding gradients → stabilizes training
        nn.utils.clip_grad_norm_(self.online.parameters(), 10.0)

        self.optimizer.step()

        # ==============================
        # TARGET NETWORK UPDATE
        # ==============================
        self.step_count += 1
        if self.step_count % self.target_update_freq == 0:
            self.target.load_state_dict(self.online.state_dict())

        return float(loss.item())

    # ==============================
    # EPSILON DECAY
    # ==============================
    def decay_epsilon(self) -> None:
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    # ==============================
    # SAVE / LOAD
    # ==============================
    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save(
            {
                "online": self.online.state_dict(),
                "epsilon": self.epsilon,
            },
            path,
        )

    def load(self, path: str) -> None:
        if not os.path.exists(path):
            return
        checkpoint = torch.load(path, map_location=self.device)
        self.online.load_state_dict(checkpoint["online"])
        self.target.load_state_dict(checkpoint["online"])
        self.epsilon = float(checkpoint.get("epsilon", self.epsilon_min))


class AgentManager:
    def __init__(self) -> None:
        self._agents = {}

    def register(self, node_id, agent) -> None:
        self._agents[node_id] = agent

    def get(self, node_id):
        return self._agents[node_id]

    def act_all(self, states, contexts=None):
    # """
    # Vectorized action selection for DQN agents.
    # Non-DQN agents (BaseStock, Sterman) still use individual calls.
    # """
        contexts = contexts or {}

        node_ids = []
        state_list = []
        agents_list = []

        # Collect DQN states
        for node_id, agent in self._agents.items():
            if isinstance(agent, DQNAgent):
                node_ids.append(node_id)
                state_list.append(states[node_id])
                agents_list.append(agent)

        result = {}

        # Batch forward pass
        if state_list:
            device = agents_list[0].device  # assume shared device
            state_tensor = torch.tensor(
                np.stack(state_list), dtype=torch.float32
            ).to(device)

            with torch.no_grad():
                q_values = agents_list[0].online(state_tensor)

            actions = torch.argmax(q_values, dim=1).cpu().numpy()

            for i, node_id in enumerate(node_ids):
                action = float(actions[i])

                # Optional smoothing (keep if you added it earlier)
                agent = self._agents[node_id]
                if hasattr(agent, "last_action"):
                    action = 0.7 * agent.last_action + 0.3 * action
                    agent.last_action = action

                result[node_id] = action

        # Handle non-DQN agents
        for node_id, agent in self._agents.items():
            if not isinstance(agent, DQNAgent):
                result[node_id] = agent.act(states[node_id], contexts.get(node_id))

        return result

    def remember_all(self, states, actions, rewards, next_states, done):
        for node_id, agent in self._agents.items():
            if isinstance(agent, DQNAgent):
                agent.remember(
                    states[node_id],
                    int(actions[node_id]),
                    rewards[node_id],
                    next_states[node_id],
                    done,
                )

    def replay_all(self):
        losses = {}
        seen = set()

        for agent in self._agents.values():
            if isinstance(agent, DQNAgent) and id(agent) not in seen:
                seen.add(id(agent))
                losses[id(agent)] = agent.replay()

        return losses

    def decay_all(self):
        seen = set()

        for agent in self._agents.values():
            if isinstance(agent, DQNAgent) and id(agent) not in seen:
                seen.add(id(agent))
                agent.decay_epsilon()