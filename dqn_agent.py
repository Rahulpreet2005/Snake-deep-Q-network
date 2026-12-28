from collections import deque
from pathlib import Path
import random
from typing import Deque, List, Sequence, Tuple
import torch
import torch.nn as nn
import torch.optim as optim

from snake_game import Action

FeatureTransition = Tuple[List[float], int, float, List[float], bool]
GridState = List[List[List[float]]]
GridTransition = Tuple[GridState, int, float, GridState, bool]


class QNetwork(nn.Module):
    def __init__(self, input_dim: int = 11, hidden_dim: int = 256, output_dim: int = 3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GridQNetwork(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        grid_w: int = 20,
        grid_h: int = 20,
        output_dim: int = 3,
    ):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((5, 5)),
        )
        flat_dim = 64 * 5 * 5
        self.head = nn.Sequential(
            nn.Linear(flat_dim, 256),
            nn.ReLU(),
            nn.Linear(256, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.conv(x).flatten(start_dim=1)
        return self.head(feat)


class DQNAgent:
    def __init__(
        self,
        state_dim: int = 11,
        action_dim: int = 3,
        lr: float = 1e-3,
        gamma: float = 0.9,
        batch_size: int = 128,
        memory_size: int = 100_000,
        target_sync_episodes: int = 25,
        epsilon_start: float = 1.0,
        epsilon_min: float = 0.01,
        epsilon_decay_episodes: int = 600,
        device: str | None = None,
    ):
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_sync_episodes = target_sync_episodes

        self.epsilon = epsilon_start
        self.epsilon_start = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay_episodes = max(1, epsilon_decay_episodes)
        self.episodes_done = 0

        self.policy_net = QNetwork(state_dim, 256, action_dim).to(self.device)
        self.target_net = QNetwork(state_dim, 256, action_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.criterion = nn.MSELoss()
        self.memory: Deque[FeatureTransition] = deque(maxlen=memory_size)

    def remember(
        self,
        state: Sequence[float],
        action: Action,
        reward: float,
        next_state: Sequence[float],
        done: bool,
    ) -> None:
        self.memory.append(
            (list(state), int(action), float(reward), list(next_state), bool(done))
        )

    def select_action(self, state: Sequence[float], explore: bool = True) -> Action:
        if explore and random.random() < self.epsilon:
            return Action(random.randrange(self.action_dim))

        state_t = torch.tensor(
            state, dtype=torch.float32, device=self.device
        ).unsqueeze(0)
        with torch.no_grad():
            q_values = self.policy_net(state_t)
            best_idx = int(torch.argmax(q_values, dim=1).item())
        return Action(best_idx)

    def train_step(self) -> float | None:
        if len(self.memory) < self.batch_size:
            return None

        batch = random.sample(self.memory, self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        states_t = torch.tensor(states, dtype=torch.float32, device=self.device)
        actions_t = torch.tensor(actions, dtype=torch.long, device=self.device).unsqueeze(1)
        rewards_t = torch.tensor(rewards, dtype=torch.float32, device=self.device).unsqueeze(1)
        next_states_t = torch.tensor(next_states, dtype=torch.float32, device=self.device)
        dones_t = torch.tensor(dones, dtype=torch.float32, device=self.device).unsqueeze(1)

        current_q = self.policy_net(states_t).gather(1, actions_t)
        with torch.no_grad():
            next_q = self.target_net(next_states_t).max(dim=1, keepdim=True)[0]
            target_q = rewards_t + (1.0 - dones_t) * self.gamma * next_q

        loss = self.criterion(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=5.0)
        self.optimizer.step()
        return float(loss.item())

    def end_episode(self) -> None:
        self.episodes_done += 1
        progress = min(1.0, self.episodes_done / self.epsilon_decay_episodes)
        self.epsilon = self.epsilon_start - progress * (self.epsilon_start - self.epsilon_min)

        if self.episodes_done % self.target_sync_episodes == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

    def save(self, path: str | Path = "snake_dqn.pt") -> None:
        checkpoint = {
            "policy_state": self.policy_net.state_dict(),
            "target_state": self.target_net.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "episodes_done": self.episodes_done,
            "epsilon": self.epsilon,
        }
        torch.save(checkpoint, Path(path))

    def load(self, path: str | Path = "snake_dqn.pt") -> bool:
        file_path = Path(path)
        if not file_path.exists():
            return False
        checkpoint = torch.load(file_path, map_location=self.device)
        self.policy_net.load_state_dict(checkpoint["policy_state"])
        self.target_net.load_state_dict(
            checkpoint.get("target_state", checkpoint["policy_state"])
        )
        if "optimizer_state" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer_state"])
        self.episodes_done = int(checkpoint.get("episodes_done", 0))
        self.epsilon = float(checkpoint.get("epsilon", self.epsilon_min))
        self.target_net.eval()
        return True


class GridDQNAgent:
    def __init__(
        self,
        in_channels: int = 3,
        grid_w: int = 20,
        grid_h: int = 20,
        action_dim: int = 3,
        lr: float = 5e-4,
        gamma: float = 0.9,
        batch_size: int = 128,
        memory_size: int = 50_000,
        target_sync_episodes: int = 25,
        epsilon_start: float = 1.0,
        epsilon_min: float = 0.02,
        epsilon_decay_episodes: int = 1200,
        device: str | None = None,
    ):
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.action_dim = action_dim
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_sync_episodes = target_sync_episodes

        self.epsilon = epsilon_start
        self.epsilon_start = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay_episodes = max(1, epsilon_decay_episodes)
        self.episodes_done = 0

        self.policy_net = GridQNetwork(in_channels, grid_w, grid_h, action_dim).to(
            self.device
        )
        self.target_net = GridQNetwork(in_channels, grid_w, grid_h, action_dim).to(
            self.device
        )
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.criterion = nn.MSELoss()
        self.memory: Deque[GridTransition] = deque(maxlen=memory_size)

    def remember(
        self,
        grid: GridState,
        action: Action,
        reward: float,
        next_grid: GridState,
        done: bool,
    ) -> None:
        self.memory.append(
            (grid, int(action), float(reward), next_grid, bool(done))
        )

    def select_action(self, grid: GridState, explore: bool = True) -> Action:
        if explore and random.random() < self.epsilon:
            return Action(random.randrange(self.action_dim))

        grid_t = torch.tensor(
            grid, dtype=torch.float32, device=self.device
        ).unsqueeze(0)
        with torch.no_grad():
            q_values = self.policy_net(grid_t)
            best_idx = int(torch.argmax(q_values, dim=1).item())
        return Action(best_idx)

    def train_step(self) -> float | None:
        if len(self.memory) < self.batch_size:
            return None

        batch = random.sample(self.memory, self.batch_size)
        grids, actions, rewards, next_grids, dones = zip(*batch)

        grids_t = torch.tensor(grids, dtype=torch.float32, device=self.device)
        actions_t = torch.tensor(actions, dtype=torch.long, device=self.device).unsqueeze(1)
        rewards_t = torch.tensor(rewards, dtype=torch.float32, device=self.device).unsqueeze(1)
        next_grids_t = torch.tensor(next_grids, dtype=torch.float32, device=self.device)
        dones_t = torch.tensor(dones, dtype=torch.float32, device=self.device).unsqueeze(1)

        current_q = self.policy_net(grids_t).gather(1, actions_t)
        with torch.no_grad():
            next_q = self.target_net(next_grids_t).max(dim=1, keepdim=True)[0]
            target_q = rewards_t + (1.0 - dones_t) * self.gamma * next_q

        loss = self.criterion(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=5.0)
        self.optimizer.step()
        return float(loss.item())

    def end_episode(self) -> None:
        self.episodes_done += 1
        progress = min(1.0, self.episodes_done / self.epsilon_decay_episodes)
        self.epsilon = self.epsilon_start - progress * (self.epsilon_start - self.epsilon_min)

        if self.episodes_done % self.target_sync_episodes == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

    def save(self, path: str | Path = "snake_dqn_grid.pt") -> None:
        checkpoint = {
            "policy_state": self.policy_net.state_dict(),
            "target_state": self.target_net.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "episodes_done": self.episodes_done,
            "epsilon": self.epsilon,
        }
        torch.save(checkpoint, Path(path))

    def load(self, path: str | Path = "snake_dqn_grid.pt") -> bool:
        file_path = Path(path)
        if not file_path.exists():
            return False
        checkpoint = torch.load(file_path, map_location=self.device)
        self.policy_net.load_state_dict(checkpoint["policy_state"])
        self.target_net.load_state_dict(
            checkpoint.get("target_state", checkpoint["policy_state"])
        )
        if "optimizer_state" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer_state"])
        self.episodes_done = int(checkpoint.get("episodes_done", 0))
        self.epsilon = float(checkpoint.get("epsilon", self.epsilon_min))
        self.target_net.eval()
        return True
