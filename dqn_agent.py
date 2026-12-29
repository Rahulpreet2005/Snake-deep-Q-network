from collections import deque
from pathlib import Path
import random
from typing import Deque, List, Sequence, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from snake_game import CHECKPOINT_AI1, CHECKPOINT_AI2, GRID_SIZE, Action

FeatureTransition = Tuple[List[float], int, float, List[float], bool]
GridState = List[List[List[float]]]


def get_device(preferred: str | None = None) -> torch.device:
    if preferred:
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def configure_gpu_backends(device: torch.device) -> None:
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")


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
        in_channels: int = 4,
        grid_w: int = GRID_SIZE,
        grid_h: int = GRID_SIZE,
        output_dim: int = 3,
    ):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
        )
        with torch.no_grad():
            flat_dim = self.conv(
                torch.zeros(1, in_channels, grid_h, grid_w)
            ).numel()
        self.head = nn.Sequential(
            nn.Linear(flat_dim, 256),
            nn.ReLU(),
            nn.Linear(256, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.conv(x).reshape(x.shape[0], -1)
        return self.head(feat)


class DQNAgent:
    """Agente AI 1 (11 feature) - invariato per compatibilità con snake_dqn.pt."""

    def __init__(
        self,
        state_dim: int = 11,
        action_dim: int = 3,
        lr: float = 1e-3,
        gamma: float = 0.9,
        batch_size: int = 256,
        memory_size: int = 100_000,
        target_sync_episodes: int = 25,
        epsilon_start: float = 1.0,
        epsilon_min: float = 0.01,
        epsilon_decay_episodes: int = 600,
        device: str | None = None,
        use_amp: bool = True,
    ):
        self.device = get_device(device)
        configure_gpu_backends(self.device)
        self.use_amp = use_amp and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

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

        state_t = torch.as_tensor(
            state, dtype=torch.float32, device=self.device
        ).unsqueeze(0)
        with torch.inference_mode():
            q_values = self.policy_net(state_t)
            best_idx = int(torch.argmax(q_values, dim=1).item())
        return Action(best_idx)

    def train_step(self) -> float | None:
        if len(self.memory) < self.batch_size:
            return None

        batch = random.sample(self.memory, self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        non_blocking = self.device.type == "cuda"
        states_t = (
            torch.as_tensor(states, dtype=torch.float32).pin_memory()
            if non_blocking
            else torch.as_tensor(states, dtype=torch.float32)
        )
        next_states_t = (
            torch.as_tensor(next_states, dtype=torch.float32).pin_memory()
            if non_blocking
            else torch.as_tensor(next_states, dtype=torch.float32)
        )

        states_t = states_t.to(self.device, non_blocking=non_blocking)
        next_states_t = next_states_t.to(self.device, non_blocking=non_blocking)
        actions_t = torch.as_tensor(actions, dtype=torch.long, device=self.device).unsqueeze(1)
        rewards_t = torch.as_tensor(rewards, dtype=torch.float32, device=self.device).unsqueeze(1)
        dones_t = torch.as_tensor(dones, dtype=torch.float32, device=self.device).unsqueeze(1)

        self.optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=self.use_amp):
            current_q = self.policy_net(states_t).gather(1, actions_t)
            with torch.no_grad():
                next_q = self.target_net(next_states_t).max(dim=1, keepdim=True)[0]
                target_q = rewards_t + (1.0 - dones_t) * self.gamma * next_q
            loss = self.criterion(current_q, target_q)

        if self.use_amp:
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=5.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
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

    def save(self, path: str | Path = CHECKPOINT_AI1) -> None:
        checkpoint = {
            "policy_state": self.policy_net.state_dict(),
            "target_state": self.target_net.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "episodes_done": self.episodes_done,
            "epsilon": self.epsilon,
        }
        torch.save(checkpoint, Path(path))

    def load(self, path: str | Path = CHECKPOINT_AI1) -> bool:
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
    """Agente AI 2 (Double DQN su griglia a 4 canali + Huber loss)."""

    def __init__(
        self,
        in_channels: int = 4,
        grid_w: int = GRID_SIZE,
        grid_h: int = GRID_SIZE,
        action_dim: int = 3,
        lr: float = 3e-4,
        gamma: float = 0.95,
        batch_size: int = 128,
        memory_size: int = 100_000,
        target_sync_episodes: int = 15,
        epsilon_start: float = 1.0,
        epsilon_min: float = 0.02,
        epsilon_decay_episodes: int = 450,
        device: str | None = None,
        use_amp: bool = True,
    ):
        self.device = get_device(device)
        configure_gpu_backends(self.device)
        self.use_amp = use_amp and self.device.type == "cuda"
        self.use_bf16 = (
            self.use_amp
            and hasattr(torch.cuda, "is_bf16_supported")
            and torch.cuda.is_bf16_supported()
        )
        self.amp_dtype = torch.bfloat16 if self.use_bf16 else torch.float16
        self.use_scaler = self.use_amp and not self.use_bf16
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_scaler)
        self.use_channels_last = self.device.type == "cuda"

        self.in_channels = in_channels
        self.grid_w = grid_w
        self.grid_h = grid_h
        self.action_dim = action_dim
        self.gamma = gamma
        self.batch_size = batch_size
        self.memory_size = memory_size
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
        if self.use_channels_last:
            self.policy_net = self.policy_net.to(memory_format=torch.channels_last)
            self.target_net = self.target_net.to(memory_format=torch.channels_last)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        adam_kwargs = {"lr": lr}
        if self.device.type == "cuda":
            adam_kwargs["fused"] = True
        self.optimizer = optim.Adam(self.policy_net.parameters(), **adam_kwargs)
        self.criterion = nn.SmoothL1Loss()

        shape = (memory_size, in_channels, grid_h, grid_w)
        # Replay buffer residente su device (float16 su CUDA ~= 640 MB per 100k transizioni)
        self.buf_dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.states_buf = torch.zeros(shape, dtype=self.buf_dtype, device=self.device)
        self.next_states_buf = torch.zeros(
            shape, dtype=self.buf_dtype, device=self.device
        )
        self.actions_buf = torch.zeros(memory_size, dtype=torch.int64, device=self.device)
        self.rewards_buf = torch.zeros(memory_size, dtype=torch.float32, device=self.device)
        self.dones_buf = torch.zeros(memory_size, dtype=torch.float32, device=self.device)
        self.mem_pos = 0
        self.mem_size = 0

    def remember(
        self,
        grid: GridState | np.ndarray,
        action: Action,
        reward: float,
        next_grid: GridState | np.ndarray,
        done: bool,
    ) -> None:
        idx = self.mem_pos
        self.states_buf[idx].copy_(
            torch.as_tensor(grid, dtype=self.buf_dtype, device=self.device)
        )
        self.next_states_buf[idx].copy_(
            torch.as_tensor(next_grid, dtype=self.buf_dtype, device=self.device)
        )
        self.actions_buf[idx] = int(action)
        self.rewards_buf[idx] = float(reward)
        self.dones_buf[idx] = float(done)

        self.mem_pos = (idx + 1) % self.memory_size
        self.mem_size = min(self.mem_size + 1, self.memory_size)

    def select_action(self, grid: GridState | np.ndarray, explore: bool = True) -> Action:
        if explore and random.random() < self.epsilon:
            return Action(random.randrange(self.action_dim))

        grid_t = torch.as_tensor(
            grid, dtype=torch.float32, device=self.device
        ).unsqueeze(0)
        if self.use_channels_last:
            grid_t = grid_t.to(memory_format=torch.channels_last)
        with torch.inference_mode():
            with torch.amp.autocast(
                "cuda", dtype=self.amp_dtype, enabled=self.use_amp
            ):
                q_values = self.policy_net(grid_t)
            best_idx = int(torch.argmax(q_values, dim=1).item())
        return Action(best_idx)

    def train_step(self, return_loss: bool = False) -> float | None:
        if self.mem_size < self.batch_size:
            return None

        idxs = torch.randint(
            0, self.mem_size, (self.batch_size,), device=self.device
        )
        states_t = self.states_buf[idxs]
        next_states_t = self.next_states_buf[idxs]
        if self.use_channels_last:
            states_t = states_t.to(
                dtype=torch.float32, memory_format=torch.channels_last
            )
            next_states_t = next_states_t.to(
                dtype=torch.float32, memory_format=torch.channels_last
            )
        actions_t = self.actions_buf[idxs].unsqueeze(1)
        rewards_t = self.rewards_buf[idxs].unsqueeze(1)
        dones_t = self.dones_buf[idxs].unsqueeze(1)

        self.optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=self.use_amp):
            current_q = self.policy_net(states_t).gather(1, actions_t)
            with torch.no_grad():
                # Double DQN: policy_net sceglie l'azione, target_net ne valuta il Q-value
                next_actions = self.policy_net(next_states_t).argmax(dim=1, keepdim=True)
                next_q = self.target_net(next_states_t).gather(1, next_actions)
                target_q = rewards_t + (1.0 - dones_t) * self.gamma * next_q
            loss = self.criterion(current_q, target_q)

        if self.use_scaler:
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=5.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            loss.backward()
            nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=5.0)
            self.optimizer.step()

        return float(loss.item()) if return_loss else None

    def end_episode(self) -> None:
        self.episodes_done += 1
        progress = min(1.0, self.episodes_done / self.epsilon_decay_episodes)
        self.epsilon = self.epsilon_start - progress * (self.epsilon_start - self.epsilon_min)

        if self.episodes_done % self.target_sync_episodes == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

    def save(self, path: str | Path = CHECKPOINT_AI2) -> None:
        checkpoint = {
            "policy_state": self.policy_net.state_dict(),
            "target_state": self.target_net.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "episodes_done": self.episodes_done,
            "epsilon": self.epsilon,
            "in_channels": self.in_channels,
            "grid_w": self.grid_w,
            "grid_h": self.grid_h,
        }
        torch.save(checkpoint, Path(path))

    def load(self, path: str | Path = CHECKPOINT_AI2) -> bool:
        file_path = Path(path)
        if not file_path.exists():
            return False
        checkpoint = torch.load(file_path, map_location=self.device)
        if (
            checkpoint.get("in_channels", self.in_channels) != self.in_channels
            or checkpoint.get("grid_w", self.grid_w) != self.grid_w
            or checkpoint.get("grid_h", self.grid_h) != self.grid_h
        ):
            return False
        try:
            self.policy_net.load_state_dict(checkpoint["policy_state"])
            self.target_net.load_state_dict(
                checkpoint.get("target_state", checkpoint["policy_state"])
            )
            if "optimizer_state" in checkpoint:
                self.optimizer.load_state_dict(checkpoint["optimizer_state"])
        except RuntimeError:
            return False
        self.episodes_done = int(checkpoint.get("episodes_done", 0))
        self.epsilon = float(checkpoint.get("epsilon", self.epsilon_min))
        self.target_net.eval()
        return True



"""
class GridQNetwork(nn.Module):
    def __init__(
        self,
        in_channels: int = 4,
        grid_w: int = GRID_SIZE,
        grid_h: int = GRID_SIZE,
        output_dim: int = 3,
    ):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
        )
        with torch.no_grad():
            flat_dim = self.conv(
                torch.zeros(1, in_channels, grid_h, grid_w)
            ).numel()
        self.head = nn.Sequential(
            nn.Linear(flat_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.conv(x).reshape(x.shape[0], -1)
        return self.head(feat)

"""