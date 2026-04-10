import random
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from tetris.constants import BOARD_WIDTH, BOARD_HEIGHT


@dataclass
class GameState:
    board: List[List[Optional[Tuple]]]  # BOARD_HEIGHT x BOARD_WIDTH, None or color
    current_name: str                   # piece type e.g. "T"
    next_name: str


# Action space: rotation (0-3) × column (0-9) = 40 discrete actions
N_ROTATIONS = 4
N_COLS      = BOARD_WIDTH   # 10
N_ACTIONS   = N_ROTATIONS * N_COLS  # 40


def decode_action(a: int) -> Tuple[int, int]:
    """Return (rotation, x_col) from a flat action index."""
    return divmod(a, N_COLS)


# Observation space constants
PIECE_NAMES = ["I", "O", "T", "S", "Z", "J", "L"]
BOARD_DIM   = BOARD_WIDTH * BOARD_HEIGHT  # 200
META_DIM    = len(PIECE_NAMES) * 2        # 14  (current + next piece one-hot)
OBS_DIM     = BOARD_DIM + META_DIM        # 214


def state_to_obs(state: GameState) -> np.ndarray:
    board = np.array(
        [[1.0 if cell is not None else 0.0 for cell in row] for row in state.board],
        dtype=np.float32,
    ).flatten()

    piece_oh = np.zeros(len(PIECE_NAMES), dtype=np.float32)
    piece_oh[PIECE_NAMES.index(state.current_name)] = 1.0

    next_oh = np.zeros(len(PIECE_NAMES), dtype=np.float32)
    next_oh[PIECE_NAMES.index(state.next_name)] = 1.0

    return np.concatenate([board, piece_oh, next_oh])


# ---------------------------------------------------------------------------
# Shared actor-critic mixin
# ---------------------------------------------------------------------------

class _ActorCriticBase(nn.Module):
    """Shared act/evaluate logic; subclasses only need to implement forward."""

    def act(self, obs: torch.Tensor):
        """Sample action; returns (action, log_prob, value)."""
        logits, value = self(obs)
        dist = torch.distributions.Categorical(logits=logits)
        action = dist.sample()
        return action, dist.log_prob(action), value

    def evaluate(self, obs: torch.Tensor, actions: torch.Tensor):
        """Returns (log_probs, values, entropy) for a batch."""
        logits, values = self(obs)
        dist = torch.distributions.Categorical(logits=logits)
        return dist.log_prob(actions), values, dist.entropy()


# ---------------------------------------------------------------------------
# MLP architecture  (~124k params)
# ---------------------------------------------------------------------------

class ActorCritic(_ActorCriticBase):
    def __init__(self, obs_dim: int = OBS_DIM, n_actions: int = N_ACTIONS, hidden: int = 256):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden),  nn.ReLU(),
        )
        self.policy_head = nn.Linear(hidden, n_actions)
        self.value_head  = nn.Linear(hidden, 1)

    def forward(self, obs: torch.Tensor):
        x = self.shared(obs)
        return self.policy_head(x), self.value_head(x).squeeze(-1)


# ---------------------------------------------------------------------------
# CNN + global avg pool architecture
# ---------------------------------------------------------------------------

class ActorCriticCNN(_ActorCriticBase):
    """
    Splits the observation into:
      - board  (200) → reshaped to (1, 20, 10) → two conv layers → global avg pool → 64
      - meta   ( 14) → current piece one-hot (7) + next piece one-hot (7)
    Concatenated (78) → two FC layers → policy / value heads.
    """

    def __init__(self, n_actions: int = N_ACTIONS, hidden: int = 256):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1), nn.ReLU(),  # (32, 20, 10)
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(), # (64, 20, 10)
        )
        # global avg pool collapses (64, 20, 10) → 64
        conv_out = 64 + META_DIM  # 78

        self.fc = nn.Sequential(
            nn.Linear(conv_out, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden),   nn.ReLU(),
        )
        self.policy_head = nn.Linear(hidden, n_actions)
        self.value_head  = nn.Linear(hidden, 1)

    def forward(self, obs: torch.Tensor):
        board = obs[:, :BOARD_DIM].view(-1, 1, BOARD_HEIGHT, BOARD_WIDTH)
        meta  = obs[:, BOARD_DIM:]

        board_feat = self.conv(board).mean(dim=(-2, -1))  # global avg pool
        x = torch.cat([board_feat, meta], dim=1)
        x = self.fc(x)
        return self.policy_head(x), self.value_head(x).squeeze(-1)


# ---------------------------------------------------------------------------
# Minds
# ---------------------------------------------------------------------------

class BaseMind:
    def decide(self, state: GameState) -> int:
        """Return a flat action index (rotation * N_COLS + x_col)."""
        raise NotImplementedError


class RandomMind(BaseMind):
    """Picks a random placement each piece."""

    def decide(self, state: GameState) -> int:
        return random.randrange(N_ACTIONS)


class PPOMind(BaseMind):
    """Runs a trained PPO model (greedy inference). Supports both MLP and CNN."""

    def __init__(self, checkpoint_path: str, device: str = "cpu"):
        self.device = torch.device(device)
        ckpt = torch.load(checkpoint_path, map_location=self.device)
        arch = ckpt.get("arch", "mlp")
        self.model = ActorCriticCNN() if arch == "cnn" else ActorCritic()
        self.model = self.model.to(self.device)
        self.model.load_state_dict(ckpt["model"])
        self.model.eval()

    def decide(self, state: GameState) -> int:
        obs = state_to_obs(state)
        obs_t = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            logits, _ = self.model(obs_t)
        return logits.argmax(dim=-1).item()
