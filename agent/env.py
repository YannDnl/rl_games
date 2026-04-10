import numpy as np
import gymnasium as gym
from gymnasium import spaces

from tetris.game import Game
from tetris.constants import BOARD_WIDTH, BOARD_HEIGHT
from agent.mind import GameState, N_ACTIONS, OBS_DIM, decode_action, state_to_obs


# Reward shaping weights
SCORE_SCALE    = 0.2    # raw score delta multiplier
LEVEL_BONUS    = 0.0    # reward per level gained
GAME_OVER_PEN  = -50    # penalty on death
SURVIVAL_BONUS = 0.1    # reward per piece placed

# Shaping — applied at every piece placement
HOLE_PEN       = -0.2   # penalty per new hole created
HEIGHT_PEN     = -0.0   # penalty per unit of aggregate height increase
BUMP_PEN       = -0.8   # penalty per unit of bumpiness increase


class TetrisEnv(gym.Env):
    """Headless Tetris environment: one action per piece (rotation × column)."""

    metadata = {"render_modes": []}

    def __init__(self):
        super().__init__()
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(OBS_DIM,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(N_ACTIONS)
        self.game = Game()
        self._prev_holes, self._prev_height, self._prev_bump = self._board_stats()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.game = Game()
        self._prev_holes, self._prev_height, self._prev_bump = self._board_stats()
        return state_to_obs(self._state()), {}

    def step(self, action: int):
        prev_score = self.game.score
        prev_level = self.game.level

        rotation, x_col = decode_action(int(action))

        # Apply the chosen rotation
        piece = self.game.current
        target_rot = rotation % 4
        for _ in range(4):
            if piece.rotation_index == target_rot:
                break
            self.game.rotate(1)

        # Move to the chosen column
        dx = x_col - self.game.current.x
        direction = 1 if dx > 0 else -1
        for _ in range(abs(dx)):
            self.game.move(direction)

        # Hard drop to place the piece
        self.game.hard_drop()
        self.game.update()

        terminated = self.game.game_over
        reward = self._reward(prev_score, prev_level, terminated)
        obs = state_to_obs(self._state())
        return obs, reward, terminated, False, {}

    # ------------------------------------------------------------------
    # Board analysis
    # ------------------------------------------------------------------

    def _board_stats(self):
        board = self.game.board
        heights = []
        for col in range(BOARD_WIDTH):
            for row in range(BOARD_HEIGHT):
                if board[row][col] is not None:
                    heights.append(BOARD_HEIGHT - row)
                    break
            else:
                heights.append(0)

        holes = sum(
            1
            for col in range(BOARD_WIDTH)
            for row in range(1, BOARD_HEIGHT)
            if board[row][col] is None
            and any(board[r][col] is not None for r in range(row))
        )
        aggregate_height = sum(heights)
        bumpiness = sum(abs(heights[c] - heights[c + 1]) for c in range(BOARD_WIDTH - 1))
        return holes, aggregate_height, bumpiness

    # ------------------------------------------------------------------
    # Reward
    # ------------------------------------------------------------------

    def _reward(self, prev_score: int, prev_level: int, terminated: bool) -> float:
        reward = (self.game.score - prev_score) * SCORE_SCALE
        reward += (self.game.level - prev_level) * LEVEL_BONUS
        reward += GAME_OVER_PEN if terminated else 0.0
        reward += SURVIVAL_BONUS

        holes, height, bump = self._board_stats()
        reward += (holes  - self._prev_holes)  * HOLE_PEN
        reward += (height - self._prev_height) * HEIGHT_PEN
        reward += (bump   - self._prev_bump)   * BUMP_PEN
        self._prev_holes, self._prev_height, self._prev_bump = holes, height, bump

        return reward

    def _state(self) -> GameState:
        g = self.game
        return GameState(
            board=g.board,
            current_name=g.current.name,
            next_name=g.next.name,
        )
