import numpy as np
import gymnasium as gym
from gymnasium import spaces

from tetris.game import Game
from tetris.constants import BOARD_WIDTH, BOARD_HEIGHT
from agent.mind import GameState, N_ACTIONS, OBS_DIM, decode_action, state_to_obs


# Reward shaping defaults
SCORE_SCALE    = 0.1    # raw score delta multiplier
LEVEL_BONUS    = 0.0    # reward per level gained
GAME_OVER_PEN  = 0      # penalty on death
SURVIVAL_BONUS = 0.1    # reward per piece placed
HOLE_PEN       = -0.0   # penalty per new hole created
HEIGHT_PEN     = -0.0   # penalty per unit of aggregate height increase
BUMP_PEN       = -0.0   # penalty per unit of bumpiness increase


class TetrisEnv(gym.Env):
    """Headless Tetris environment: one action per piece (rotation × column)."""

    metadata = {"render_modes": []}

    def __init__(self,
                 score_scale=SCORE_SCALE,
                 level_bonus=LEVEL_BONUS,
                 game_over_pen=GAME_OVER_PEN,
                 survival_bonus=SURVIVAL_BONUS,
                 hole_pen=HOLE_PEN,
                 height_pen=HEIGHT_PEN,
                 bump_pen=BUMP_PEN):
        super().__init__()
        self.score_scale    = score_scale
        self.level_bonus    = level_bonus
        self.game_over_pen  = game_over_pen
        self.survival_bonus = survival_bonus
        self.hole_pen       = hole_pen
        self.height_pen     = height_pen
        self.bump_pen       = bump_pen

        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(OBS_DIM,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(N_ACTIONS)
        self.game = Game()
        self._prev_holes, self._prev_height, self._prev_bump = self._board_stats()
        self.last_episode_score = 0  # survives auto-reset, readable from training loop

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
        if terminated:
            self.last_episode_score = self.game.score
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
        reward = (self.game.score - prev_score) * self.score_scale
        reward += (self.game.level - prev_level) * self.level_bonus
        reward += self.game_over_pen if terminated else 0.0
        reward += self.survival_bonus

        holes, height, bump = self._board_stats()
        reward += (holes  - self._prev_holes)  * self.hole_pen
        reward += (height - self._prev_height) * self.height_pen
        reward += (bump   - self._prev_bump)   * self.bump_pen
        self._prev_holes, self._prev_height, self._prev_bump = holes, height, bump

        return reward

    def _state(self) -> GameState:
        g = self.game
        return GameState(
            board=g.board,
            current_name=g.current.name,
            next_name=g.next.name,
        )
