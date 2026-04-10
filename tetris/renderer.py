import pygame
from tetris.constants import (
    BOARD_WIDTH, BOARD_HEIGHT, CELL_SIZE,
    SIDEBAR_WIDTH, WINDOW_WIDTH, WINDOW_HEIGHT,
    BLACK, WHITE, GRAY, DARK_GRAY, LIGHT_GRAY, GHOST_ALPHA,
)

BOARD_X = 0  # pixel x-offset of the board
BOARD_Y = 0


class Renderer:
    def __init__(self, screen: pygame.Surface):
        self.screen = screen
        self.font_large = pygame.font.SysFont("monospace", 60, bold=True)
        self.font_small = pygame.font.SysFont("monospace", 45)

    # ------------------------------------------------------------------
    # Main draw call
    # ------------------------------------------------------------------

    def draw(self, game, cum_reward: float = None):
        self.screen.fill(DARK_GRAY)
        self._draw_board(game)
        self._draw_ghost(game)
        self._draw_current(game)
        self._draw_grid()
        self._draw_sidebar(game, cum_reward)
        if game.game_over:
            self._draw_game_over()

    # ------------------------------------------------------------------
    # Board
    # ------------------------------------------------------------------

    def _draw_board(self, game):
        for row in range(BOARD_HEIGHT):
            for col in range(BOARD_WIDTH):
                color = game.board[row][col]
                rect = self._cell_rect(row, col)
                if color:
                    pygame.draw.rect(self.screen, color, rect)
                    pygame.draw.rect(self.screen, BLACK, rect, 1)
                else:
                    pygame.draw.rect(self.screen, GRAY, rect)
                    pygame.draw.rect(self.screen, DARK_GRAY, rect, 1)

    def _draw_grid(self):
        for col in range(BOARD_WIDTH + 1):
            x = BOARD_X + col * CELL_SIZE
            pygame.draw.line(self.screen, DARK_GRAY, (x, BOARD_Y), (x, BOARD_Y + BOARD_HEIGHT * CELL_SIZE))
        for row in range(BOARD_HEIGHT + 1):
            y = BOARD_Y + row * CELL_SIZE
            pygame.draw.line(self.screen, DARK_GRAY, (BOARD_X, y), (BOARD_X + BOARD_WIDTH * CELL_SIZE, y))

    # ------------------------------------------------------------------
    # Pieces
    # ------------------------------------------------------------------

    def _draw_current(self, game):
        piece = game.current
        for row, col in piece.cells():
            if row >= 0:
                rect = self._cell_rect(row, col)
                pygame.draw.rect(self.screen, piece.color, rect)
                pygame.draw.rect(self.screen, BLACK, rect, 1)

    def _draw_ghost(self, game):
        ghost_y = game.ghost_y()
        piece = game.current
        ghost_surface = pygame.Surface((CELL_SIZE, CELL_SIZE), pygame.SRCALPHA)
        ghost_surface.fill((*piece.color, GHOST_ALPHA))
        for row, col in piece.cells():
            dy = ghost_y - piece.y
            ghost_row = row + dy
            if ghost_row >= 0 and ghost_row != row:
                rect = self._cell_rect(ghost_row, col)
                self.screen.blit(ghost_surface, rect)

    def _draw_piece_preview(self, piece, origin_x, origin_y):
        mat = piece.matrix
        for r, row in enumerate(mat):
            for c, val in enumerate(row):
                if val:
                    rect = pygame.Rect(
                        origin_x + c * CELL_SIZE,
                        origin_y + r * CELL_SIZE,
                        CELL_SIZE - 1,
                        CELL_SIZE - 1,
                    )
                    pygame.draw.rect(self.screen, piece.color, rect)
                    pygame.draw.rect(self.screen, BLACK, rect, 1)

    # ------------------------------------------------------------------
    # Sidebar
    # ------------------------------------------------------------------

    def _draw_sidebar(self, game, cum_reward: float = None):
        sx = BOARD_WIDTH * CELL_SIZE + 10  # sidebar left edge with padding

        # Next piece
        self._label(sx, (WINDOW_HEIGHT * 20)//700, "NEXT")
        self._draw_piece_preview(game.next, sx, (WINDOW_HEIGHT * 50)//700)

        # Score
        self._label(sx, (WINDOW_HEIGHT * 200)//700, "SCORE")
        self._value(sx, (WINDOW_HEIGHT * 228)//700, str(game.score))

        # Level
        self._label(sx, (WINDOW_HEIGHT * 290)//700, "LEVEL")
        self._value(sx, (WINDOW_HEIGHT * 318)//700, str(game.level))

        # Lines
        self._label(sx, (WINDOW_HEIGHT * 380)//700, "LINES")
        self._value(sx, (WINDOW_HEIGHT * 408)//700, str(game.lines_cleared))

        # Cumulative reward
        if cum_reward is not None:
            self._label(sx, (WINDOW_HEIGHT * 460)//700, "REWARD")
            self._value(sx, (WINDOW_HEIGHT * 488)//700, f"{cum_reward:.1f}")

        # Controls hint
        hints = ["← → move", "↑ rotate", "↓ soft drop", "space hard drop", "R restart"]
        for i, hint in enumerate(hints):
            surf = self.font_small.render(hint, True, LIGHT_GRAY)
            self.screen.blit(surf, (sx, WINDOW_HEIGHT - (WINDOW_HEIGHT * 140)//700 + i * (WINDOW_HEIGHT * 22)//700))

    def _label(self, x, y, text):
        surf = self.font_small.render(text, True, LIGHT_GRAY)
        self.screen.blit(surf, (x, y))

    def _value(self, x, y, text):
        surf = self.font_large.render(text, True, WHITE)
        self.screen.blit(surf, (x, y))

    # ------------------------------------------------------------------
    # Game over overlay
    # ------------------------------------------------------------------

    def _draw_game_over(self):
        overlay = pygame.Surface((BOARD_WIDTH * CELL_SIZE, BOARD_HEIGHT * CELL_SIZE), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 160))
        self.screen.blit(overlay, (BOARD_X, BOARD_Y))

        msg1 = self.font_large.render("GAME OVER", True, WHITE)
        msg2 = self.font_small.render("Press R to restart", True, LIGHT_GRAY)
        cx = BOARD_X + (BOARD_WIDTH * CELL_SIZE) // 2
        cy = BOARD_Y + (BOARD_HEIGHT * CELL_SIZE) // 2
        self.screen.blit(msg1, msg1.get_rect(center=(cx, cy - (WINDOW_HEIGHT * 20)//700)))
        self.screen.blit(msg2, msg2.get_rect(center=(cx, cy + (WINDOW_HEIGHT * 20)//700)))

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _cell_rect(self, row, col):
        return pygame.Rect(
            BOARD_X + col * CELL_SIZE,
            BOARD_Y + row * CELL_SIZE,
            CELL_SIZE - 1,
            CELL_SIZE - 1,
        )
