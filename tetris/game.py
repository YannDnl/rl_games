from tetris.pieces import Piece
from tetris.constants import (
    BOARD_WIDTH, BOARD_HEIGHT,
    LINE_POINTS, LINES_PER_LEVEL, LEVEL_SPEEDS, DEFAULT_SPEED,
)


class Game:
    def __init__(self):
        self.reset()

    def reset(self):
        self.board = [[None] * BOARD_WIDTH for _ in range(BOARD_HEIGHT)]
        self.current = Piece()
        self.next = Piece()
        self.score = 0
        self.lines_cleared = 0
        self.level = 1
        self.game_over = False
        self.fall_counter = 0
        self._place_failed = False

    # ------------------------------------------------------------------
    # Collision
    # ------------------------------------------------------------------

    def _valid(self, piece, dx=0, dy=0, rotation_index=None):
        for row, col in piece.cells(dx, dy, rotation_index):
            if col < 0 or col >= BOARD_WIDTH:
                return False
            if row >= BOARD_HEIGHT:
                return False
            if row >= 0 and self.board[row][col] is not None:
                return False
        return True

    # ------------------------------------------------------------------
    # Ghost piece
    # ------------------------------------------------------------------

    def ghost_y(self):
        dy = 0
        while self._valid(self.current, dy=dy + 1):
            dy += 1
        return self.current.y + dy

    # ------------------------------------------------------------------
    # Player actions
    # ------------------------------------------------------------------

    def move(self, dx):
        if self._valid(self.current, dx=dx):
            self.current.x += dx

    def rotate(self, direction=1):
        new_rot = self.current.rotated(direction)
        # Try basic rotation, then wall-kick offsets
        for dx in (0, -1, 1, -2, 2):
            if self._valid(self.current, dx=dx, rotation_index=new_rot):
                self.current.x += dx
                self.current.rotation_index = new_rot
                return

    def hard_drop(self):
        dy = 0
        while self._valid(self.current, dy=dy + 1):
            dy += 1
        self.current.y += dy
        self._lock_piece()

    def soft_drop(self):
        """Move down one row; returns True if moved, False if locked."""
        if self._valid(self.current, dy=1):
            self.current.y += 1
            return True
        self._lock_piece()
        return False

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _lock_piece(self):
        for row, col in self.current.cells():
            if row < 0:
                self.game_over = True
                return
            self.board[row][col] = self.current.color

        cleared = self._clear_lines()
        self._update_score(cleared)
        self.current = self.next
        self.next = Piece()
        # Check if new piece immediately collides
        if not self._valid(self.current):
            self.game_over = True

    def _clear_lines(self):
        full = [r for r in range(BOARD_HEIGHT) if all(self.board[r])]
        for r in full:
            del self.board[r]
            self.board.insert(0, [None] * BOARD_WIDTH)
        return len(full)

    def _update_score(self, cleared):
        if cleared:
            self.score += LINE_POINTS.get(cleared, 0) * self.level
            self.lines_cleared += cleared
            self.level = self.lines_cleared // LINES_PER_LEVEL + 1

    # ------------------------------------------------------------------
    # Game loop update (call once per frame)
    # ------------------------------------------------------------------

    def update(self):
        if self.game_over:
            return
        speed = LEVEL_SPEEDS.get(self.level, DEFAULT_SPEED)
        self.fall_counter += 1
        if self.fall_counter >= speed:
            self.fall_counter = 0
            self.soft_drop()
