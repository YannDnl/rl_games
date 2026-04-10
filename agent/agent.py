from tetris.game import Game
from agent.mind import BaseMind, GameState, decode_action


class Agent:
    """
    Bridges the Game and a Mind for piece-level decisions.

    The mind is called once when a new piece spawns. It returns a flat action
    index encoding (rotation, x_col). The agent then rotates and moves the
    piece, then hard-drops it. A visual delay is inserted before the drop so
    the placement is visible on screen.
    """

    def __init__(self, game: Game, mind: BaseMind, action_delay: int = 6):
        """
        action_delay: frames to wait after positioning before hard-dropping.
        """
        self.game = game
        self.mind = mind
        self.action_delay = action_delay

        self._prev_piece_id = id(game.current)
        self._decided   = False   # have we positioned the current piece?
        self._wait      = 0       # countdown before hard-drop

    def _build_state(self) -> GameState:
        g = self.game
        return GameState(
            board=g.board,
            current_name=g.current.name,
            next_name=g.next.name,
        )

    def _place(self, action: int):
        """Rotate and translate the current piece to the desired position."""
        rotation, x_col = decode_action(action)
        g = self.game

        target_rot = rotation % 4
        for _ in range(4):
            if g.current.rotation_index == target_rot:
                break
            g.rotate(1)

        dx = x_col - g.current.x
        direction = 1 if dx > 0 else -1
        for _ in range(abs(dx)):
            g.move(direction)

    def step(self):
        """Call once per frame."""
        if self.game.game_over:
            return

        current_id = id(self.game.current)

        # New piece spawned — decide placement immediately
        if current_id != self._prev_piece_id:
            self._prev_piece_id = current_id
            self._decided = False
            self._wait = self.action_delay

        if not self._decided:
            state  = self._build_state()
            action = self.mind.decide(state)
            self._place(action)
            self._decided = True

        # Wait a few frames so the player can see the positioned piece
        if self._wait > 0:
            self._wait -= 1
        else:
            self.game.hard_drop()
