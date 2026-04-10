import random
from tetris.constants import PIECE_COLORS

# Each piece is a list of rotation states.
# Each rotation state is a list of rows (list of 0/1).
SHAPES = {
    "I": [
        [[0, 0, 0, 0],
         [1, 1, 1, 1],
         [0, 0, 0, 0],
         [0, 0, 0, 0]],
        [[0, 0, 1, 0],
         [0, 0, 1, 0],
         [0, 0, 1, 0],
         [0, 0, 1, 0]],
        [[0, 0, 0, 0],
         [0, 0, 0, 0],
         [1, 1, 1, 1],
         [0, 0, 0, 0]],
        [[0, 1, 0, 0],
         [0, 1, 0, 0],
         [0, 1, 0, 0],
         [0, 1, 0, 0]],
    ],
    "O": [
        [[1, 1],
         [1, 1]],
    ],
    "T": [
        [[0, 1, 0],
         [1, 1, 1],
         [0, 0, 0]],
        [[1, 0],
         [1, 1],
         [1, 0]],
        [[1, 1, 1],
         [0, 1, 0],
         [0, 0, 0]],
        [[0, 1],
         [1, 1],
         [0, 1]],
    ],
    "S": [
        [[0, 1, 1],
         [1, 1, 0],
         [0, 0, 0]],
        [[1, 0],
         [1, 1],
         [0, 1]],
        [[0, 0, 0],
         [0, 1, 1],
         [1, 1, 0]],
        [[1, 0],
         [1, 1],
         [0, 1]],
    ],
    "Z": [
        [[1, 1, 0],
         [0, 1, 1],
         [0, 0, 0]],
        [[0, 1],
         [1, 1],
         [1, 0]],
        [[0, 0, 0],
         [1, 1, 0],
         [0, 1, 1]],
        [[0, 1],
         [1, 1],
         [1, 0]],
    ],
    "J": [
        [[1, 0, 0],
         [1, 1, 1],
         [0, 0, 0]],
        [[1, 1],
         [1, 0],
         [1, 0]],
        [[1, 1, 1],
         [0, 0, 1],
         [0, 0, 0]],
        [[0, 1],
         [0, 1],
         [1, 1]],
    ],
    "L": [
        [[0, 0, 1],
         [1, 1, 1],
         [0, 0, 0]],
        [[1, 0],
         [1, 0],
         [1, 1]],
        [[1, 1, 1],
         [1, 0, 0],
         [0, 0, 0]],
        [[1, 1],
         [0, 1],
         [0, 1]],
    ],
}

PIECE_NAMES = list(SHAPES.keys())


class Piece:
    def __init__(self, name=None):
        self.name = name or random.choice(PIECE_NAMES)
        self.color = PIECE_COLORS[self.name]
        self.rotations = SHAPES[self.name]
        self.rotation_index = 0
        self.x = 3  # starting column
        self.y = 0  # starting row

    @property
    def matrix(self):
        return self.rotations[self.rotation_index]

    def rotated(self, direction=1):
        """Return rotation index after rotating (does not mutate)."""
        return (self.rotation_index + direction) % len(self.rotations)

    def cells(self, dx=0, dy=0, rotation_index=None):
        """Return list of (row, col) occupied by this piece with optional offset."""
        if rotation_index is None:
            rotation_index = self.rotation_index
        mat = self.rotations[rotation_index]
        result = []
        for r, row in enumerate(mat):
            for c, val in enumerate(row):
                if val:
                    result.append((self.y + r + dy, self.x + c + dx))
        return result
