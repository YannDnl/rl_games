# Board dimensions
BOARD_WIDTH = 10
BOARD_HEIGHT = 20
CELL_SIZE = 75

# Window
SIDEBAR_WIDTH = 450
WINDOW_WIDTH = BOARD_WIDTH * CELL_SIZE + SIDEBAR_WIDTH
WINDOW_HEIGHT = BOARD_HEIGHT * CELL_SIZE

FPS = 60

# Colors (R, G, B)
BLACK      = (0,   0,   0)
WHITE      = (255, 255, 255)
GRAY       = (40,  40,  40)
DARK_GRAY  = (20,  20,  20)
LIGHT_GRAY = (100, 100, 100)

PIECE_COLORS = {
    "I": (0,   240, 240),
    "O": (240, 240, 0),
    "T": (160, 0,   240),
    "S": (0,   240, 0),
    "Z": (240, 0,   0),
    "J": (0,   0,   240),
    "L": (240, 160, 0),
}

GHOST_ALPHA = 60  # transparency of ghost piece (0-255)

# Fall speeds in frames between automatic drops
LEVEL_SPEEDS = {
    1: 48, 2: 43, 3: 38, 4: 33, 5: 28,
    6: 23, 7: 18, 8: 13, 9: 8, 10: 6,
}
DEFAULT_SPEED = 48

# Scoring (points per lines cleared at once)
LINE_POINTS = {1: 100, 2: 300, 3: 500, 4: 800}
LINES_PER_LEVEL = 10
