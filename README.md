# rl_games

typical rewards:

SCORE_SCALE    = 0.2    # raw score delta multiplier
LEVEL_BONUS    = 0.0    # reward per level gained
GAME_OVER_PEN  = -50    # penalty on death
SURVIVAL_BONUS = 0.1    # reward per piece placed

HOLE_PEN       = -0.2   # penalty per new hole created
HEIGHT_PEN     = -0.0   # penalty per unit of aggregate height increase
BUMP_PEN       = -0.8   # penalty per unit of bumpiness increase
