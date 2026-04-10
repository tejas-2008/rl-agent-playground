"""
maze/types.py
All shared constants: cell types, actions, rewards, colors.
"""

# ── Cell Types ────────────────────────────────────────────
FREE  = 0
WALL  = 1
START = 2
GOAL  = 3
HOLE  = 4

CELL_SYMBOLS = {FREE: ".", WALL: "#", START: "S", GOAL: "G", HOLE: "H"}

# ── Action Space ─────────────────────────────────────────
UP    = 0
DOWN  = 1
LEFT  = 2
RIGHT = 3

ACTIONS      = [UP, DOWN, LEFT, RIGHT]
ACTION_NAMES = {UP: "↑", DOWN: "↓", LEFT: "←", RIGHT: "→"}
ACTION_LABEL = {UP: "UP", DOWN: "DOWN", LEFT: "LEFT", RIGHT: "RIGHT"}

# Row/col delta per action
DELTAS = {UP: (-1, 0), DOWN: (1, 0), LEFT: (0, -1), RIGHT: (0, 1)}

# ── Reward Space ─────────────────────────────────────────
REWARDS = {
    FREE:  -1.0,
    START: -1.0,
    GOAL:  +10.0,
    HOLE:  -10.0,
    WALL:   0.0,   # unreachable, just a safe default
}

# ── OpenGL render colors (R, G, B) 0..1 ──────────────────
CELL_COLOR = {
    FREE:  (0.13, 0.14, 0.18),   # dark background
    WALL:  (0.08, 0.08, 0.10),   # near-black
    START: (0.22, 0.48, 0.90),   # blue
    GOAL:  (0.18, 0.80, 0.44),   # green
    HOLE:  (0.88, 0.22, 0.22),   # red
}

CELL_BORDER_COLOR = {
    FREE:  (0.22, 0.24, 0.30),
    WALL:  (0.05, 0.05, 0.06),
    START: (0.30, 0.58, 1.00),
    GOAL:  (0.25, 0.92, 0.55),
    HOLE:  (1.00, 0.30, 0.30),
}

AGENT_COLOR       = (0.95, 0.85, 0.15)   # gold
PATH_COLOR        = (0.95, 0.85, 0.15, 0.55)  # semi-transparent gold
ARROW_COLOR       = (0.80, 0.80, 0.90)
VALUE_LOW_COLOR   = (0.78, 0.15, 0.15)   # red  for low V
VALUE_HIGH_COLOR  = (0.15, 0.75, 0.40)   # green for high V
BG_COLOR          = (0.07, 0.07, 0.09)
