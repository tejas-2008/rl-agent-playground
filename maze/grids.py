"""
maze/grids.py
Predefined grid layouts. Add your own here.

Convention: each constant is a 2-D np.ndarray of cell types from maze.types.
"""

import numpy as np
from maze.types import FREE, WALL, START, GOAL, HOLE

# ── 5×5 default maze ────────────────────────────────────────────────────────
MAZE_5x5 = np.array([
    [START, FREE,  FREE,  HOLE,  FREE ],
    [FREE,  WALL,  FREE,  WALL,  FREE ],
    [FREE,  FREE,  FREE,  FREE,  FREE ],
    [FREE,  WALL,  HOLE,  WALL,  FREE ],
    [FREE,  FREE,  FREE,  FREE,  GOAL ],
])

# ── 7×7 winding corridor ────────────────────────────────────────────────────
MAZE_7x7 = np.array([
    [START, FREE,  WALL,  FREE,  FREE,  FREE,  FREE ],
    [WALL,  FREE,  WALL,  FREE,  WALL,  WALL,  FREE ],
    [FREE,  FREE,  FREE,  FREE,  WALL,  FREE,  FREE ],
    [FREE,  WALL,  WALL,  HOLE,  WALL,  FREE,  WALL ],
    [FREE,  FREE,  FREE,  FREE,  FREE,  FREE,  WALL ],
    [WALL,  WALL,  FREE,  WALL,  HOLE,  FREE,  FREE ],
    [FREE,  FREE,  FREE,  WALL,  FREE,  FREE,  GOAL ],
])

# ── 8×8 open field with scattered obstacles ─────────────────────────────────
MAZE_8x8 = np.array([
    [START, FREE,  FREE,  FREE,  FREE,  FREE,  FREE,  FREE ],
    [FREE,  WALL,  WALL,  FREE,  WALL,  FREE,  WALL,  FREE ],
    [FREE,  FREE,  FREE,  FREE,  WALL,  FREE,  FREE,  FREE ],
    [FREE,  WALL,  FREE,  HOLE,  FREE,  FREE,  WALL,  FREE ],
    [FREE,  FREE,  FREE,  WALL,  FREE,  HOLE,  FREE,  FREE ],
    [FREE,  WALL,  FREE,  FREE,  FREE,  WALL,  FREE,  FREE ],
    [FREE,  FREE,  HOLE,  FREE,  WALL,  FREE,  WALL,  FREE ],
    [FREE,  FREE,  FREE,  FREE,  FREE,  FREE,  FREE,  GOAL ],
])

# ── 10×10 complex labyrinth ──────────────────────────────────────────────────
MAZE_10x10 = np.array([
    [START, FREE,  WALL,  FREE,  FREE,  FREE,  WALL,  FREE,  FREE,  FREE ],
    [WALL,  FREE,  WALL,  FREE,  WALL,  FREE,  WALL,  FREE,  WALL,  FREE ],
    [FREE,  FREE,  FREE,  FREE,  WALL,  FREE,  FREE,  FREE,  WALL,  FREE ],
    [FREE,  WALL,  WALL,  WALL,  WALL,  HOLE,  WALL,  WALL,  WALL,  FREE ],
    [FREE,  FREE,  FREE,  FREE,  FREE,  FREE,  FREE,  FREE,  FREE,  FREE ],
    [FREE,  WALL,  FREE,  WALL,  WALL,  WALL,  FREE,  WALL,  FREE,  WALL ],
    [FREE,  WALL,  FREE,  FREE,  HOLE,  FREE,  FREE,  FREE,  FREE,  FREE ],
    [FREE,  WALL,  WALL,  WALL,  WALL,  FREE,  WALL,  WALL,  WALL,  FREE ],
    [FREE,  FREE,  FREE,  FREE,  FREE,  FREE,  FREE,  FREE,  WALL,  FREE ],
    [HOLE,  WALL,  FREE,  WALL,  FREE,  HOLE,  WALL,  FREE,  FREE,  GOAL ],
])

GRIDS = {
    "5x5":   MAZE_5x5,
    "7x7":   MAZE_7x7,
    "8x8":   MAZE_8x8,
    "10x10": MAZE_10x10,
}
