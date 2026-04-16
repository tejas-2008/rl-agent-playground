"""maps/grids.py — Predefined grid layouts."""
import numpy as np

FREE=0; WALL=1; START=2; GOAL=3; HOLE=4

MAZE_5x5 = np.array([
    [START, FREE,  FREE,  HOLE,  FREE ],
    [FREE,  WALL,  FREE,  WALL,  FREE ],
    [FREE,  FREE,  FREE,  FREE,  FREE ],
    [FREE,  WALL,  HOLE,  WALL,  FREE ],
    [FREE,  FREE,  FREE,  FREE,  GOAL ],
])

MAZE_7x7 = np.array([
    [START, FREE,  WALL,  FREE,  FREE,  FREE,  FREE ],
    [WALL,  FREE,  WALL,  FREE,  WALL,  WALL,  FREE ],
    [FREE,  FREE,  FREE,  FREE,  WALL,  FREE,  FREE ],
    [FREE,  WALL,  WALL,  HOLE,  WALL,  FREE,  WALL ],
    [FREE,  FREE,  FREE,  FREE,  FREE,  FREE,  WALL ],
    [WALL,  WALL,  FREE,  WALL,  HOLE,  FREE,  FREE ],
    [FREE,  FREE,  FREE,  WALL,  FREE,  FREE,  GOAL ],
])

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

MAZE_10x10 = np.array([
    [START, FREE,  WALL,  FREE,  FREE,  FREE,  WALL,  FREE,  FREE,  FREE ],
    [WALL,  FREE,  WALL,  FREE,  WALL,  FREE,  WALL,  FREE,  WALL,  FREE ],
    [FREE,  FREE,  FREE,  FREE,  WALL,  FREE,  FREE,  FREE,  WALL,  FREE ],
    [FREE,  WALL,  WALL,  WALL,  WALL,  HOLE,  WALL,  WALL,  WALL,  FREE ],
    [WALL,  FREE,  FREE,  FREE,  FREE,  FREE,  FREE,  FREE,  FREE,  FREE ],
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


def randomize_grid(grid, randomize=False):
    if not randomize:
        return grid.copy()
    
    grid_copy = grid.copy()
    rows, cols = grid_copy.shape
    
    # Extract positions of different cell types
    start_pos = np.argwhere(grid_copy == START)
    goal_pos = np.argwhere(grid_copy == GOAL)
    wall_positions = np.argwhere(grid_copy == WALL)
    hole_positions = np.argwhere(grid_copy == HOLE)
    
    # Reset grid to all FREE except START and GOAL
    grid_copy[:] = FREE
    
    # Keep START and GOAL in place
    if len(start_pos) > 0:
        grid_copy[start_pos[0][0], start_pos[0][1]] = START
    if len(goal_pos) > 0:
        grid_copy[goal_pos[0][0], goal_pos[0][1]] = GOAL
    
    # Shuffle wall and hole positions among available free cells
    free_positions = np.argwhere(grid_copy == FREE)
    np.random.shuffle(free_positions)
    
    # Place walls
    num_walls = len(wall_positions)
    for i in range(min(num_walls, len(free_positions))):
        grid_copy[free_positions[i][0], free_positions[i][1]] = WALL
    
    # Place holes
    num_holes = len(hole_positions)
    start_idx = num_walls
    for i in range(min(num_holes, len(free_positions) - start_idx)):
        grid_copy[free_positions[start_idx + i][0], free_positions[start_idx + i][1]] = HOLE
    
    return grid_copy
