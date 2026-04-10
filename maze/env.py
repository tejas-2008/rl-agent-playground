"""
maze/env.py
GridMaze MDP environment.
"""

from __future__ import annotations
import numpy as np
from maze.types import (
    WALL, GOAL, HOLE, START, FREE,
    ACTIONS, DELTAS, REWARDS, CELL_SYMBOLS, ACTION_NAMES
)


class GridMaze:
    """
    A configurable grid-world MDP.

    Parameters
    ----------
    grid       : 2-D np.ndarray of cell-type integers
    gamma      : discount factor  (default 0.9)
    slip_prob  : probability of a uniformly random action instead of chosen one
                 (0 = fully deterministic)
    """

    def __init__(self, grid: np.ndarray, gamma: float = 0.9, slip_prob: float = 0.0):
        self.grid      = grid.copy()
        self.gamma     = gamma
        self.slip_prob = slip_prob
        self.rows, self.cols = grid.shape

        # ── State space: every non-wall cell ─────────────────
        self.states: list[tuple] = [
            (r, c)
            for r in range(self.rows)
            for c in range(self.cols)
            if grid[r, c] != WALL
        ]
        self.n_states  = len(self.states)
        self.state_idx = {s: i for i, s in enumerate(self.states)}

        # ── Start & terminals ────────────────────────────────
        starts = [(r, c) for r, c in self.states if grid[r, c] == START]
        assert len(starts) == 1, "Grid must have exactly one START cell."
        self.start_state = starts[0]

        self.terminal_states: set[tuple] = {
            (r, c) for r, c in self.states if grid[r, c] in (GOAL, HOLE)
        }

    # ── MDP interface ─────────────────────────────────────────────────────

    def is_terminal(self, state: tuple) -> bool:
        return state in self.terminal_states

    def reward(self, state: tuple) -> float:
        return REWARDS[self.grid[state]]

    def transitions(self, state: tuple, action: int):
        """
        Returns list of (next_state, probability, reward).

        Handles:
          - Terminal states (self-loop, zero reward)
          - Wall bouncing (agent stays in place)
          - Slip probability (stochastic wind)
        """
        if self.is_terminal(state):
            return [(state, 1.0, 0.0)]

        def try_step(s, a):
            dr, dc = DELTAS[a]
            nr, nc = s[0] + dr, s[1] + dc
            if 0 <= nr < self.rows and 0 <= nc < self.cols \
                    and self.grid[nr, nc] != WALL:
                return (nr, nc)
            return s   # bounce

        # Accumulate outcome probabilities
        outcome: dict[tuple, float] = {}
        for a in ACTIONS:
            if a == action:
                p = 1.0 - self.slip_prob + self.slip_prob / len(ACTIONS)
            else:
                p = self.slip_prob / len(ACTIONS)
            ns = try_step(state, a)
            outcome[ns] = outcome.get(ns, 0.0) + p

        return [(ns, p, self.reward(ns)) for ns, p in outcome.items()]

    # ── Helpers ────────────────────────────────────────────────────────────

    def uniform_random_policy(self) -> np.ndarray:
        """Returns a random (but deterministic argmax) policy — all zeros (UP)."""
        return np.zeros(self.n_states, dtype=int)

    def render_text(self, values: np.ndarray = None,
                    policy: np.ndarray = None,
                    title: str = "Grid Maze") -> None:
        """ASCII render to stdout."""
        print(f"\n{'─'*48}\n  {title}\n{'─'*48}")
        for r in range(self.rows):
            row = ""
            for c in range(self.cols):
                ct = self.grid[r, c]
                sym = CELL_SYMBOLS[ct]
                if ct == WALL:
                    row += "  ████  "
                elif policy is not None and (r, c) not in self.terminal_states:
                    idx = self.state_idx[(r, c)]
                    row += f"  {sym}{ACTION_NAMES[policy[idx]]}    "
                elif values is not None and (r, c) in self.state_idx:
                    v = values[self.state_idx[(r, c)]]
                    row += f" {v:+6.2f} "
                else:
                    row += f"   {sym}    "
            print(row)
        print()

    def __repr__(self) -> str:
        return (f"GridMaze({self.rows}x{self.cols}, "
                f"{self.n_states} states, Y={self.gamma}, slip={self.slip_prob})")
