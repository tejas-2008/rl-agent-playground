"""
game/env.py — MazeEnv
=====================
The central environment class that both pipelines depend on.

MDP interface (for algorithms/):
  env.states, env.n_states, env.state_idx
  env.transitions(state, action) -> [(next_state, prob, reward)]
  env.is_terminal(state), env.reward(state)
  env.gamma

Gym-like interface (for the game loop):
  env.reset()  -> obs (tuple)
  env.step(action) -> (obs, reward, done, info)
  env.current_state, env.episode_steps, env.episode_return, env.done
"""

import numpy as np
from typing import Optional

# ── Cell type constants ───────────────────────────────────────────────────────
FREE  = 0
WALL  = 1
START = 2
GOAL  = 3
HOLE  = 4

CELL_SYMBOLS = {FREE: ".", WALL: "#", START: "S", GOAL: "G", HOLE: "H"}

# ── Action constants ──────────────────────────────────────────────────────────
UP    = 0
DOWN  = 1
LEFT  = 2
RIGHT = 3

ACTIONS      = [UP, DOWN, LEFT, RIGHT]
ACTION_NAMES = {UP: "↑", DOWN: "↓", LEFT: "←", RIGHT: "→"}
DELTAS       = {UP: (-1, 0), DOWN: (1, 0), LEFT: (0, -1), RIGHT: (0, 1)}

# ── Reward table ──────────────────────────────────────────────────────────────
STEP_REWARD  = -1.0
GOAL_REWARD  = +10.0
HOLE_REWARD  = -10.0

CELL_REWARDS = {
    FREE:  STEP_REWARD,
    START: STEP_REWARD,
    GOAL:  GOAL_REWARD,
    HOLE:  HOLE_REWARD,
    WALL:  0.0,
}


class MazeEnv:
    """
    Grid-world MDP with a Gym-compatible episode interface.

    Parameters
    ----------
    grid      : 2-D np.ndarray of cell-type integers
    gamma     : discount factor
    slip_prob : stochastic wind probability (0 = deterministic)
    """

    def __init__(
        self,
        grid:      np.ndarray,
        gamma:     float = 0.9,
        slip_prob: float = 0.0,
    ):
        self.grid      = grid.copy()
        self.gamma     = gamma
        self.slip_prob = slip_prob
        self.rows, self.cols = grid.shape

        # ── Static MDP structure ──────────────────────────────────────────────
        self.states: list[tuple] = [
            (r, c)
            for r in range(self.rows)
            for c in range(self.cols)
            if grid[r, c] != WALL
        ]
        self.n_states  = len(self.states)
        self.state_idx = {s: i for i, s in enumerate(self.states)}
        self.n_actions = len(ACTIONS)

        starts = [(r, c) for r, c in self.states if grid[r, c] == START]
        assert len(starts) == 1, "Grid must have exactly one START cell."
        self.start_state = starts[0]

        self.terminal_states: set[tuple] = {
            (r, c) for r, c in self.states
            if grid[r, c] in (GOAL, HOLE)
        }

        # ── Episode state (reset before use) ──────────────────────────────────
        self.current_state:   tuple = self.start_state
        self.episode_steps:   int   = 0
        self.episode_return:  float = 0.0
        self.done:            bool  = False
        self._discount:       float = 1.0   # tracks γ^t for return calc

    # ── Gym interface ─────────────────────────────────────────────────────────

    def reset(self) -> tuple:
        """Begin a new episode. Returns initial observation."""
        self.current_state  = self.start_state
        self.episode_steps  = 0
        self.episode_return = 0.0
        self.done           = False
        self._discount      = 1.0
        return self.current_state

    def step(self, action: int) -> tuple[tuple, float, bool, dict]:
        """
        Execute one action.

        Returns
        -------
        obs    : next state (row, col)
        reward : immediate scalar reward
        done   : True if terminal state reached
        info   : dict with extra diagnostics
        """
        if self.done:
            raise RuntimeError("step() called on a done environment — call reset() first.")

        # Sample next state from transition distribution
        trans = self.transitions(self.current_state, action)
        probs = [p for _, p, _ in trans]
        idx   = np.random.choice(len(trans), p=probs)
        next_state, _, reward = trans[idx]

        self.episode_steps  += 1
        self.episode_return += self._discount * reward
        self._discount      *= self.gamma
        self.current_state   = next_state
        self.done            = next_state in self.terminal_states

        info = {
            "step":    self.episode_steps,
            "return":  self.episode_return,
            "done":    self.done,
            "success": self.grid[next_state] == GOAL if self.done else False,
        }
        return next_state, reward, self.done, info

    # ── MDP interface (for DP algorithms) ────────────────────────────────────

    def is_terminal(self, state: tuple) -> bool:
        return state in self.terminal_states

    def reward(self, state: tuple) -> float:
        return CELL_REWARDS[self.grid[state]]

    def transitions(self, state: tuple, action: int) -> list[tuple]:
        """
        Returns list of (next_state, probability, reward).
        Handles wall-bouncing and optional slip probability.
        """
        if self.is_terminal(state):
            return [(state, 1.0, 0.0)]

        def try_step(s, a):
            dr, dc = DELTAS[a]
            nr, nc = s[0] + dr, s[1] + dc
            if 0 <= nr < self.rows and 0 <= nc < self.cols \
                    and self.grid[nr, nc] != WALL:
                return (nr, nc)
            return s

        outcomes: dict[tuple, float] = {}
        for a in ACTIONS:
            p = (1.0 - self.slip_prob + self.slip_prob / len(ACTIONS)) \
                if a == action else (self.slip_prob / len(ACTIONS))
            ns = try_step(state, a)
            outcomes[ns] = outcomes.get(ns, 0.0) + p

        return [(ns, p, self.reward(ns)) for ns, p in outcomes.items()]

    # ── Convenience ───────────────────────────────────────────────────────────

    def render_text(
        self,
        values: Optional[np.ndarray] = None,
        policy: Optional[np.ndarray] = None,
        title: str = "MazeEnv",
    ) -> None:
        print(f"\n{'─'*52}\n  {title}\n{'─'*52}")
        for r in range(self.rows):
            row = ""
            for c in range(self.cols):
                ct  = self.grid[r, c]
                sym = CELL_SYMBOLS[ct]
                if ct == WALL:
                    row += "  ████  "
                elif policy is not None \
                        and (r, c) not in self.terminal_states \
                        and (r, c) in self.state_idx:
                    row += f"  {sym}{ACTION_NAMES[policy[self.state_idx[(r,c)]]]}    "
                elif values is not None and (r, c) in self.state_idx:
                    row += f" {values[self.state_idx[(r,c)]]:+6.2f} "
                else:
                    row += f"   {sym}    "
            print(row)
        print()

    def __repr__(self) -> str:
        return (
            f"MazeEnv({self.rows}×{self.cols}, "
            f"{self.n_states} states, γ={self.gamma}, slip={self.slip_prob})"
        )
