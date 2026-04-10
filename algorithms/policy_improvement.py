"""
algorithms/policy_improvement.py
Greedy Policy Improvement.

Given V^π, construct a new greedy policy π' such that
  π'(s) = argmax_a  Σ P(s'|s,a) [R + γ V(s')]
"""

from __future__ import annotations
import numpy as np
from maze.env   import GridMaze
from maze.types import ACTIONS


def policy_improvement(env: GridMaze, V: np.ndarray) -> tuple[np.ndarray, bool]:
    """
    One round of greedy policy improvement.

    Returns
    -------
    new_policy : int array, shape (n_states,)
    stable     : True if the policy did not change (π is already optimal)
    """
    new_policy = np.zeros(env.n_states, dtype=int)

    for s_idx, state in enumerate(env.states):
        if env.is_terminal(state):
            new_policy[s_idx] = 0   # irrelevant; terminal has no future
            continue

        q_values = [
            sum(prob * (r + env.gamma * V[env.state_idx[ns]])
                for ns, prob, r in env.transitions(state, a))
            for a in ACTIONS
        ]
        new_policy[s_idx] = int(np.argmax(q_values))

    return new_policy
