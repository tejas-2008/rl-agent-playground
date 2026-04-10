"""algorithms/policy_improvement.py — Greedy Policy Improvement."""
import numpy as np
from game.env import MazeEnv, ACTIONS


def policy_improvement(env: MazeEnv, V: np.ndarray) -> np.ndarray:
    """
    Build a new greedy policy from V.
    π'(s) = argmax_a Σ P(s'|s,a)[R + γV(s')]

    Returns new_policy : int array, shape (n_states,)
    """
    policy = np.zeros(env.n_states, dtype=int)

    for s_idx, state in enumerate(env.states):
        if env.is_terminal(state):
            continue
        q = [
            sum(p * (r + env.gamma * V[env.state_idx[ns]])
                for ns, p, r in env.transitions(state, a))
            for a in ACTIONS
        ]
        policy[s_idx] = int(np.argmax(q))

    return policy
