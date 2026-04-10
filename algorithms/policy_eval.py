"""
algorithms/policy_eval.py
Iterative Policy Evaluation.

Given a fixed policy π, compute V^π by repeatedly applying the
Bellman expectation equation until convergence.
"""

import numpy as np
from maze.env import GridMaze


def policy_evaluation(
    env:      GridMaze,
    policy:   np.ndarray,
    theta:    float = 1e-6,
    max_iter: int   = 5000,
    verbose:  bool  = False,
) -> np.ndarray:
    """
    Iterative policy evaluation.

    Parameters
    ----------
    env     : GridMaze instance
    policy  : int array, shape (n_states,) — action index per state
    theta   : convergence threshold
    max_iter: safety cap on iterations

    Returns
    -------
    V : float array, shape (n_states,) — V^π for every state
    """
    V = np.zeros(env.n_states)

    for k in range(max_iter):
        delta = 0.0
        V_new = V.copy()

        for s_idx, state in enumerate(env.states):
            if env.is_terminal(state):
                V_new[s_idx] = env.reward(state)
                continue

            action = policy[s_idx]
            v = sum(
                prob * (r + env.gamma * V[env.state_idx[ns]])
                for ns, prob, r in env.transitions(state, action)
            )
            delta = max(delta, abs(v - V[s_idx]))
            V_new[s_idx] = v

        V = V_new
        if delta < theta:
            if verbose:
                print(f"  PolicyEval  converged in {k+1:4d} sweeps  (Δ={delta:.2e})")
            return V

    if verbose:
        print(f"  PolicyEval  hit max_iter={max_iter}  (Δ={delta:.2e})")
    return V
