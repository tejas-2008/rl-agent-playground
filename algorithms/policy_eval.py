"""algorithms/policy_eval.py — Iterative Policy Evaluation."""
import numpy as np
from game.env import MazeEnv


def policy_evaluation(
    env:      MazeEnv,
    policy:   np.ndarray,
    theta:    float = 1e-6,
    max_iter: int   = 5000,
    verbose:  bool  = False,
) -> np.ndarray:
    """
    Compute V^π by iterating the Bellman expectation equation until |ΔV| < theta.

    Returns V : float array, shape (n_states,)
    """
    V = np.zeros(env.n_states)

    for k in range(max_iter):
        delta = 0.0
        V_new = V.copy()

        for s_idx, state in enumerate(env.states):
            if env.is_terminal(state):
                V_new[s_idx] = env.reward(state)
                continue
            v = sum(
                p * (r + env.gamma * V[env.state_idx[ns]])
                for ns, p, r in env.transitions(state, policy[s_idx])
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
