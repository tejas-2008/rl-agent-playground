"""
algorithms/policy_iteration.py
Full Policy Iteration and Value Iteration.

Policy Iteration:
  Repeat:
    1. Policy Evaluation  → V^π
    2. Policy Improvement → π' = greedy(V^π)
  Until π' == π.

Value Iteration (bonus):
  Vk+1(s) = max_a Σ P(s'|s,a)[R + γ Vk(s')]
  Then extract greedy policy once at the end.
"""

from __future__ import annotations
import numpy as np
from maze.env                      import GridMaze
from algorithms.policy_eval        import policy_evaluation
from algorithms.policy_improvement import policy_improvement


# ── Policy Iteration ─────────────────────────────────────────────────────────

def policy_iteration(
    env:      GridMaze,
    theta:    float = 1e-6,
    max_iter: int   = 200,
    verbose:  bool  = True,
) -> tuple[np.ndarray, np.ndarray, list]:
    """
    Returns
    -------
    policy   : optimal policy, shape (n_states,)
    V        : optimal value function, shape (n_states,)
    history  : list of (V_snapshot, policy_snapshot) per outer iteration
    """
    policy  = np.zeros(env.n_states, dtype=int)   # initialise: all UP
    history = []

    if verbose:
        print("\n" + "═"*52)
        print("  POLICY ITERATION")
        print("═"*52)

    for it in range(max_iter):
        if verbose:
            print(f"\n[Iteration {it+1}]")

        V          = policy_evaluation(env, policy, theta=theta, verbose=verbose)
        new_policy = policy_improvement(env, V)

        history.append((V.copy(), policy.copy()))

        if np.array_equal(new_policy, policy):
            if verbose:
                print(f"\n  ✓ Converged after {it+1} outer iterations.")
            return new_policy, V, history

        policy = new_policy

    if verbose:
        print("  ⚠ Reached max_iter without full convergence.")
    return policy, V, history


# ── Value Iteration ───────────────────────────────────────────────────────────

def value_iteration(
    env:      GridMaze,
    theta:    float = 1e-6,
    max_iter: int   = 5000,
    verbose:  bool  = True,
) -> tuple[np.ndarray, np.ndarray, list]:
    """
    Value Iteration (Bellman optimality operator).

    Returns
    -------
    policy   : greedy policy extracted from V*
    V        : optimal value function
    history  : list of V snapshots per sweep
    """
    from maze.types import ACTIONS

    V       = np.zeros(env.n_states)
    history = []

    if verbose:
        print("\n" + "═"*52)
        print("  VALUE ITERATION")
        print("═"*52)

    for k in range(max_iter):
        delta = 0.0
        V_new = V.copy()

        for s_idx, state in enumerate(env.states):
            if env.is_terminal(state):
                V_new[s_idx] = env.reward(state)
                continue

            best = max(
                sum(prob * (r + env.gamma * V[env.state_idx[ns]])
                    for ns, prob, r in env.transitions(state, a))
                for a in ACTIONS
            )
            delta = max(delta, abs(best - V[s_idx]))
            V_new[s_idx] = best

        V = V_new
        history.append(V.copy())

        if delta < theta:
            if verbose:
                print(f"  ValueIter   converged in {k+1:4d} sweeps  (Δ={delta:.2e})")
            break

    policy = policy_improvement(env, V)
    return policy, V, history
