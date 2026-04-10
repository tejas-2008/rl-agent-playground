"""
agent/dp_agent.py — DPAgent
============================
Agent that learns by running Dynamic Programming (Policy Iteration or
Value Iteration) offline before the game loop starts.

After training:
  act(obs)       returns the greedy action from the learned policy
  get_overlays() returns V* and π* for the renderer to visualise
"""

import time
import numpy as np
from dataclasses import dataclass, field
from typing import Optional

from agent.base   import BaseAgent
from game.env     import MazeEnv, ACTIONS
from algorithms   import policy_iteration, value_iteration


@dataclass
class TrainingResult:
    algo:       str
    iterations: int          # outer iterations (PI) or sweeps (VI)
    wall_time:  float        # seconds
    converged:  bool


class DPAgent(BaseAgent):
    """
    Dynamic Programming agent.

    Parameters
    ----------
    algorithm : 'pi' (Policy Iteration) | 'vi' (Value Iteration)
    theta     : convergence threshold passed to the algorithm
    verbose   : print convergence info during training
    """

    def __init__(
        self,
        algorithm: str   = "pi",
        theta:     float = 1e-6,
        verbose:   bool  = True,
    ):
        assert algorithm in ("pi", "vi"), "algorithm must be 'pi' or 'vi'"
        self.algorithm = algorithm
        self.theta     = theta
        self.verbose   = verbose

        # Populated by train()
        self._policy:  Optional[np.ndarray] = None
        self._V:       Optional[np.ndarray] = None
        self._env:     Optional[MazeEnv]    = None
        self._result:  Optional[TrainingResult] = None

    # ── Agent interface ───────────────────────────────────────────────────────

    def act(self, obs: tuple) -> int:
        """Return the greedy policy action for obs = (row, col)."""
        if self._policy is None:
            raise RuntimeError("DPAgent.train(env) must be called before act().")
        idx = self._env.state_idx.get(obs)
        if idx is None:
            # obs is a wall or unknown — random fallback
            return int(np.random.choice(ACTIONS))
        return int(self._policy[idx])

    def train(self, env: MazeEnv) -> TrainingResult:
        """
        Run the selected DP algorithm on `env`.
        Stores policy and value function for act() and get_overlays().
        """
        self._env = env
        t0 = time.perf_counter()

        if self.algorithm == "pi":
            policy, V, history = policy_iteration(
                env, theta=self.theta, verbose=self.verbose)
            iters = len(history)
            label = "Policy Iteration"
        else:
            policy, V, history = value_iteration(
                env, theta=self.theta, verbose=self.verbose)
            iters = len(history)
            label = "Value Iteration"

        elapsed = time.perf_counter() - t0
        self._policy = policy
        self._V      = V
        self._result = TrainingResult(
            algo       = label,
            iterations = iters,
            wall_time  = elapsed,
            converged  = True,
        )
        return self._result

    def get_overlays(self) -> dict:
        out: dict = {"algo": self._algo_label()}
        if self._V      is not None: out["V"]      = self._V
        if self._policy is not None: out["policy"] = self._policy
        if self._result is not None:
            out["stats"] = {
                "iters":    self._result.iterations,
                "time_ms":  f"{self._result.wall_time*1000:.1f} ms",
            }
        return out

    # ── Convenience ───────────────────────────────────────────────────────────

    @property
    def is_trained(self) -> bool:
        return self._policy is not None

    def _algo_label(self) -> str:
        if self._result:
            return self._result.algo
        return {"pi": "Policy Iteration", "vi": "Value Iteration"}[self.algorithm]

    def print_summary(self):
        """Print a text summary of the trained policy and value function."""
        if not self.is_trained:
            print("DPAgent: not yet trained.")
            return
        r = self._result
        print(f"\n{'─'*50}")
        print(f"  {r.algo}  |  {r.iterations} iters  |  {r.wall_time*1000:.1f} ms")
        print(f"{'─'*50}")
        self._env.render_text(values=self._V,      title="V*")
        self._env.render_text(policy=self._policy, title="π*")

    def __repr__(self) -> str:
        status = f"trained={self.is_trained}"
        return f"DPAgent(algo={self.algorithm}, {status})"
