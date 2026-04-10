"""
agent/base.py — BaseAgent
==========================
Abstract interface that every agent must implement.

Any agent that satisfies this contract can be plugged into GameLoop
without changing a single line of game code.
"""

from abc import ABC, abstractmethod
from typing import Optional
import numpy as np


class BaseAgent(ABC):
    """
    Minimal agent interface.

    Methods
    -------
    act(obs)          → int           Required. Choose an action for the given state.
    train(env)        → None          Optional. Pre-compute a policy from the env.
    get_overlays()    → dict          Optional. Supply visualization data to the renderer.
    reset()           → None          Optional. Reset any episode-level state.
    """

    @abstractmethod
    def act(self, obs: tuple) -> int:
        """
        Choose an action for the current observation.

        Parameters
        ----------
        obs : (row, col) — current agent position

        Returns
        -------
        action : int in {0=UP, 1=DOWN, 2=LEFT, 3=RIGHT}
        """
        ...

    def train(self, env) -> None:
        """
        Run any offline training (e.g. Policy Iteration, Value Iteration).
        Called once before the game loop starts.
        Override in subclasses that need it.
        """
        pass

    def get_overlays(self) -> dict:
        """
        Return a dict of visualization data for the renderer.

        Recognised keys
        ---------------
        'V'      : np.ndarray shape (n_states,) — value function heatmap
        'policy' : np.ndarray shape (n_states,) — greedy action per state
        'algo'   : str                           — algorithm label for HUD
        'stats'  : dict                          — arbitrary stats for HUD
        """
        return {}

    def reset(self) -> None:
        """Reset any episode-level state. Called at the start of each episode."""
        pass

    def __repr__(self) -> str:
        return self.__class__.__name__
