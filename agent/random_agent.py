"""agent/random_agent.py — Uniformly random baseline agent."""

import numpy as np
from agent.base import BaseAgent
from game.env   import ACTIONS


class RandomAgent(BaseAgent):
    """Picks a uniformly random action each step. No training required."""

    def act(self, obs: tuple) -> int:
        return int(np.random.choice(ACTIONS))

    def get_overlays(self) -> dict:
        return {"algo": "Random"}

    def __repr__(self) -> str:
        return "RandomAgent"
