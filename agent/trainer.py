"""
agent/trainer.py — Trainer
===========================
Orchestrates the interaction between an agent and the environment
for evaluation purposes (no rendering — pure number-crunching).

Use this to:
  - Evaluate a trained agent over N episodes
  - Compare agents (DPAgent vs RandomAgent)
  - Collect episode-level statistics
"""

import time
import numpy as np
from dataclasses import dataclass, field
from typing import Optional

from game.env   import MazeEnv, GOAL
from agent.base import BaseAgent


@dataclass
class EpisodeResult:
    episode:       int
    steps:         int
    total_return:  float
    success:       bool
    path:          list = field(default_factory=list)


@dataclass
class EvalSummary:
    agent_name:    str
    n_episodes:    int
    success_rate:  float
    mean_return:   float
    std_return:    float
    mean_steps:    float
    min_steps:     int
    max_steps:     int
    wall_time_s:   float

    def print(self):
        print(f"\n{'═'*52}")
        print(f"  Eval: {self.agent_name}  ({self.n_episodes} episodes)")
        print(f"{'═'*52}")
        print(f"  Success rate : {self.success_rate*100:.1f}%")
        print(f"  Mean return  : {self.mean_return:+.3f}  (σ={self.std_return:.3f})")
        print(f"  Steps (mean) : {self.mean_steps:.1f}  "
              f"[min={self.min_steps}, max={self.max_steps}]")
        print(f"  Wall time    : {self.wall_time_s*1000:.1f} ms")
        print(f"{'═'*52}\n")


class Trainer:
    """
    Headless episode runner.

    Parameters
    ----------
    env   : MazeEnv
    agent : any BaseAgent
    """

    def __init__(self, env: MazeEnv, agent: BaseAgent):
        self.env   = env
        self.agent = agent

    def train(self) -> None:
        """Run agent.train(env) and print timing."""
        print(f"\nTraining {self.agent} …")
        t0 = time.perf_counter()
        self.agent.train(self.env)
        elapsed = time.perf_counter() - t0
        print(f"  Done in {elapsed*1000:.1f} ms\n")

    def run_episode(
        self,
        ep_num:    int = 0,
        max_steps: int = 500,
    ) -> EpisodeResult:
        """Roll out one episode and return stats."""
        obs  = self.env.reset()
        path = [obs]
        self.agent.reset()

        for _ in range(max_steps):
            if self.env.done:
                break
            action        = self.agent.act(obs)
            obs, _, _, _  = self.env.step(action)
            path.append(obs)

        success = self.env.grid[obs] == GOAL
        return EpisodeResult(
            episode      = ep_num,
            steps        = self.env.episode_steps,
            total_return = self.env.episode_return,
            success      = success,
            path         = path,
        )

    def evaluate(
        self,
        n_episodes: int = 100,
        max_steps:  int = 500,
        verbose:    bool = False,
    ) -> EvalSummary:
        """
        Run n_episodes and return aggregate statistics.

        Parameters
        ----------
        n_episodes : number of evaluation episodes
        max_steps  : step cap per episode
        verbose    : print per-episode lines
        """
        results: list[EpisodeResult] = []
        t0 = time.perf_counter()

        for i in range(n_episodes):
            r = self.run_episode(ep_num=i, max_steps=max_steps)
            results.append(r)
            if verbose:
                print(f"  Ep {i+1:4d}  steps={r.steps:4d}  "
                      f"ret={r.total_return:+.2f}  "
                      f"{'✓' if r.success else '✗'}")

        elapsed = time.perf_counter() - t0
        returns = np.array([r.total_return for r in results])
        steps   = np.array([r.steps        for r in results])

        summary = EvalSummary(
            agent_name  = repr(self.agent),
            n_episodes  = n_episodes,
            success_rate= np.mean([r.success for r in results]),
            mean_return = float(returns.mean()),
            std_return  = float(returns.std()),
            mean_steps  = float(steps.mean()),
            min_steps   = int(steps.min()),
            max_steps   = int(steps.max()),
            wall_time_s = elapsed,
        )
        return summary

    def compare(
        self,
        agents:     list[BaseAgent],
        n_episodes: int = 200,
    ) -> list[EvalSummary]:
        """
        Evaluate multiple agents on the same env and print a comparison table.

        Each agent is trained if it has a train() method that does anything.
        """
        summaries = []
        for ag in agents:
            print(f"\nEvaluating {ag} …")
            ag.train(self.env)
            t = Trainer(self.env, ag)
            s = t.evaluate(n_episodes)
            s.print()
            summaries.append(s)

        print(f"\n{'─'*52}")
        print(f"  {'Agent':<22} {'Success%':>9}  {'MeanReturn':>11}  {'MeanSteps':>10}")
        print(f"{'─'*52}")
        for s in summaries:
            print(f"  {s.agent_name:<22} {s.success_rate*100:>8.1f}%  "
                  f"{s.mean_return:>+11.3f}  {s.mean_steps:>10.1f}")
        print(f"{'─'*52}\n")
        return summaries
