"""
main.py — Integration Entry Point
===================================
Wires the two pipelines together:

  Game Pipeline  :  MazeEnv  →  GLRenderer  →  GameLoop
  Agent Pipeline :  DPAgent (train) → act() → get_overlays()

The GameLoop is the only place where both pipelines touch.

Usage
-----
  python main.py                          # 5x5, Policy Iteration, manual start
  python main.py --grid 7x7              # different map
  python main.py --algo vi               # Value Iteration
  python main.py --agent random          # RandomAgent (no training)
  python main.py --mode agent            # start in agent mode immediately
  python main.py --gamma 0.5             # low discount
  python main.py --slip 0.15             # stochastic wind
  python main.py --headless              # no window — evaluate only
  python main.py --compare               # headless: DP vs Random comparison
  python main.py --list-grids            # print available maps
"""

import argparse
import sys

from maps     import GRIDS, randomize_grid
from game.env import MazeEnv
from agent    import DPAgent, RandomAgent, Trainer


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="RL Grid Playground — two-pipeline architecture"
    )
    p.add_argument("--grid",      default="5x5",
        choices=list(GRIDS.keys()),
        help="Map name  (default: 5x5)")
    p.add_argument("--algo",      default="pi", choices=["pi", "vi"],
        help="DP algorithm: pi=Policy Iteration  vi=Value Iteration  (default: pi)")
    p.add_argument("--agent",     default="dp", choices=["dp", "random"],
        help="Agent type  (default: dp)")
    p.add_argument("--mode",      default="manual", choices=["manual", "agent"],
        help="Starting mode  (default: manual)")
    p.add_argument("--gamma",     type=float, default=0.9,
        help="Discount factor γ  (default: 0.9)")
    p.add_argument("--slip",      type=float, default=0.0,
        help="Stochastic slip probability  (default: 0.0)")
    p.add_argument("--headless",  action="store_true",
        help="Run without OpenGL window — evaluate only")
    p.add_argument("--compare",   action="store_true",
        help="Headless: compare DPAgent vs RandomAgent over 200 episodes")
    p.add_argument("--episodes",  type=int, default=200,
        help="Episodes for headless evaluation  (default: 200)")
    p.add_argument("--verbose",   action="store_true",
        help="Verbose algorithm output")
    p.add_argument("--list-grids",action="store_true",
        help="List available grids and exit")
    p.add_argument("--randomize", action="store_true",
        help="Randomize wall/hole positions while keeping START/GOAL fixed")
    
    return p.parse_args()


# ── Headless runners ──────────────────────────────────────────────────────────

def run_headless(env: MazeEnv, agent, args):
    """Train, evaluate, print results — no window."""
    trainer = Trainer(env, agent)
    trainer.train()
    if hasattr(agent, "print_summary"):
        agent.print_summary()

    print(f"Evaluating over {args.episodes} episodes …")
    summary = trainer.evaluate(n_episodes=args.episodes, verbose=args.verbose)
    summary.print()


def run_compare(env: MazeEnv, args):
    """Compare DPAgent vs RandomAgent headlessly."""
    dp     = DPAgent(algorithm=args.algo, verbose=args.verbose)
    random = RandomAgent()

    trainer = Trainer(env, dp)
    trainer.compare([dp, random], n_episodes=args.episodes)


# ── GUI runner ────────────────────────────────────────────────────────────────

def run_gui(env: MazeEnv, agent, args):
    """
    Full integration:
      1. Train agent offline (Agent Pipeline)
      2. Launch GameLoop which drives both pipelines (Game Pipeline)
    """
    from game.loop import GameLoop

    # ── Agent Pipeline: train offline ─────────────────────────────────────────
    print(f"\nTraining {agent} …")
    agent.train(env)
    if hasattr(agent, "print_summary"):
        agent.print_summary()

    # ── Game Pipeline: launch window with agent injected ──────────────────────
    title = (
        f"RL Grid Playground  |  {args.grid}  |  "
        f"{getattr(agent, '_algo_label', lambda: args.algo.upper())()}"
        if hasattr(agent, "_algo_label")
        else f"RL Grid Playground  |  {args.grid}"
    )

    loop = GameLoop(
        env        = env,
        agent      = agent,
        start_mode = args.mode,
        title      = title,
    )
    loop.run()


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    if args.list_grids:
        print("\nAvailable grids:")
        for name, g in GRIDS.items():
            print(f"  {name:8s}  {g.shape[0]}×{g.shape[1]}")
        print()
        sys.exit(0)

    # ── Build environment  (Game Pipeline root) ───────────────────────────────
    if args.randomize:
        grid = randomize_grid(GRIDS[args.grid], randomize=True)
    else:
        grid = GRIDS[args.grid]
    env = MazeEnv(grid=grid, gamma=args.gamma, slip_prob=args.slip)

    print(f"\n{env}")
    print(f"  Start    : {env.start_state}")
    print(f"  Terminals: {env.terminal_states}\n")

    # ── Build agent  (Agent Pipeline root) ────────────────────────────────────
    if args.agent == "random":
        agent = RandomAgent()
    else:
        agent = DPAgent(algorithm=args.algo, verbose=not (args.headless or args.compare))

    # ── Dispatch ──────────────────────────────────────────────────────────────
    if args.compare:
        run_compare(env, args)
    elif args.headless:
        run_headless(env, agent, args)
    else:
        run_gui(env, agent, args)


if __name__ == "__main__":
    main()
