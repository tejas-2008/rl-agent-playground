"""
main.py
Entry point for the RL Grid Playground.

Usage
-----
  python main.py                        # 5x5 grid, policy iteration, OpenGL window
  python main.py --grid 7x7            # choose a different map
  python main.py --algo vi             # value iteration instead
  python main.py --gamma 0.5           # custom discount factor
  python main.py --slip 0.1            # add 10% stochasticity
  python main.py --headless            # run algorithms only, no window (for CI/SSH)
  python main.py --list-grids          # show available maps
"""

import argparse
import sys
import numpy as np

from maze.env        import GridMaze
from maze.grids      import GRIDS
from algorithms      import policy_iteration, value_iteration


def parse_args():
    p = argparse.ArgumentParser(description="RL Grid Playground")
    p.add_argument("--grid",       default="5x5",
                   help="Map name: 5x5 | 7x7 | 8x8 | 10x10  (default: 5x5)")
    p.add_argument("--algo",       default="pi",
                   choices=["pi", "vi"],
                   help="Algorithm: pi=Policy Iteration  vi=Value Iteration  (default: pi)")
    p.add_argument("--gamma",      type=float, default=0.9,
                   help="Discount factor γ  (default: 0.9)")
    p.add_argument("--slip",       type=float, default=0.0,
                   help="Slip probability for stochastic transitions  (default: 0.0)")
    p.add_argument("--headless",   action="store_true",
                   help="Run without OpenGL window (print results to terminal)")
    p.add_argument("--list-grids", action="store_true",
                   help="List available grids and exit")
    return p.parse_args()


def simulate_episode(env, policy, max_steps=200):
    """Roll out one episode; returns (path, discounted_return)."""
    state    = env.start_state
    path     = [state]
    total    = 0.0
    discount = 1.0

    for _ in range(max_steps):
        if env.is_terminal(state):
            break
        idx    = env.state_idx[state]
        action = policy[idx]
        trans  = env.transitions(state, action)
        ns, _, r = max(trans, key=lambda t: t[1])
        total   += discount * r
        discount *= env.gamma
        path.append(ns)
        state = ns

    return path, total


def run_headless(env, policy, V, algo_name):
    env.render_text(title="Grid Layout")
    env.render_text(values=V,      title=f"V* — {algo_name}")
    env.render_text(policy=policy, title=f"π* — {algo_name}")

    path, ret = simulate_episode(env, policy)
    print("── Episode ──")
    print(f"  Path   : {' → '.join(str(s) for s in path)}")
    print(f"  Return : {ret:.4f}  (γ={env.gamma})")
    terminal = path[-1]
    outcome  = env.grid[terminal]
    from maze.types import GOAL, HOLE
    result = "✓ GOAL reached" if outcome == GOAL else "✗ HOLE  (suboptimal)"
    print(f"  Outcome: {result}\n")


def run_gui(env, policy, V, algo_name):
    from renderer.gl_renderer import GLRenderer
    renderer = GLRenderer(env, title=f"RL Playground — {algo_name}")
    renderer.set_solution(policy, V, algo_name=algo_name)

    running = True
    while running:
        running = renderer.handle_events()
        renderer.draw()
        renderer.clock.tick(60)

    renderer.close()


def main():
    args = parse_args()

    if args.list_grids:
        print("\nAvailable grids:")
        for name, grid in GRIDS.items():
            r, c = grid.shape
            print(f"  {name:8s}  {r}×{c}")
        print()
        sys.exit(0)

    if args.grid not in GRIDS:
        print(f"Unknown grid '{args.grid}'. Use --list-grids to see options.")
        sys.exit(1)

    grid = GRIDS[args.grid]
    env  = GridMaze(grid=grid, gamma=args.gamma, slip_prob=args.slip)

    print(f"\n{env}")
    print(f"  Start    : {env.start_state}")
    print(f"  Terminals: {env.terminal_states}")
    print(f"  Algorithm: {'Policy Iteration' if args.algo == 'pi' else 'Value Iteration'}\n")

    if args.algo == "pi":
        policy, V, _ = policy_iteration(env, verbose=True)
        algo_name = "Policy Iteration"
    else:
        policy, V, _ = value_iteration(env, verbose=True)
        algo_name = "Value Iteration"

    if args.headless:
        run_headless(env, policy, V, algo_name)
    else:
        run_gui(env, policy, V, algo_name)


if __name__ == "__main__":
    main()
