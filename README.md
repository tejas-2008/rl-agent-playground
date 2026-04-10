# RL Grid Playground

An interactive OpenGL playground for exploring classic **Dynamic Programming** algorithms in Reinforcement Learning — built to accompany hands-on RL study.

---

## Features

| Feature | Detail |
|---------|--------|
| **Algorithms** | Policy Evaluation, Policy Improvement, Policy Iteration, Value Iteration |
| **Maps** | 5×5, 7×7, 8×8, 10×10 grids (add your own in `maze/grids.py`) |
| **Renderer** | OpenGL 2-D with value heatmap, policy arrows, agent animation, path trail |
| **Stochasticity** | Optional slip probability for stochastic wind transitions |
| **Headless mode** | Run without a display (CI, SSH) via `--headless` |

---

## Setup

```bash
pip install -r requirements.txt
```

---

## Running

```bash
# Default: 5×5 map, Policy Iteration, OpenGL window
python main.py

# Bigger map
python main.py --grid 10x10

# Value Iteration instead
python main.py --algo vi

# Stochastic environment (10% slip)
python main.py --slip 0.1 --grid 7x7

# Low discount (short-sighted agent)
python main.py --gamma 0.5

# No display
python main.py --headless --grid 8x8

# List all maps
python main.py --list-grids
```

---

## Controls (OpenGL window)

| Key | Action |
|-----|--------|
| `SPACE` | Step agent one move |
| `A` | Toggle auto-animation |
| `R` | Reset agent to start |
| `V` | Toggle value heatmap |
| `P` | Toggle policy arrows |
| `T` | Toggle path trail |
| `+` / `-` | Animation speed |
| `Q` / `ESC` | Quit |

---

## Project Structure

```
rl-grid-playground/
├── main.py                    # Entry point & CLI
├── requirements.txt
│
├── maze/
│   ├── types.py               # Constants: cell types, actions, rewards, colors
│   ├── env.py                 # GridMaze MDP class
│   └── grids.py               # Predefined map layouts
│
├── algorithms/
│   ├── policy_eval.py         # Iterative Policy Evaluation
│   ├── policy_improvement.py  # Greedy Policy Improvement
│   └── policy_iteration.py    # Policy Iteration + Value Iteration
│
└── renderer/
    └── gl_renderer.py         # OpenGL renderer (pygame + PyOpenGL)
```

---

## Extending

### Add a custom map
Edit `maze/grids.py` and add a new `np.array` using `FREE, WALL, START, GOAL, HOLE`.  
Register it in the `GRIDS` dict — it'll appear automatically in `--list-grids`.

### Add a new algorithm
Create `algorithms/monte_carlo.py` (or td_learning.py, etc.), implement a function  
that returns `(policy, V)`, and wire it up in `main.py`.

---

## Concepts Covered

- **MDP**: State space, action space, reward function, transition model, discount factor
- **Policy Evaluation**: Iterative Bellman expectation sweeps → V^π
- **Policy Improvement**: Greedy action selection → better π
- **Policy Iteration**: Alternate Eval ↔ Improve until convergence → π\*, V\*
- **Value Iteration**: Max-Bellman sweeps → V\*, then extract π\*

---

## Exercises

1. Set `--gamma 0.5` — how does V* change? Why do values near the goal shrink less?
2. Set `--slip 0.2` — does the optimal policy avoid cells adjacent to holes more?
3. Run `--algo vi` vs `--algo pi` on `10x10` — count outer iterations. Which is faster?
4. Implement `policy_evaluation` yourself for a **random** policy and compare V_random vs V\*.
5. Add a **second goal** to a custom grid — what happens to the value function?
