# RL Grid Playground

An interactive OpenGL maze playground with two cleanly separated pipelines:

| Pipeline | Folder | What it does |
|---|---|---|
| **Game** | `game/` | 2-D OpenGL maze, WASD controls, smooth agent animation, HUD |
| **Agent** | `agent/` | DP algorithms, policy execution, headless evaluation |

Both pipelines connect through a single seam: `GameLoop` calls `agent.act()` and `agent.get_overlays()` — no other coupling exists.

---

## Setup

```bash
pip install -r requirements.txt
python main.py
```

---

## Running

```bash
# Interactive — starts in MANUAL mode (WASD to move)
python main.py

# Different map
python main.py --grid 10x10

# Start in AGENT mode immediately (watch the trained agent play)
python main.py --mode agent

# Value Iteration instead of Policy Iteration
python main.py --algo vi

# Stochastic environment (15% slip)
python main.py --slip 0.15 --grid 7x7

# Low discount factor
python main.py --gamma 0.5

# Headless — train and evaluate, no window
python main.py --headless --episodes 500

# Compare DPAgent vs RandomAgent
python main.py --compare --grid 8x8

# List available maps
python main.py --list-grids
```

---

## Controls

| Key | Effect |
|---|---|
| `WASD` / `↑↓←→` | Move agent (manual mode) |
| `TAB` | Switch between MANUAL ↔ AGENT mode |
| `SPACE` | Pause / single-step (agent mode) |
| `+` / `-` | Animation speed (agent mode) |
| `R` | Reset episode |
| `V` | Toggle value heatmap |
| `P` | Toggle policy arrows |
| `T` | Toggle path trail |
| `Q` / `ESC` | Quit |

---

## Architecture

```
rl-grid-playground/
│
├── main.py                   ← Integration entry point
├── requirements.txt
│
├── maps/
│   └── grids.py              ← Grid map definitions (5×5 … 10×10)
│
├── game/                     ← PIPELINE 1: The Game
│   ├── env.py                  MazeEnv — MDP + Gym step/reset interface
│   ├── renderer.py             GLRenderer — OpenGL drawing (pure rendering)
│   ├── loop.py                 GameLoop  — MANUAL/AGENT modes, event loop
│   └── config.py               Colors, timing, layout constants
│
├── agent/                    ← PIPELINE 2: Agent Behaviour
│   ├── base.py                 BaseAgent abstract interface
│   ├── dp_agent.py             DPAgent — Policy/Value Iteration
│   ├── random_agent.py         RandomAgent — baseline
│   └── trainer.py              Trainer — headless evaluation & comparison
│
└── algorithms/               ← Pure DP functions (no rendering dependencies)
    ├── policy_eval.py          Iterative Policy Evaluation
    ├── policy_improvement.py   Greedy Policy Improvement
    └── policy_iteration.py     Policy Iteration + Value Iteration
```

### Integration seam

```
GameLoop
  │
  ├─ env.reset() / env.step()        →  game/env.py   (Game Pipeline)
  ├─ renderer.draw(...)              →  game/renderer.py
  │
  ├─ agent.act(obs)                  →  agent/dp_agent.py  (Agent Pipeline)
  └─ agent.get_overlays()            →  returns V, policy, algo label
```

The renderer never touches the agent. The agent never touches the renderer.

---

## Adding a new agent

Create `agent/my_agent.py`:

```python
from agent.base import BaseAgent

class MyAgent(BaseAgent):
    def train(self, env):
        # implement Q-learning, SARSA, Monte Carlo …
        pass

    def act(self, obs):
        return self.policy[env.state_idx[obs]]

    def get_overlays(self):
        return {"algo": "My Algorithm", "V": self.V, "policy": self.policy}
```

Then in `main.py`:
```python
from agent.my_agent import MyAgent
agent = MyAgent()
```

No other changes needed — `GameLoop` accepts any `BaseAgent`.

---

## Concepts in the codebase

| Concept | Where |
|---|---|
| MDP (S, A, R, P, γ) | `game/env.py` — `MazeEnv` |
| Bellman evaluation | `algorithms/policy_eval.py` |
| Greedy improvement | `algorithms/policy_improvement.py` |
| Policy Iteration | `algorithms/policy_iteration.py` — `policy_iteration()` |
| Value Iteration | `algorithms/policy_iteration.py` — `value_iteration()` |
| Episode rollout | `agent/trainer.py` — `Trainer.run_episode()` |
| Gym-like interface | `game/env.py` — `reset()` / `step()` |

---

## Exercises

1. **Manual vs Agent**: Play the 7×7 maze yourself first, then watch the trained agent. Does it find a shorter path?
2. **Stochastic challenge**: Set `--slip 0.3`. Does the agent change its route to avoid cells near holes?
3. **Implement a new agent**: Create `agent/mc_agent.py` with first-visit Monte Carlo. It should satisfy `BaseAgent` and drop into the game loop with zero changes elsewhere.
4. **Compare algorithms**: Run `--compare` on `10x10` with `--episodes 500`. Is the PI agent faster/better than the VI agent? (Hint: they should be identical — why?)
5. **Custom map**: Add a new grid to `maps/grids.py` with two goals and three holes. Which goal does the agent prefer at γ=0.9? At γ=0.3?
