"""
game/loop.py — GameLoop
========================
Integrates MazeEnv + GLRenderer and manages the two playable modes:

  MANUAL  — Player moves the agent with WASD / arrow keys.
  AGENT   — The injected agent acts automatically each tick.

The loop knows about both pipelines only at this integration seam:
  - It calls env.step() / env.reset() (Game Pipeline)
  - It calls agent.act() / agent.get_overlays() (Agent Pipeline)
  - It calls renderer.draw() (Game Pipeline)
Neither the renderer nor the agent know about each other.
"""

import pygame
from pygame.locals import QUIT, KEYDOWN

import game.config as C
from game.env     import MazeEnv, UP, DOWN, LEFT, RIGHT
from game.renderer import GLRenderer


_KEY_ACTION = {
    pygame.K_w:     UP,    pygame.K_UP:    UP,
    pygame.K_s:     DOWN,  pygame.K_DOWN:  DOWN,
    pygame.K_a:     LEFT,  pygame.K_LEFT:  LEFT,
    pygame.K_d:     RIGHT, pygame.K_RIGHT: RIGHT,
}


class GameLoop:
    """
    Main game loop.

    Parameters
    ----------
    env        : MazeEnv instance (already configured)
    agent      : any BaseAgent (or None — manual-only mode)
    start_mode : 'manual' | 'agent'
    title      : window title string
    """

    MODE_MANUAL = "manual"
    MODE_AGENT  = "agent"

    def __init__(
        self,
        env:        MazeEnv,
        agent       = None,
        start_mode: str = "manual",
        title:      str = "RL Grid Playground",
    ):
        self.env   = env
        self.agent = agent
        self.mode  = start_mode

        # Rendering flags (toggled by keyboard)
        self.show_values = False
        self.show_policy = True
        self.show_trail  = True

        # ── Episode state ─────────────────────────────────────────────────────
        self.obs          = env.reset()
        self.episode_num  = 0
        self.total_steps  = 0

        # ── Visual interpolation ──────────────────────────────────────────────
        self.vrow = float(self.obs[0])
        self.vcol = float(self.obs[1])

        # ── Path trail ────────────────────────────────────────────────────────
        self.path: list[tuple] = [self.obs]

        # ── Agent-mode timers ─────────────────────────────────────────────────
        self.step_delay   = C.AGENT_STEP_DELAY
        self.step_timer   = 0.0
        self.agent_paused = False

        # ── Episode-end pause ─────────────────────────────────────────────────
        self.end_timer    = 0.0

        self.renderer = GLRenderer(env, title=title)

    # ── Public entry point ────────────────────────────────────────────────────
    def run(self):
        """Start the blocking game loop. Returns when the window closes."""
        running = True
        while running:
            dt      = self.renderer.clock.tick(60) / 1000.0
            running = self._handle_events()
            self._update(dt)
            self._render()
        self.renderer.close()

    # ── Event handling ────────────────────────────────────────────────────────
    def _handle_events(self) -> bool:
        for event in pygame.event.get():
            if event.type == QUIT:
                return False
            if event.type != KEYDOWN:
                continue

            k = event.key
            if k in (pygame.K_ESCAPE, pygame.K_q):
                return False

            # ── Global keys ────────────────────────────────────────────────
            elif k == pygame.K_TAB:
                self._switch_mode()
            elif k == pygame.K_r:
                self._reset()
            elif k == pygame.K_v:
                self.show_values = not self.show_values
            elif k == pygame.K_p:
                self.show_policy = not self.show_policy
            elif k == pygame.K_t:
                self.show_trail  = not self.show_trail

            # ── Manual-mode movement ────────────────────────────────────────
            elif self.mode == self.MODE_MANUAL:
                action = _KEY_ACTION.get(k)
                if action is not None and not self.env.done:
                    self._execute(action)

            # ── Agent-mode controls ─────────────────────────────────────────
            elif self.mode == self.MODE_AGENT:
                if k == pygame.K_SPACE:
                    if self.agent_paused:
                        # single-step
                        if not self.env.done:
                            self._agent_step()
                    else:
                        self.agent_paused = True
                elif k == pygame.K_p and pygame.key.get_mods() == 0:
                    self.agent_paused = not self.agent_paused
                elif k in (pygame.K_PLUS, pygame.K_EQUALS):
                    self.step_delay = max(0.05, self.step_delay - 0.05)
                elif k == pygame.K_MINUS:
                    self.step_delay = min(2.0,  self.step_delay + 0.05)

        return True

    # ── Update (physics / timers) ─────────────────────────────────────────────
    def _update(self, dt: float):
        # Smooth visual lerp toward logical position
        tr, tc = self.obs
        self.vrow += (tr - self.vrow) * min(1.0, C.MOVE_LERP_SPEED * dt)
        self.vcol += (tc - self.vcol) * min(1.0, C.MOVE_LERP_SPEED * dt)

        if self.env.done:
            # Short pause then auto-reset
            self.end_timer += dt
            if self.end_timer >= C.RESET_PAUSE_S:
                self._reset()
            return

        # Agent auto-step
        if self.mode == self.MODE_AGENT and not self.agent_paused:
            self.step_timer += dt
            if self.step_timer >= self.step_delay:
                self.step_timer = 0.0
                self._agent_step()

    # ── Render ────────────────────────────────────────────────────────────────
    def _render(self):
        overlays = self._collect_overlays()

        self.renderer.draw(
            visual_pos   = (self.vrow, self.vcol),
            actual_pos   = self.obs,
            path_history = self.path if self.show_trail else [],
            mode         = self.mode,
            overlays     = overlays,
            episode_info = {
                "episode":    self.episode_num,
                "steps":      self.env.episode_steps,
                "return":     self.env.episode_return,
                "done":       self.env.done,
                "state":      self.obs,
                "paused":     self.agent_paused,
                "step_delay": self.step_delay,
            },
        )

    # ── Helpers ───────────────────────────────────────────────────────────────
    def _collect_overlays(self) -> dict:
        if self.agent is None:
            return {}
        try:
            raw = self.agent.get_overlays()
        except Exception:
            return {}
        out = {"algo": raw.get("algo", "—")}
        if self.show_values and "V" in raw:
            out["V"] = raw["V"]
        if self.show_policy and "policy" in raw:
            out["policy"] = raw["policy"]
        return out

    def _execute(self, action: int):
        obs, _, done, _ = self.env.step(action)
        self.obs = obs
        self.total_steps += 1
        if not self.path or self.path[-1] != obs:
            self.path.append(obs)

    def _agent_step(self):
        if self.agent is None or self.env.done:
            return
        action = self.agent.act(self.obs)
        self._execute(action)

    def _reset(self):
        self.obs          = self.env.reset()
        self.vrow         = float(self.obs[0])
        self.vcol         = float(self.obs[1])
        self.path         = [self.obs]
        self.step_timer   = 0.0
        self.end_timer    = 0.0
        self.agent_paused = False
        self.episode_num += 1

    def _switch_mode(self):
        self.mode = (
            self.MODE_AGENT if self.mode == self.MODE_MANUAL
            else self.MODE_MANUAL
        )
        self._reset()
        if self.mode == self.MODE_AGENT:
            self.agent_paused = False
