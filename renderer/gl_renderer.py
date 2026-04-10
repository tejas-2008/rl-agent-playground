"""
renderer/gl_renderer.py
OpenGL renderer for the RL Grid Playground.

Stack
-----
  pygame  — window creation, event loop, font rendering → GL textures
  PyOpenGL — 2-D immediate-mode drawing (orthographic projection)

Coordinate system
-----------------
  OpenGL origin is bottom-left.
  Grid origin is top-left (row 0 = top).
  Conversion:  gl_y  =  win_h - offset_y - (row+1)*cell_h

Visual layers (drawn in order)
-------------------------------
  1. Background
  2. Cell quads  (color-coded by type or value heatmap)
  3. Cell border lines
  4. Policy arrows
  5. Path trail   (translucent quads connecting visited cells)
  6. Agent circle
  7. HUD text     (mode, controls — rendered as GL textures via pygame fonts)
"""

from __future__ import annotations
import math
import numpy as np
import pygame
from pygame.locals import DOUBLEBUF, OPENGL, QUIT, KEYDOWN
from OpenGL.GL import (
    glBegin, glEnd, glVertex2f, glColor3f, glColor4f,
    glLineWidth, glEnable, glDisable, glBlendFunc,
    GL_LINES, GL_QUADS, GL_TRIANGLE_FAN, GL_LINE_LOOP,
    GL_BLEND, GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA,
    glMatrixMode, glLoadIdentity, glOrtho,
    GL_PROJECTION, GL_MODELVIEW,
    GL_TEXTURE_2D, glGenTextures, glBindTexture, glTexImage2D,
    glTexParameteri, GL_TEXTURE_MIN_FILTER, GL_TEXTURE_MAG_FILTER,
    GL_LINEAR, GL_RGBA, GL_UNSIGNED_BYTE,
    glDeleteTextures, GL_LINE_STRIP,
    glViewport, glClear, glClearColor,
    GL_COLOR_BUFFER_BIT,
)

from maze.env   import GridMaze
from maze.types import (
    FREE, WALL, START, GOAL, HOLE,
    ACTIONS, DELTAS, ACTION_NAMES,
    CELL_COLOR, CELL_BORDER_COLOR,
    AGENT_COLOR, PATH_COLOR, ARROW_COLOR,
    VALUE_LOW_COLOR, VALUE_HIGH_COLOR, BG_COLOR,
)

# ── Layout constants ──────────────────────────────────────────────────────────
WIN_W, WIN_H   = 900, 700
PANEL_W        = 220       # right panel width for HUD
GRID_MARGIN    = 20        # px margin around the grid
CELL_PADDING   = 3         # px gap between cells (border effect)
CIRCLE_SEGS    = 48        # smoothness of the agent circle
ARROW_SCALE    = 0.28      # fraction of cell_size for arrow length
AGENT_RADIUS   = 0.22      # fraction of cell_size
PATH_WIDTH     = 3.0       # GL line width for path trail

# HUD colours
HUD_BG         = (0.10, 0.10, 0.13)
HUD_TEXT_COLOR = (220, 220, 230)
HUD_TITLE_COLOR= (100, 220, 140)
HUD_KEY_COLOR  = (255, 210,  70)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _lerp_color(ca, cb, t):
    """Linear interpolate between two RGB tuples."""
    return tuple(ca[i] + (cb[i] - ca[i]) * t for i in range(3))


def _value_color(v, v_min, v_max):
    """Map a scalar value to a color between VALUE_LOW and VALUE_HIGH."""
    if v_max == v_min:
        return VALUE_HIGH_COLOR
    t = max(0.0, min(1.0, (v - v_min) / (v_max - v_min)))
    return _lerp_color(VALUE_LOW_COLOR, VALUE_HIGH_COLOR, t)


def _make_text_texture(font, text: str, color=(220, 220, 230)):
    """
    Render `text` with pygame font, upload as GL texture.
    Returns (texture_id, width, height).
    """
    surf = font.render(text, True, color)
    data = pygame.image.tostring(surf, "RGBA", True)
    w, h = surf.get_size()
    tex = glGenTextures(1)
    glBindTexture(GL_TEXTURE_2D, tex)
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, data)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
    return tex, w, h


def _draw_text_quad(tex, x, y, w, h):
    """Draw a textured quad at pixel coordinates (y measured from bottom)."""
    from OpenGL.GL import glTexCoord2f
    glEnable(GL_TEXTURE_2D)
    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
    glColor4f(1, 1, 1, 1)
    glBindTexture(GL_TEXTURE_2D, tex)
    glBegin(GL_QUADS)
    glTexCoord2f(0, 0); glVertex2f(x,     y    )
    glTexCoord2f(1, 0); glVertex2f(x + w, y    )
    glTexCoord2f(1, 1); glVertex2f(x + w, y + h)
    glTexCoord2f(0, 1); glVertex2f(x,     y + h)
    glEnd()
    glDisable(GL_TEXTURE_2D)
    glDeleteTextures([tex])


def _draw_filled_circle(cx, cy, r, color, alpha=1.0, segments=CIRCLE_SEGS):
    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
    glColor4f(*color, alpha)
    glBegin(GL_TRIANGLE_FAN)
    glVertex2f(cx, cy)
    for i in range(segments + 1):
        angle = 2.0 * math.pi * i / segments
        glVertex2f(cx + r * math.cos(angle), cy + r * math.sin(angle))
    glEnd()


def _draw_circle_outline(cx, cy, r, color, width=2.0, segments=CIRCLE_SEGS):
    glLineWidth(width)
    glColor3f(*color)
    glBegin(GL_LINE_LOOP)
    for i in range(segments):
        angle = 2.0 * math.pi * i / segments
        glVertex2f(cx + r * math.cos(angle), cy + r * math.sin(angle))
    glEnd()


def _draw_quad(x, y, w, h, color, alpha=1.0):
    if alpha < 1.0:
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glColor4f(*color, alpha)
    else:
        glColor3f(*color)
    glBegin(GL_QUADS)
    glVertex2f(x,     y    )
    glVertex2f(x + w, y    )
    glVertex2f(x + w, y + h)
    glVertex2f(x,     y + h)
    glEnd()


def _draw_quad_outline(x, y, w, h, color, line_w=1.5):
    glLineWidth(line_w)
    glColor3f(*color)
    glBegin(GL_LINE_LOOP)
    glVertex2f(x,     y    )
    glVertex2f(x + w, y    )
    glVertex2f(x + w, y + h)
    glVertex2f(x,     y + h)
    glEnd()


def _draw_arrow(cx, cy, action, cell_w, cell_h, color=ARROW_COLOR):
    """Draw a filled arrowhead pointing in `action` direction, centred at (cx, cy)."""
    dr, dc = DELTAS[action]
    length = min(cell_w, cell_h) * ARROW_SCALE
    hw     = length * 0.45   # half-width of arrowhead base

    # Convert grid coords (row-based: UP=-1) to GL coords (UP=+1)
    # Negate dr to flip from grid space to GL space
    dr_gl = -dr

    # tip of the arrow
    tip_x = cx + dc * length
    tip_y = cy + dr_gl * length

    # perpendicular direction
    px, py = -dr_gl, dc

    # base centre (opposite the tip)
    bx = cx - dc * length * 0.5
    by = cy - dr_gl * length * 0.5

    glColor3f(*color)
    glBegin(GL_TRIANGLE_FAN)
    glVertex2f(tip_x, tip_y)
    glVertex2f(bx + px * hw, by + py * hw)
    glVertex2f(bx - px * hw, by - py * hw)
    glEnd()

    # stem
    glLineWidth(2.0)
    glBegin(GL_LINES)
    glVertex2f(cx, cy)
    glVertex2f(tip_x, tip_y)
    glEnd()


# ── Main Renderer ─────────────────────────────────────────────────────────────

class GLRenderer:
    """
    OpenGL renderer for the RL grid playground.

    Usage
    -----
        renderer = GLRenderer(env)
        renderer.set_solution(policy, V)   # after running an algorithm
        running = True
        while running:
            running = renderer.handle_events()
            renderer.draw()
            renderer.clock.tick(60)
    """

    # ── init ──────────────────────────────────────────────────────────────────
    def __init__(self, env: GridMaze, title: str = "RL Grid Playground"):
        self.env   = env
        self.title = title

        pygame.init()
        pygame.display.set_caption(title)
        self.screen = pygame.display.set_mode(
            (WIN_W, WIN_H), DOUBLEBUF | OPENGL
        )
        self.clock = pygame.time.Clock()

        # ── Fonts ──────────────────────────────────────────
        self.font_sm   = pygame.font.SysFont("monospace", 13)
        self.font_md   = pygame.font.SysFont("monospace", 15, bold=True)
        self.font_lg   = pygame.font.SysFont("monospace", 19, bold=True)
        self.font_cell = pygame.font.SysFont("monospace", 12)

        # ── GL projection: pixel-space ortho ───────────────
        self._set_projection()

        # ── State ──────────────────────────────────────────
        self.policy:        np.ndarray | None = None
        self.V:             np.ndarray | None = None
        self.algo_name:     str               = "—"

        self.show_values   = False
        self.show_policy   = True
        self.show_path     = True
        self.animating     = False

        self.agent_pos:    tuple             = env.start_state
        self.path_history: list[tuple]       = [env.start_state]
        self.path_plan:    list[tuple]       = []  # precomputed optimal path
        self.path_step:    int               = 0
        self.anim_timer:   float             = 0.0
        self.anim_delay:   float             = 0.38  # seconds per step

        # precompute cell geometry
        self._compute_layout()

    # ── Layout ────────────────────────────────────────────────────────────────
    def _compute_layout(self):
        grid_area_w = WIN_W - PANEL_W - 2 * GRID_MARGIN
        grid_area_h = WIN_H - 2 * GRID_MARGIN
        cell_w = grid_area_w / self.env.cols
        cell_h = grid_area_h / self.env.rows
        self.cell_size = cs = min(cell_w, cell_h)

        # centre the grid in the available area
        actual_w = cs * self.env.cols
        actual_h = cs * self.env.rows
        self.ox = GRID_MARGIN + (grid_area_w - actual_w) / 2   # left offset
        self.oy = (WIN_H - actual_h) / 2                        # bottom offset (GL)

    def _cell_rect(self, row, col):
        """Return (x, y, w, h) in GL pixel coords (y = bottom of cell)."""
        x = self.ox + col * self.cell_size + CELL_PADDING
        y = self.oy + (self.env.rows - 1 - row) * self.cell_size + CELL_PADDING
        w = self.cell_size - 2 * CELL_PADDING
        h = self.cell_size - 2 * CELL_PADDING
        return x, y, w, h

    def _cell_centre(self, row, col):
        x, y, w, h = self._cell_rect(row, col)
        return x + w / 2, y + h / 2

    # ── GL setup ─────────────────────────────────────────────────────────────
    def _set_projection(self):
        glViewport(0, 0, WIN_W, WIN_H)
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        glOrtho(0, WIN_W, 0, WIN_H, -1, 1)
        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

    # ── Public API ────────────────────────────────────────────────────────────
    def set_solution(
        self,
        policy: np.ndarray,
        V:      np.ndarray,
        algo_name: str = "Policy Iteration",
    ):
        self.policy    = policy
        self.V         = V
        self.algo_name = algo_name
        self._plan_path()

    def _plan_path(self):
        """Walk the greedy policy from start to terminal (max 200 steps)."""
        if self.policy is None:
            return
        state = self.env.start_state
        path  = [state]
        for _ in range(200):
            if self.env.is_terminal(state):
                break
            idx    = self.env.state_idx[state]
            action = self.policy[idx]
            trans  = self.env.transitions(state, action)
            state  = max(trans, key=lambda t: t[1])[0]
            path.append(state)
        self.path_plan  = path
        self.path_history = [self.env.start_state]
        self.path_step    = 0
        self.agent_pos    = self.env.start_state

    def reset_agent(self):
        self.agent_pos    = self.env.start_state
        self.path_history = [self.env.start_state]
        self.path_step    = 0
        self.animating    = False

    def step_agent(self):
        """Advance agent one step along the planned path."""
        if not self.path_plan:
            return
        next_step = self.path_step + 1
        if next_step < len(self.path_plan):
            self.path_step    = next_step
            self.agent_pos    = self.path_plan[next_step]
            self.path_history.append(self.agent_pos)

    # ── Event handling ────────────────────────────────────────────────────────
    def handle_events(self) -> bool:
        """Process pygame events. Returns False when the window should close."""
        dt = self.clock.get_time() / 1000.0

        if self.animating:
            self.anim_timer += dt
            if self.anim_timer >= self.anim_delay:
                self.anim_timer = 0.0
                self.step_agent()
                if self.path_step >= len(self.path_plan) - 1:
                    self.animating = False

        for event in pygame.event.get():
            if event.type == QUIT:
                return False
            if event.type == KEYDOWN:
                k = event.key
                if k in (pygame.K_ESCAPE, pygame.K_q):
                    return False
                elif k == pygame.K_v:
                    self.show_values = not self.show_values
                elif k == pygame.K_p:
                    self.show_policy = not self.show_policy
                elif k == pygame.K_t:
                    self.show_path   = not self.show_path
                elif k == pygame.K_SPACE:
                    self.step_agent()
                elif k == pygame.K_a:
                    self.animating = not self.animating
                    self.anim_timer = 0.0
                elif k == pygame.K_r:
                    self.reset_agent()
                elif k in (pygame.K_PLUS, pygame.K_EQUALS):
                    self.anim_delay = max(0.05, self.anim_delay - 0.05)
                elif k == pygame.K_MINUS:
                    self.anim_delay = min(2.0, self.anim_delay + 0.05)
        return True

    # ── Draw ──────────────────────────────────────────────────────────────────
    def draw(self):
        glClearColor(*BG_COLOR, 1.0)
        glClear(GL_COLOR_BUFFER_BIT)

        self._draw_cells()
        if self.show_path:
            self._draw_path_trail()
        if self.show_policy and self.policy is not None:
            self._draw_policy_arrows()
        self._draw_agent()
        self._draw_panel()

        pygame.display.flip()

    # ── Layer: cells ──────────────────────────────────────────────────────────
    def _draw_cells(self):
        v_min = float(self.V.min()) if self.V is not None else 0
        v_max = float(self.V.max()) if self.V is not None else 1

        for r in range(self.env.rows):
            for c in range(self.env.cols):
                cell_type = self.env.grid[r, c]
                state     = (r, c)
                x, y, w, h = self._cell_rect(r, c)

                # base color
                if self.show_values and self.V is not None \
                        and cell_type != WALL \
                        and state in self.env.state_idx \
                        and state not in self.env.terminal_states:
                    idx   = self.env.state_idx[state]
                    color = _value_color(self.V[idx], v_min, v_max)
                    alpha = 0.85
                else:
                    color = CELL_COLOR[cell_type]
                    alpha = 1.0

                _draw_quad(x, y, w, h, color, alpha=alpha)

                # border
                border_col = CELL_BORDER_COLOR[cell_type]
                _draw_quad_outline(x, y, w, h, border_col, line_w=1.2)

                # wall cross-hatch
                if cell_type == WALL:
                    glColor3f(0.14, 0.14, 0.16)
                    glLineWidth(1.0)
                    glBegin(GL_LINES)
                    glVertex2f(x,     y    ); glVertex2f(x + w, y + h)
                    glVertex2f(x + w, y    ); glVertex2f(x,     y + h)
                    glEnd()

                # value text overlay
                if self.show_values and self.V is not None \
                        and cell_type != WALL \
                        and state in self.env.state_idx:
                    idx = self.env.state_idx[state]
                    txt = f"{self.V[idx]:+.1f}"
                    tex, tw, th = _make_text_texture(
                        self.font_cell, txt, (230, 230, 240))
                    cx, cy = self._cell_centre(r, c)
                    _draw_text_quad(tex, cx - tw/2, cy - th/2, tw, th)

    # ── Layer: policy arrows ───────────────────────────────────────────────────
    def _draw_policy_arrows(self):
        for r in range(self.env.rows):
            for c in range(self.env.cols):
                state = (r, c)
                if self.env.grid[r, c] == WALL:
                    continue
                if state in self.env.terminal_states:
                    continue
                if state not in self.env.state_idx:
                    continue

                idx    = self.env.state_idx[state]
                action = self.policy[idx]
                cx, cy = self._cell_centre(r, c)
                _draw_arrow(cx, cy, action, self.cell_size, self.cell_size)

    # ── Layer: path trail ─────────────────────────────────────────────────────
    def _draw_path_trail(self):
        if len(self.path_history) < 2:
            return

        # Translucent connecting line
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glLineWidth(PATH_WIDTH)
        glColor4f(*PATH_COLOR)
        glBegin(GL_LINE_STRIP)
        for state in self.path_history:
            cx, cy = self._cell_centre(*state)
            glVertex2f(cx, cy)
        glEnd()

        # Small circle at each visited cell
        r_dot = self.cell_size * 0.08
        for state in self.path_history[:-1]:
            cx, cy = self._cell_centre(*state)
            _draw_filled_circle(cx, cy, r_dot, PATH_COLOR[:3], alpha=0.7)

    # ── Layer: agent ──────────────────────────────────────────────────────────
    def _draw_agent(self):
        r, c   = self.agent_pos
        cx, cy = self._cell_centre(r, c)
        radius = self.cell_size * AGENT_RADIUS

        # glow ring
        _draw_filled_circle(cx, cy, radius * 1.45, AGENT_COLOR, alpha=0.18)
        # body
        _draw_filled_circle(cx, cy, radius, AGENT_COLOR, alpha=1.0)
        # outline
        _draw_circle_outline(cx, cy, radius, (1.0, 1.0, 1.0), width=2.0)

    # ── Layer: HUD panel ──────────────────────────────────────────────────────
    def _draw_panel(self):
        px = WIN_W - PANEL_W
        # panel background
        _draw_quad(px, 0, PANEL_W, WIN_H, HUD_BG, alpha=0.95)
        glColor3f(0.25, 0.28, 0.35)
        glLineWidth(1.5)
        glBegin(GL_LINES)
        glVertex2f(px, 0); glVertex2f(px, WIN_H)
        glEnd()

        y = WIN_H - 28
        def label(text, color=HUD_TEXT_COLOR, font=None):
            nonlocal y
            f   = font or self.font_md
            tex, tw, th = _make_text_texture(f, text, color)
            _draw_text_quad(tex, px + 12, y - th, tw, th)
            y -= th + 6

        label("RL PLAYGROUND", color=HUD_TITLE_COLOR, font=self.font_lg)
        label("─" * 20)
        label(f"Algo : {self.algo_name}")
        label(f"Grid : {self.env.rows}×{self.env.cols}")
        label(f"γ    : {self.env.gamma}")
        label(f"Slip : {self.env.slip_prob}")
        label("─" * 20)

        step_str = (f"{self.path_step+1}/{len(self.path_plan)}"
                    if self.path_plan else "—")
        label(f"Step : {step_str}")
        reached = self.env.is_terminal(self.agent_pos)
        status  = "✓ GOAL" if self.env.grid[self.agent_pos] == GOAL \
                  else ("✗ HOLE" if reached else "moving…")
        label(f"State: {status}")
        label(f"Speed: {self.anim_delay:.2f}s")
        label("─" * 20)

        label("CONTROLS", color=HUD_TITLE_COLOR, font=self.font_lg)
        for key, desc in [
            ("SPACE", "Step agent"),
            ("A",     "Animate"),
            ("R",     "Reset"),
            ("V",     "Values on/off"),
            ("P",     "Policy on/off"),
            ("T",     "Trail on/off"),
            ("+/-",   "Speed"),
            ("Q/ESC", "Quit"),
        ]:
            tex_k, tw_k, th_k = _make_text_texture(self.font_sm, f"[{key}]", HUD_KEY_COLOR)
            tex_d, tw_d, th_d = _make_text_texture(self.font_sm, f" {desc}", HUD_TEXT_COLOR)
            _draw_text_quad(tex_k, px + 12, y - th_k, tw_k, th_k)
            _draw_text_quad(tex_d, px + 12 + tw_k, y - th_d, tw_d, th_d)
            y -= th_k + 5

        # legend
        y -= 10
        label("LEGEND", color=HUD_TITLE_COLOR, font=self.font_lg)
        for cell_type, name in [(START,"Start"), (GOAL,"Goal"),
                                 (HOLE,"Hole"),  (WALL,"Wall")]:
            col = CELL_COLOR[cell_type]
            _draw_quad(px + 12, y - 14, 14, 14, col)
            tex, tw, th = _make_text_texture(self.font_sm, f"  {name}", HUD_TEXT_COLOR)
            _draw_text_quad(tex, px + 12, y - th, tw, th)
            y -= th + 5

    # ── Cleanup ───────────────────────────────────────────────────────────────
    def close(self):
        pygame.quit()
