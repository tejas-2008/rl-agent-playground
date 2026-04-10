"""
game/renderer.py — GLRenderer
==============================
OpenGL 2-D renderer for the RL Grid Playground.
Knows nothing about agents or algorithms — it just draws what it's told.

Stack: pygame (window/fonts/events) + PyOpenGL (2-D immediate mode)
Coordinate system: orthographic pixel-space, origin bottom-left.
"""

import math
import time
import numpy as np
import pygame
from pygame.locals import DOUBLEBUF, OPENGL
from OpenGL.GL import (
    glBegin, glEnd, glVertex2f, glColor3f, glColor4f,
    glLineWidth, glEnable, glDisable, glBlendFunc,
    GL_LINES, GL_QUADS, GL_TRIANGLE_FAN, GL_LINE_LOOP, GL_LINE_STRIP,
    GL_BLEND, GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA,
    glMatrixMode, glLoadIdentity, glOrtho,
    GL_PROJECTION, GL_MODELVIEW,
    GL_TEXTURE_2D, glGenTextures, glBindTexture, glTexImage2D,
    glTexParameteri, GL_TEXTURE_MIN_FILTER, GL_TEXTURE_MAG_FILTER,
    GL_LINEAR, GL_RGBA, GL_UNSIGNED_BYTE,
    glDeleteTextures,
    glViewport, glClear, glClearColor, GL_COLOR_BUFFER_BIT,
)

from game.env import (
    MazeEnv, FREE, WALL, START, GOAL, HOLE, ACTIONS, DELTAS, ACTION_NAMES,
)
import game.config as C


# ── Low-level GL helpers ──────────────────────────────────────────────────────

def _lerp(a, b, t):
    return a + (b - a) * max(0.0, min(1.0, t))

def _lerp3(ca, cb, t):
    return (_lerp(ca[0], cb[0], t), _lerp(ca[1], cb[1], t), _lerp(ca[2], cb[2], t))

def _value_color(v, v_min, v_max):
    t = 0.5 if v_max == v_min else (v - v_min) / (v_max - v_min)
    return _lerp3(C.VAL_LOW_COLOR, C.VAL_HIGH_COLOR, max(0.0, min(1.0, t)))

def _quad(x, y, w, h, color, alpha=1.0):
    if alpha < 1.0:
        glEnable(GL_BLEND); glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glColor4f(*color, alpha)
    else:
        glColor3f(*color)
    glBegin(GL_QUADS)
    glVertex2f(x, y); glVertex2f(x+w, y)
    glVertex2f(x+w, y+h); glVertex2f(x, y+h)
    glEnd()

def _quad_outline(x, y, w, h, color, lw=1.0):
    glLineWidth(lw); glColor3f(*color)
    glBegin(GL_LINE_LOOP)
    glVertex2f(x, y); glVertex2f(x+w, y)
    glVertex2f(x+w, y+h); glVertex2f(x, y+h)
    glEnd()

def _circle(cx, cy, r, color, alpha=1.0, segs=C.CIRCLE_SEGS):
    glEnable(GL_BLEND); glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
    glColor4f(*color, alpha)
    glBegin(GL_TRIANGLE_FAN)
    glVertex2f(cx, cy)
    for i in range(segs + 1):
        a = 2 * math.pi * i / segs
        glVertex2f(cx + r * math.cos(a), cy + r * math.sin(a))
    glEnd()

def _circle_outline(cx, cy, r, color, lw=2.0, segs=C.CIRCLE_SEGS):
    glLineWidth(lw); glColor3f(*color)
    glBegin(GL_LINE_LOOP)
    for i in range(segs):
        a = 2 * math.pi * i / segs
        glVertex2f(cx + r * math.cos(a), cy + r * math.sin(a))
    glEnd()

def _arrow(cx, cy, action, cs):
    """Filled arrowhead pointing in `action` direction, cell-size cs."""
    dr, dc  = DELTAS[action]
    length  = cs * 0.30
    hw      = length * 0.42
    tip_x   = cx + dc * length
    tip_y   = cy - dr * length
    bx      = cx - dc * length * 0.5
    by      = cy + dr * length * 0.5
    px, py  = dr, dc
    glColor4f(*C.ARROW_COLOR, C.ARROW_ALPHA)
    glEnable(GL_BLEND); glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
    glBegin(GL_TRIANGLE_FAN)
    glVertex2f(tip_x, tip_y)
    glVertex2f(bx + px*hw, by + py*hw)
    glVertex2f(bx - px*hw, by - py*hw)
    glEnd()
    glLineWidth(1.5)
    glBegin(GL_LINES)
    glVertex2f(cx, cy); glVertex2f(tip_x, tip_y)
    glEnd()

def _text_texture(font, text, color):
    surf = font.render(text, True, color)
    data = pygame.image.tostring(surf, "RGBA", True)
    w, h = surf.get_size()
    tex  = glGenTextures(1)
    glBindTexture(GL_TEXTURE_2D, tex)
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, data)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
    return tex, w, h

def _draw_text(tex, x, y, w, h):
    from OpenGL.GL import glTexCoord2f
    glEnable(GL_TEXTURE_2D); glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
    glColor4f(1, 1, 1, 1)
    glBindTexture(GL_TEXTURE_2D, tex)
    glBegin(GL_QUADS)
    glTexCoord2f(0,0); glVertex2f(x, y)
    glTexCoord2f(1,0); glVertex2f(x+w, y)
    glTexCoord2f(1,1); glVertex2f(x+w, y+h)
    glTexCoord2f(0,1); glVertex2f(x, y+h)
    glEnd()
    glDisable(GL_TEXTURE_2D)
    glDeleteTextures(1, [tex])


# ── Main renderer ─────────────────────────────────────────────────────────────

class GLRenderer:
    """
    Draws the maze, agent, overlays, and HUD panel.
    Pure rendering — no game state is modified here.

    draw() accepts all state it needs as arguments:
      visual_pos   — (float_row, float_col) smooth agent position
      actual_pos   — (row, col)             logical agent cell
      path_history — list of (row, col) visited cells
      mode         — 'manual' | 'agent'
      overlays     — {'V': np.ndarray, 'policy': np.ndarray, 'algo': str}
      episode_info — dict with step/return/done/paused keys
    """

    def __init__(self, env: MazeEnv, title: str = "RL Grid Playground"):
        self.env = env

        pygame.init()
        pygame.display.set_caption(title)
        self.screen = pygame.display.set_mode(
            (C.WIN_W, C.WIN_H), DOUBLEBUF | OPENGL
        )
        self.clock = pygame.time.Clock()

        self.font_sm   = pygame.font.SysFont("monospace", 13)
        self.font_md   = pygame.font.SysFont("monospace", 15, bold=True)
        self.font_lg   = pygame.font.SysFont("monospace", 20, bold=True)
        self.font_cell = pygame.font.SysFont("monospace", 11)
        self.font_mode = pygame.font.SysFont("monospace", 22, bold=True)

        glViewport(0, 0, C.WIN_W, C.WIN_H)
        glMatrixMode(GL_PROJECTION); glLoadIdentity()
        glOrtho(0, C.WIN_W, 0, C.WIN_H, -1, 1)
        glMatrixMode(GL_MODELVIEW); glLoadIdentity()
        glEnable(GL_BLEND); glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

        self._compute_layout()

    # ── Layout ────────────────────────────────────────────────────────────────
    def _compute_layout(self):
        grid_w = C.WIN_W - C.PANEL_W - 2 * C.GRID_MARGIN
        grid_h = C.WIN_H - 2 * C.GRID_MARGIN
        cs     = min(grid_w / self.env.cols, grid_h / self.env.rows)
        self.cs   = cs
        actual_w  = cs * self.env.cols
        actual_h  = cs * self.env.rows
        self.ox   = C.GRID_MARGIN + (grid_w - actual_w) / 2
        self.oy   = (C.WIN_H - actual_h) / 2

    def _cell_rect(self, row, col):
        """GL pixel rect (x,y=bottom,w,h) for integer cell position."""
        x = self.ox + col * self.cs + C.CELL_PAD
        y = self.oy + (self.env.rows - 1 - row) * self.cs + C.CELL_PAD
        w = self.cs - 2 * C.CELL_PAD
        h = self.cs - 2 * C.CELL_PAD
        return x, y, w, h

    def _cell_centre(self, row, col):
        """GL pixel centre for a possibly float (row, col)."""
        x = self.ox + (col + 0.5) * self.cs
        y = self.oy + (self.env.rows - 0.5 - row) * self.cs
        return x, y

    # ── Main draw call ────────────────────────────────────────────────────────
    def draw(
        self,
        visual_pos:   tuple,
        actual_pos:   tuple,
        path_history: list,
        mode:         str,
        overlays:     dict,
        episode_info: dict,
    ):
        glClearColor(*C.BG_COLOR, 1.0)
        glClear(GL_COLOR_BUFFER_BIT)

        V      = overlays.get("V")
        policy = overlays.get("policy")

        self._draw_cells(V)
        self._draw_path(path_history)
        if policy is not None:
            self._draw_policy(policy)
        self._draw_agent(visual_pos)
        self._draw_panel(mode, overlays, episode_info, actual_pos)

        pygame.display.flip()

    # ── Layer: cells ──────────────────────────────────────────────────────────
    def _draw_cells(self, V):
        t_now = time.time()
        v_min = float(V.min()) if V is not None else 0
        v_max = float(V.max()) if V is not None else 1

        for r in range(self.env.rows):
            for c in range(self.env.cols):
                state = (r, c)
                ct    = self.env.grid[r, c]
                x, y, w, h = self._cell_rect(r, c)

                # Base fill
                if (V is not None
                        and ct not in (WALL,)
                        and state in self.env.state_idx
                        and state not in self.env.terminal_states):
                    idx   = self.env.state_idx[state]
                    color = _value_color(V[idx], v_min, v_max)
                    alpha = 0.82
                else:
                    color = C.CELL_FILL[ct]
                    alpha = 1.0

                # Pulsing goal overlay
                if ct == GOAL:
                    pulse = 0.5 + 0.5 * math.sin(2 * math.pi * C.GOAL_PULSE_HZ * t_now)
                    glow  = _lerp3(C.CELL_FILL[GOAL], (0.30, 0.95, 0.60), pulse * 0.4)
                    _quad(x, y, w, h, glow, alpha=1.0)
                else:
                    _quad(x, y, w, h, color, alpha=alpha)

                _quad_outline(x, y, w, h, C.CELL_BORDER[ct], lw=1.2)

                # Wall hatch
                if ct == WALL:
                    glColor3f(0.10, 0.10, 0.13)
                    glLineWidth(0.8)
                    glBegin(GL_LINES)
                    glVertex2f(x, y);   glVertex2f(x+w, y+h)
                    glVertex2f(x+w, y); glVertex2f(x,   y+h)
                    glEnd()

                # Value text (only if heatmap active)
                if V is not None and ct != WALL and state in self.env.state_idx:
                    idx = self.env.state_idx[state]
                    tex, tw, th = _text_texture(
                        self.font_cell, f"{V[idx]:+.1f}", (230, 232, 245))
                    cx, cy = self._cell_centre(r, c)
                    _draw_text(tex, cx - tw/2, cy - th/2, tw, th)

    # ── Layer: path trail ─────────────────────────────────────────────────────
    def _draw_path(self, history):
        if len(history) < 2:
            return
        glEnable(GL_BLEND); glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glLineWidth(C.PATH_WIDTH)
        glColor4f(*C.PATH_COLOR, C.PATH_ALPHA)
        glBegin(GL_LINE_STRIP)
        for s in history:
            cx, cy = self._cell_centre(*s)
            glVertex2f(cx, cy)
        glEnd()
        r_dot = self.cs * 0.07
        for s in history[:-1]:
            cx, cy = self._cell_centre(*s)
            _circle(cx, cy, r_dot, C.PATH_COLOR, alpha=0.65)

    # ── Layer: policy arrows ──────────────────────────────────────────────────
    def _draw_policy(self, policy):
        for r in range(self.env.rows):
            for c in range(self.env.cols):
                state = (r, c)
                if self.env.grid[r, c] == WALL:
                    continue
                if state in self.env.terminal_states:
                    continue
                if state not in self.env.state_idx:
                    continue
                cx, cy = self._cell_centre(r, c)
                action = policy[self.env.state_idx[state]]
                _arrow(cx, cy, action, self.cs)

    # ── Layer: agent ──────────────────────────────────────────────────────────
    def _draw_agent(self, visual_pos):
        vr, vc  = visual_pos
        cx, cy  = self._cell_centre(vr, vc)
        radius  = self.cs * 0.24
        # Glow ring
        _circle(cx, cy, radius * 1.55, C.AGENT_GLOW, alpha=0.14)
        _circle(cx, cy, radius * 1.20, C.AGENT_GLOW, alpha=0.10)
        # Body
        _circle(cx, cy, radius, C.AGENT_FILL, alpha=1.0)
        _circle_outline(cx, cy, radius, C.AGENT_OUTLINE, lw=2.0)

    # ── Layer: HUD panel ──────────────────────────────────────────────────────
    def _draw_panel(self, mode, overlays, ep_info, actual_pos):
        px = C.WIN_W - C.PANEL_W
        _quad(px, 0, C.PANEL_W, C.WIN_H, C.PANEL_BG, alpha=0.96)
        glColor3f(*C.PANEL_DIVIDER)
        glLineWidth(1.5)
        glBegin(GL_LINES)
        glVertex2f(px, 0); glVertex2f(px, C.WIN_H)
        glEnd()

        y = C.WIN_H - 22

        def text(txt, color=C.HUD_TEXT, font=None, indent=12):
            nonlocal y
            f = font or self.font_md
            tex, tw, th = _text_texture(f, txt, color)
            _draw_text(tex, px + indent, y - th, tw, th)
            y -= th + 5

        def sep():
            nonlocal y
            glColor3f(*C.PANEL_DIVIDER)
            glLineWidth(1.0)
            glBegin(GL_LINES)
            glVertex2f(px + 10, y); glVertex2f(px + C.PANEL_W - 10, y)
            glEnd()
            y -= 8

        # Mode badge
        mode_col = C.MODE_MANUAL_COL if mode == "manual" else C.MODE_AGENT_COL
        badge_label = "MANUAL MODE" if mode == "manual" else "AGENT MODE"
        _quad(px + 8, y - 26, C.PANEL_W - 16, 26, mode_col, alpha=0.22)
        _quad_outline(px + 8, y - 26, C.PANEL_W - 16, 26, mode_col, lw=1.0)
        bgtex, bw, bh = _text_texture(self.font_mode, badge_label,
            tuple(min(0, max(255, int(c * 255 * 1.4))) for c in mode_col))
        _draw_text(bgtex, px + (C.PANEL_W - bw) // 2, y - bh - 2, bw, bh)
        y -= 34

        sep()

        # Env info
        text("ENVIRONMENT", color=C.HUD_TITLE, font=self.font_lg)
        text(f"Grid   {self.env.rows}×{self.env.cols}", font=self.font_sm)
        text(f"States {self.env.n_states}", font=self.font_sm)
        text(f"γ      {self.env.gamma}", font=self.font_sm)
        text(f"Slip   {self.env.slip_prob}", font=self.font_sm)
        sep()

        # Algorithm info
        algo_name = overlays.get("algo", "—")
        V         = overlays.get("V")
        text("AGENT", color=C.HUD_TITLE, font=self.font_lg)
        text(f"Algo   {algo_name}", font=self.font_sm)
        trained = "Yes" if V is not None else "No"
        trained_col = C.HUD_OK if V is not None else C.HUD_WARN
        text(f"Trained {trained}", color=trained_col, font=self.font_sm)
        sep()

        # Episode info
        text("EPISODE", color=C.HUD_TITLE, font=self.font_lg)
        text(f"Ep     {ep_info.get('episode', 0)}", font=self.font_sm)
        text(f"Steps  {ep_info.get('steps', 0)}", font=self.font_sm)
        ret = ep_info.get('return', 0.0)
        text(f"Return {ret:+.2f}", font=self.font_sm)
        state = ep_info.get('state', actual_pos)
        text(f"Pos    {state}", font=self.font_sm)

        if ep_info.get('done'):
            ct = self.env.grid[actual_pos]
            status_txt = "GOAL ✓" if ct == GOAL else "HOLE ✗"
            status_col = C.HUD_OK if ct == GOAL else C.HUD_WARN
            text(status_txt, color=status_col, font=self.font_lg)

        if mode == "agent":
            paused = ep_info.get('paused', False)
            ptext  = "PAUSED" if paused else "RUNNING"
            pcol   = C.HUD_WARN if paused else C.HUD_OK
            text(f"       {ptext}", color=pcol, font=self.font_sm)
            text(f"Speed  {ep_info.get('step_delay', 0.3):.2f}s", font=self.font_sm)

        sep()

        # Controls
        text("CONTROLS", color=C.HUD_TITLE, font=self.font_lg)
        controls = [
            ("TAB",   "Switch mode"),
            ("R",     "Reset episode"),
            ("V",     "Value heatmap"),
            ("P",     "Policy arrows"),
            ("T",     "Path trail"),
        ]
        if mode == "manual":
            controls = [("WASD/↑↓←→", "Move"), ("R", "Reset")] + controls[2:]
        else:
            controls = [
                ("SPACE", "Pause / Step"),
                ("+/-",   "Speed"),
            ] + controls[2:]

        for key, desc in controls:
            tk, wk, hk = _text_texture(self.font_sm, f"[{key}]", C.HUD_KEY)
            td, wd, hd = _text_texture(self.font_sm, f" {desc}", C.HUD_TEXT)
            _draw_text(tk, px + 12, y - hk, wk, hk)
            _draw_text(td, px + 12 + wk, y - hd, wd, hd)
            y -= hk + 5

        sep()

        # Legend
        text("LEGEND", color=C.HUD_TITLE, font=self.font_lg)
        for ct, label in [(START,"Start"),(GOAL,"Goal"),(HOLE,"Hole"),(WALL,"Wall")]:
            _quad(px + 12, y - 14, 14, 14, C.CELL_FILL[ct])
            tl, wl, hl = _text_texture(self.font_sm, f"  {label}", C.HUD_TEXT)
            _draw_text(tl, px + 12, y - hl, wl, hl)
            y -= hl + 5

    def close(self):
        pygame.quit()
