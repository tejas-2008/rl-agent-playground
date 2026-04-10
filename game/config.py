"""
game/config.py
All visual and game-timing constants for the Game Pipeline.
Import this wherever you need colors or layout — no game logic here.
"""

# ── Window layout ─────────────────────────────────────────────────────────────
WIN_W        = 1120
WIN_H        = 760
PANEL_W      = 270        # right HUD panel width
GRID_MARGIN  = 30         # px margin around grid area
CELL_PAD     = 5          # px gap between neighbouring cells (makes border visible)
CIRCLE_SEGS  = 52         # polygon resolution for circles

# ── Animation timing ──────────────────────────────────────────────────────────
MOVE_LERP_SPEED  = 11.0   # agent visual lerp speed (cells/sec)
AGENT_STEP_DELAY = 0.32   # default seconds between auto-steps in agent mode
GOAL_PULSE_HZ    = 2.2    # goal glow pulse frequency (Hz)
RESET_PAUSE_S    = 1.4    # seconds to pause after episode ends before auto-reset

# ── Cell colors (R, G, B) floats 0–1 ─────────────────────────────────────────
# Cell type integers (duplicated here so config is standalone)
FREE  = 0
WALL  = 1
START = 2
GOAL  = 3
HOLE  = 4

CELL_FILL = {
    FREE:  (0.105, 0.112, 0.145),
    WALL:  (0.052, 0.052, 0.065),
    START: (0.145, 0.310, 0.600),
    GOAL:  (0.110, 0.580, 0.340),
    HOLE:  (0.660, 0.130, 0.130),
}

CELL_BORDER = {
    FREE:  (0.180, 0.190, 0.240),
    WALL:  (0.038, 0.038, 0.048),
    START: (0.190, 0.400, 0.760),
    GOAL:  (0.170, 0.730, 0.440),
    HOLE:  (0.840, 0.200, 0.200),
}

# ── Other element colors ──────────────────────────────────────────────────────
BG_COLOR       = (0.050, 0.055, 0.070)
PANEL_BG       = (0.068, 0.072, 0.092)
PANEL_DIVIDER  = (0.160, 0.170, 0.215)

AGENT_FILL     = (0.960, 0.840, 0.200)   # gold
AGENT_OUTLINE  = (1.000, 1.000, 1.000)
AGENT_GLOW     = (0.960, 0.840, 0.200)

PATH_COLOR     = (0.960, 0.840, 0.200)
PATH_ALPHA     = 0.40
PATH_WIDTH     = 3.0

ARROW_COLOR    = (0.700, 0.720, 0.860)
ARROW_ALPHA    = 0.85

VAL_LOW_COLOR  = (0.780, 0.150, 0.150)
VAL_HIGH_COLOR = (0.150, 0.730, 0.390)

# HUD text colors  (as (R,G,B) for pygame font  ×255)
HUD_TITLE      = (100, 220, 140)
HUD_KEY        = (255, 210,  70)
HUD_TEXT       = (210, 212, 225)
HUD_DIM        = (120, 122, 145)
HUD_WARN       = (240, 100, 100)
HUD_OK         = ( 80, 210, 120)

# Mode badge colors
MODE_MANUAL_COL = (0.20, 0.50, 0.90)
MODE_AGENT_COL  = (0.15, 0.72, 0.42)
