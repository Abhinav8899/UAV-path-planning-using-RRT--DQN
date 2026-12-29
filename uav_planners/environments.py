"""
environments.py — Benchmark environment definitions
=====================================================

Environments are labelled consistently as Env1-Env4 throughout the codebase,
matching Table 3 of the paper:
  Env1  Dense rectangular workspace   (50×50×10 m,  12 obstacles)
  Env2  Complex thin-pillar workspace (30×30×15 m,  15 obstacles)
  Env3  Open sparse workspace         (30×30×15 m,   7 obstacles)
  Env4  Large complex+trap workspace  (150×150×30 m, dynamic)

All obstacle arrays are (N, 6) float64: [x_lo, y_lo, z_lo, x_hi, y_hi, z_hi].
"""

import numpy as np
from typing import NamedTuple, List


class Environment(NamedTuple):
    name:       str          # e.g. "Env1_Dense"
    bounds:     np.ndarray   # shape (3, 2)  — [[xmin,xmax],[ymin,ymax],[zmin,zmax]]
    start:      np.ndarray   # shape (3,)
    goal:       np.ndarray   # shape (3,)
    obstacles:  np.ndarray   # shape (N, 6)  — axis-aligned boxes
    description: str


def _box(x0, y0, z0, x1, y1, z1) -> List[float]:
    return [x0, y0, z0, x1, y1, z1]


# ─────────────────────────────────────────────────────────────────────────────
# Env1 — Dense rectangular (50×50×10 m, 12 obstacles)
# ─────────────────────────────────────────────────────────────────────────────
_ENV1_OBSTACLES = np.array([
    _box( 5,  5, 0, 10, 10, 8),
    _box(12, 18, 0, 17, 23, 6),
    _box(20,  5, 0, 25, 10, 9),
    _box(28, 15, 0, 33, 20, 7),
    _box(35, 25, 0, 40, 30, 8),
    _box(10, 30, 0, 15, 35, 5),
    _box(22, 28, 0, 27, 33, 6),
    _box(38,  8, 0, 43, 13, 9),
    _box( 5, 42, 0, 10, 47, 7),
    _box(30, 38, 0, 35, 43, 8),
    _box(18, 40, 0, 23, 45, 6),
    _box(40, 26, 0, 45, 31, 7),   # shifted so goal [47,33,5] is ≥1.0 m clear
], dtype=np.float64)

ENV1 = Environment(
    name        = "Env1_Dense",
    bounds      = np.array([[0, 50], [0, 50], [0, 10]], dtype=np.float64),
    start       = np.array([2.0,  2.0, 2.0]),
    goal        = np.array([47.0, 33.0, 5.0]),   # ≥1.0 m from all obstacles
    obstacles   = _ENV1_OBSTACLES,
    description = "Dense: 50×50×10 m, 12 box obstacles, narrow corridors",
)

# ─────────────────────────────────────────────────────────────────────────────
# Env2 — Complex thin-pillar workspace (30×30×15 m, 15 obstacles)
# ─────────────────────────────────────────────────────────────────────────────
_ENV2_OBSTACLES = np.array([
    _box(-8,  -8, 0, -5,  -5, 12),
    _box(-8,   0, 0, -5,   3, 12),
    _box(-8,   8, 0, -5,  11, 12),
    _box( 0,  -8, 0,  3,  -5, 12),
    _box( 0,   8, 0,  3,  11, 12),
    _box( 8,  -8, 0, 11,  -5, 12),
    _box( 8,   0, 0, 11,   3, 12),
    _box( 8,   8, 0, 11,  11, 12),
    _box(-4,  -4, 0, -1,  -1, 10),
    _box(-4,   4, 0, -1,   7, 10),
    _box( 4,  -4, 0,  7,  -1, 10),
    _box( 4,   4, 0,  7,   7, 10),
    _box(-2,  -2, 0,  1,   1,  8),
    _box( 2,  -6, 0,  5,  -3,  9),
    _box(-6,   2, 0, -3,   5,  9),
], dtype=np.float64)

ENV2 = Environment(
    name        = "Env2_Complex",
    bounds      = np.array([[-15, 15], [-15, 15], [0, 15]], dtype=np.float64),
    start       = np.array([-12.0, -12.0, 1.0]),
    goal        = np.array([ 12.0,  12.0, 5.0]),
    obstacles   = _ENV2_OBSTACLES,
    description = "Complex: 30×30×15 m, 15 thin tall pillars, symmetrical layout",
)

# ─────────────────────────────────────────────────────────────────────────────
# Env3 — Open sparse workspace (30×30×15 m, 7 obstacles)
# ─────────────────────────────────────────────────────────────────────────────
_ENV3_OBSTACLES = np.array([
    _box(-10,  -5, 0, -6,  -1, 10),
    _box( -5,   5, 0, -1,   9, 10),
    _box(  3,  -8, 0,  7,  -4,  8),
    _box(  6,   3, 0, 10,   7,  9),
    _box( -3,  -3, 0,  1,   1,  7),
    _box(-10,   7, 0, -6,  11,  6),
    _box(  7,  -2, 0, 11,   2,  8),
], dtype=np.float64)

ENV3 = Environment(
    name        = "Env3_Open",
    bounds      = np.array([[-15, 15], [-15, 15], [0, 15]], dtype=np.float64),
    start       = np.array([-12.0, -12.0, 1.0]),
    goal        = np.array([ 12.0,  12.0, 5.0]),
    obstacles   = _ENV3_OBSTACLES,
    description = "Open: 30×30×15 m, 7 scattered obstacles, relatively uncluttered",
)

# ─────────────────────────────────────────────────────────────────────────────
# Env4 — Large complex + trap workspace (150×150×30 m)
# ─────────────────────────────────────────────────────────────────────────────
def _make_env4_obstacles() -> np.ndarray:
    obs = []
    # Central wall with gap
    obs += [_box(-5, -60, 0, 5, -10, 15)]
    obs += [_box(-5,  10, 0, 5,  60, 15)]
    # Outer ring pillars
    for x in [-40, -20, 0, 20, 40]:
        obs += [_box(x - 2, -70, 0, x + 2, -60, 12)]
        obs += [_box(x - 2,  60, 0, x + 2,  70, 12)]
    for y in [-40, -20, 0, 20, 40]:
        obs += [_box(-70, y - 2, 0, -60, y + 2, 12)]
        obs += [_box( 60, y - 2, 0,  70, y + 2, 12)]
    # Interior scattered blocks
    for i, (bx, by, bz) in enumerate([
        (20,  20, 18), (-20, -20, 18), (30, -30, 15),
        (-30, 30, 15), (10, -10, 20),  (-10, 10, 20),
        (40,   5, 10), (-40, -5, 10),  (5,   40, 12),
        (-5, -40, 12),
    ]):
        obs += [_box(bx - 3, by - 3, 0, bx + 3, by + 3, bz)]
    return np.array(obs, dtype=np.float64)

ENV4 = Environment(
    name        = "Env4_LargeComplex",
    bounds      = np.array([[-75, 75], [-75, 75], [0, 30]], dtype=np.float64),
    start       = np.array([-60.0, -60.0, 2.0]),
    goal        = np.array([ 60.0,  60.0, 5.0]),
    obstacles   = _make_env4_obstacles(),
    description = "Large+Trap: 150×150×30 m, central wall barrier, outer ring, interior pillars",
)

ALL_ENVIRONMENTS = [ENV1, ENV2, ENV3, ENV4]
