"""
Shared constants for the whole benchmark suite.
=================================================
Every planner (Proposed Method + all baselines: A*, Dijkstra, RRT*,
Informed-RRT*, PF-RRT*, HPO-RRT*, AGWO) and the benchmark runner import
SAFETY_MARGIN from *this single module*.

Every method inflates obstacles by the identical margin, and any
produced path is validated against the identical hard clearance floor
before being accepted as a result — no planner can look artificially
better than another by using a looser or tighter collision envelope.

Change SAFETY_MARGIN in exactly one place to re-run the whole comparison
under a different real-world UAV footprint.

This module also hosts `box_clearance()` / `batch_box_clearance()`: a
single, shared, vectorised point-to-nearest-AABB distance
implementation used by every planner's collision/clearance checks and
by `benchmark/metrics.py`, so there is exactly one clearance
implementation in the codebase.
"""

import numpy as np

# Obstacle inflation radius (metres) used by every planner's collision
# checker. Chosen to correspond to the physical half-width + a hover
# stability buffer of a small multirotor UAV. Documented explicitly in
# the paper's "Experimental Setup" section.
SAFETY_MARGIN: float = 0.30

# A produced path is only accepted as a valid result if its minimum
# clearance along the whole trajectory is >= this value. Because it is
# tied to SAFETY_MARGIN, a path can never be reported as "successful"
# while grazing an obstacle inside the inflation envelope itself.
MIN_CLEARANCE_HARD: float = SAFETY_MARGIN

# Segment collision-checking resolution (metres) for continuous-space
# planners. Also shared so that no sampling-based method gets an unfair
# resolution advantage over another in the same benchmark run.
CHECK_RES: float = 0.10


# ─────────────────────────────────────────────────────────────────────────────
# Shared vectorised clearance helpers
# ─────────────────────────────────────────────────────────────────────────────
def box_clearance(p: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    """
    Exact Euclidean distance from a single point `p` (shape (3,)) to the
    *nearest* of N axis-aligned boxes given by `lo`, `hi` (each shape
    (N, 3)). Returns 0.0 if p is inside any box, +inf if there are no
    boxes at all (N == 0).

    This is the same "clamp-then-norm" distance formula every baseline
    already used inside a boolean `check_collision()`; the only change
    is that it is written once, vectorised over all N boxes with NumPy
    broadcasting (no Python-level per-obstacle loop, no per-axis list
    comprehension building throwaway arrays), and returns the actual
    distance rather than a yes/no so it can also serve as the DQN's
    clearance signal.
    """
    if lo.shape[0] == 0:
        return float("inf")
    d = np.maximum(lo - p, 0.0)
    d = np.maximum(d, p - hi)
    return float(np.sqrt(np.sum(d * d, axis=1)).min())


def batch_box_clearance(points: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """
    Vectorised clearance for *many* points at once against the same N
    boxes. `points` has shape (M, 3); `lo`/`hi` have shape (N, 3).
    Returns shape (M,): each point's distance to its nearest box
    (+inf per-row if N == 0).

    Used to collision/clearance-check every sample point along an edge
    (or every knot of a fitted B-spline) in one NumPy call instead of M
    separate Python-level calls — this is what turns an O(M) Python
    loop of O(N) Python loops (the original `_edge_collision_free` +
    `_point_clearance` combination) into a single O(M*N) *vectorised*
    array op.
    """
    if lo.shape[0] == 0:
        return np.full(points.shape[0], np.inf)
    d = np.maximum(lo[None, :, :] - points[:, None, :], 0.0)
    d = np.maximum(d, points[:, None, :] - hi[None, :, :])
    return np.sqrt(np.sum(d * d, axis=2)).min(axis=1)
