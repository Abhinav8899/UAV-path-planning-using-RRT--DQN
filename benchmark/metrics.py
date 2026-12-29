"""
metrics.py — Path quality metrics with full mathematical specification
======================================================================

All equations match the paper exactly.  Clearance is computed against
the actual obstacle geometry using the AABB/sphere distance, not an
inflated version, so the reported numbers reflect true geometric clearance
(not the SAFETY_MARGIN-expanded version used during planning).

Resolution-invariant smoothness
-----------------------------------------------------------------
`path_smoothness()` (Eq. 13, mean turning angle per waypoint) and the
clearance metrics are computed on a fixed arc-length resample of the
input path (`resample_polyline`, default spacing = CHECK_RES, the same
resolution already used for collision-checking throughout the codebase)
rather than on the path's raw waypoints. This keeps the statistic a
property of the curve itself rather than of how many points happen to
represent it: shortcutting reduces waypoint count by design, and
without resampling, the same total turning divided among fewer
waypoints would raise the per-waypoint average angle and penalise the
exact thing that makes a path better, while a densely-spaced raw path
would get the opposite, undeserved benefit from many tiny near-zero
angles between closely-spaced points. `path_length` needs no such
correction: summing consecutive segment lengths of a polyline is
already exactly invariant to how densely it is resampled.
"""

import math
import numpy as np
from typing import Optional, Dict, List

try:
    from uav_planners.planner_common import SAFETY_MARGIN, CHECK_RES, batch_box_clearance
except ImportError:
    SAFETY_MARGIN, CHECK_RES = 0.30, 0.10
    batch_box_clearance = None


def resample_polyline(path: np.ndarray, spacing: float) -> np.ndarray:
    """
    Resample a polyline to (approximately) uniform arc-length spacing via
    linear interpolation along its existing segments. Does not change the
    geometric path (no smoothing) — only how many points represent it,
    which is exactly the confound this fixes: two methods describing the
    same curve with different point counts must score the same on any
    metric that is supposed to describe the *curve*, not the *sampling*.

    Always keeps the exact first and last input points (start/goal).
    Returns the input unchanged if it has fewer than 2 points or is
    shorter than `spacing`.
    """
    path = np.asarray(path, dtype=np.float64)
    if len(path) < 2:
        return path
    seg_vecs = np.diff(path, axis=0)
    seg_lens = np.linalg.norm(seg_vecs, axis=1)
    total_len = float(np.sum(seg_lens))
    if total_len < spacing or total_len < 1e-9:
        return path

    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    n_out = max(2, int(round(total_len / spacing)) + 1)
    targets = np.linspace(0.0, total_len, n_out)

    out = np.empty((n_out, path.shape[1]), dtype=np.float64)
    seg_idx = np.searchsorted(cum, targets, side="right") - 1
    seg_idx = np.clip(seg_idx, 0, len(seg_lens) - 1)
    seg_start = cum[seg_idx]
    denom = np.where(seg_lens[seg_idx] > 1e-12, seg_lens[seg_idx], 1.0)
    t = np.clip((targets - seg_start) / denom, 0.0, 1.0)
    out = path[seg_idx] + t[:, None] * seg_vecs[seg_idx]
    out[0] = path[0]
    out[-1] = path[-1]
    return out


def path_length(path: np.ndarray) -> float:
    """
    L = Σ_{i=1}^{N-1} ‖p_{i+1} − p_i‖          (Eq. 10 in paper)
    """
    if path is None or len(path) < 2:
        return float("nan")
    return float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))


def path_efficiency(path: np.ndarray, start: np.ndarray, goal: np.ndarray) -> float:
    """
    E = (‖p_goal − p_start‖ / L) × 100          (Eq. 14)
    Returns value in [0, 100] %.
    """
    L = path_length(path)
    if math.isnan(L) or L < 1e-9:
        return float("nan")
    d_straight = float(np.linalg.norm(np.asarray(goal) - np.asarray(start)))
    return min(100.0, d_straight / L * 100.0)


def _pt_to_box_dist(p: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    """Minimum Euclidean distance from point p to axis-aligned box [lo, hi]."""
    dx = max(lo[0] - p[0], 0.0, p[0] - hi[0])
    dy = max(lo[1] - p[1], 0.0, p[1] - hi[1])
    dz = max(lo[2] - p[2], 0.0, p[2] - hi[2])
    return math.sqrt(dx*dx + dy*dy + dz*dz)


def _clearance_at(
    p:        np.ndarray,
    lo_arr:   np.ndarray,
    hi_arr:   np.ndarray,
    other_obs: List,
) -> float:
    """Single-point clearance. Kept for callers that only need one point;
    mean_clearance/min_clearance below use the vectorised batch path."""
    cl = float("inf")
    for lo, hi in zip(lo_arr, hi_arr):
        cl = min(cl, _pt_to_box_dist(p, lo, hi))
    for obs in other_obs:
        if isinstance(obs, dict):
            c, r = np.asarray(obs["position"]), float(obs["radius"])
        else:
            c, r = np.asarray(obs[0]), float(obs[1])
        cl = min(cl, max(0.0, float(np.linalg.norm(p - c)) - r))
    return max(0.0, cl)


def _split_obstacles(obstacles: np.ndarray):
    if isinstance(obstacles, np.ndarray) and obstacles.ndim == 2 and obstacles.shape[1] == 6:
        return obstacles[:, :3], obstacles[:, 3:]
    return np.empty((0, 3)), np.empty((0, 3))


def _batch_clearance(path: np.ndarray, lo_arr: np.ndarray, hi_arr: np.ndarray,
                      other_obs: List) -> np.ndarray:
    """Clearance at every point of `path` (shape (M,3)) to the nearest
    obstacle, vectorised over both points and box obstacles at once.
    Falls back to the pointwise Python loop only if the shared
    vectorised helper could not be imported (see module header)."""
    if batch_box_clearance is not None:
        cl = batch_box_clearance(path, lo_arr, hi_arr)
    else:  # pragma: no cover - only hit if planner_common import failed
        cl = np.array([
            min((_pt_to_box_dist(p, lo, hi) for lo, hi in zip(lo_arr, hi_arr)), default=np.inf)
            for p in path
        ])
    for obs in other_obs:
        if isinstance(obs, dict):
            c, r = np.asarray(obs["position"]), float(obs["radius"])
        else:
            c, r = np.asarray(obs[0]), float(obs[1])
        d = np.linalg.norm(path - c[None, :], axis=1) - r
        cl = np.minimum(cl, d)
    return np.maximum(0.0, cl)


def mean_clearance(
    path:      np.ndarray,
    obstacles: np.ndarray,
    other_obs: Optional[List] = None,
    spacing:   Optional[float] = CHECK_RES,
) -> float:
    """
    C_mean = (1/N) Σ_{i=1}^N min_{o∈O} ‖p_i − o‖       (Eq. 11)

    Computed on a fixed-arc-length resample (see module header) so a
    sparsely- vs. densely-described path isn't biased in either
    direction. Pass spacing=None to compute on the raw waypoints instead.
    """
    if path is None or len(path) == 0:
        return float("nan")
    other_obs = other_obs or []
    lo_arr, hi_arr = _split_obstacles(obstacles)
    eval_path = resample_polyline(np.asarray(path, dtype=np.float64), spacing) \
        if spacing else np.asarray(path, dtype=np.float64)
    return float(np.mean(_batch_clearance(eval_path, lo_arr, hi_arr, other_obs)))


def min_clearance(
    path:      np.ndarray,
    obstacles: np.ndarray,
    other_obs: Optional[List] = None,
    spacing:   Optional[float] = CHECK_RES,
) -> float:
    """
    C_min = min_{1≤i≤N} min_{o∈O} ‖p_i − o‖             (Eq. 12)

    Computed on a fixed-arc-length resample (see module header), same
    rationale as mean_clearance. Pass spacing=None to compute on the raw
    waypoints instead.
    """
    if path is None or len(path) == 0:
        return float("nan")
    other_obs = other_obs or []
    lo_arr, hi_arr = _split_obstacles(obstacles)
    eval_path = resample_polyline(np.asarray(path, dtype=np.float64), spacing) \
        if spacing else np.asarray(path, dtype=np.float64)
    return float(np.min(_batch_clearance(eval_path, lo_arr, hi_arr, other_obs)))


def path_smoothness(path: np.ndarray, spacing: Optional[float] = CHECK_RES) -> float:
    """
    S = 100 · (1 − (1 / (M·π)) · Σ_{i=2}^{N-1} θ_i)   (Eq. 13)

    θ_i is the turning angle at waypoint i (angle between successive
    segments). Returns 100% for a perfectly straight path and 0% for one
    that reverses direction at every step.

    Resamples to a fixed arc-length spacing before computing angles (see
    module header for why the raw, unresampled version is not comparable
    across methods that emit different waypoint counts for geometrically
    similar paths). `spacing` defaults to CHECK_RES — the same
    collision-checking resolution used everywhere else in the codebase.
    Pass spacing=None for the raw, waypoint-count-sensitive version.
    """
    if path is None or len(path) < 3:
        return 100.0
    eval_path = resample_polyline(np.asarray(path, dtype=np.float64), spacing) \
        if spacing else np.asarray(path, dtype=np.float64)
    if len(eval_path) < 3:
        return 100.0
    angles: List[float] = []
    for i in range(1, len(eval_path) - 1):
        v1 = eval_path[i]     - eval_path[i - 1]
        v2 = eval_path[i + 1] - eval_path[i]
        n1 = np.linalg.norm(v1)
        n2 = np.linalg.norm(v2)
        if n1 < 1e-9 or n2 < 1e-9:
            continue
        cos_a = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
        angles.append(math.acos(cos_a))
    if not angles:
        return 100.0
    M = len(angles)
    return float(100.0 * (1.0 - sum(angles) / (M * math.pi)))


def max_turning_angle_deg(path: np.ndarray, spacing: Optional[float] = CHECK_RES) -> float:
    """
    The mean-based smoothness score above (Eq. 13) is the paper's own
    metric and is kept for direct comparability, but on these
    environments — once fairly resampled — it tends to saturate close to
    100% for essentially every method (most of any of these paths is a
    straight line between occasional obstacles; see module header),
    which makes a single mean hard to interpret on its own. This reports
    the single worst turning angle (degrees) anywhere along the same
    fixed-spacing resample used by `path_smoothness`, i.e. the sharpest
    remaining corner. It stays discriminative exactly where the mean
    saturates, and it's the number that actually matters for whether a
    real UAV can fly the path without an abrupt manoeuvre: one 70-degree
    corner is a bigger flight-dynamics problem than the mean angle
    implies, even if it's diluted to a fraction of a percent by hundreds
    of straight, boring resampled points elsewhere on the same path.
    Returns 0.0 for a path with fewer than 3 (resampled) points.
    """
    if path is None or len(path) < 3:
        return 0.0
    eval_path = resample_polyline(np.asarray(path, dtype=np.float64), spacing) \
        if spacing else np.asarray(path, dtype=np.float64)
    if len(eval_path) < 3:
        return 0.0
    worst = 0.0
    for i in range(1, len(eval_path) - 1):
        v1 = eval_path[i]     - eval_path[i - 1]
        v2 = eval_path[i + 1] - eval_path[i]
        n1 = np.linalg.norm(v1)
        n2 = np.linalg.norm(v2)
        if n1 < 1e-9 or n2 < 1e-9:
            continue
        cos_a = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
        worst = max(worst, math.degrees(math.acos(cos_a)))
    return float(worst)


def collision_free(
    path:      np.ndarray,
    obstacles: np.ndarray,
    other_obs: Optional[List] = None,
    margin:    float = SAFETY_MARGIN,
    check_res: float = CHECK_RES,
) -> bool:
    """
    Returns True iff every segment of the path is collision-free.
    Defaults to the single shared SAFETY_MARGIN / CHECK_RES used by every
    planner in the benchmark, so post-hoc validation can never be looser
    or stricter than what the planners themselves enforced.
    """
    if path is None or len(path) < 1:
        return False
    other_obs = other_obs or []
    if isinstance(obstacles, np.ndarray) and obstacles.ndim == 2 and obstacles.shape[1] == 6:
        lo_arr = obstacles[:, :3]
        hi_arr = obstacles[:, 3:]
    else:
        lo_arr = hi_arr = np.empty((0, 3))

    def _col(p):
            for lo, hi in zip(lo_arr, hi_arr):
                if _pt_to_box_dist(p, lo, hi) < margin:
                    return True
            for obs in other_obs:
                if isinstance(obs, dict):
                    c, r = np.asarray(obs["position"]), float(obs["radius"])
                else:
                    c, r = np.asarray(obs[0]), float(obs[1])
                if np.linalg.norm(p - c) <= r + margin:
                    return True
            return False

    for i in range(len(path) - 1):
        seg_len = float(np.linalg.norm(path[i + 1] - path[i]))
        n = max(3, int(math.ceil(seg_len / check_res)) + 1)
        for t in np.linspace(0.0, 1.0, n):
            if _col(path[i] + t * (path[i + 1] - path[i])):
                return False
    return True


def compute_all_metrics(
    path:       Optional[np.ndarray],
    env,                           # Environment namedtuple
    timing:     Optional[Dict] = None,
    n_nodes:    int = 0,
    memory_mb:  Optional[float] = None,
) -> Dict:
    """
    Compute the full metric dictionary for one run.
    Returns NaN for all metrics when path is None (planning failure).
    """
    obs   = env.obstacles
    start = env.start
    goal  = env.goal

    if path is None:
        metrics = {
            "success":         0,
            "path_length_m":   float("nan"),
            "efficiency_pct":  float("nan"),
            "mean_clear_m":    float("nan"),
            "min_clear_m":     float("nan"),
            "smoothness_pct":  float("nan"),
            "max_turn_deg":    float("nan"),
            "n_nodes":         n_nodes,
        }
    else:
        metrics = {
            "success":         1,
            "path_length_m":   path_length(path),
            "efficiency_pct":  path_efficiency(path, start, goal),
            "mean_clear_m":    mean_clearance(path, obs),
            "min_clear_m":     min_clearance(path, obs),
            "smoothness_pct":  path_smoothness(path),
            "max_turn_deg":    max_turning_angle_deg(path),
            "n_nodes":         n_nodes,
        }

    if timing:
        metrics.update({
            "t_total_s":         timing.get("t_total_s",         float("nan")),
            "t_training_dqn_s":  timing.get("t_training_dqn_s",  float("nan")),
            "t_inference_dqn_s": timing.get("t_inference_dqn_s", float("nan")),
            "t_smoothing_s":     timing.get("t_smoothing_s",      float("nan")),
            "t_planning_s":      timing.get("t_planning_s",       float("nan")),
        })
    metrics["memory_mb"] = float(memory_mb) if memory_mb is not None else float("nan")
    return metrics
