"""
RRT* Baseline — CAT-B Sampling-based
=====================================
  - Incremental KD-tree (_KDTreeMixin) — O(log n) NN queries,
    rebuilt every 100 inserts instead of every iteration.
  - Best-path tracking (no early exit after first solution).
  - SAFETY_MARGIN and CHECK_RES from planner_common (shared constants).
  - Auto-scale step_size / search_radius / max_iterations to diagonal.
  - plan_path() returns (path, timing) for uniform benchmark interface.
  - random.seed() set alongside np.random.seed() for full reproducibility.
"""
import time, random
import numpy as np
from math import ceil
from typing import List, Optional, Tuple, Dict

try:
    from ..planner_common import SAFETY_MARGIN, CHECK_RES
    from ._kdtree_mixin import _KDTreeMixin
except ImportError:
    from planner_common import SAFETY_MARGIN, CHECK_RES
    from _kdtree_mixin import _KDTreeMixin


class Node:
    __slots__ = ("position", "parent", "cost")
    def __init__(self, position: np.ndarray):
        self.position = np.asarray(position, dtype=np.float64)
        self.parent   = None
        self.cost     = 0.0


class RRTBasicPlanner(_KDTreeMixin):
    def __init__(self, start, goal, bounds, obstacles,
                 max_iterations=20000, step_size=0.5,
                 search_radius=2.0, goal_sample_rate=0.10):
        self.start  = Node(np.asarray(start, dtype=np.float64))
        self.goal   = Node(np.asarray(goal,  dtype=np.float64))
        self.bounds = np.asarray(bounds, dtype=np.float64)
        self.nodes: List[Node] = [self.start]
        self.goal_sample_rate  = goal_sample_rate

        _diag  = float(np.linalg.norm(self.bounds[:,1] - self.bounds[:,0]))
        _scale = max(_diag / 70.0, 1.0)
        self.step_size      = min(float(step_size)     * _scale, 10.0)
        self.search_radius  = min(float(search_radius) * _scale, 50.0)
        self.max_iterations = max(int(max_iterations), int(max_iterations * min(_scale, 1.6)))
        self._parse_obs(obstacles)
        self._kd_init(self.start)

    def _parse_obs(self, obstacles):
        if isinstance(obstacles, np.ndarray) and obstacles.ndim == 2:
            obs_list = [obstacles[i] for i in range(len(obstacles))]
        else:
            obs_list = list(obstacles)
        box = [o for o in obs_list if isinstance(o, np.ndarray)]
        self._lo    = np.array([o[:3] for o in box], dtype=np.float64) if box else np.empty((0,3))
        self._hi    = np.array([o[3:] for o in box], dtype=np.float64) if box else np.empty((0,3))
        self._other = [o for o in obs_list if not isinstance(o, np.ndarray)]

    def check_collision(self, p: np.ndarray) -> bool:
        if self._lo.shape[0] > 0:
            if np.any(np.all(p+SAFETY_MARGIN>=self._lo,axis=1) &
                      np.all(p-SAFETY_MARGIN<=self._hi,axis=1)):
                return True
        for obs in self._other:
            c, r = (np.asarray(obs["position"]), float(obs["radius"])) if isinstance(obs, dict) \
                   else (np.asarray(obs[0]), float(obs[1]))
            if np.linalg.norm(p-c) <= r+SAFETY_MARGIN: return True
        return False

    def _seg_free(self, p1: np.ndarray, p2: np.ndarray) -> bool:
        length = float(np.linalg.norm(p2-p1))
        if length < 1e-9: return not self.check_collision(p1)
        n = max(3, int(ceil(length/CHECK_RES))+1)
        for t in np.linspace(0, 1, n):
            if self.check_collision(p1+t*(p2-p1)): return False
        return True

    def _sample(self) -> np.ndarray:
        if random.random() < self.goal_sample_rate: return self.goal.position.copy()
        return np.array([random.uniform(self.bounds[i,0], self.bounds[i,1]) for i in range(3)])

    def plan_path(self, checkpoint_cb=None, checkpoint_interval: int = 100
                  ) -> Tuple[Optional[np.ndarray], Dict]:
        """
        checkpoint_cb: optional callable(iteration_idx: int, best_goal_cost: float)
            invoked every `checkpoint_interval` iterations (and once at the
            end) with the best incumbent goal-path cost found so far
            (float('inf') if none yet). Added for the convergence-analysis
            study (benchmark/convergence_runner.py); default None means
            zero behaviour change and zero overhead for every existing
            caller (benchmark_runner.py, ablation_runner.py) that doesn't
            pass it.
        """
        t0 = time.perf_counter()
        best_goal_node, best_goal_cost = None, float("inf")

        for it in range(self.max_iterations):
            x_rand  = self._sample()
            nearest = self._kd_nearest(x_rand)
            d       = x_rand - nearest.position
            dist    = float(np.linalg.norm(d))
            if dist < 1e-9:
                if checkpoint_cb is not None and it % checkpoint_interval == 0:
                    checkpoint_cb(it, best_goal_cost)
                continue
            x_new_pt = nearest.position + d/dist * min(dist, self.step_size)

            if not self._seg_free(nearest.position, x_new_pt):
                if checkpoint_cb is not None and it % checkpoint_interval == 0:
                    checkpoint_cb(it, best_goal_cost)
                continue

            nbs      = self._kd_near(x_new_pt, self.search_radius)
            best_par = nearest
            best_c   = nearest.cost + float(np.linalg.norm(x_new_pt - nearest.position))
            for nb in nbs:
                c = nb.cost + float(np.linalg.norm(x_new_pt - nb.position))
                if c < best_c and self._seg_free(nb.position, x_new_pt):
                    best_c, best_par = c, nb

            new_node        = Node(x_new_pt)
            new_node.parent = best_par
            new_node.cost   = best_c
            self.nodes.append(new_node)
            self._kd_add(new_node)

            for nb in nbs:
                if nb is best_par: continue
                c = new_node.cost + float(np.linalg.norm(nb.position - x_new_pt))
                if c < nb.cost and self._seg_free(x_new_pt, nb.position):
                    nb.parent = new_node; nb.cost = c

            d_goal = float(np.linalg.norm(x_new_pt - self.goal.position))
            if d_goal < self.step_size and self._seg_free(x_new_pt, self.goal.position):
                total = best_c + d_goal
                if total < best_goal_cost:
                    best_goal_cost = total; best_goal_node = new_node

            if checkpoint_cb is not None and it % checkpoint_interval == 0:
                checkpoint_cb(it, best_goal_cost)

        if checkpoint_cb is not None:
            checkpoint_cb(self.max_iterations, best_goal_cost)

        self._kd_finalize()
        t_total = time.perf_counter() - t0
        timing  = {"t_total_s": round(t_total,4), "t_planning_s": round(t_total,4)}
        if best_goal_node is None: return None, timing
        path = [self.goal.position.copy()]
        cur  = best_goal_node
        while cur: path.append(cur.position.copy()); cur = cur.parent
        return np.array(path[::-1]), timing
