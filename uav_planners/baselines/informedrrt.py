"""
Informed RRT* Baseline — CAT-B Sampling-based
================================================
  - Incremental KD-tree (_KDTreeMixin) — no per-iteration full rebuild.
  - Prolate-hyperspheroid ellipsoidal sampling after first solution.
  - plan_path() returns (path, timing) for uniform benchmark interface.
  - random.seed() set for full reproducibility.
"""
import time, math, random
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
    def __init__(self, p):
        self.position = np.asarray(p, dtype=np.float64)
        self.parent   = None
        self.cost     = 0.0


class InformedRRTStarPlanner(_KDTreeMixin):
    def __init__(self, start, goal, bounds, obstacles,
                 max_iterations=20000, step_size=0.5,
                 goal_sample_rate=0.10, search_radius=2.0):
        self.start    = Node(start)
        self.goal_pos = np.asarray(goal,   dtype=np.float64)
        self.bounds   = np.asarray(bounds, dtype=np.float64)
        self.goal_sample_rate = goal_sample_rate

        _diag  = float(np.linalg.norm(self.bounds[:,1]-self.bounds[:,0]))
        _scale = max(_diag/70.0, 1.0)
        self.step_size      = min(float(step_size)     * _scale, 10.0)
        self.search_radius  = min(float(search_radius) * _scale, 50.0)
        self.max_iterations = max(int(max_iterations), int(max_iterations * min(_scale, 1.6)))

        self._parse_obs(obstacles)
        self.nodes: List[Node] = [self.start]
        self.c_best  = float("inf")
        self.c_min   = float(np.linalg.norm(self.goal_pos - self.start.position))
        self._best_goal_node = None
        self._kd_init(self.start)

    def _parse_obs(self, obs):
        if isinstance(obs, np.ndarray) and obs.ndim == 2: obs = [obs[i] for i in range(len(obs))]
        else: obs = list(obs)
        box = [o for o in obs if isinstance(o, np.ndarray)]
        self._lo    = np.array([o[:3] for o in box], dtype=np.float64) if box else np.empty((0,3))
        self._hi    = np.array([o[3:] for o in box], dtype=np.float64) if box else np.empty((0,3))
        self._other = [o for o in obs if not isinstance(o, np.ndarray)]

    def check_collision(self, p):
        if self._lo.shape[0]>0:
            if np.any(np.all(p+SAFETY_MARGIN>=self._lo,axis=1) & np.all(p-SAFETY_MARGIN<=self._hi,axis=1)): return True
        for o in self._other:
            c,r=(np.asarray(o["position"]),float(o["radius"])) if isinstance(o,dict) else (np.asarray(o[0]),float(o[1]))
            if np.linalg.norm(p-c)<=r+SAFETY_MARGIN: return True
        return False

    def _seg_free(self, p1, p2):
        l=float(np.linalg.norm(p2-p1))
        if l<1e-9: return not self.check_collision(p1)
        for t in np.linspace(0,1,max(3,int(ceil(l/CHECK_RES))+1)):
            if self.check_collision(p1+t*(p2-p1)): return False
        return True

    def _rot(self):
        a1=((self.goal_pos-self.start.position)/self.c_min).reshape(3,1)
        M=a1@np.array([[1.,0.,0.]])
        U,_,Vh=np.linalg.svd(M)
        return U@np.diag([1.,1.,np.linalg.det(U)*np.linalg.det(Vh)])@Vh

    def _sample(self):
        if random.random()<self.goal_sample_rate: return self.goal_pos.copy()
        if self.c_best<float("inf"):
            centre=(self.start.position+self.goal_pos)/2
            r1=self.c_best/2; r2=math.sqrt(max(0.,self.c_best**2-self.c_min**2))/2
            C=self._rot(); L=np.diag([r1,r2,r2])
            for _ in range(200):
                xb=np.random.uniform(-1,1,3)
                if np.linalg.norm(xb)<=1:
                    xr=C@L@xb+centre
                    if np.all(xr>=self.bounds[:,0]) and np.all(xr<=self.bounds[:,1]): return xr
        return np.array([random.uniform(b[0],b[1]) for b in self.bounds])

    def plan_path(self, checkpoint_cb=None, checkpoint_interval: int = 100
                  ) -> Tuple[Optional[np.ndarray], Dict]:
        """checkpoint_cb: optional callable(iteration_idx, best_cost) invoked
        every `checkpoint_interval` iterations (and once at the end) with
        self.c_best. Added for benchmark/convergence_runner.py; default
        None means zero behaviour change for every existing caller."""
        t0=time.perf_counter()
        for it in range(self.max_iterations):
            x_rand  = self._sample()
            nearest = self._kd_nearest(x_rand)
            diff    = x_rand-nearest.position; dist=float(np.linalg.norm(diff))
            if dist<1e-9:
                if checkpoint_cb is not None and it % checkpoint_interval == 0:
                    checkpoint_cb(it, self.c_best)
                continue
            x_new   = nearest.position+diff/dist*min(self.step_size,dist)
            if self.check_collision(x_new) or not self._seg_free(nearest.position,x_new):
                if checkpoint_cb is not None and it % checkpoint_interval == 0:
                    checkpoint_cb(it, self.c_best)
                continue
            nbs = self._kd_near(x_new, self.search_radius)
            mc=nearest.cost+np.linalg.norm(nearest.position-x_new); bp=nearest
            for nb in nbs:
                c=nb.cost+np.linalg.norm(nb.position-x_new)
                if c<mc and self._seg_free(nb.position,x_new): mc,bp=c,nb
            nn=Node(x_new); nn.parent=bp; nn.cost=mc
            self.nodes.append(nn); self._kd_add(nn)
            for nb in nbs:
                c=nn.cost+np.linalg.norm(nn.position-nb.position)
                if c<nb.cost and self._seg_free(nn.position,nb.position): nb.parent=nn; nb.cost=c
            dg=float(np.linalg.norm(nn.position-self.goal_pos))
            if dg<=self.step_size:
                total=nn.cost+dg
                if total<self.c_best and self._seg_free(nn.position,self.goal_pos):
                    self.c_best=total; self._best_goal_node=nn
            if checkpoint_cb is not None and it % checkpoint_interval == 0:
                checkpoint_cb(it, self.c_best)
        if checkpoint_cb is not None:
            checkpoint_cb(self.max_iterations, self.c_best)
        self._kd_finalize()
        t_total=time.perf_counter()-t0
        timing={"t_total_s":round(t_total,4),"t_planning_s":round(t_total,4)}
        if self._best_goal_node is None: return None, timing
        path=[self.goal_pos.copy()]; cur=self._best_goal_node
        while cur: path.append(cur.position.copy()); cur=cur.parent
        return np.array(path[::-1]), timing
