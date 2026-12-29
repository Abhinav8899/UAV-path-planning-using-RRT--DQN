"""
HPO-RRT* Baseline — CAT-B Sampling-based
===========================================
  - Incremental KD-tree (_KDTreeMixin) — no per-iteration full rebuild.
  - plan_path() returns (path, timing) for uniform benchmark interface.
"""
import time, random
import numpy as np
from math import ceil
from typing import Optional, Tuple, Dict, List

try:
    from ..planner_common import SAFETY_MARGIN, CHECK_RES
    from ._kdtree_mixin import _KDTreeMixin
except ImportError:
    from planner_common import SAFETY_MARGIN, CHECK_RES
    from _kdtree_mixin import _KDTreeMixin


class Node:
    __slots__ = ("position","parent","cost","potential")
    def __init__(self,p):
        self.position=np.asarray(p,dtype=np.float64); self.parent=None; self.cost=0.; self.potential=0.

class HPORRTStarPlanner(_KDTreeMixin):
    def __init__(self,start,goal,bounds,obstacles,
                 max_iterations=20000,step_size=0.5,search_radius=2.0,goal_bias=0.10):
        self.start=Node(start); self.goal_pos=np.asarray(goal,dtype=np.float64)
        self.bounds=np.asarray(bounds,dtype=np.float64)
        _d=float(np.linalg.norm(self.bounds[:,1]-self.bounds[:,0])); _s=max(_d/70.,1.)
        self.step_size=min(float(step_size)*_s,10.); self.search_radius=min(float(search_radius)*_s,50.)
        self.max_iterations=max(int(max_iterations),int(max_iterations*min(_s,1.6)))
        self.goal_bias=goal_bias; self._parse_obs(obstacles)
        self.start.potential=self._pot(self.start.position)
        self.nodes=[self.start]; self._kd_init(self.start)

    def _parse_obs(self,obs):
        if isinstance(obs,np.ndarray) and obs.ndim==2: obs=[obs[i] for i in range(len(obs))]
        else: obs=list(obs)
        box=[o for o in obs if isinstance(o,np.ndarray)]
        self._lo=np.array([o[:3] for o in box],dtype=np.float64) if box else np.empty((0,3))
        self._hi=np.array([o[3:] for o in box],dtype=np.float64) if box else np.empty((0,3))
        self._other=[o for o in obs if not isinstance(o,np.ndarray)]
        cents=[]
        for o in obs:
            if isinstance(o,np.ndarray): cents.append((o[:3]+o[3:])/2.)
            elif isinstance(o,dict): cents.append(np.asarray(o["position"]))
            else: cents.append(np.asarray(o[0]))
        self._cents=np.array(cents,dtype=np.float64) if cents else np.empty((0,3))

    def _pot(self,p):
        dg=float(np.linalg.norm(p-self.goal_pos))
        md=float(np.linalg.norm(self._cents-p,axis=1).min()) if self._cents.shape[0]>0 else 100.
        return dg+1./(md+0.1)

    def check_collision(self,p):
        if self._lo.shape[0]>0:
            if np.any(np.all(p+SAFETY_MARGIN>=self._lo,axis=1)&np.all(p-SAFETY_MARGIN<=self._hi,axis=1)): return True
        for o in self._other:
            c,r=(np.asarray(o["position"]),float(o["radius"])) if isinstance(o,dict) else (np.asarray(o[0]),float(o[1]))
            if np.linalg.norm(p-c)<=r+SAFETY_MARGIN: return True
        return False

    def _seg_free(self,p1,p2):
        l=float(np.linalg.norm(p2-p1))
        if l<1e-9: return not self.check_collision(p1)
        for t in np.linspace(0,1,max(3,int(ceil(l/CHECK_RES))+1)):
            if self.check_collision(p1+t*(p2-p1)): return False
        return True

    def plan_path(self, checkpoint_cb=None, checkpoint_interval: int = 100
                  ) -> Tuple[Optional[np.ndarray], Dict]:
        """checkpoint_cb: optional callable(iteration_idx, best_cost) invoked
        every `checkpoint_interval` iterations (and once at the end).
        Added for benchmark/convergence_runner.py; default None means zero
        behaviour change for every existing caller."""
        t0=time.perf_counter(); bgn=None; bgc=float("inf")
        for it in range(self.max_iterations):
            x_rand=(self.goal_pos.copy() if random.random()<self.goal_bias
                    else np.array([random.uniform(self.bounds[i,0],self.bounds[i,1]) for i in range(3)]))
            nearest=self._kd_nearest(x_rand)
            diff=x_rand-nearest.position; dist=float(np.linalg.norm(diff))
            if dist<1e-9:
                if checkpoint_cb is not None and it % checkpoint_interval == 0:
                    checkpoint_cb(it, bgc)
                continue
            x_new=nearest.position+diff/dist*min(self.step_size,dist)
            if not self._seg_free(nearest.position,x_new):
                up=nearest.position.copy()
                up[2]=min(up[2]+self.step_size,self.bounds[2,1]-SAFETY_MARGIN)
                if not self._seg_free(nearest.position,up):
                    if checkpoint_cb is not None and it % checkpoint_interval == 0:
                        checkpoint_cb(it, bgc)
                    continue
                x_new=up
            nbs=self._kd_near(x_new,self.search_radius)
            bp=nearest; bc=nearest.cost+float(np.linalg.norm(x_new-nearest.position))
            for nb in nbs:
                c=nb.cost+float(np.linalg.norm(x_new-nb.position))
                if c<bc and self._seg_free(nb.position,x_new): bc,bp=c,nb
            nn=Node(x_new); nn.parent=bp; nn.cost=bc; nn.potential=self._pot(x_new)
            self.nodes.append(nn); self._kd_add(nn)
            for nb in nbs:
                if nb is bp: continue
                c=nn.cost+float(np.linalg.norm(nb.position-x_new))
                if c<nb.cost and self._seg_free(x_new,nb.position): nb.parent=nn; nb.cost=c
            dg=float(np.linalg.norm(x_new-self.goal_pos))
            if dg<=self.step_size and self._seg_free(x_new,self.goal_pos):
                total=bc+dg
                if total<bgc: bgc=total; bgn=nn
            if checkpoint_cb is not None and it % checkpoint_interval == 0:
                checkpoint_cb(it, bgc)
        if checkpoint_cb is not None:
            checkpoint_cb(self.max_iterations, bgc)
        self._kd_finalize()
        t_total=time.perf_counter()-t0
        timing={"t_total_s":round(t_total,4),"t_planning_s":round(t_total,4)}
        if bgn is None: return None, timing
        path=[self.goal_pos.copy()]; cur=bgn
        while cur: path.append(cur.position.copy()); cur=cur.parent
        return np.array(path[::-1]), timing
