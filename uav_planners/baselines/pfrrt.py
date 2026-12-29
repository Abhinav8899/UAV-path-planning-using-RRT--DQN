"""
PF-RRT* Baseline — CAT-B Sampling-based
==========================================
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
    __slots__ = ("position","parent","cost")
    def __init__(self,p):
        self.position=np.asarray(p,dtype=np.float64); self.parent=None; self.cost=0.

class PFRRTStarPlanner(_KDTreeMixin):
    def __init__(self,start,goal,bounds,obstacles,
                 max_iterations=20000,step_size=0.5,search_radius=2.0,
                 k_att=1.0,k_rep=80.0,rho_0=3.0,goal_bias=0.10):
        self.start=Node(start); self.goal_pos=np.asarray(goal,dtype=np.float64)
        self.bounds=np.asarray(bounds,dtype=np.float64)
        _d=float(np.linalg.norm(self.bounds[:,1]-self.bounds[:,0])); _s=max(_d/70.,1.)
        self.step_size=min(float(step_size)*_s,10.); self.search_radius=min(float(search_radius)*_s,50.)
        self.max_iterations=max(int(max_iterations),int(max_iterations*min(_s,1.6)))
        self.k_att=k_att; self.k_rep=k_rep; self.rho_0=rho_0; self.goal_bias=goal_bias
        self.nodes=[self.start]; self._parse_obs(obstacles); self._kd_init(self.start)

    def _parse_obs(self,obs):
        if isinstance(obs,np.ndarray) and obs.ndim==2: obs=[obs[i] for i in range(len(obs))]
        else: obs=list(obs)
        box=[o for o in obs if isinstance(o,np.ndarray)]
        self._lo=np.array([o[:3] for o in box],dtype=np.float64) if box else np.empty((0,3))
        self._hi=np.array([o[3:] for o in box],dtype=np.float64) if box else np.empty((0,3))
        self._other=[o for o in obs if not isinstance(o,np.ndarray)]; self._obs=list(obs)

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

    def _force(self,p):
        f=self.k_att*(self.goal_pos-p)
        for o in self._obs:
            c=((o[:3]+o[3:])/2. if isinstance(o,np.ndarray)
               else np.asarray(o["position"] if isinstance(o,dict) else o[0]))
            d=p-c; dist=float(np.linalg.norm(d))
            if 1e-9<dist<self.rho_0: f+=self.k_rep*(1./dist-1./self.rho_0)/dist**2*(d/dist)
        return f

    def _steer(self,frm,to):
        force=self._force(frm); fn=float(np.linalg.norm(force)); fd=force/(fn+1e-9)
        rd=to-frm; rn=float(np.linalg.norm(rd)); rd/=(rn+1e-9)
        comb=0.7*rd+0.3*fd; cn=float(np.linalg.norm(comb))
        return frm+comb/(cn+1e-9)*self.step_size

    def _candidates(self,nearest,x_rand):
        x_new=np.clip(self._steer(nearest.position,x_rand),self.bounds[:,0],self.bounds[:,1])
        if self._seg_free(nearest.position,x_new): return x_new
        diff=x_rand-nearest.position; dist=float(np.linalg.norm(diff))
        if dist>1e-9:
            bd=diff/dist
            for ang in [np.pi/4,-np.pi/4,np.pi/2,-np.pi/2,3*np.pi/4,-3*np.pi/4]:
                ca,sa=np.cos(ang),np.sin(ang)
                nd=np.array([ca*bd[0]-sa*bd[1],sa*bd[0]+ca*bd[1],bd[2]]); nd/=(np.linalg.norm(nd)+1e-9)
                np2=np.clip(nearest.position+nd*self.step_size,self.bounds[:,0],self.bounds[:,1])
                if self._seg_free(nearest.position,np2): return np2
        up=nearest.position.copy(); up[2]=min(up[2]+self.step_size,self.bounds[2,1]-SAFETY_MARGIN)
        return up if self._seg_free(nearest.position,up) else None

    def plan_path(self, checkpoint_cb=None, checkpoint_interval: int = 100
                  ) -> Tuple[Optional[np.ndarray], Dict]:
        """checkpoint_cb: optional callable(iteration_idx, best_cost) invoked
        every `checkpoint_interval` iterations (and once at the end).
        Added for benchmark/convergence_runner.py; default None means zero
        behaviour change for every existing caller."""
        t0=time.perf_counter(); bgn=None; bgc=float("inf")
        for it in range(self.max_iterations):
            x_rand=(self.goal_pos.copy() if random.random()<self.goal_bias
                    else np.array([random.uniform(b[0],b[1]) for b in self.bounds]))
            nearest=self._kd_nearest(x_rand)
            x_new=self._candidates(nearest,x_rand)
            if x_new is None:
                if checkpoint_cb is not None and it % checkpoint_interval == 0:
                    checkpoint_cb(it, bgc)
                continue
            nbs=self._kd_near(x_new,self.search_radius)
            bp=nearest; bc=nearest.cost+float(np.linalg.norm(x_new-nearest.position))
            for nb in nbs:
                c=nb.cost+float(np.linalg.norm(x_new-nb.position))
                if c<bc and self._seg_free(nb.position,x_new): bc,bp=c,nb
            nn=Node(x_new); nn.parent=bp; nn.cost=bc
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
