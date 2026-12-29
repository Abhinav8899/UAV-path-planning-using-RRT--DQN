"""AGWO Baseline — meta-heuristic (CAT-C), fixed margins, timing output."""
import time
import numpy as np
from math import ceil
from typing import Optional, Tuple, Dict, List

try:
    from ..planner_common import SAFETY_MARGIN, CHECK_RES
except ImportError:  # allow standalone execution
    from planner_common import SAFETY_MARGIN, CHECK_RES


class GreyWPlanner:
    def __init__(self,start,goal,bounds,obstacles):
        self.start =np.asarray(start, dtype=np.float64)
        self.goal  =np.asarray(goal,  dtype=np.float64)
        self.bounds=np.asarray(bounds,dtype=np.float64)
        self.nodes =[]
        _d=float(np.linalg.norm(self.bounds[:,1]-self.bounds[:,0]))
        _s=max(1.,_d/70.)
        self.resolution=min(0.5*_s,5.)
        self.max_path_length=int(400*min(_s,4.))
        self._parse_obs(obstacles)

    def _parse_obs(self,obs):
        if isinstance(obs,np.ndarray) and obs.ndim==2: obs=[obs[i] for i in range(len(obs))]
        else: obs=list(obs)
        box=[o for o in obs if isinstance(o,np.ndarray)]
        self._lo=np.array([o[:3] for o in box],dtype=np.float64) if box else np.empty((0,3))
        self._hi=np.array([o[3:] for o in box],dtype=np.float64) if box else np.empty((0,3))
        self._other=[o for o in obs if not isinstance(o,np.ndarray)]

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

    def _gen_path(self):
        path=[self.start.copy()]; current=self.start.copy()
        while len(path)<self.max_path_length:
            if np.linalg.norm(current-self.goal)<self.resolution:
                path.append(self.goal.copy()); break
            if np.random.random()<0.8:
                d=self.goal-current; d/=(np.linalg.norm(d)+1e-9)
            else:
                d=np.random.randn(3); d/=(np.linalg.norm(d)+1e-9)
            npos=np.clip(current+d*self.resolution,self.bounds[:,0],self.bounds[:,1])
            if self._seg_free(current,npos):
                path.append(npos); current=npos
            else:
                moved=False
                for ang in [np.pi/4,-np.pi/4,np.pi/2,-np.pi/2,np.pi]:
                    ca,sa=np.cos(ang),np.sin(ang)
                    rot=np.array([[ca,-sa,0],[sa,ca,0],[0,0,1]])
                    nd=rot@d; np2=np.clip(current+nd*self.resolution,self.bounds[:,0],self.bounds[:,1])
                    if self._seg_free(current,np2):
                        path.append(np2); current=np2; moved=True; break
                if not moved:
                    up=np.clip(current+np.array([0.,0.,self.resolution]),self.bounds[:,0],self.bounds[:,1])
                    if self._seg_free(current,up):
                        path.append(up); current=up
        if len(path)>1 and np.linalg.norm(path[-1]-self.goal)>self.resolution:
            path.append(self.goal.copy())
        return np.array(path)

    def plan_path(self, checkpoint_cb=None, checkpoint_interval: int = 5
                  ) -> Tuple[Optional[np.ndarray], Dict]:
        """
        checkpoint_cb: optional callable(trial_idx: int, best_len: float)
            invoked every `checkpoint_interval` candidate-path trials (and
            once at the end) with the best candidate path length found so
            far (float('inf') if none feasible yet). NOTE: AGWO's "trial"
            (one full greedy candidate-path generation, up to
            max_path_length waypoints) is not the same unit of work as
            RRT*/Proposed Method's "iteration" (one tree-node insertion
            attempt) -- convergence_runner.py normalises the x-axis to
            percent-of-planning-budget rather than raw counts specifically
            because of this, and says so. Default None means zero
            behaviour change for every existing caller.
        """
        t0=time.perf_counter()
        best_path=None; best_len=float("inf")
        for trial in range(300):
            p=self._gen_path()
            if len(p)>1 and np.linalg.norm(p[-1]-self.goal)<self.resolution*2:
                L=sum(np.linalg.norm(p[i]-p[i-1]) for i in range(1,len(p)))
                if L<best_len: best_len=L; best_path=p; self.nodes=list(p)
            if checkpoint_cb is not None and trial % checkpoint_interval == 0:
                checkpoint_cb(trial, best_len)
        if checkpoint_cb is not None:
            checkpoint_cb(300, best_len)
        t_total=time.perf_counter()-t0
        timing={"t_total_s":round(t_total,4),"t_planning_s":round(t_total,4)}
        if best_path is None: return None, timing
        if not np.allclose(best_path[-1],self.goal):
            best_path=np.vstack([best_path,self.goal])
        return best_path, timing
