"""Improved Dijkstra Baseline — graph-based (CAT-A), no partial-path fallback, timing."""
import time, heapq
import numpy as np
from math import ceil
from typing import List, Optional, Tuple, Dict

try:
    from ..planner_common import SAFETY_MARGIN, CHECK_RES
except ImportError:  # allow standalone execution
    from planner_common import SAFETY_MARGIN, CHECK_RES


class DijkstraPlanner:
    def __init__(self,start,goal,bounds,obstacles):
        self.start =np.asarray(start, dtype=np.float64)
        self.goal  =np.asarray(goal,  dtype=np.float64)
        self.bounds=np.asarray(bounds,dtype=np.float64)
        self.nodes =[]
        self._parse_obs(obstacles)
        _d=float(np.linalg.norm(self.bounds[:,1]-self.bounds[:,0]))
        self.resolution=min(0.5*max(1.,_d/70.),5.)
        self._node_cap=int(20000*max(1.,_d/70.))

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

    def _neighbours(self,pt):
        res=self.resolution; dirs=[]
        for dx in [-res,0,res]:
            for dy in [-res,0,res]:
                for dz in [-res,0,res]:
                    if dx==dy==dz==0: continue
                    dirs.append(np.array([dx,dy,dz]))
        out=[]
        for d in dirs:
            nb=pt+d
            if not all(self.bounds[i,0]+0.1<=nb[i]<=self.bounds[i,1]-0.1 for i in range(3)): continue
            if self._seg_free(pt,nb): out.append(nb)
        return out

    def plan_path(self) -> Tuple[Optional[np.ndarray], Dict]:
        t0=time.perf_counter()
        st=tuple(np.round(self.start/self.resolution).astype(int))
        heap=[(0.,st)]; g={st:0.}; parents={}; closed=set()
        real_map={st:self.start.copy()}
        while heap and len(self.nodes)<self._node_cap:
            cost,cur=heapq.heappop(heap)
            if cur in closed: continue
            closed.add(cur); cur_r=real_map[cur]; self.nodes.append(cur_r)
            if np.linalg.norm(cur_r-self.goal)<self.resolution*1.5:
                path=[self.goal.copy()]; c=cur
                while c in parents:
                    path.append(real_map[c].copy()); c=parents[c]
                path.append(self.start.copy())
                t_total=time.perf_counter()-t0
                return np.array(path[::-1]), {"t_total_s":round(t_total,4),"t_planning_s":round(t_total,4)}
            for nb_r in self._neighbours(cur_r):
                nb_t=tuple(np.round(nb_r/self.resolution).astype(int))
                if nb_t in closed: continue
                ng=g[cur]+float(np.linalg.norm(nb_r-cur_r))
                if ng<g.get(nb_t,float("inf")):
                    g[nb_t]=ng; parents[nb_t]=cur; real_map[nb_t]=nb_r
                    heapq.heappush(heap,(ng+float(np.linalg.norm(nb_r-self.goal)),nb_t))
        t_total=time.perf_counter()-t0
        return None, {"t_total_s":round(t_total,4),"t_planning_s":round(t_total,4)}
