"""
A* Baseline — graph-based (CAT-A), fixed margins, timing output.

NOTE on inter-category comparison:
  A* and Dijkstra operate on a discretised grid with step_size resolution.
  Path lengths are therefore quantised and cannot be directly compared with
  continuous-space planners (RRT* family) on a raw-metre basis.
  The benchmark runner labels these as CAT-A_Graph and annotates all
  cross-category comparisons as "indicative only."
"""
import time, heapq
import numpy as np
from math import ceil
from typing import List, Optional, Tuple, Dict

try:
    from ..planner_common import SAFETY_MARGIN, CHECK_RES
except ImportError:  # allow standalone execution
    from planner_common import SAFETY_MARGIN, CHECK_RES


class _Node:
    __slots__ = ("position","g_cost","h_cost","f_cost","parent")
    def __init__(self,p):
        self.position=np.asarray(p,dtype=np.float64)
        self.g_cost=float("inf"); self.h_cost=0.; self.f_cost=float("inf"); self.parent=None
    def __lt__(self,other): return self.f_cost<other.f_cost


class AStarBasicPlanner:
    def __init__(self,start,goal,bounds,obstacles):
        self.start=np.asarray(start,dtype=np.float64)
        self.goal =np.asarray(goal, dtype=np.float64)
        self.bounds=np.asarray(bounds,dtype=np.float64)
        self.nodes=[]
        self._parse_obs(obstacles)
        _d=float(np.linalg.norm(self.bounds[:,1]-self.bounds[:,0]))
        self._step=min(1.0*max(1.,_d/70.),8.)
        self._node_cap=int(25000*max(1.,_d/70.))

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
        s=self._step; dirs=[]
        for dx in [-s,0,s]:
            for dy in [-s,0,s]:
                for dz in [-s,0,s]:
                    if dx==dy==dz==0: continue
                    dirs.append(np.array([dx,dy,dz]))
        out=[]
        for d in dirs:
            nb=pt+d
            if not all(self.bounds[i,0]<=nb[i]<=self.bounds[i,1] for i in range(3)): continue
            if self._seg_free(pt,nb): out.append(nb)
        return out

    def plan_path(self) -> Tuple[Optional[np.ndarray], Dict]:
        t0=time.perf_counter()
        sn=_Node(self.start); sn.g_cost=0.; sn.h_cost=float(np.linalg.norm(self.start-self.goal))
        sn.f_cost=sn.h_cost
        heap=[sn]; closed=set(); node_dict={tuple(np.round(self.start,6)):sn}
        while heap and len(self.nodes)<self._node_cap:
            cur=heapq.heappop(heap)
            key=tuple(np.round(cur.position,6))
            if key in closed: continue
            closed.add(key); self.nodes.append(cur)
            if np.linalg.norm(cur.position-self.goal)<self._step*1.5:
                path=[]; n=cur
                while n: path.append(n.position.copy()); n=n.parent
                t_total=time.perf_counter()-t0
                return np.array(path[::-1]), {"t_total_s":round(t_total,4),"t_planning_s":round(t_total,4)}
            for nb_pos in self._neighbours(cur.position):
                nk=tuple(np.round(nb_pos,6))
                if nk in closed: continue
                ng=cur.g_cost+float(np.linalg.norm(nb_pos-cur.position))
                if nk not in node_dict:
                    nb=_Node(nb_pos); node_dict[nk]=nb
                else:
                    nb=node_dict[nk]
                if ng<nb.g_cost:
                    nb.parent=cur; nb.g_cost=ng
                    nb.h_cost=float(np.linalg.norm(nb_pos-self.goal))
                    nb.f_cost=ng+nb.h_cost
                    heapq.heappush(heap,nb)
        t_total=time.perf_counter()-t0
        return None, {"t_total_s":round(t_total,4),"t_planning_s":round(t_total,4)}
