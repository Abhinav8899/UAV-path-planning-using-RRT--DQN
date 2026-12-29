"""
Proposed Method: Hybrid RRT*-DQN Planner for 3D UAV Navigation
================================================================
Implements the hybrid planner described in the paper: an RRT* tree
search whose only learned component is a Deep Q-Network (DQN) that acts
as a bounded tie-breaker during parent selection.

DQN integration depth
----------------------
The DQN affects exactly one decision: which of several near-cost-tied
neighbours becomes the parent of a newly steered node. It never
influences sampling, steering, rewiring acceptance, or the geometric
cost model itself.

Let C* = min_{neighbors} cost(neighbor) + ||x_new - neighbor||, the pure
RRT* parent cost. This implementation:
    - always computes C* first, from geometric costs alone;
    - identifies the DQN action a and its scalar alignment score only
      as a secondary key;
    - the secondary key is added to a candidate's cost ONLY when
      cost(candidate) - C* <= cost_tie_thresh, i.e. only among
      candidates that are already (near-)cost-optimal.
Consequence: whenever the geometric optimum is unique by a margin greater
than cost_tie_thresh, the DQN has zero effect on the chosen parent — the
output is identical to vanilla RRT*.

Bounded-regret, asymptotically-corrected optimality
-----------------------------------------------------------------
Rewiring (the other RRT* operator that can change a node's cost) is, by
construction here, completely unbiased: the rewiring acceptance test
uses the true geometric cost `alt`, never the DQN's score (see the
"Plain RRT* rewiring" comment at its call site in plan_path()).
Karaman & Frazzoli's convergence proof establishes that, given infinite
samples, this rewiring/local-improvement operator alone drives
cost(v) -> c*(v) for every node v, regardless of which parent v was
originally assigned — it is precisely what lets RRT* "forget" an early
suboptimal choice once a better connection becomes reachable within the
shrinking neighbourhood radius r(n). Since the DQN here never touches
rewiring, and never touches any parent choice whose candidates are not
already within cost_tie_thresh of optimal, its effect on any single
node's cost is bounded by cost_tie_thresh at the moment of insertion and
is then subject to the same asymptotic correction as any other
suboptimal-parent event vanilla RRT* can produce and already provably
corrects. The claim this code supports is therefore bounded-regret,
asymptotically-corrected optimality: at no point does the DQN introduce
an error that rewiring cannot later erase, and the per-insertion error
it can introduce is capped at cost_tie_thresh regardless of n. This is
a sketch of the argument, made checkable by the fact that
cost_tie_thresh and sigma_max are explicit, unit-testable hyperparameters
rather than implicit behaviour — a full appendix-style proof is a
separate exercise from what this module implements.

Action space and state
-----------------------------------------------------------------
Action space: K = 8 discrete unit vectors, one per 3D octant (full
kinematic coverage, not just the 6 cardinal axes). See OCTANT_DIRS.
State: s in R^9 = [x_new/D, x_nearest/D, x_goal/D], D = workspace diagonal.

Reward function (Eq. 12 in the paper)
-----------------------------------------------------------------
    r = r_collision                                     if edge collides
      = r_goal                                           if x_new reaches goal
      = w_cost_red      * (delta_cost  / step_size)
      + w_clearance     * (delta_clear / step_size)
      + w_goal_approach * (delta_goal  / c_min)          otherwise
All five constants are named hyperparameters below.

Reproducibility
-----------------------------------------------------------------
Every hyperparameter (architecture, learning rate, gamma, epsilon
schedule, replay buffer size, batch size, target-update frequency) is a
named field in `HyperParams` with an inline comment, matching Table 2
of the paper. `HyperParams().to_dict()` gives a full dump for logging.

Collision / clearance checking
-----------------------------------------------------------------
Point and edge clearance queries are routed through
`planner_common.box_clearance` / `batch_box_clearance`, a single
vectorised point-to-nearest-AABB distance implementation shared by
every planner and by `benchmark/metrics.py`, so there is exactly one
clearance implementation in the codebase.

Path smoothing (Section 4.3 of the paper)
-----------------------------------------------------------------
Runs exactly once, on the final incumbent, after the search loop ends:
greedy shortcut -> cubic B-spline (kept only if the entire
densely-evaluated curve is collision-free and clears
`min_clearance_hard`) -> otherwise a Laplacian-relaxed fallback of the
shortcut path. This matches the paper's description of the step
("collision check passed by a densely sampled version of the curve...
otherwise, a fallback is done").
"""

import math
import random
import time
from collections import deque
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.spatial import cKDTree
from scipy.interpolate import splprep, splev

try:
    from .planner_common import (
        SAFETY_MARGIN, MIN_CLEARANCE_HARD, CHECK_RES,
        box_clearance, batch_box_clearance,
    )
except ImportError:  # allow running this file standalone / outside a package
    from planner_common import (
        SAFETY_MARGIN, MIN_CLEARANCE_HARD, CHECK_RES,
        box_clearance, batch_box_clearance,
    )


NAME = "Proposed Method"  # canonical display name used in logs, tables, plots


# ─────────────────────────────────────────────────────────────────────────────
# Action space: K = 8 octant unit vectors
# ─────────────────────────────────────────────────────────────────────────────
OCTANT_DIRS = np.array([
    [+1, +1, +1], [+1, +1, -1], [+1, -1, +1], [+1, -1, -1],
    [-1, +1, +1], [-1, +1, -1], [-1, -1, +1], [-1, -1, -1],
], dtype=np.float64)
OCTANT_DIRS /= np.linalg.norm(OCTANT_DIRS, axis=1, keepdims=True)


# ─────────────────────────────────────────────────────────────────────────────
# Hyperparameters (mirrors Table 2 of the paper)
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class HyperParams:
    # -- RRT* tree --------------------------------------------------------
    max_iterations:    int   = 20000
    step_size:         float = 0.5     # metres, steering step length
    search_radius:     float = 2.0     # metres, rewire/parent neighbourhood
    goal_sample_rate:  float = 0.10    # probability of sampling goal directly
    rebuild_every:     int   = 50      # KD-tree rebuild cadence (perf only,
                                        # never affects correctness; see
                                        # _IncrementalKDTree below)

    # -- DQN architecture ---------------------------------------------------
    # A 9-dimensional state mapped to 8 discrete tie-breaking actions is a
    # small decision surface; a 2-layer MLP is ample capacity for it.
    state_dim:    int = 9                       # [x_new | x_near | x_goal] / D
    n_actions:    int = 8                       # K = 8 octant bias vectors
    hidden_sizes: Tuple[int, ...] = (64, 64)     # 2 hidden FC layers, ReLU

    # -- DQN training ---------------------------------------------------
    lr:          float = 1e-3     # Adam learning rate
    gamma:       float = 0.99     # discount factor
    eps_start:   float = 0.90     # initial epsilon-greedy exploration rate
    eps_end:     float = 0.01     # final epsilon
    eps_decay:   float = 0.995    # multiplicative decay applied per training step
    buffer_size: int   = 10000    # replay buffer capacity
    batch_size:  int   = 64       # mini-batch size
    target_freq: int   = 100      # target-network hard-update period (steps)
    train_every: int   = 4        # one optimiser step per `train_every` stored
                                   # transitions, standard DQN practice (e.g.
                                   # the Nature DQN trains every 4 environment
                                   # steps rather than every single step).

    # -- DQN integration tightness ------------------------
    sigma_max:       float = 0.05   # max magnitude of DQN bias added to a cost
    cost_tie_thresh: float = 0.10   # candidates within this cost window of the
                                     # geometric optimum are eligible for the
                                     # DQN tie-break; costs outside it are
                                     # completely unaffected by the DQN.

    # -- Reward function (Eq. 12) -------------------
    r_collision:     float = -10.0   # terminal penalty on edge collision
    r_goal:          float = +50.0   # terminal bonus on reaching the goal
    w_cost_red:      float = 1.0     # weight: path-cost reduction term
    w_clearance:     float = 2.0     # weight: clearance-improvement term
    w_goal_approach: float = 0.5     # weight: goal-approach term

    # -- Safety -------------------------------------------
    safety_margin:       float = SAFETY_MARGIN       # obstacle inflation radius
    min_clearance_hard:  float = MIN_CLEARANCE_HARD  # hard post-hoc path floor

    # -- Path smoothing -------------
    # Order of operations in smooth_path(), once, after planning finishes:
    #   1. smooth_shortcuts: greedy shortcutting
    #   2. smooth_bspline:   cubic B-spline through the shortcut waypoints,
    #      densely re-evaluated, kept only if the *entire* dense curve
    #      clears min_clearance_hard
    #   3. smooth_laplacian: fallback path if step 2 is disabled or its
    #      safety check fails — conservative Laplacian relaxation that
    #      only ever accepts moves that stay collision-free and keep
    #      clearance >= min_clearance_hard
    smooth_shortcuts:      bool  = True
    smooth_bspline:        bool  = True
    bspline_eval_points:   int   = 250    # dense re-evaluation resolution
    bspline_smooth_factor: float = 1.5    # scipy `s` parameter *per waypoint*
                                           # (actual s passed = factor * n_pts);
                                           # 0 = interpolate exactly through
                                           # every shortcut waypoint (still C2
                                           # continuous, just more knots than
                                           # necessary); >0 lets the curve
                                           # deviate from sharp corners to
                                           # reduce curvature, subject to the
                                           # collision-fallback check.
    smooth_laplacian:      bool  = True
    laplacian_iters:       int   = 80
    laplacian_alpha:       float = 0.12

    def to_dict(self) -> Dict:
        return asdict(self)


# ─────────────────────────────────────────────────────────────────────────────
# DQN network
# Input:  s in R^9         Hidden: FC(h1)->ReLU->FC(h2)->ReLU-> ... (per
#                           hp.hidden_sizes, default (64,64))
# Output: Q(s, a_k), k = 0..7      Loss: Huber (SmoothL1) TD loss
# ─────────────────────────────────────────────────────────────────────────────
class DQN(nn.Module):
    def __init__(self, hp: HyperParams):
        super().__init__()
        sizes = [hp.state_dim] + list(hp.hidden_sizes) + [hp.n_actions]
        layers: List[nn.Module] = []
        for i in range(len(sizes) - 1):
            layers.append(nn.Linear(sizes[i], sizes[i + 1]))
            if i < len(sizes) - 2:
                layers.append(nn.ReLU())
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Node:
    __slots__ = ("position", "parent", "cost")

    def __init__(self, position: np.ndarray):
        self.position = np.asarray(position, dtype=np.float64)
        self.parent: Optional["Node"] = None
        self.cost: float = 0.0


# ─────────────────────────────────────────────────────────────────────────────
# Incremental KD-tree: exact neighbour queries at amortised low cost.
# The tree is rebuilt every `rebuild_every` insertions rather than on
# every single insertion. Nodes inserted since the last rebuild are kept
# in a small pending buffer that is always scanned alongside the indexed
# KD-tree, so a neighbour query is never stale — it just costs a short
# linear scan over the pending buffer in addition to the indexed query.
# ─────────────────────────────────────────────────────────────────────────────
class _IncrementalKDTree:
    def __init__(self, rebuild_every: int = 50):
        self._rebuild_every = max(1, rebuild_every)
        self._indexed: List[Node] = []
        self._pending: List[Node] = []
        self._tree: Optional[cKDTree] = None

    def add(self, node: Node):
        self._pending.append(node)
        if len(self._pending) >= self._rebuild_every:
            self._rebuild()

    def _rebuild(self):
        self._indexed.extend(self._pending)
        self._pending = []
        pts = np.array([n.position for n in self._indexed])
        self._tree = cKDTree(pts)

    def nearest(self, p: np.ndarray) -> Node:
        best_node, best_d = None, float("inf")
        if self._tree is not None:
            d, idx = self._tree.query(p)
            best_node, best_d = self._indexed[int(idx)], float(d)
        for n in self._pending:
            d = float(np.linalg.norm(n.position - p))
            if d < best_d:
                best_node, best_d = n, d
        return best_node

    def near(self, p: np.ndarray, radius: float) -> List[Node]:
        out: List[Node] = []
        if self._tree is not None:
            idxs = self._tree.query_ball_point(p, radius)
            out.extend(self._indexed[i] for i in idxs)
        for n in self._pending:
            if np.linalg.norm(n.position - p) <= radius:
                out.append(n)
        return out

    def finalize(self):
        """Force all pending nodes into the indexed tree (call before returning)."""
        if self._pending:
            self._rebuild()


# ─────────────────────────────────────────────────────────────────────────────
# Main planner
# ─────────────────────────────────────────────────────────────────────────────
class ProposedMethod:
    """
    Hybrid RRT*-DQN planner ("Proposed Method").

    The DQN affects exactly one decision: which of several near-cost-tied
    neighbours becomes the parent of a newly steered node. It never
    influences sampling, steering, rewiring acceptance, or the geometric
    cost model itself. This is a deliberately narrow integration; see the
    "bounded-regret, asymptotically-corrected optimality" argument in the
    module docstring for exactly what is and is not implied by that
    narrowness. The shallowness is a checkable property — bias magnitude
    capped at `sigma_max`, active only inside a fixed `cost_tie_thresh`
    window, and never present in rewiring — rather than an unverified
    assumption.
    """

    NAME = NAME  # "Proposed Method"

    def __init__(
        self,
        start: np.ndarray,
        goal: np.ndarray,
        bounds: np.ndarray,
        obstacles: List[Union[np.ndarray, Tuple, dict]],
        hp: Optional[HyperParams] = None,
        seed: Optional[int] = None,
        device: Optional[str] = None,
    ):
        self.hp = hp or HyperParams()
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)

        self.bounds = np.asarray(bounds, dtype=np.float64)
        self._parse_obstacles(obstacles)
        self.safety_margin = self.hp.safety_margin
        self.min_clearance_hard = self.hp.min_clearance_hard

        span = self.bounds[:, 1] - self.bounds[:, 0]
        self.D = float(np.linalg.norm(span)) or 1.0

        self.start = Node(np.asarray(start, dtype=np.float64))
        self.goal = Node(np.asarray(goal, dtype=np.float64))
        self.c_min = float(np.linalg.norm(self.goal.position - self.start.position))
        self.nodes: List[Node] = [self.start]
        self._index = _IncrementalKDTree(self.hp.rebuild_every)
        self._index.add(self.start)

        # `device` lets a caller force CPU explicitly. This matters under
        # multiprocessing: a CUDA context cannot be safely re-initialized
        # inside a forked child process, so a worker in a process pool
        # should always receive an explicit device rather than relying on
        # auto-detection post-fork. Standalone use (no override) keeps
        # auto-detect behaviour.
        if device is not None:
            self.device = torch.device(device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.policy_net = DQN(self.hp).to(self.device)
        self.target_net = DQN(self.hp).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=self.hp.lr)
        self.memory: deque = deque(maxlen=self.hp.buffer_size)  # O(1) append & eviction
        self.epsilon = self.hp.eps_start
        self._update_steps = 0
        self._steps_since_store = self.hp.train_every  # train on first eligible step

        self._t_training  = 0.0
        self._t_inference = 0.0
        self._t_smoothing = 0.0   # time spent in greedy-shortcut + Laplacian smoothing

    # ------------------------------------------------------------------
    # Obstacle handling / collision checking (uses shared SAFETY_MARGIN)
    # ------------------------------------------------------------------
    def _parse_obstacles(self, obstacles):
        box = [o for o in obstacles if isinstance(o, np.ndarray)]
        self._lo = np.array([o[:3] for o in box]) if box else np.empty((0, 3))
        self._hi = np.array([o[3:] for o in box]) if box else np.empty((0, 3))
        self._other = [o for o in obstacles if not isinstance(o, np.ndarray)]

    def _point_clearance(self, p: np.ndarray) -> float:
        # Vectorised distance-to-nearest-obstacle query, shared with
        # every other module via planner_common.box_clearance.
        cl = box_clearance(p, self._lo, self._hi)
        for obs in self._other:
            c, r = (np.asarray(obs["position"]), float(obs["radius"])) \
                if isinstance(obs, dict) else (np.asarray(obs[0]), float(obs[1]))
            cl = min(cl, float(np.linalg.norm(p - c)) - r)
        return cl

    def check_collision(self, p: np.ndarray) -> bool:
        return self._point_clearance(p) < self.safety_margin

    def _edge_collision_free(self, a: np.ndarray, b: np.ndarray) -> bool:
        # Samples every point along the edge at CHECK_RES resolution and
        # clearance-checks all of them against all obstacles in one
        # batched call via planner_common.batch_box_clearance.
        length = float(np.linalg.norm(b - a))
        n = max(3, int(math.ceil(length / CHECK_RES)) + 1)
        ts = np.linspace(0.0, 1.0, n)
        pts = a[None, :] + ts[:, None] * (b - a)[None, :]  # (n, 3)

        box_cl = batch_box_clearance(pts, self._lo, self._hi)  # (n,)
        if np.any(box_cl < self.safety_margin):
            return False
        for obs in self._other:
            c, r = (np.asarray(obs["position"]), float(obs["radius"])) \
                if isinstance(obs, dict) else (np.asarray(obs[0]), float(obs[1]))
            d = np.linalg.norm(pts - c[None, :], axis=1) - r
            if np.any(d < self.safety_margin):
                return False
        return True

    def _min_clearance_along(self, path: np.ndarray) -> float:
        return min(self._point_clearance(p) for p in path) if len(path) else float("inf")

    # ------------------------------------------------------------------
    # Sampling / steering
    # ------------------------------------------------------------------
    def _sample_free(self) -> np.ndarray:
        if random.random() < self.hp.goal_sample_rate:
            return self.goal.position.copy()
        return np.array([np.random.uniform(self.bounds[i, 0], self.bounds[i, 1])
                          for i in range(3)])

    def _steer(self, frm: np.ndarray, to: np.ndarray) -> np.ndarray:
        diff = to - frm
        d = float(np.linalg.norm(diff))
        if d < 1e-9:
            return frm.copy()
        return frm + diff / d * min(d, self.hp.step_size)

    # ------------------------------------------------------------------
    # DQN state / action / reward
    # ------------------------------------------------------------------
    def _make_state(self, p_new, p_near, p_goal) -> np.ndarray:
        return np.concatenate([p_new / self.D, p_near / self.D, p_goal / self.D]).astype(np.float32)

    def _select_action(self, state: np.ndarray) -> Tuple[int, np.ndarray]:
        if random.random() < self.epsilon:
            a = random.randrange(self.hp.n_actions)
            q = np.zeros(self.hp.n_actions, dtype=np.float32)
        else:
            t0 = time.perf_counter()
            with torch.inference_mode():  # forward-pass only; no gradients needed
                s = torch.FloatTensor(state).unsqueeze(0).to(self.device)
                q_t = self.policy_net(s).squeeze(0)
            q = q_t.cpu().numpy()
            a = int(np.argmax(q))
            self._t_inference += time.perf_counter() - t0
        return a, q

    def _compute_reward(self, x_new, x_ref, delta_cost, reached, collision) -> float:
        hp = self.hp
        if collision:
            return hp.r_collision
        if reached:
            return hp.r_goal

        # Clearance gain is computed relative to the actual parent/
        # reference node of this specific edge (x_ref), so the signal
        # stays topologically meaningful even though RRT* expansion
        # order jumps around the tree between consecutive iterations.
        clearance_new = self._point_clearance(x_new)
        clearance_ref = self._point_clearance(x_ref)
        cl_gain = float(np.clip(clearance_new - clearance_ref, -1.0, 1.0))

        d_new = float(np.linalg.norm(x_new - self.goal.position))
        d_ref = float(np.linalg.norm(x_ref - self.goal.position))
        delta_goal = d_ref - d_new  # positive = got closer to goal
        r_cost = hp.w_cost_red * (delta_cost / (hp.step_size + 1e-9))
        r_cl = hp.w_clearance * (cl_gain / (hp.step_size + 1e-9))
        r_goal_term = hp.w_goal_approach * (delta_goal / (self.c_min + 1e-9))
        return r_cost + r_cl + r_goal_term

    def _store_and_train(self, s, a, r, s_next, done: bool):
        self.memory.append((s, a, r, s_next, float(done)))
        self._steps_since_store += 1
        if (len(self.memory) < self.hp.batch_size
                or self._steps_since_store < self.hp.train_every):
            return
        self._steps_since_store = 0
        t0 = time.perf_counter()
        batch = random.sample(self.memory, self.hp.batch_size)
        s_b, a_b, r_b, sn_b, d_b = zip(*batch)
        S = torch.FloatTensor(np.stack(s_b)).to(self.device)
        A = torch.LongTensor(a_b).to(self.device)
        R = torch.FloatTensor(r_b).to(self.device)
        SN = torch.FloatTensor(np.stack(sn_b)).to(self.device)
        D_term = torch.FloatTensor(d_b).to(self.device)

        q_curr = self.policy_net(S).gather(1, A.unsqueeze(1)).squeeze(1)
        with torch.inference_mode():  # target net, forward-pass only
            q_next = self.target_net(SN).max(1)[0]
        # Terminal transitions (collision or goal-reached) have no real
        # "next state" to bootstrap from -- mask the discounted term so
        # the target collapses to the immediate reward alone.
        q_target = R + self.hp.gamma * q_next * (1.0 - D_term)

        loss = nn.SmoothL1Loss()(q_curr, q_target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
        self.optimizer.step()
        self._t_training += time.perf_counter() - t0

        self.epsilon = max(self.hp.eps_end, self.epsilon * self.hp.eps_decay)
        self._update_steps += 1
        if self._update_steps % self.hp.target_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

    # ------------------------------------------------------------------
    # Parent selection: strict geometric optimum, DQN as tie-breaker ONLY
    # ------------------------------------------------------------------
    def _select_parent(self, x_new: np.ndarray, action: int,
                        candidates: List[Node]) -> Optional[Tuple[Node, float]]:
        feasible = []
        for nb in candidates:
            if self._edge_collision_free(nb.position, x_new):
                c = nb.cost + float(np.linalg.norm(x_new - nb.position))
                feasible.append((nb, c))
        if not feasible:
            return None

        best_geo_cost = min(c for _, c in feasible)
        tied = [(nb, c) for nb, c in feasible if (c - best_geo_cost) <= self.hp.cost_tie_thresh]

        if len(tied) == 1:
            # Unique geometric optimum outside the tie window: DQN never runs.
            return tied[0]

        # Two or more candidates are geometrically (near-)equal: let the DQN
        # break the tie by preferring the candidate whose direction from
        # x_new best aligns with the chosen octant action. The bias is
        # capped at sigma_max, so it can only ever re-order candidates
        # already within cost_tie_thresh of one another.
        def biased_score(nb: Node, c: float) -> float:
            d = nb.position - x_new
            n = float(np.linalg.norm(d))
            align = 0.0 if n < 1e-9 else float(np.dot(OCTANT_DIRS[action], d / n))
            return c - self.hp.sigma_max * max(0.0, align)  # reward alignment

        return min(tied, key=lambda t: biased_score(*t))

    # ------------------------------------------------------------------
    # Path smoothing
    # ------------------------------------------------------------------
    def _greedy_shortcut(self, path: np.ndarray) -> np.ndarray:
        if len(path) < 3:
            return path
        result = [path[0]]
        i = 0
        while i < len(path) - 1:
            j = len(path) - 1
            while j > i + 1 and not self._edge_collision_free(path[i], path[j]):
                j -= 1
            result.append(path[j])
            i = j
        return np.array(result)

    def _laplacian_smooth(self, path: np.ndarray) -> np.ndarray:
        p = path.copy()
        for _ in range(self.hp.laplacian_iters):
            changed = False
            for k in range(1, len(p) - 1):
                cand = p[k] + self.hp.laplacian_alpha * (0.5 * (p[k - 1] + p[k + 1]) - p[k])
                if (self._point_clearance(cand) >= self.min_clearance_hard
                        and self._edge_collision_free(p[k - 1], cand)
                        and self._edge_collision_free(cand, p[k + 1])):
                    p[k] = cand
                    changed = True
            if not changed:
                break
        return p

    def _bspline_fit(self, path: np.ndarray) -> Optional[np.ndarray]:
        """
        Cubic B-spline through `path` (typically the shortcut waypoints),
        densely re-evaluated at `hp.bspline_eval_points` points — the
        smoothing step described in Section 4.3 of the paper. Returns
        None (caller falls back) if there are too few distinct points or
        `scipy.interpolate.splprep` fails to fit (can happen on nearly
        collinear/degenerate inputs).

        Endpoints are pinned back to the exact start/goal after
        evaluation: splprep with a positive smoothing factor is an
        approximating spline and can otherwise drift the curve off its
        boundary knots by a small amount.
        """
        pts = np.asarray(path, dtype=np.float64)
        keep = [0]
        for i in range(1, len(pts)):
            if np.linalg.norm(pts[i] - pts[keep[-1]]) > 1e-6:
                keep.append(i)
        pts = pts[keep]
        if len(pts) < 4:
            return None

        k = min(3, len(pts) - 1)
        s = self.hp.bspline_smooth_factor * len(pts)
        try:
            tck, _ = splprep([pts[:, 0], pts[:, 1], pts[:, 2]], k=k, s=s)
            u_fine = np.linspace(0.0, 1.0, self.hp.bspline_eval_points)
            x, y, z = splev(u_fine, tck)
            curve = np.stack([x, y, z], axis=1)
        except Exception:
            return None

        curve[0] = pts[0]
        curve[-1] = pts[-1]
        return curve

    def _dense_path_is_safe(self, path: np.ndarray) -> bool:
        """Vectorised safety check for a densely-sampled curve: every
        point must clear `min_clearance_hard`, and every consecutive pair
        must be an obstacle-free segment (guards against a spline that
        clears at its sample points but cuts a corner between them)."""
        cl = batch_box_clearance(path, self._lo, self._hi)
        if np.any(cl < self.min_clearance_hard):
            return False
        for obs in self._other:
            c, r = (np.asarray(obs["position"]), float(obs["radius"])) \
                if isinstance(obs, dict) else (np.asarray(obs[0]), float(obs[1]))
            if np.any(np.linalg.norm(path - c[None, :], axis=1) - r < self.min_clearance_hard):
                return False
        for i in range(len(path) - 1):
            if not self._edge_collision_free(path[i], path[i + 1]):
                return False
        return True

    def smooth_path(self, path: List[np.ndarray]) -> np.ndarray:
        """
        Called exactly once, on the final incumbent, after the search
        loop ends.

        Pipeline: greedy shortcut -> cubic B-spline (kept only if the
        entire densely-evaluated curve is collision-free and clears
        min_clearance_hard) -> else Laplacian-smoothed shortcut path as
        the safe fallback. Matches the paper's description of this step
        ("collision check passed by a densely sampled version of the
        curve... otherwise, a fallback is done").
        """
        if path is None or len(path) < 3:
            return np.array(path) if path else np.array([])
        t0 = time.perf_counter()
        raw = np.array(path)
        out = raw
        if self.hp.smooth_shortcuts:
            out = self._greedy_shortcut(out)

        result = out
        if self.hp.smooth_bspline:
            spline = self._bspline_fit(out)
            if spline is not None and self._dense_path_is_safe(spline):
                result = spline
            elif self.hp.smooth_laplacian:
                result = self._laplacian_smooth(out)
        elif self.hp.smooth_laplacian:
            result = self._laplacian_smooth(out)

        self._t_smoothing += time.perf_counter() - t0
        return result

    def _extract_path(self) -> List[np.ndarray]:
        path, cur = [], self.goal
        while cur is not None:
            path.append(cur.position.copy())
            cur = cur.parent
        return path[::-1]

    # ------------------------------------------------------------------
    # Main planning loop
    # ------------------------------------------------------------------
    def plan_path(self, checkpoint_cb=None, checkpoint_interval: int = 100
                  ) -> Tuple[Optional[np.ndarray], Dict]:
        """
        Returns
        -------
        path   : np.ndarray | None  — Nx3 waypoints, or None on failure /
                 hard clearance-floor rejection.
        timing : dict — t_total_s, t_training_dqn_s, t_inference_dqn_s,
                 t_smoothing_s, t_planning_s.

        checkpoint_cb: optional callable(iteration_idx: int, best_cost: float)
            invoked every `checkpoint_interval` iterations (and once at the
            end) with the best incumbent goal-path cost found so far
            (float('inf') if none yet). This is the raw tree cost, before
            the end-of-run smoothing pass (smoothing runs once, on the
            final incumbent, so it has no well-defined value mid-run —
            see benchmark/convergence_runner.py for how this curve is
            used). Default None means zero behaviour change and zero
            overhead for callers that don't use it.
        """
        t_start = time.perf_counter()
        best_goal_node: Optional[Node] = None
        best_cost = float("inf")

        for it in range(self.hp.max_iterations):
            x_rand = self._sample_free()
            x_near_node = self._index.nearest(x_rand)
            x_new = self._steer(x_near_node.position, x_rand)

            state = self._make_state(x_new, x_near_node.position, self.goal.position)
            action, _ = self._select_action(state)

            if self.check_collision(x_new):
                s_next = self._make_state(x_new, x_near_node.position, self.goal.position)
                r = self._compute_reward(x_new, x_near_node.position, 0.0, False, True)
                self._store_and_train(state, action, r, s_next, True)
                if checkpoint_cb is not None and it % checkpoint_interval == 0:
                    checkpoint_cb(it, best_cost)
                continue

            # _select_parent() tests _edge_collision_free() for every
            # nearby candidate, which is what catches a thin obstacle
            # sitting entirely between two collision-free points. When
            # every candidate fails that check, x_new is a free point
            # but nothing nearby can reach it without colliding — that
            # case is also stored as a collision transition below so the
            # DQN receives a training signal from it.
            candidates = self._index.near(x_new, self.hp.search_radius) or [x_near_node]
            selection = self._select_parent(x_new, action, candidates)
            if selection is None:
                s_next = self._make_state(x_new, x_near_node.position, self.goal.position)
                r = self._compute_reward(x_new, x_near_node.position, 0.0, False, True)
                self._store_and_train(state, action, r, s_next, True)
                if checkpoint_cb is not None and it % checkpoint_interval == 0:
                    checkpoint_cb(it, best_cost)
                continue
            best_parent, parent_cost = selection

            new_node = Node(x_new)
            new_node.parent = best_parent
            new_node.cost = best_parent.cost + float(np.linalg.norm(x_new - best_parent.position))
            self.nodes.append(new_node)
            self._index.add(new_node)

            # Plain RRT* rewiring — no DQN influence (see module docstring).
            for nb in candidates:
                if nb is best_parent:
                    continue
                alt = new_node.cost + float(np.linalg.norm(nb.position - x_new))
                if alt < nb.cost and self._edge_collision_free(x_new, nb.position):
                    nb.parent = new_node
                    nb.cost = alt

            dist_to_goal = float(np.linalg.norm(x_new - self.goal.position))
            reached = dist_to_goal < self.hp.step_size and self._edge_collision_free(x_new, self.goal.position)
            delta_cost = max(0.0, (x_near_node.cost + np.linalg.norm(x_new - x_near_node.position)) - new_node.cost)
            reward = self._compute_reward(x_new, best_parent.position, delta_cost, reached, False)
            s_next = self._make_state(x_new, best_parent.position, self.goal.position)
            self._store_and_train(state, action, reward, s_next, reached)

            if reached:
                cand_goal_cost = new_node.cost + dist_to_goal
                if cand_goal_cost < best_cost:
                    # Only the identity of the current best incumbent is
                    # tracked here; smoothing happens once, after the
                    # loop, on whichever node is best at the end.
                    self.goal.parent = new_node
                    self.goal.cost = cand_goal_cost
                    best_cost = cand_goal_cost
                    best_goal_node = new_node

            if checkpoint_cb is not None and it % checkpoint_interval == 0:
                checkpoint_cb(it, best_cost)

        if checkpoint_cb is not None:
            checkpoint_cb(self.hp.max_iterations, best_cost)

        self._index.finalize()

        # Smooth exactly once, on the final incumbent.
        best_path: Optional[np.ndarray] = None
        if best_goal_node is not None:
            best_path = self.smooth_path(self._extract_path())

        # Hard clearance floor: never report a path that grazes the
        # inflation envelope as a valid, safe result.
        if best_path is not None and len(best_path) > 0:
            if self._min_clearance_along(best_path) < self.min_clearance_hard - 1e-4:
                best_path = None

        t_total = time.perf_counter() - t_start
        timing = {
            "t_total_s":         round(t_total, 4),
            "t_training_dqn_s":  round(self._t_training, 4),
            "t_inference_dqn_s": round(self._t_inference, 4),
            "t_smoothing_s":     round(self._t_smoothing, 4),
            "t_planning_s":      round(t_total - self._t_training - self._t_smoothing, 4),
        }
        return best_path, timing


# Backwards-compatible alias in case other modules import the old name
EnhancedRRTStarDQN = ProposedMethod
