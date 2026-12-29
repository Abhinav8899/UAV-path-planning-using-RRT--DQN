# RRT*-DQN: A Hybrid Path Planner for 3D UAV Navigation

Python implementation of **RRT\*-DQN**, a hybrid path planner for UAV
navigation in simulated 3D environments with static obstacles. It uses
**RRT\*** for the search and a small **Deep Q-Network (DQN)** as a
bounded tie-breaker during parent selection.

The repository also includes seven baseline planners and scripts for
benchmarking, ablation and convergence experiments.

> Based on the paper: [*Optimizing 3D UAV navigation via a
> high-efficiency hybrid RRT\*-DQN approach*](https://doi.org/10.1088/2631-8695/ae9b5e),
> A. Bajpai, Abhinav, N. K. Tiwari, Engineering Research Express 8,
> 175214 (2026).

Some implementation details may differ from the published version, so
results may not match the paper exactly.

---

## How the hybrid works

RRT\* grows a tree by repeatedly sampling a point, steering toward it,
and choosing the lowest-cost collision-free parent from nearby nodes.
RRT\*-DQN keeps that process and adds one step: when two or more
candidate parents are geometrically tied (within
`cost_tie_thresh = 0.10 m` of the true minimum cost), a small
DQN helps break the tie by favoring candidates whose direction aligns
with the octant action it selects (one of 8), with the bias capped at
`sigma_max = 0.05 m`.

- If only one candidate is within the tie window, the lowest-cost parent
  is chosen and the DQN has no effect on that choice.
- Rewiring uses geometric cost only; the DQN does not influence it.
- The DQN's influence on each parent choice is limited by the tie window
  and the bias cap. The design aims to stay close to standard RRT\*
  behaviour; no formal optimality proof is provided here.

After the tree search finishes, the best path is post-processed once:
greedy shortcutting → cubic B-spline fit (kept only if the entire
densely-sampled curve clears the hard safety floor) → otherwise a
Laplacian-smoothed fallback.

## Repository layout

```
uav_planners/
  Proposed_method.py     # RRT*-DQN hybrid planner
  planner_common.py       # Shared constants + vectorised collision/clearance code
  environments.py         # The four 3D benchmark environments (Env1-Env4)
  baselines/
    rrtstar.py             # RRT*
    informedrrt.py         # Informed RRT*
    pfrrt.py                # Potential-Field RRT*
    hporrt.py                # Heuristic Potential Optimization RRT*
    astar.py                # A* (grid-based)
    dijkstra.py              # Improved Dijkstra (grid-based)
    agwo.py                   # Adaptive Grey Wolf Optimizer
    _kdtree_mixin.py           # Shared incremental KD-tree used by sampling baselines

benchmark/
  benchmark_runner.py      # Full multi-algorithm, multi-environment benchmark
  ablation_runner.py       # Component ablation study (DQN tie-break, reward
                            # terms, smoothing stages, network size)
  convergence_runner.py    # "Path efficiency vs. planning budget" curves
  metrics.py                # Path length, clearance, smoothness, efficiency
  statistics.py              # Aggregation + Bonferroni-corrected Wilcoxon tests
  latex_tables.py             # LaTeX table generation
  memory_tracking.py           # Peak RSS tracking per run
```

## Installation

```bash
pip install -r requirements.txt
```

Requires Python 3.10+, NumPy, SciPy, PyTorch, pandas, and psutil.
PyTorch runs on CPU by default; see `requirements.txt` for the CUDA
wheel install command if you want GPU-accelerated DQN training.

## Troubleshooting

**Proposed Method fails every run (0/N success) while baselines succeed.**
Check `results/results_raw.csv` — every failed run's `error` column
holds the full traceback. If the traceback points at PyTorch/OpenMP/MKL
and every run finishes suspiciously fast, that's almost always a
`--workers > 1` multiprocessing issue rather than a planner bug: PyTorch
initializes a CPU thread pool on first use, and forking a worker process
*after* PyTorch has already been used in the parent produces a
half-cloned, broken thread pool in the child. This codebase avoids that
by never calling a PyTorch op in the parent process before workers are
forked — if you've modified `benchmark_runner.py`/`ablation_runner.py`
and re-introduced any `ProposedMethod(...)` call before the
`ctx.Pool(...)` line, that's the first place to look. As a quick
workaround you can also rerun with `--workers 1` to confirm the planner
itself is fine outside of multiprocessing.

## Usage

### Plan a single path

```python
import numpy as np
from uav_planners.Proposed_method import ProposedMethod, HyperParams
from uav_planners.environments import ENV1

planner = ProposedMethod(
    start=ENV1.start, goal=ENV1.goal,
    bounds=ENV1.bounds, obstacles=ENV1.obstacles,
    hp=HyperParams(), seed=0,
)
path, timing = planner.plan_path()
print(path.shape, timing)
```

### Run the full benchmark (RRT\*-DQN vs. all 7 baselines)

The benchmark and ablation scripts start CPU workers with `fork`, so run
them on Linux or WSL; native Windows is not supported in CPU mode.

```bash
python -m benchmark.benchmark_runner --runs 30 --envs 1,2,3,4 --seed 0 --out results/
```

This produces, per environment: raw per-run metrics, mean±std summary
tables, Bonferroni-corrected Wilcoxon signed-rank significance tests
against every baseline, LaTeX tables, and timing/memory breakdowns.

Use `--device cuda` to run the DQN on GPU (recommended only for very
large environments — see the module docstring in `benchmark_runner.py`
for why CPU is the better default for this workload). Use `--workers N`
to parallelize across environments/algorithms/runs.

### Ablation study

```bash
python -m benchmark.ablation_runner --runs 30 --envs 1,2,3,4 --out results/ablation/
```

Compares variants with individual components changed: the DQN tie-break,
the clearance and goal-approach reward terms, the tie-window width, B-spline smoothing, and network capacity.

### Convergence analysis

```bash
python -m benchmark.convergence_runner --runs 10 --envs 1,2,3 --out results/convergence/
```

Plots path efficiency vs. percent of each algorithm's own planning
budget, treating anytime planners (RRT\* family, AGWO)
separately from single-shot graph planners (A\*, Dijkstra).

## Benchmark environments

| Env | Bounds (m) | Obstacles | Description |
|---|---|---|---|
| Env1 Dense | 50×50×10 | 12 | Dense rectangular workspace, narrow corridors |
| Env2 Complex | 30×30×15 | 15 | Thin, tall pillars in a symmetrical layout |
| Env3 Open | 30×30×15 | 7 | Sparse, relatively uncluttered |
| Env4 LargeComplex | 150×150×30 | 32 | Large-scale, central wall barrier, outer ring of pillars, scattered interior obstacles |

## Shared settings

The proposed method and all seven baselines use:

- the same obstacle inflation margin (`SAFETY_MARGIN = 0.30 m`),
- the same hard minimum-clearance floor for a path to be accepted as
  successful (`MIN_CLEARANCE_HARD = 0.30 m`),
- the same collision-checking resolution (`CHECK_RES = 0.10 m`).

Grid-based planners (A\*, Improved-Dijkstra) are reported separately
from continuous-space sampling planners in all tables, since their
path lengths are inherently constrained by grid resolution and are not
directly comparable on a raw-metre basis.

## Citation

If you use this code, please cite the paper:

```bibtex
@article{bajpai2026rrtstardqn,
  title   = {Optimizing 3D UAV navigation via a high-efficiency hybrid RRT*-DQN approach},
  author  = {Bajpai, Abhishek and Abhinav and Tiwari, Naveen Kumar},
  journal = {Engineering Research Express},
  volume  = {8},
  pages   = {175214},
  year    = {2026},
  doi     = {10.1088/2631-8695/ae9b5e}
}
```

## License

See `LICENSE`.
