"""
benchmark_runner.py — Full multi-algorithm benchmark
===========================================================================
Runs "Proposed Method" against every baseline (A*, Improved-Dijkstra, RRT*,
Informed-RRT*, PF-RRT*, HPO-RRT*, AGWO) across Env1-Env4, and produces
the full set of results reported in the paper:

  * >=30 independent runs/algorithm/environment; mean±std, 95% CI,
    Bonferroni-corrected Wilcoxon signed-rank tests vs Proposed Method.
  * Algorithms tagged by category (CAT-A Graph / CAT-B Sampling /
    CAT-C Meta-heuristic); LaTeX tables separate categories with
    \\midrule and a grid-resolution footnote for CAT-A planners.
  * Environments consistently named Env1-Env4 (see uav_planners/environments.py).
  * Any path whose minimum clearance falls below the shared
    MIN_CLEARANCE_HARD is rejected as a failure, for every planner.
  * Wall-clock timing (total / training / inference / planning / smoothing)
    AND peak memory (psutil RSS delta) recorded for every single run.
  * Full hyperparameter dump (JSON + CSV) written alongside results.

Performance notes
-----------------
  * Parallel execution: --workers N uses N processes (default = CPU count).
  * Device:
      --device cpu   (default) Proposed Method's DQN runs on CPU. Workers are
                      fork()ed (cheap), and a one-time PyTorch CPU warmup runs
                      in the parent first so every forked worker inherits it
                      via copy-on-write instead of each paying its own ~1-2s
                      first-use cost. Recommended default: this network is
                      small and called ~40k times/run with no cross-call
                      batching possible (each RRT* iteration depends on the
                      previous one), which is exactly the regime where GPU
                      transfer/kernel-launch overhead tends to exceed CPU
                      dispatch overhead rather than beat it.
      --device cuda   Proposed Method's DQN runs on the GPU. Workers are
                      spawn()ed, not forked (a CUDA context cannot survive
                      fork()), and concurrency is capped by --gpu-workers
                      (default 2) rather than --workers, since several
                      processes would otherwise all open independent CUDA
                      contexts on the same physical GPU and contend for
                      VRAM/the driver's context-switch lock instead of
                      running embarrassingly parallel like the CPU
                      baselines do.
      --device auto   cuda if torch.cuda.is_available(), else cpu.
    Baselines never touch a GPU and are unaffected by this flag.
  * Baselines use incremental KD-trees (rebuilt every 100 inserts, not every
    iteration) rather than the naive per-iteration cKDTree(pts) pattern.

Usage
-----
    # Full benchmark:
    python -m benchmark.benchmark_runner --runs 30 --envs 1,2,3,4 --seed 0 --out results/

    # Same, but using the GPU for Proposed Method:
    python -m benchmark.benchmark_runner --runs 30 --envs 1,2,3,4 --seed 0 --out results/ --device cuda

    # Quick smoke test (3 runs, env 1 only, 2 workers):
    python -m benchmark.benchmark_runner --runs 3 --envs 1 --workers 2 --out results_test/

    # Single algorithm, single run, with verbose path stats:
    python -m benchmark.benchmark_runner --runs 1 --envs 1 --algos "Proposed Method" --out results_single/
"""

import os

# Must happen before numpy/scipy/torch are imported anywhere in this process
# (these libraries read *_NUM_THREADS once, at first import, to size their
# internal BLAS/OpenMP thread pools). This benchmark parallelises across
# RUNS using OS processes (--workers), so each individual process should do
# its own tensor/linear-algebra ops single-threaded -- otherwise N worker
# processes x each spawning its own multi-threaded BLAS pool oversubscribes
# the machine's cores by a factor of N, which can dominate wall-clock time
# far more than any single algorithmic cost. setdefault() so an operator who
# already exported a value keeps their own setting.
for _env_var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                  "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_env_var, "1")

import sys
import json
import time
import random
import argparse
import traceback
import multiprocessing as mp
from pathlib import Path
from typing import Dict, List, Optional
from copy import deepcopy

import numpy as np
import pandas as pd
import torch
torch.set_num_threads(1)  # belt-and-suspenders: effective even if a caller
                           # imported this module after already setting the
                           # env vars above to something else at runtime.

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from uav_planners.environments import ALL_ENVIRONMENTS, Environment
from uav_planners.Proposed_method import ProposedMethod, HyperParams
from uav_planners.planner_common import SAFETY_MARGIN, MIN_CLEARANCE_HARD, CHECK_RES

from benchmark.metrics import compute_all_metrics, collision_free
from benchmark.memory_tracking import track_memory
from benchmark.statistics import (
    summarise_runs, wilcoxon_tests,
    build_summary_table, build_timing_table,
)
from benchmark.latex_tables import generate_latex_table

# Baseline planners
from uav_planners.baselines.rrtstar     import RRTBasicPlanner
from uav_planners.baselines.informedrrt import InformedRRTStarPlanner
from uav_planners.baselines.pfrrt       import PFRRTStarPlanner
from uav_planners.baselines.hporrt      import HPORRTStarPlanner
from uav_planners.baselines.astar       import AStarBasicPlanner
from uav_planners.baselines.dijkstra    import DijkstraPlanner
from uav_planners.baselines.agwo        import GreyWPlanner


PROPOSED_NAME = "Proposed Method"


def _stable_algo_offset(name: str) -> int:
    """
    Deterministic per-algorithm seed offset, stable across separate process
    invocations. Python's builtin hash() is randomized per-process for str
    objects by default (PYTHONHASHSEED), specifically so hash(algo) is NOT
    safe to use for a reproducible seed derivation -- running this script
    twice with the identical --seed would silently feed a different actual
    seed to every planner each time. hashlib is unaffected by that
    randomization.
    """
    import hashlib
    return int(hashlib.md5(name.encode("utf-8")).hexdigest(), 16) % 997


# ─────────────────────────────────────────────────────────────────────────────
# Algorithm registry (explicit category tagging)
# ─────────────────────────────────────────────────────────────────────────────
ALGORITHM_REGISTRY = {
    PROPOSED_NAME: {"category": "CAT-B_Sampling", "class": None, "proposed": True},

    "RRT*":            {"category": "CAT-B_Sampling", "class": RRTBasicPlanner},
    "Informed-RRT*":   {"category": "CAT-B_Sampling", "class": InformedRRTStarPlanner},
    "PF-RRT*":         {"category": "CAT-B_Sampling", "class": PFRRTStarPlanner},
    "HPO-RRT*":        {"category": "CAT-B_Sampling", "class": HPORRTStarPlanner},

    "A*":              {"category": "CAT-A_Graph", "class": AStarBasicPlanner},
    "Improved-Dijkstra": {"category": "CAT-A_Graph", "class": DijkstraPlanner},

    "AGWO":            {"category": "CAT-C_MetaHeuristic", "class": GreyWPlanner},
}
CATEGORIES = {k: v["category"] for k, v in ALGORITHM_REGISTRY.items()}


# ─────────────────────────────────────────────────────────────────────────────
# Run one algorithm on one environment, one trial
# ─────────────────────────────────────────────────────────────────────────────
def _run_one(algo_name: str, env: Environment, hp: HyperParams, seed: int,
             device: str = "cpu") -> Dict:
    info = ALGORITHM_REGISTRY[algo_name]
    t_wall_start = time.perf_counter()
    grid_resolution = float("nan")

    try:
        with track_memory() as mem:
            if info.get("proposed"):
                # `device` is passed explicitly by run_benchmark, which also
                # chose the matching multiprocessing context: "cpu" workers
                # are fork()ed (cheap; a CUDA context cannot survive fork,
                # so this path must never touch CUDA) and "cuda" workers are
                # spawn()ed (a fresh interpreter, safe to initialize CUDA
                # in).
                planner = ProposedMethod(
                    start=env.start, goal=env.goal, bounds=env.bounds,
                    obstacles=env.obstacles, hp=deepcopy(hp), seed=seed,
                    device=device,
                )
                path, timing = planner.plan_path()
                n_nodes = len(planner.nodes)
            else:
                PlClass = info["class"]
                # Seed BOTH Python random and numpy for full reproducibility
                random.seed(seed)
                np.random.seed(seed)
                planner = PlClass(start=env.start, goal=env.goal,
                                   bounds=env.bounds, obstacles=env.obstacles)
                path = planner.plan_path()
                # baseline plan_path() may return (path, timing) or just path
                if isinstance(path, tuple):
                    path, timing = path
                else:
                    t_wall = time.perf_counter() - t_wall_start
                    timing = {"t_total_s": round(t_wall, 4), "t_planning_s": round(t_wall, 4)}
                n_nodes = len(getattr(planner, "nodes", []))
                grid_resolution = float(getattr(planner, "_step",
                                        getattr(planner, "resolution", float("nan"))))

        if path is not None:
            if not collision_free(path, env.obstacles, margin=SAFETY_MARGIN, check_res=CHECK_RES):
                path = None
            elif len(path) > 0:
                from benchmark.metrics import min_clearance as _min_cl
                if _min_cl(path, env.obstacles) < MIN_CLEARANCE_HARD:
                    path = None  # hard clearance floor

        metrics = compute_all_metrics(path, env, timing=timing, n_nodes=n_nodes,
                                       memory_mb=mem["memory_mb"])
    except Exception:
        t_wall = time.perf_counter() - t_wall_start
        metrics = compute_all_metrics(None, env, timing={"t_total_s": t_wall}, n_nodes=0)
        metrics["error"] = traceback.format_exc()

    metrics["algorithm"]      = algo_name
    metrics["category"]       = info["category"]
    metrics["environment"]    = env.name
    metrics["seed"]           = seed
    metrics["grid_resolution_m"] = grid_resolution
    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# Main benchmark loop
# ─────────────────────────────────────────────────────────────────────────────
def run_benchmark(
    n_runs:      int = 30,
    env_ids:     Optional[List[int]] = None,
    base_seed:   int = 0,
    out_dir:     str = "results",
    hp:          Optional[HyperParams] = None,
    algo_names:  Optional[List[str]] = None,
    n_workers:   Optional[int] = None,
    verbose:     bool = True,
    device:      str = "cpu",
    gpu_workers: Optional[int] = None,
) -> Dict:
    if n_runs < 10:
        print(f"[Warning] --runs {n_runs} < 10: fine for a smoke test, but "
              f"use >=30 for statistically meaningful results. This run's "
              f"stats/Wilcoxon output should not be treated as a final result.")
    assert n_runs >= 1, "n_runs must be positive."

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    hp = hp or HyperParams()
    envs = ALL_ENVIRONMENTS if env_ids is None else [ALL_ENVIRONMENTS[i - 1] for i in env_ids]
    algo_names = algo_names or list(ALGORITHM_REGISTRY.keys())

    # Resolve device once, up front, so the rest of this function (worker
    # context selection, warmup, logging) all agree on the same value.
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device not in ("cpu", "cuda"):
        raise ValueError(f"--device must be 'cpu', 'cuda', or 'auto', got {device!r}")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "device='cuda' was requested but torch.cuda.is_available() is False on this "
            "machine (no GPU, no driver, or a CPU-only torch build). Install a CUDA build "
            "of torch matching your driver (see requirements.txt) or run with --device cpu "
            "/ --device auto."
        )
    gpu_workers = gpu_workers or 2  # kept small: several processes each opening
                                     # their own CUDA context on the same physical
                                     # GPU contend for VRAM + the driver's
                                     # context-switch lock, not a free win.

    # ── Device info ──────────────────────────────────────────────────────
    if device == "cuda":
        print(f"[Device] Proposed Method will use: CUDA ({torch.cuda.get_device_name(0)})  "
              f"|  max {gpu_workers} concurrent GPU worker(s) (--gpu-workers)")
    else:
        print("[Device] Proposed Method will use: CPU")

    # NOTE: we deliberately do NOT warm up PyTorch in this parent process
    # before forking CPU workers. PyTorch's CPU backend initializes an
    # OpenMP/MKL thread pool on first use; fork() only clones the calling
    # thread, so a child process forked *after* that thread pool exists in
    # the parent inherits a half-cloned, broken thread pool and crashes or
    # hangs on its first torch call. Each forked worker instead pays its
    # own one-time PyTorch init cost (~1-2s) independently and in
    # parallel with the other workers, which is safe and, since it
    # happens once per worker rather than serially, cheap relative to a
    # full benchmark run.

    _save_hyperparams(hp, out_path)

    # Determine worker count: default to CPU count, capped at n_runs
    n_workers = n_workers or min(mp.cpu_count(), n_runs)
    print(f"[Parallelism] Using {n_workers} worker processes  |  {n_runs} runs per algorithm")

    all_raw: List[Dict] = []
    nested: Dict[str, Dict[str, List[Dict]]] = {}
    grid_res: Dict[str, Dict[str, float]] = {}

    for env in envs:
        nested[env.name] = {}
        grid_res[env.name] = {}
        for algo in algo_names:
            # Only Proposed Method reads `device`; baselines ignore the
            # extra argument entirely (it's just unused in that branch of
            # _run_one), so it's simplest to pass it uniformly.
            algo_device = device if algo == PROPOSED_NAME else "cpu"

            # Build all (algo, env, hp, seed, device) task tuples for this algo × env
            tasks = [
                (algo, env, deepcopy(hp),
                 abs(base_seed + run_idx * 1000 + _stable_algo_offset(algo)) % (2**31),
                 algo_device)
                for run_idx in range(n_runs)
            ]

            t0_algo = time.perf_counter()
            print(f"  [{env.name}] {algo:<22} ...", end=" ", flush=True)

            # Run in parallel. Each worker is its own OS process (needed so
            # Proposed Method's memory measurement is trustworthy -- see
            # below), and maxtasksperchild=1 + chunksize=1 together force a
            # brand-new process for every single _run_one call:
            #   - maxtasksperchild=1 alone is NOT enough: starmap's
            #     auto-computed chunksize bundles several calls into one
            #     dispatch, and "1 task" for maxtasksperchild purposes
            #     means 1 *chunk*, not 1 call -- so the 2nd+ call inside
            #     a chunk would still silently reuse the same process.
            #   - Reusing a process matters because numpy/torch allocators
            #     cache freed memory instead of returning it to the OS, so
            #     gc.collect() alone does not reset track_memory()'s RSS
            #     baseline between tasks sharing a process.
            #
            # Context and worker count both depend on which device this
            # specific algorithm/run will use:
            #   - "cpu" (baselines, and Proposed Method by default): fork().
            #     Cheap (copy-on-write). Safe here specifically because this
            #     parent process never calls a PyTorch op before this point
            #     (see the device-info section above) — each forked child
            #     is the one to trigger PyTorch's one-time thread-pool
            #     init, inside itself, on its own first torch call, which
            #     is the safe pattern (a torch thread pool created in the
            #     parent and then inherited via fork() is not — the child
            #     only clones the calling thread, not the parent's other
            #     OpenMP/MKL worker threads, and its first torch op on that
            #     half-cloned pool crashes or hangs).
            #   - "cuda" (Proposed Method with --device cuda): spawn().
            #     A CUDA context cannot survive fork() regardless of what
            #     the parent has or hasn't touched. spawn() starts a genuinely
            #     fresh interpreter per worker, which is the only start
            #     method PyTorch documents as safe for CUDA. Concurrency is
            #     capped at gpu_workers (default 2), not n_workers: unlike
            #     the CPU baselines, several processes here would all be
            #     opening independent CUDA contexts on the *same* physical
            #     GPU, and contend for VRAM and the driver's context-switch
            #     lock rather than getting embarrassingly-parallel speedup.
            if algo == PROPOSED_NAME and device == "cuda":
                ctx = mp.get_context("spawn")
                workers_this = max(1, min(n_workers, gpu_workers))
            else:
                ctx = mp.get_context("fork")
                workers_this = n_workers

            if workers_this > 1:
                with ctx.Pool(processes=workers_this, maxtasksperchild=1) as pool:
                    results = pool.starmap(_run_one, tasks, chunksize=1)
            else:
                results = [_run_one(*t) for t in tasks]

            elapsed_wall = time.perf_counter() - t0_algo
            n_ok = sum(r.get("success", 0) for r in results)
            avg_t = sum(r.get("t_total_s", 0) for r in results) / len(results)
            print(f"done  ({elapsed_wall:.1f}s wall | {avg_t:.2f}s avg/run | {n_ok}/{n_runs} success)")

            if n_ok == 0:
                # Every run for this algorithm/environment combo failed.
                # Surface the first exception immediately rather than making
                # the user go digging through results_raw.csv's "error"
                # column to find out why -- a silent 0/N is the least
                # actionable thing this script can print.
                first_error = next((r["error"] for r in results if r.get("error")), None)
                if first_error:
                    print(f"    [!] All {n_runs} runs failed. First traceback:\n"
                          + "\n".join(f"        {line}" for line in first_error.strip().splitlines()))

            nested[env.name][algo] = []
            for run_idx, rec in enumerate(results):
                rec["run_idx"] = run_idx
                nested[env.name][algo].append(rec)
                all_raw.append(rec)
                if not np.isnan(rec.get("grid_resolution_m", float("nan"))):
                    grid_res[env.name][algo] = rec["grid_resolution_m"]
                if verbose:
                    status = "OK" if rec["success"] else "FAIL"
                    pl = rec.get("path_length_m", float("nan"))
                    print(f"    run {run_idx+1:2d}/{n_runs}  {status}  "
                          f"L={pl:.2f}m  t={rec.get('t_total_s', float('nan')):.3f}s  "
                          f"mem={rec.get('memory_mb', float('nan')):.1f}MB")

    # ── Summaries ────────────────────────────────────────────────────────────
    all_summaries: Dict[str, Dict[str, Dict]] = {}
    for env_name, algo_dict in nested.items():
        all_summaries[env_name] = {a: summarise_runs(r) for a, r in algo_dict.items()}

    raw_df = pd.DataFrame(all_raw)
    raw_df.to_csv(out_path / "results_raw.csv", index=False)

    summ_df = build_summary_table(all_summaries)
    summ_df.to_csv(out_path / "results_summary.csv", index=False)
    print(f"\n[Summary table]\n{summ_df.to_string()}\n")

    time_df = build_timing_table(all_summaries)  # now includes memory_mb
    time_df.to_csv(out_path / "results_timing_and_memory.csv", index=False)
    print(f"[Timing & memory table]\n{time_df.to_string()}\n")

    # ── Wilcoxon tests + LaTeX tables, per environment ────────────────────────
    tex_dir = out_path / "latex_tables"
    tex_dir.mkdir(exist_ok=True)

    for env in envs:
        if PROPOSED_NAME not in nested[env.name]:
            continue
        proposed_runs = nested[env.name][PROPOSED_NAME]
        baselines = {k: v for k, v in nested[env.name].items() if k != PROPOSED_NAME}

        wilcoxon_by_metric = {}
        for metric in ["path_length_m", "smoothness_pct", "max_turn_deg",
                        "efficiency_pct", "t_total_s", "memory_mb"]:
            wx_df = wilcoxon_tests(proposed_runs, baselines, metric=metric)
            wilcoxon_by_metric[metric] = wx_df
            fname = f"wilcoxon_{env.name}_{metric}.csv"
            wx_df.to_csv(out_path / fname, index=False)
            print(f"[Wilcoxon {env.name} / {metric}]\n{wx_df.to_string()}\n")

        tex = generate_latex_table(
            env_name=env.name,
            env_description=env.description,
            summaries=all_summaries[env.name],
            categories=CATEGORIES,
            grid_resolutions=grid_res[env.name],
            proposed_key=PROPOSED_NAME,
            n_runs=n_runs,
            wilcoxon_by_metric=wilcoxon_by_metric,
        )
        tex_file = tex_dir / f"table_{env.name}.tex"
        tex_file.write_text(tex)
        print(f"[LaTeX table saved -> {tex_file}]")

    return {"raw": all_raw, "summaries": all_summaries}


# ─────────────────────────────────────────────────────────────────────────────
# Hyperparameter export
# ─────────────────────────────────────────────────────────────────────────────
def _save_hyperparams(hp: HyperParams, out_path: Path):
    hp_dict = hp.to_dict()
    hp_dict["safety_margin_m_ACTUAL_SHARED_CONSTANT"] = SAFETY_MARGIN
    hp_dict["min_clearance_hard_m_ACTUAL_SHARED_CONSTANT"] = MIN_CLEARANCE_HARD
    hp_dict["check_res_m_ACTUAL_SHARED_CONSTANT"] = CHECK_RES

    with open(out_path / "hyperparams.json", "w") as f:
        json.dump(hp_dict, f, indent=2, default=str)

    pd.DataFrame([{"parameter": k, "value": v} for k, v in hp_dict.items()]) \
        .to_csv(out_path / "hyperparams.csv", index=False)
    print(f"[Hyperparameters saved -> {out_path / 'hyperparams.json'}]")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Proposed Method benchmark runner")
    parser.add_argument("--runs", type=int, default=30,
                        help="Independent runs per algorithm/env (>=10, recommend 30)")
    parser.add_argument("--envs", type=str, default="1,2,3",
                        help="Comma-separated env IDs, e.g. 1,2,3 or 1,2,3,4")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=str, default="results")
    parser.add_argument("--algos", type=str, default="",
                        help="Comma-separated algorithm names (default: all)")
    parser.add_argument("--workers", type=int, default=None,
                        help="Parallel worker processes (default: CPU count). "
                             "Set to 1 to disable parallelism (useful for debugging).")
    parser.add_argument("--quiet", action="store_true",
                        help="Suppress per-run verbose output (only show per-algo summary)")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda", "auto"],
                        help="Device for Proposed Method's DQN. 'cpu' (default): recommended, "
                             "see the module docstring for why this beats GPU for this workload. "
                             "'cuda': use the GPU (fails fast with a clear error if "
                             "torch.cuda.is_available() is False). 'auto': cuda if available, "
                             "else cpu. Baselines never use a GPU regardless of this flag.")
    parser.add_argument("--gpu-workers", type=int, default=2,
                        help="Max concurrent worker processes for Proposed Method when "
                             "--device cuda (ignored for --device cpu/auto-resolved-cpu, and "
                             "does not affect --workers for the baselines). Keep small: each "
                             "worker opens its own CUDA context on the same physical GPU, so "
                             "this is contention, not free parallelism. Default: 2.")
    args = parser.parse_args()

    env_ids = [int(x) for x in args.envs.split(",")]
    algo_list = [x.strip() for x in args.algos.split(",") if x.strip()] or None

    run_benchmark(n_runs=args.runs, env_ids=env_ids, base_seed=args.seed,
                  out_dir=args.out, algo_names=algo_list,
                  n_workers=args.workers, verbose=not args.quiet,
                  device=args.device, gpu_workers=args.gpu_workers)
