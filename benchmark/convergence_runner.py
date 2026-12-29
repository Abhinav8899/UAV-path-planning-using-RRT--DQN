"""
convergence_runner.py — Convergence analysis (iteration vs. path efficiency)
================================================================================
This is the code artifact backing the paper's "Convergence Analysis"
subsection (Section 6.4) and Table 10. It generates real convergence
curves from the same planner code (RRT*, AGWO, Proposed Method, A*,
Improved-Dijkstra) used everywhere else in this repo.

Two families of planner, handled differently
-----------------------------------------------------------
**Anytime planners (Proposed Method, RRT*, Informed-RRT*, PF-RRT*,
HPO-RRT*, AGWO)** maintain an improving incumbent solution over the
course of the run — there genuinely is a "path efficiency at iteration
k" to plot, and each exposes an optional `checkpoint_cb` hook on
`plan_path()` that reports the incumbent's cost at fixed intervals. The
hook defaults to `None` and is never passed by benchmark_runner.py or
ablation_runner.py, so it adds zero behaviour change to results those
scripts produce.

**Graph planners (A*, Improved-Dijkstra)** are single-shot best-first
searches: they expand nodes until the goal is popped off the priority
queue and then return the one, final, only answer. There is no partial
incumbent to report mid-search, matching the paper's own framing of
these methods as single-shot planners (Section 6.4). This script
represents them accordingly: a flat 0% until the number of nodes
they've expanded reaches their solve point, then a single vertical jump
to their final efficiency, using their own `self.nodes` expansion count
as the x-axis position of that jump — the correct shape for a
single-shot search's convergence curve.

Why the x-axis is "% of planning budget", not raw iteration count
-------------------------------------------------------------------
RRT*/Proposed Method's unit of work is one tree-node insertion *attempt*.

AGWO's unit of work (as actually implemented in agwo.py) is one full
greedy candidate-path generation, up to ~400 waypoints each — a much
larger, more expensive unit. A*/Improved-Dijkstra's unit is one graph-
node expansion. Plotting these against a shared raw "iteration" axis
would silently compare different units of computation as if they were
the same thing. This script instead normalises every curve's x-axis to
**percent of that planner's own configured budget** (max_iterations for
RRT*/Proposed, 300 trials for AGWO, node cap for A*/Dijkstra) and says
so on the plot. Raw, un-normalised counts are still in the output CSV
for anyone who wants to look under this choice.

Usage
-----
    python -m benchmark.convergence_runner --runs 10 --envs 1,2,3 \\
        --out results/convergence/

    # Smoke test:
    python -m benchmark.convergence_runner --runs 2 --envs 1 \\
        --max-iterations 800 --out results_convergence_test/

Outputs in `--out`:
    convergence_<env>.png        — the figure
    convergence_<env>_raw.csv    — every individual checkpoint, every
                                    seed, every algorithm: the numbers
                                    the PNG was built from
    convergence_<env>_curve.csv  — the aggregated mean/CI curve per
                                    algorithm actually plotted
    convergence_report.md        — auto-generated, written directly from
                                    the same CSVs, summarising what the
                                    curves show per environment
"""

import os
for _env_var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                  "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_env_var, "1")

import sys
import time
import random
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import replace

import numpy as np
import pandas as pd
import torch
torch.set_num_threads(1)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from uav_planners.environments import ALL_ENVIRONMENTS, Environment
from uav_planners.Proposed_method import ProposedMethod, HyperParams
from uav_planners.baselines.rrtstar import RRTBasicPlanner
from uav_planners.baselines.agwo import GreyWPlanner
from uav_planners.baselines.astar import AStarBasicPlanner
from uav_planners.baselines.dijkstra import DijkstraPlanner
from uav_planners.baselines.informedrrt import InformedRRTStarPlanner
from uav_planners.baselines.pfrrt import PFRRTStarPlanner
from uav_planners.baselines.hporrt import HPORRTStarPlanner

from benchmark.benchmark_runner import _stable_algo_offset

ANYTIME_ALGOS = ["Proposed Method", "RRT*", "Informed-RRT*", "PF-RRT*", "HPO-RRT*", "AGWO"]
GRAPH_ALGOS   = ["A*", "Improved-Dijkstra"]
ALL_ALGOS     = ANYTIME_ALGOS + GRAPH_ALGOS

# A fixed, shared x-grid (as % of each planner's own budget) that every
# per-seed curve is resampled onto before averaging, so seeds with
# slightly different checkpoint counts still align.
PCT_GRID = np.linspace(0.0, 100.0, 51)  # 0%, 2%, 4%, ..., 100%


def _efficiency_from_cost(cost: float, d_straight: float) -> float:
    """Same formula as benchmark/metrics.py::path_efficiency (Eq. 14),
    applied to a mid-run incumbent cost instead of a final path length."""
    if cost is None or not np.isfinite(cost) or cost < 1e-9:
        return 0.0  # no incumbent yet -> 0% efficiency by convention
    return float(min(100.0, d_straight / cost * 100.0))


# ─────────────────────────────────────────────────────────────────────────────
# One run of one anytime planner -> a (pct_budget, efficiency) checkpoint series
# ─────────────────────────────────────────────────────────────────────────────
def _run_anytime(algo: str, env: Environment, seed: int, hp: HyperParams,
                  max_iterations_override: Optional[int] = None,
                  agwo_trials_override: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
    d_straight = float(np.linalg.norm(env.goal - env.start))
    checkpoints: List[Tuple[int, float]] = []

    def cb(step_idx: int, cost: float):
        checkpoints.append((step_idx, cost))

    if algo == "Proposed Method":
        hp_run = replace(hp, max_iterations=max_iterations_override or hp.max_iterations)
        planner = ProposedMethod(start=env.start, goal=env.goal, bounds=env.bounds,
                                  obstacles=env.obstacles, hp=hp_run, seed=seed, device="cpu")
        planner.plan_path(checkpoint_cb=cb, checkpoint_interval=max(1, hp_run.max_iterations // 100))
        budget = hp_run.max_iterations

    elif algo == "RRT*":
        random.seed(seed); np.random.seed(seed)
        planner = RRTBasicPlanner(start=env.start, goal=env.goal, bounds=env.bounds,
                                   obstacles=env.obstacles,
                                   max_iterations=max_iterations_override or 20000)
        planner.plan_path(checkpoint_cb=cb,
                           checkpoint_interval=max(1, planner.max_iterations // 100))
        budget = planner.max_iterations

    elif algo == "Informed-RRT*":
        random.seed(seed); np.random.seed(seed)
        planner = InformedRRTStarPlanner(start=env.start, goal=env.goal, bounds=env.bounds,
                                          obstacles=env.obstacles,
                                          max_iterations=max_iterations_override or 20000)
        planner.plan_path(checkpoint_cb=cb,
                           checkpoint_interval=max(1, planner.max_iterations // 100))
        budget = planner.max_iterations

    elif algo == "PF-RRT*":
        random.seed(seed); np.random.seed(seed)
        planner = PFRRTStarPlanner(start=env.start, goal=env.goal, bounds=env.bounds,
                                    obstacles=env.obstacles,
                                    max_iterations=max_iterations_override or 20000)
        planner.plan_path(checkpoint_cb=cb,
                           checkpoint_interval=max(1, planner.max_iterations // 100))
        budget = planner.max_iterations

    elif algo == "HPO-RRT*":
        random.seed(seed); np.random.seed(seed)
        planner = HPORRTStarPlanner(start=env.start, goal=env.goal, bounds=env.bounds,
                                     obstacles=env.obstacles,
                                     max_iterations=max_iterations_override or 20000)
        planner.plan_path(checkpoint_cb=cb,
                           checkpoint_interval=max(1, planner.max_iterations // 100))
        budget = planner.max_iterations

    elif algo == "AGWO":
        random.seed(seed); np.random.seed(seed)
        planner = GreyWPlanner(start=env.start, goal=env.goal, bounds=env.bounds,
                                obstacles=env.obstacles)
        n_trials = agwo_trials_override or 300
        planner.plan_path(checkpoint_cb=cb, checkpoint_interval=max(1, n_trials // 100))
        budget = n_trials

    else:
        raise ValueError(f"_run_anytime doesn't handle {algo!r}")

    pct = np.array([100.0 * c[0] / budget for c in checkpoints])
    eff = np.array([_efficiency_from_cost(c[1], d_straight) for c in checkpoints])
    # enforce monotonic non-decreasing efficiency for display purposes only
    # (the underlying incumbent cost is already monotonic non-increasing by
    # construction in all three planners -- "best cost so far" can only
    # improve -- this just guards float-noise, it never hides a real dip)
    eff = np.maximum.accumulate(eff)
    return pct, eff


# ─────────────────────────────────────────────────────────────────────────────
# One run of one graph planner -> a single (pct_budget_at_solve, efficiency) point
# ─────────────────────────────────────────────────────────────────────────────
def _run_graph(algo: str, env: Environment, seed: int) -> Dict:
    d_straight = float(np.linalg.norm(env.goal - env.start))
    random.seed(seed); np.random.seed(seed)
    t0 = time.perf_counter()
    if algo == "A*":
        planner = AStarBasicPlanner(start=env.start, goal=env.goal, bounds=env.bounds,
                                     obstacles=env.obstacles)
        budget = planner._node_cap
    elif algo == "Improved-Dijkstra":
        planner = DijkstraPlanner(start=env.start, goal=env.goal, bounds=env.bounds,
                                   obstacles=env.obstacles)
        budget = planner._node_cap
    else:
        raise ValueError(f"_run_graph doesn't handle {algo!r}")

    path, timing = planner.plan_path()
    n_expanded = len(planner.nodes)
    solved = path is not None
    eff = 0.0
    if solved:
        L = sum(float(np.linalg.norm(path[i] - path[i - 1])) for i in range(1, len(path)))
        eff = _efficiency_from_cost(L, d_straight)
    return {
        "solved": solved,
        "pct_budget_at_solve": 100.0 * n_expanded / budget,
        "efficiency": eff,
        "t_total_s": timing.get("t_total_s", time.perf_counter() - t0),
        "n_expanded": n_expanded,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Aggregate per-algorithm across seeds onto the shared PCT_GRID
# ─────────────────────────────────────────────────────────────────────────────
def _aggregate_anytime(runs: List[Tuple[np.ndarray, np.ndarray]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Step-interpolate each seed's (pct, eff) series onto PCT_GRID (a
    checkpoint's efficiency holds until the next checkpoint improves it --
    this is the correct interpolation for an incumbent-tracking series,
    NOT linear interpolation, which would fabricate gradual improvement
    between two checkpoints that were actually a step change), then return
    mean and a 95% normal-approximation CI at each grid point."""
    resampled = []
    for pct, eff in runs:
        if len(pct) == 0:
            continue
        y = np.array([eff[pct <= x][-1] if np.any(pct <= x) else 0.0 for x in PCT_GRID])
        resampled.append(y)
    if not resampled:
        return PCT_GRID, np.full_like(PCT_GRID, np.nan), np.full_like(PCT_GRID, np.nan)
    arr = np.vstack(resampled)
    mean = arr.mean(axis=0)
    sem = arr.std(axis=0, ddof=1) / max(1, np.sqrt(arr.shape[0])) if arr.shape[0] > 1 else np.zeros_like(mean)
    ci95 = 1.96 * sem
    return PCT_GRID, mean, ci95


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def run_convergence_analysis(
    n_runs: int = 10,
    env_ids: Optional[List[int]] = None,
    base_seed: int = 0,
    out_dir: str = "results/convergence",
    hp: Optional[HyperParams] = None,
    max_iterations_override: Optional[int] = None,
    agwo_trials_override: Optional[int] = None,
    verbose: bool = True,
) -> Dict:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    hp = hp or HyperParams()
    envs = ALL_ENVIRONMENTS if env_ids is None else [ALL_ENVIRONMENTS[i - 1] for i in env_ids]

    if n_runs < 10:
        print(f"[Warning] --runs {n_runs} < 10: fine for a smoke test, the per-seed "
              f"variability in the CI bands below won't be trustworthy for a formal "
              f"result at this n. Use >=10 (ideally >=20) for real figures.")

    report_lines = ["# Convergence analysis — auto-generated", "",
                     "Every curve below is a real run of the actual planner code in "
                     "this repo (not a projection). x-axis is percent of each "
                     "algorithm's own planning budget (see module docstring for why "
                     "raw iteration counts aren't directly comparable across "
                     "algorithms with different units of work).", ""]

    for env in envs:
        print(f"\n[Convergence] {env.name} ({env.description})")
        all_raw_rows = []
        curve_rows = []
        fig, ax = plt.subplots(figsize=(7, 4.5))

        env_summary = {}
        for algo in ANYTIME_ALGOS:
            runs = []
            t0 = time.perf_counter()
            for run_idx in range(n_runs):
                seed = abs(base_seed + run_idx * 1000 + _stable_algo_offset(algo)) % (2**31)
                pct, eff = _run_anytime(algo, env, seed, hp,
                                         max_iterations_override, agwo_trials_override)
                runs.append((pct, eff))
                for p, e in zip(pct, eff):
                    all_raw_rows.append({"environment": env.name, "algorithm": algo,
                                          "seed": seed, "pct_budget": p, "efficiency_pct": e})
            grid, mean, ci95 = _aggregate_anytime(runs)
            for p, m, c in zip(grid, mean, ci95):
                curve_rows.append({"environment": env.name, "algorithm": algo,
                                    "pct_budget": p, "efficiency_mean": m, "ci95": c})
            ax.plot(grid, mean, label=algo, linewidth=2)
            ax.fill_between(grid, mean - ci95, mean + ci95, alpha=0.15)
            elapsed = time.perf_counter() - t0
            final_eff = mean[-1] if len(mean) else float("nan")
            env_summary[algo] = {"final_efficiency": final_eff, "elapsed_s": elapsed,
                                  "eff_at_25pct": float(np.interp(25, grid, mean)),
                                  "eff_at_50pct": float(np.interp(50, grid, mean))}
            print(f"  {algo:<20} done ({elapsed:.1f}s, {n_runs} runs) "
                  f"final_eff={final_eff:.1f}%  eff@25%={env_summary[algo]['eff_at_25pct']:.1f}%")

        for algo in GRAPH_ALGOS:
            recs = []
            t0 = time.perf_counter()
            for run_idx in range(n_runs):
                seed = abs(base_seed + run_idx * 1000 + _stable_algo_offset(algo)) % (2**31)
                r = _run_graph(algo, env, seed)
                recs.append(r)
                all_raw_rows.append({"environment": env.name, "algorithm": algo, "seed": seed,
                                      "pct_budget": r["pct_budget_at_solve"],
                                      "efficiency_pct": r["efficiency"] if r["solved"] else 0.0})
            solved_recs = [r for r in recs if r["solved"]]
            solve_rate = len(solved_recs) / n_runs
            if solved_recs:
                mean_pct = float(np.mean([r["pct_budget_at_solve"] for r in solved_recs]))
                mean_eff = float(np.mean([r["efficiency"] for r in solved_recs]))
                # Step function: flat 0 up to mean_pct, then jump to mean_eff.
                xs = [0, mean_pct, mean_pct, 100]
                ys = [0, 0, mean_eff, mean_eff]
                ax.plot(xs, ys, linestyle="--", marker="|", markersize=10, label=algo)
                curve_rows.append({"environment": env.name, "algorithm": algo,
                                    "pct_budget": mean_pct, "efficiency_mean": mean_eff,
                                    "ci95": float(np.std([r["efficiency"] for r in solved_recs]))})
            else:
                mean_pct, mean_eff = float("nan"), float("nan")
            elapsed = time.perf_counter() - t0
            env_summary[algo] = {"final_efficiency": mean_eff, "elapsed_s": elapsed,
                                  "solve_rate": solve_rate, "pct_budget_at_solve": mean_pct}
            print(f"  {algo:<20} done ({elapsed:.1f}s, {n_runs} runs) "
                  f"solve_rate={solve_rate:.2f}  eff_if_solved={mean_eff:.1f}%  "
                  f"solved_at={mean_pct:.1f}% of node budget")

        ax.set_xlabel("Planning budget used (%)")
        ax.set_ylabel("Path efficiency (%)")
        ax.set_title(f"Convergence — {env.name}")
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 105)
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        png_path = out_path / f"convergence_{env.name}.png"
        fig.savefig(png_path, dpi=150)
        plt.close(fig)
        print(f"  -> {png_path}")

        pd.DataFrame(all_raw_rows).to_csv(out_path / f"convergence_{env.name}_raw.csv", index=False)
        pd.DataFrame(curve_rows).to_csv(out_path / f"convergence_{env.name}_curve.csv", index=False)

        report_lines.append(f"## {env.name}")
        report_lines.append("")
        for algo in ANYTIME_ALGOS:
            s = env_summary[algo]
            report_lines.append(f"- **{algo}**: reaches {s['eff_at_25pct']:.1f}% efficiency at "
                                 f"25% of budget, {s['eff_at_50pct']:.1f}% at 50%, "
                                 f"{s['final_efficiency']:.1f}% at 100% (n={n_runs}).")
        for algo in GRAPH_ALGOS:
            s = env_summary[algo]
            if s["solve_rate"] > 0:
                report_lines.append(f"- **{algo}**: single-shot search, solves in "
                                     f"{s['solve_rate']*100:.0f}% of runs, at "
                                     f"{s['pct_budget_at_solve']:.1f}% of its node budget when it "
                                     f"does, giving {s['final_efficiency']:.1f}% path efficiency "
                                     f"(no partial/anytime solution before that point — see module "
                                     f"docstring).")
            else:
                report_lines.append(f"- **{algo}**: did not find a feasible path in any of "
                                     f"{n_runs} runs on this environment within its node budget.")
        report_lines.append("")

    report_lines.append("## How to read this")
    report_lines.append("")
    report_lines.append("- The x-axis is `% of each algorithm's own planning budget`, not a "
                         "shared raw iteration count — RRT*/Proposed Method (tree-node "
                         "insertion attempts), AGWO (full candidate-path generations), and "
                         "A*/Improved-Dijkstra (graph-node expansions) are different units of "
                         "work; see the module docstring for why this matters.")
    report_lines.append("- `eff_at_25pct` / `eff_at_50pct` are the numbers to cite for an "
                         "'early convergence' claim, not just the final value — a method that "
                         "reaches the same final efficiency but gets there later is a real, "
                         "measured difference this captures that a bar chart of endpoints "
                         "would miss.")
    report_lines.append("- This is a real run — see `convergence_<env>_raw.csv` for every "
                         "individual checkpoint from every seed that produced the plotted "
                         "curve.")
    (out_path / "convergence_report.md").write_text("\n".join(report_lines))
    print(f"\n[Convergence report -> {out_path / 'convergence_report.md'}]")
    return {"out_dir": str(out_path)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convergence analysis (iteration vs path efficiency)")
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--envs", type=str, default="1,2,3")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=str, default="results/convergence")
    parser.add_argument("--max-iterations", type=int, default=None,
                        help="Override RRT*/Proposed Method max_iterations for every run "
                             "(useful for a fast smoke test; omit for real figures).")
    parser.add_argument("--agwo-trials", type=int, default=None,
                        help="Override AGWO's 300-trial budget (smoke test only).")
    args = parser.parse_args()

    env_ids = [int(x) for x in args.envs.split(",")]
    hp = HyperParams()
    run_convergence_analysis(n_runs=args.runs, env_ids=env_ids, base_seed=args.seed,
                              out_dir=args.out, hp=hp,
                              max_iterations_override=args.max_iterations,
                              agwo_trials_override=args.agwo_trials)
