"""
ablation_runner.py — Component ablation study for "Proposed Method"
=====================================================================
This is the code artifact backing the paper's ablation table (Table 5:
the per-component contribution analysis described in Section 6.1). It
answers a different question than benchmark_runner.py: not "how does
Proposed Method compare to other planners" but "which piece of Proposed
Method is actually doing the work".

Every variant below is Proposed Method itself, run with one design
choice switched off or perturbed relative to the defaults in
`HyperParams()`. Nothing here touches the baselines, the environments,
the collision/clearance model, or the hard MIN_CLEARANCE_HARD floor —
only the ablated planner's own hyperparameters, exactly as the
reproducibility table (hyperparams.json) already exposes them. This
means every ablation here is a legitimate, checkable configuration of
the shipped code, not a separate reimplementation that could quietly
drift from what "Proposed Method" actually is.

Variants
--------
Full (Proposed Method)
    Control condition: default `HyperParams()`, unmodified.

No DQN (tie-break disabled)
    `cost_tie_thresh=0.0`, `sigma_max=0.0`. No candidate parent is ever
    close enough to the geometric optimum to be "tied" (threshold is
    zero), and even if one were, the bias magnitude is zero. Parent
    selection is therefore pure geometric RRT*; rewiring already was
    (see Proposed_method.py module docstring). The DQN network is still
    constructed and trained (so timing/memory reflect the same code
    path a real run takes) but has zero effect on the tree that is
    returned. This isolates whatever the tie-break is contributing, if
    anything, to path quality — directly checkable against the
    bounded-regret argument in Proposed_method.py: if that argument is
    right, this variant should look statistically indistinguishable
    from Full on path_length_m specifically, since the DQN is only ever
    allowed to act on ties in the first place.

No clearance reward (w_clearance=0)
    Reward's clearance-improvement term zeroed. Isolates whether the
    tie-break's clearance-seeking term does anything for the metric it
    exists for: min_clear_m / mean_clear_m.

No goal-approach reward (w_goal_approach=0)
    Reward's goal-approach term zeroed. Isolates whether that term
    measurably speeds convergence / shortens paths versus just the
    cost-reduction + clearance terms.

Wide tie window (cost_tie_thresh=0.50)
    5x the default 0.10 m window: more candidates become eligible for
    the DQN tie-break on every insertion. A sensitivity check on the
    bounded-regret argument, which is only as tight as this constant —
    if path_length_m visibly degrades here relative to Full, that is
    evidence for keeping the window narrow.

No B-spline smoothing (smooth_bspline=False)
    Post-processing keeps greedy shortcutting + Laplacian relaxation,
    drops the cubic B-spline fit. Isolates the B-spline's specific
    contribution to smoothness_pct / max_turn_deg over-and-above
    shortcutting alone.

No smoothing at all (raw tree path)
    `smooth_shortcuts=False, smooth_bspline=False, smooth_laplacian=False`.
    The exact incumbent path extracted from the tree, unmodified. This
    is the "smoothing contributes nothing" null model — the full
    contribution of Section 4.3's post-processing chain, isolated from
    everything else Proposed Method does.

Larger network
    `hidden_sizes=(128, 256, 128)` instead of the default `(64, 64)`.
    Checks whether the default 2-layer, 64-unit network is under-capacity
    for this 9-D-in/8-way-out tie-breaking problem — if path quality is
    statistically indistinguishable from Full here, the smaller default
    is well justified.

Usage
-----
    python -m benchmark.ablation_runner --runs 30 --envs 1 --seed 0 \\
        --out results/ablation/

    # Smoke test:
    python -m benchmark.ablation_runner --runs 3 --envs 1 --workers 1 \\
        --out results_ablation_test/ --max-iterations 300

Outputs in `--out` (same shapes as benchmark_runner.py, so any
downstream tooling built for that pipeline works unmodified):
    ablation_raw.csv           — one row per (variant, run)
    ablation_summary.csv       — mean ± std per metric, per variant
    ablation_timing.csv        — wall-clock + memory, per variant
    wilcoxon_<env>_<metric>.csv — each variant vs. Full, Bonferroni-corrected
    ablation_table_<env>.tex   — ready-to-paste manuscript table
    ablation_report.md         — auto-generated narrative summary of what
                                  the numbers actually show (no numbers in
                                  this file are hand-entered; it is written
                                  from the same DataFrames as the CSVs)
"""

import os

for _env_var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                  "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_env_var, "1")

import sys
import time
import argparse
import multiprocessing as mp
from pathlib import Path
from typing import Dict, List, Optional
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pandas as pd
import torch
torch.set_num_threads(1)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from uav_planners.environments import ALL_ENVIRONMENTS, Environment
from uav_planners.Proposed_method import ProposedMethod, HyperParams

from benchmark.statistics import (
    summarise_runs, wilcoxon_tests, build_summary_table, build_timing_table,
)
from benchmark.benchmark_runner import _run_one, _stable_algo_offset, PROPOSED_NAME

CONTROL_NAME = "Full (Proposed Method)"


# ─────────────────────────────────────────────────────────────────────────────
# Ablation registry: variant name -> HyperParams overrides
# ─────────────────────────────────────────────────────────────────────────────
def _variants(base_hp: HyperParams) -> Dict[str, HyperParams]:
    """
    Build every ablation variant from a single base HyperParams instance,
    so a caller who wants to ablate on top of a *non-default* base config
    (e.g. --max-iterations override for a smoke test) gets every variant
    consistently derived from it, rather than each variant separately
    hard-coding max_iterations etc.
    """
    return {
        CONTROL_NAME: replace(base_hp),

        "No DQN (tie-break disabled)": replace(
            base_hp, cost_tie_thresh=0.0, sigma_max=0.0),

        "No clearance reward": replace(
            base_hp, w_clearance=0.0),

        "No goal-approach reward": replace(
            base_hp, w_goal_approach=0.0),

        "Wide tie window (0.50m)": replace(
            base_hp, cost_tie_thresh=0.50),

        "No B-spline smoothing": replace(
            base_hp, smooth_bspline=False),

        "No smoothing (raw tree path)": replace(
            base_hp, smooth_shortcuts=False, smooth_bspline=False,
            smooth_laplacian=False),

        "Larger network (128,256,128)": replace(
            base_hp, hidden_sizes=(128, 256, 128)),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Run one (variant, environment, seed)
# ─────────────────────────────────────────────────────────────────────────────
def _run_variant(variant_name: str, env: Environment, hp: HyperParams,
                  seed: int, device: str) -> Dict:
    """
    Thin wrapper around benchmark_runner._run_one: every ablation variant
    *is* Proposed Method (same ALGORITHM_REGISTRY entry, same code path),
    just constructed with different hyperparameters, so this reuses the
    exact same run/metrics/clearance-floor/error-handling logic the main
    benchmark uses instead of a second, potentially-drifting copy of it.
    Only the recorded `algorithm` label is overwritten afterwards, to the
    variant name, so downstream tables read naturally.
    """
    rec = _run_one(PROPOSED_NAME, env, hp, seed, device=device)
    rec["algorithm"] = variant_name
    return rec


# ─────────────────────────────────────────────────────────────────────────────
# Main ablation loop
# ─────────────────────────────────────────────────────────────────────────────
def run_ablation(
    n_runs:      int = 30,
    env_ids:     Optional[List[int]] = None,
    base_seed:   int = 0,
    out_dir:     str = "results/ablation",
    base_hp:     Optional[HyperParams] = None,
    variant_names: Optional[List[str]] = None,
    n_workers:   Optional[int] = None,
    device:      str = "cpu",
    gpu_workers: Optional[int] = None,
    verbose:     bool = True,
) -> Dict:
    if n_runs < 10:
        print(f"[Warning] --runs {n_runs} < 10: fine for a smoke test of this script, "
              f"but not enough for the Wilcoxon-vs-Full comparisons below to be "
              f"anything other than a directional hint. Use >=30 for the manuscript.")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    base_hp = base_hp or HyperParams()
    envs = ALL_ENVIRONMENTS if env_ids is None else [ALL_ENVIRONMENTS[i - 1] for i in env_ids]
    variants = _variants(base_hp)
    if variant_names:
        missing = [v for v in variant_names if v not in variants]
        if missing:
            raise ValueError(f"Unknown variant(s): {missing}. "
                              f"Available: {list(variants.keys())}")
        variants = {k: variants[k] for k in variant_names}
    if CONTROL_NAME not in variants:
        raise ValueError(f"'{CONTROL_NAME}' must always be included — every "
                          f"comparison below is stated relative to it.")

    # ── Device resolution (mirrors benchmark_runner.py's run_benchmark) ────
    # Every variant here IS "Proposed Method" (just with different
    # HyperParams), so unlike run_benchmark there is no per-algorithm
    # branching needed -- the whole run uses one resolved device.
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device not in ("cpu", "cuda"):
        raise ValueError(f"--device must be 'cpu', 'cuda', or 'auto', got {device!r}")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "device='cuda' was requested but torch.cuda.is_available() is False on "
            "this machine (no GPU, no driver, or a CPU-only torch build). Install a "
            "CUDA build of torch (see requirements.txt) or run with --device cpu / "
            "--device auto. Failing fast here rather than silently falling back to "
            "CPU, so a misconfigured GPU run doesn't get misread as a real one."
        )
    gpu_workers = gpu_workers or 2  # kept small: several worker processes each
                                     # opening their own CUDA context on the same
                                     # physical GPU contend for VRAM and the
                                     # driver's context-switch lock rather than
                                     # parallelising for free the way independent
                                     # CPU processes do.

    n_workers = n_workers or min(mp.cpu_count(), n_runs)
    if device == "cuda":
        workers_this = max(1, min(n_workers, gpu_workers))
        print(f"[Device] Proposed Method (all ablation variants) will use: "
              f"CUDA ({torch.cuda.get_device_name(0)})  |  "
              f"max {workers_this} concurrent GPU worker(s) (--gpu-workers)")
        ctx = mp.get_context("spawn")  # a CUDA context cannot survive fork();
                                        # spawn() starts a genuinely fresh
                                        # interpreter per worker, the only start
                                        # method PyTorch documents as CUDA-safe.
    else:
        workers_this = n_workers
        print("[Device] Proposed Method (all ablation variants) will use: CPU")
        ctx = mp.get_context("fork")
        # NOTE: no parent-process PyTorch warmup here (see benchmark_runner.py's
        # device-info section for why): a torch CPU thread pool created in
        # this parent process would not survive fork() safely, since a
        # forked child only clones the calling thread, not the parent's
        # other OpenMP/MKL worker threads -- the child's first torch op on
        # that half-cloned pool crashes or hangs. Each forked worker instead
        # initializes its own torch state independently, on its own first
        # torch call, which is the safe pattern.

    print(f"[Ablation] {len(variants)} variant(s) x {len(envs)} env(s) x {n_runs} run(s), "
          f"{workers_this} worker(s), device={device}")

    all_raw: List[Dict] = []
    nested: Dict[str, Dict[str, List[Dict]]] = {}

    for env in envs:
        nested[env.name] = {}
        for variant_name, hp in variants.items():
            tasks = [
                (variant_name, env, deepcopy(hp),
                 abs(base_seed + run_idx * 1000 + _stable_algo_offset(variant_name)) % (2**31),
                 device)
                for run_idx in range(n_runs)
            ]

            t0 = time.perf_counter()
            print(f"  [{env.name}] {variant_name:<32} ...", end=" ", flush=True)

            if workers_this > 1:
                with ctx.Pool(processes=workers_this, maxtasksperchild=1) as pool:
                    results = pool.starmap(_run_variant, tasks, chunksize=1)
            else:
                results = [_run_variant(*t) for t in tasks]

            elapsed = time.perf_counter() - t0
            n_ok = sum(r.get("success", 0) for r in results)
            avg_t = sum(r.get("t_total_s", 0) for r in results) / len(results)
            print(f"done  ({elapsed:.1f}s wall | {avg_t:.2f}s avg/run | {n_ok}/{n_runs} success)")

            nested[env.name][variant_name] = []
            for run_idx, rec in enumerate(results):
                rec["run_idx"] = run_idx
                nested[env.name][variant_name].append(rec)
                all_raw.append(rec)
                if verbose:
                    status = "OK" if rec["success"] else "FAIL"
                    pl = rec.get("path_length_m", float("nan"))
                    print(f"      run {run_idx+1:2d}/{n_runs}  {status}  "
                          f"L={pl:.2f}m  t={rec.get('t_total_s', float('nan')):.3f}s")

    # ── Summaries ────────────────────────────────────────────────────────
    all_summaries: Dict[str, Dict[str, Dict]] = {}
    for env_name, variant_dict in nested.items():
        all_summaries[env_name] = {v: summarise_runs(r) for v, r in variant_dict.items()}

    raw_df = pd.DataFrame(all_raw)
    raw_df.to_csv(out_path / "ablation_raw.csv", index=False)

    summ_df = build_summary_table(all_summaries)
    summ_df.to_csv(out_path / "ablation_summary.csv", index=False)
    print(f"\n[Ablation summary]\n{summ_df.to_string()}\n")

    time_df = build_timing_table(all_summaries)
    time_df.to_csv(out_path / "ablation_timing.csv", index=False)

    # ── Wilcoxon: every variant vs. Full ────────────────────────────────
    metrics_to_test = ["path_length_m", "smoothness_pct", "max_turn_deg",
                        "min_clear_m", "mean_clear_m", "t_total_s"]
    wilcoxon_all: Dict[str, Dict[str, pd.DataFrame]] = {}
    for env in envs:
        if CONTROL_NAME not in nested[env.name]:
            continue
        control_runs = nested[env.name][CONTROL_NAME]
        others = {k: v for k, v in nested[env.name].items() if k != CONTROL_NAME}
        wilcoxon_all[env.name] = {}
        for metric in metrics_to_test:
            wx_df = wilcoxon_tests(control_runs, others, metric=metric)
            wilcoxon_all[env.name][metric] = wx_df
            fname = f"wilcoxon_{env.name}_{metric}.csv"
            wx_df.to_csv(out_path / fname, index=False)

    # ── LaTeX table + narrative report ──────────────────────────────────
    for env in envs:
        tex = _generate_ablation_latex(env, all_summaries.get(env.name, {}),
                                        wilcoxon_all.get(env.name, {}), n_runs)
        (out_path / f"ablation_table_{env.name}.tex").write_text(tex)

    report = _generate_report(envs, all_summaries, wilcoxon_all, n_runs, variants)
    (out_path / "ablation_report.md").write_text(report)
    print(f"[Ablation report -> {out_path / 'ablation_report.md'}]")

    return {"raw": all_raw, "summaries": all_summaries, "wilcoxon": wilcoxon_all}


# ─────────────────────────────────────────────────────────────────────────────
# LaTeX table
# ─────────────────────────────────────────────────────────────────────────────
def _generate_ablation_latex(env: Environment, summaries: Dict[str, Dict],
                              wilcoxon_by_metric: Dict[str, "pd.DataFrame"],
                              n_runs: int) -> str:
    lines = []
    lines.append(r"% Auto-generated by benchmark/ablation_runner.py — do not hand-edit.")
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(rf"\caption{{Component ablation of Proposed Method on {env.name} "
                 rf"({env.description}), $n={n_runs}$ runs/variant.}}")
    lines.append(rf"\label{{tab:ablation_{env.name}}}")
    lines.append(r"\begin{tabular}{lccccc}")
    lines.append(r"\toprule")
    lines.append(r"Variant & Path Len. (m) & Smoothness (\%) & Max Turn (\degree) "
                 r"& Min Clear. (m) & Time (s) \\")
    lines.append(r"\midrule")

    def fmt(v, s, sig):
        if v != v:  # NaN
            return "N/A"
        star = "$^{*}$" if sig else ""
        return f"{v:.2f}$\\pm${s:.2f}{star}"

    for variant, summ in summaries.items():
        # NOTE: bolding must be applied per-cell, not by wrapping the whole
        # row (including its `&` separators) in one \textbf{...}. A single
        # \textbf{a & b & c} group still has its `&` tokens read as active
        # alignment-tab characters by the surrounding tabular environment
        # (braces group macro arguments, they do not change catcodes), which
        # throws "Misplaced alignment tab character &" — a real bug in an
        # earlier draft of this function, caught by actually compiling the
        # smoke-test output rather than only eyeballing the generated string.
        is_control = (variant == CONTROL_NAME)
        cell = (lambda s: rf"\textbf{{{s}}}") if is_control else (lambda s: s)
        row = [cell(variant.replace("&", r"\&"))]
        for col in ["path_length_m", "smoothness_pct", "max_turn_deg", "min_clear_m", "t_total_s"]:
            m, s = summ.get(f"{col}_mean", float("nan")), summ.get(f"{col}_std", float("nan"))
            sig = False
            if not is_control and col in wilcoxon_by_metric:
                wx = wilcoxon_by_metric[col]
                match = wx[wx["baseline"] == variant]
                if len(match) and bool(match.iloc[0]["significant"]):
                    sig = True
            row.append(cell(fmt(m, s, sig)))
        lines.append(f"{' & '.join(row)} \\\\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(rf"\\[2pt] \footnotesize $^{{*}}$ Bonferroni-corrected Wilcoxon "
                 rf"signed-rank $p<0.05$ vs.\ {CONTROL_NAME}.")
    lines.append(r"\end{table}")
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# Narrative report (auto-generated from the same data as the tables/CSVs)
# ─────────────────────────────────────────────────────────────────────────────
def _generate_report(envs, all_summaries, wilcoxon_all, n_runs, variants) -> str:
    lines = ["# Ablation study — Proposed Method", "",
             f"Auto-generated by `benchmark/ablation_runner.py`. "
             f"n_runs={n_runs} per variant per environment. "
             f"Every number below is read directly out of `ablation_summary.csv` "
             f"/ the per-metric `wilcoxon_*.csv` files this same run produced — "
             f"nothing here is hand-entered.", ""]

    for env in envs:
        summ = all_summaries.get(env.name, {})
        if CONTROL_NAME not in summ:
            continue
        lines.append(f"## {env.name}")
        lines.append("")
        control = summ[CONTROL_NAME]
        lines.append(f"Control (`{CONTROL_NAME}`): "
                      f"path_length={control.get('path_length_m_mean', float('nan')):.2f}m, "
                      f"smoothness={control.get('smoothness_pct_mean', float('nan')):.2f}%, "
                      f"max_turn={control.get('max_turn_deg_mean', float('nan')):.2f} deg, "
                      f"min_clear={control.get('min_clear_m_mean', float('nan')):.2f}m, "
                      f"success_rate={control.get('success_rate', float('nan')):.2f}.")
        lines.append("")

        for variant in variants:
            if variant == CONTROL_NAME or variant not in summ:
                continue
            v_summ = summ[variant]
            deltas = []
            for col, label in [("path_length_m", "path length"),
                                ("smoothness_pct", "smoothness"),
                                ("max_turn_deg", "max turn"),
                                ("min_clear_m", "min clearance")]:
                cv, vv = control.get(f"{col}_mean", float("nan")), v_summ.get(f"{col}_mean", float("nan"))
                if cv == cv and vv == vv:
                    sign = "worse" if (vv > cv and col in ("path_length_m", "max_turn_deg")) or \
                                       (vv < cv and col in ("smoothness_pct", "min_clear_m")) else "better/same"
                    sig_note = ""
                    wx = wilcoxon_all.get(env.name, {}).get(col)
                    if wx is not None:
                        match = wx[wx["baseline"] == variant]
                        if len(match):
                            p = match.iloc[0]["p_corrected"]
                            if p != p:  # NaN -> too few matched pairs for a test
                                sig_note = " (Wilcoxon: insufficient pairs, n<5)"
                            else:
                                sig = bool(match.iloc[0]["significant"])
                                sig_note = f", p_corrected={p:.3f}{' (significant)' if sig else ''}"
                    deltas.append(f"{label} {vv:.2f} vs {cv:.2f} ({sign}{sig_note})")
            lines.append(f"- **{variant}**: " + "; ".join(deltas) +
                         f". success_rate={v_summ.get('success_rate', float('nan')):.2f}.")
        lines.append("")

    lines.append("## How to read this")
    lines.append("")
    lines.append("- Rows marked `significant` in the Wilcoxon columns survived Bonferroni "
                 "correction across all non-control variants tested in that environment — "
                 "treat unmarked directional differences as suggestive, not proven, "
                 "especially at n_runs < 30.")
    lines.append("- `No DQN (tie-break disabled)` isolates the DQN's net effect: if its "
                 "path_length_m is statistically indistinguishable from Full, that is direct "
                 "evidence for the bounded-regret argument in `Proposed_method.py` (the DQN "
                 "is only ever allowed to act on already-near-optimal ties).")
    lines.append("- `No smoothing (raw tree path)` isolates the *entire* Section 4.3 "
                 "post-processing chain's contribution to smoothness_pct / max_turn_deg, "
                 "separate from anything the DQN does.")
    lines.append("- This is a real run, not a projection — see `ablation_raw.csv` for "
                 "every individual (variant, environment, seed) result that produced it.")
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Proposed Method component ablation")
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--envs", type=str, default="1")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=str, default="results/ablation")
    parser.add_argument("--variants", type=str, default="",
                        help="Comma-separated variant names (default: all). "
                             f"'{CONTROL_NAME}' is always included automatically.")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda", "auto"],
                        help="Device for every ablation variant's DQN. 'cpu' (default), "
                             "'cuda' (fails fast if unavailable), or 'auto'.")
    parser.add_argument("--gpu-workers", type=int, default=2,
                        help="Max concurrent worker processes when --device cuda "
                             "(ignored for cpu). Keep small: see the module "
                             "docstring for why. Default: 2.")
    parser.add_argument("--max-iterations", type=int, default=None,
                        help="Override HyperParams.max_iterations for every variant "
                             "(useful for a fast smoke test; omit for real numbers).")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    env_ids = [int(x) for x in args.envs.split(",")]
    variant_list = [x.strip() for x in args.variants.split(",") if x.strip()] or None
    if variant_list and CONTROL_NAME not in variant_list:
        variant_list.append(CONTROL_NAME)

    base_hp = HyperParams()
    if args.max_iterations is not None:
        base_hp = replace(base_hp, max_iterations=args.max_iterations)

    run_ablation(n_runs=args.runs, env_ids=env_ids, base_seed=args.seed,
                 out_dir=args.out, base_hp=base_hp, variant_names=variant_list,
                 n_workers=args.workers, device=args.device,
                 gpu_workers=args.gpu_workers, verbose=not args.quiet)
