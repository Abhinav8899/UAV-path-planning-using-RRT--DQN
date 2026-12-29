"""
statistics.py — Rigorous statistical analysis of benchmark results
===================================================================

Provides:
  • 30 independent runs per algorithm per environment (configurable)
  • Reports mean ± std for every metric
  • 95% confidence intervals via t-distribution
  • Pairwise Wilcoxon signed-rank tests (proposed vs. each baseline)
  • Bonferroni correction for multiple comparisons
  • Success rate (fraction of runs that found a valid path)
  • Effect size (rank-biserial correlation r_rb)
"""

import math
import warnings
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from scipy import stats


# ─────────────────────────────────────────────────────────────────────────────
# Summary statistics for a single algorithm / environment combination
# ─────────────────────────────────────────────────────────────────────────────
METRIC_COLS = [
    "path_length_m",
    "efficiency_pct",
    "mean_clear_m",
    "min_clear_m",
    "smoothness_pct",
    "max_turn_deg",     # worst single turning angle on the fair resample
                         # — see benchmark/metrics.py module header.
                         # Complements smoothness_pct, which tends to
                         # saturate near 100% for most methods on these
                         # environments once fairly measured.
    "t_total_s",
    "t_training_dqn_s",
    "t_inference_dqn_s",
    "t_planning_s",
    "t_smoothing_s",
    "n_nodes",
    "memory_mb",
]


def summarise_runs(run_records: List[Dict]) -> Dict:
    """
    Given a list of per-run metric dicts (one per run), compute:
      n_runs, success_rate, and for each metric: mean, std, sem, ci95_lo, ci95_hi.

    NaN values (failed runs) are excluded from metric statistics but are
    counted in the failure rate.
    """
    n_runs       = len(run_records)
    n_success    = sum(r.get("success", 0) for r in run_records)
    success_rate = n_success / n_runs if n_runs > 0 else 0.0

    summary = {
        "n_runs":       n_runs,
        "n_success":    n_success,
        "success_rate": round(success_rate, 4),
    }

    for col in METRIC_COLS:
        vals = np.array(
            [r[col] for r in run_records if col in r and not math.isnan(r.get(col, math.nan))],
            dtype=float,
        )
        if len(vals) == 0:
            summary[f"{col}_mean"] = float("nan")
            summary[f"{col}_std"]  = float("nan")
            summary[f"{col}_sem"]  = float("nan")
            summary[f"{col}_ci95_lo"] = float("nan")
            summary[f"{col}_ci95_hi"] = float("nan")
            continue

        mean = float(np.mean(vals))
        std  = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        sem  = std / math.sqrt(len(vals)) if len(vals) > 1 else 0.0

        # 95% CI via t-distribution (two-tailed, df = n-1)
        if len(vals) > 1:
            t_crit = stats.t.ppf(0.975, df=len(vals) - 1)
        else:
            t_crit = 0.0
        ci_lo = mean - t_crit * sem
        ci_hi = mean + t_crit * sem

        summary[f"{col}_mean"]    = round(mean,  4)
        summary[f"{col}_std"]     = round(std,   4)
        summary[f"{col}_sem"]     = round(sem,   4)
        summary[f"{col}_ci95_lo"] = round(ci_lo, 4)
        summary[f"{col}_ci95_hi"] = round(ci_hi, 4)

    return summary


# ─────────────────────────────────────────────────────────────────────────────
# Pairwise Wilcoxon signed-rank tests (proposed vs. each baseline)
# ─────────────────────────────────────────────────────────────────────────────
def wilcoxon_tests(
    proposed_runs:  List[Dict],
    baseline_runs:  Dict[str, List[Dict]],
    metric:         str = "path_length_m",
    alpha:          float = 0.05,
) -> pd.DataFrame:
    """
    For each baseline algorithm, perform a two-sided Wilcoxon signed-rank
    test comparing the proposed method's per-run metric values against the
    baseline's, on matched pairs (same run index = same random seed).

    Applies Bonferroni correction for the number of baselines tested.

    Parameters
    ----------
    proposed_runs  : list of run dicts for the proposed method
    baseline_runs  : dict mapping algorithm name → list of run dicts
    metric         : which metric column to test
    alpha          : family-wise error rate (default 0.05)

    Returns
    -------
    DataFrame with columns:
      baseline, n_pairs, statistic, p_value, p_corrected,
      significant, effect_size_r, interpretation
    """
    n_comparisons = len(baseline_runs)
    alpha_adj     = alpha / max(n_comparisons, 1)   # Bonferroni

    rows = []
    for algo_name, bl_runs in baseline_runs.items():
        # Extract matched pairs, dropping rows where either is NaN
        pairs = []
        for p_run, b_run in zip(proposed_runs, bl_runs):
            pv = p_run.get(metric, float("nan"))
            bv = b_run.get(metric, float("nan"))
            if not math.isnan(pv) and not math.isnan(bv):
                pairs.append((pv, bv))

        n_pairs = len(pairs)
        if n_pairs < 5:
            rows.append({
                "baseline":       algo_name,
                "n_pairs":        n_pairs,
                "statistic":      float("nan"),
                "p_value":        float("nan"),
                "p_corrected":    float("nan"),
                "significant":    False,
                "effect_size_r":  float("nan"),
                "interpretation": "insufficient pairs",
            })
            continue

        x = np.array([p[0] for p in pairs])
        y = np.array([p[1] for p in pairs])

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = stats.wilcoxon(x, y, alternative="two-sided", zero_method="wilcox")

        stat   = float(res.statistic)
        p_val  = float(res.pvalue)
        p_corr = min(p_val * n_comparisons, 1.0)   # Bonferroni-corrected

        # Rank-biserial correlation (effect size, in [-1, +1])
        # r_rb = 1 - 2W / (n*(n+1)/2)  — positive means proposed < baseline
        n      = n_pairs
        r_rb   = 1.0 - 2.0 * stat / (n * (n + 1) / 2.0)

        interp = _interpret_effect(r_rb)
        rows.append({
            "baseline":       algo_name,
            "n_pairs":        n_pairs,
            "statistic":      round(stat,  3),
            "p_value":        round(p_val, 4),
            "p_corrected":    round(p_corr, 4),
            "significant":    p_corr < alpha,
            "effect_size_r":  round(r_rb, 3),
            "interpretation": interp,
        })

    df = pd.DataFrame(rows)
    df["alpha_bonferroni"] = round(alpha_adj, 5)
    return df


def _interpret_effect(r: float) -> str:
    """Cohen's conventions adapted to rank-biserial correlation."""
    a = abs(r)
    if a < 0.1:
        mag = "negligible"
    elif a < 0.3:
        mag = "small"
    elif a < 0.5:
        mag = "medium"
    else:
        mag = "large"
    direction = "proposed better" if r > 0 else "proposed worse"
    return f"{mag} ({direction})"


# ─────────────────────────────────────────────────────────────────────────────
# Build publication-ready summary tables
# ─────────────────────────────────────────────────────────────────────────────
def build_summary_table(
    all_summaries: Dict[str, Dict[str, Dict]],   # env_name → algo_name → summary
    metric_cols:   Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Produce a wide-format DataFrame suitable for publication (Table 5–7 style).

    Columns: environment, algorithm, then for each metric:
      mean ± std   (formatted as a string for the paper)

    Parameters
    ----------
    all_summaries : nested dict  [env_name][algo_name] → summarise_runs() output
    metric_cols   : subset of METRIC_COLS to include (default: all)
    """
    if metric_cols is None:
        metric_cols = [
            "path_length_m",
            "efficiency_pct",
            "mean_clear_m",
            "min_clear_m",
            "smoothness_pct",
            "max_turn_deg",
            "t_total_s",
            "n_nodes",
        ]

    rows = []
    for env_name, algo_dict in all_summaries.items():
        for algo_name, summ in algo_dict.items():
            row = {
                "environment": env_name,
                "algorithm":   algo_name,
                "n_runs":      summ.get("n_runs", 0),
                "success_rate":summ.get("success_rate", float("nan")),
            }
            for col in metric_cols:
                m  = summ.get(f"{col}_mean", float("nan"))
                sd = summ.get(f"{col}_std",  float("nan"))
                if math.isnan(m):
                    row[col] = "N/A"
                elif math.isnan(sd):
                    row[col] = f"{m:.2f}"
                else:
                    row[col] = f"{m:.2f} ± {sd:.2f}"
            rows.append(row)

    return pd.DataFrame(rows)


def build_timing_table(
    all_summaries: Dict[str, Dict[str, Dict]],
) -> pd.DataFrame:
    """
    Dedicated timing table with mean ± std wall-clock times.
    """
    timing_cols = [
        "t_total_s",
        "t_training_dqn_s",
        "t_inference_dqn_s",
        "t_planning_s",
        "t_smoothing_s",
        "memory_mb",
    ]
    rows = []
    for env_name, algo_dict in all_summaries.items():
        for algo_name, summ in algo_dict.items():
            row = {"environment": env_name, "algorithm": algo_name}
            for col in timing_cols:
                m  = summ.get(f"{col}_mean", float("nan"))
                sd = summ.get(f"{col}_std",  float("nan"))
                if math.isnan(m):
                    row[col] = "N/A"
                elif math.isnan(sd):
                    row[col] = f"{m:.3f}"
                else:
                    row[col] = f"{m:.3f} ± {sd:.3f}"
            rows.append(row)
    return pd.DataFrame(rows)
