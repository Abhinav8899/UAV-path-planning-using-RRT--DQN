"""
latex_tables.py — Publication-ready LaTeX table generation
=============================================================
Grid-based planners (A*, Improved-Dijkstra) are discretised to a fixed
resolution and are not directly comparable to continuous-space
sampling-based planners on raw path length. Rather than hide this in a
single flat table, every generated table:

  1. Groups algorithms into their category (CAT-A Graph-based,
     CAT-B Sampling-based, CAT-C Meta-heuristic) with a \\midrule
     between groups.
  2. Prints an explicit footnote naming the grid resolution used for
     each CAT-A planner in that environment, so a reader is never left
     wondering whether a small path-length difference is meaningful
     (it is quantisation, not a planning difference, whenever both
     numbers round to the same grid cell).
  3. Marks any baseline whose metric differs from the Proposed Method
     with statistical significance (Bonferroni-corrected Wilcoxon,
     p < 0.05) with a dagger, so readers don't have to eyeball
     mean±std and guess.
"""

import math
from typing import Dict, List, Optional

METRIC_LABELS: Dict[str, str] = {
    "path_length_m":  "Length (m)",
    "efficiency_pct": "Efficiency (\\%)",
    "mean_clear_m":   "Mean Clear. (m)",
    "min_clear_m":    "Min Clear. (m)",
    "smoothness_pct": "Smoothness (\\%)",
    "max_turn_deg":   "Max Turn (\\textdegree)",
    "t_total_s":      "Time (s)",
    "memory_mb":      "Memory (MB)",
    "success_rate":   "Success",
}


def _wilcoxon_lookup(wilcoxon_df) -> Dict[str, bool]:
    """baseline name -> True if significant (p_corrected < alpha) vs proposed."""
    if wilcoxon_df is None or len(wilcoxon_df) == 0:
        return {}
    return {
        row["baseline"]: bool(row["significant"])
        for _, row in wilcoxon_df.iterrows()
    }


def _fmt_cell(summary: Dict, metric: str, significant: bool) -> str:
    if metric == "success_rate":
        v = summary.get("success_rate", float("nan"))
        return "N/A" if (v is None or (isinstance(v, float) and math.isnan(v))) else f"{v * 100:.0f}\\%"
    mu = summary.get(f"{metric}_mean", float("nan"))
    sd = summary.get(f"{metric}_std", float("nan"))
    if mu is None or (isinstance(mu, float) and math.isnan(mu)):
        return "N/A"
    star = "$^{\\dagger}$" if significant else ""
    if sd is None or (isinstance(sd, float) and math.isnan(sd)):
        return f"{mu:.2f}{star}"
    return f"{mu:.2f}$\\pm${sd:.2f}{star}"


def generate_latex_table(
    env_name:          str,
    env_description:   str,
    summaries:         Dict[str, Dict],          # algo_name -> summarise_runs() output
    categories:        Dict[str, str],            # algo_name -> "CAT-A_Graph" | "CAT-B_Sampling" | "CAT-C_MetaHeuristic"
    grid_resolutions:  Dict[str, float],           # algo_name -> resolution (m), CAT-A only
    proposed_key:      str = "Proposed Method",
    n_runs:            int = 30,
    wilcoxon_by_metric: Optional[Dict[str, "pd.DataFrame"]] = None,  # metric -> wilcoxon_tests() df
    metrics:           Optional[List[str]] = None,
) -> str:
    """
    Build one LaTeX table for a single
    environment, separating CAT-A / CAT-B / CAT-C with \\midrule and
    annotating statistically significant differences vs the Proposed
    Method with a dagger.
    """
    if metrics is None:
        metrics = ["path_length_m", "efficiency_pct", "mean_clear_m",
                   "min_clear_m", "smoothness_pct", "max_turn_deg", "t_total_s",
                   "memory_mb", "success_rate"]

    wilcoxon_by_metric = wilcoxon_by_metric or {}
    sig_lookup = {m: _wilcoxon_lookup(df) for m, df in wilcoxon_by_metric.items()}

    cat_order = ["CAT-B_Sampling", "CAT-A_Graph", "CAT-C_MetaHeuristic"]
    cat_titles = {
        "CAT-B_Sampling":     "Continuous-space, sampling-based planners",
        "CAT-A_Graph":        "Graph-based planners (discretised; not directly "
                               "comparable to continuous-space path length)",
        "CAT-C_MetaHeuristic":"Meta-heuristic planners",
    }

    cols = " & ".join(["Algorithm"] + [METRIC_LABELS[m] for m in metrics])
    safe_label = env_name.lower().replace(" ", "_").replace("(", "").replace(")", "")

    lines = [
        f"% Auto-generated table for {env_name}",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Mean $\\pm$ std performance over $N=" + str(n_runs) +
        "$ independent runs, " + env_name + " (" + env_description + "). "
        "$^{\\dagger}$ indicates a statistically significant difference from "
        "the Proposed Method (Bonferroni-corrected Wilcoxon signed-rank test, "
        "$p<0.05$).}",
        "\\label{tab:" + safe_label + "}",
        "\\begin{tabular}{l" + "c" * len(metrics) + "}",
        "\\toprule",
        cols + " \\\\",
    ]

    for cat in cat_order:
        algos_in_cat = [a for a, c in categories.items() if c == cat and a in summaries]
        if not algos_in_cat:
            continue
        lines.append("\\midrule")
        lines.append("\\multicolumn{" + str(len(metrics) + 1) + "}{l}{\\textit{" +
                     cat_titles[cat] + "}} \\\\")
        lines.append("\\midrule")
        # Proposed method first if present in this category, then alphabetical
        ordered = sorted(algos_in_cat, key=lambda a: (a != proposed_key, a))
        for algo in ordered:
            summ = summaries[algo]
            row_vals = []
            for m in metrics:
                sig = sig_lookup.get(m, {}).get(algo, False) if algo != proposed_key else False
                row_vals.append(_fmt_cell(summ, m, sig))
            name = "\\textbf{" + algo + "}" if algo == proposed_key else algo
            lines.append(name + " & " + " & ".join(row_vals) + " \\\\")

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")

    # Explicit grid-resolution footnote
    grid_algos = [a for a, c in categories.items() if c == "CAT-A_Graph" and a in summaries]
    if grid_algos:
        notes = "; ".join(
            f"{a}: {grid_resolutions.get(a, float('nan')):.2f} m grid resolution"
            for a in grid_algos
        )
        lines.append("\\vspace{2pt}")
        lines.append(
            "\\footnotesize{Note: graph-based planners operate on a discretised "
            f"grid ({notes}); their path lengths are quantised to that "
            "resolution and are reported for completeness, not as a "
            "like-for-like comparison with continuous-space planners.}"
        )

    lines.append("\\end{table}")
    return "\n".join(lines)
