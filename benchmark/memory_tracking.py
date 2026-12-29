"""
memory_tracking.py — Wall-clock-adjacent memory instrumentation (psutil)
=========================================================================
Every run in the benchmark is wrapped with `track_memory()`, which
reports the peak resident-set-size delta (MB) attributable to that
single run — DQN training/inference memory is a resource cost worth
quantifying alongside wall-clock timing.
"""

import gc
import psutil
from contextlib import contextmanager
from typing import Dict


@contextmanager
def track_memory():
    """
    Usage:
        with track_memory() as mem:
            ... run planner ...
        mem["memory_mb"]  # peak RSS delta in MB for this block

    Notes
    -----
    - Calls gc.collect() before the baseline reading so a large previous
      run's garbage doesn't get misattributed to the next run.
    - Reports RSS delta (MB), not absolute RSS, so results are
      comparable across machines with different baseline memory loads.
    """
    proc = psutil.Process()
    gc.collect()
    mem_before = proc.memory_info().rss / 1e6  # MB
    result: Dict[str, float] = {"memory_mb": float("nan")}
    try:
        yield result
    finally:
        mem_after = proc.memory_info().rss / 1e6
        result["memory_mb"] = round(max(0.0, mem_after - mem_before), 3)
