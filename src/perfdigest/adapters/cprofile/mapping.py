"""cProfile / pstats fields -> standard CPU function timing terms.

``duration_us`` on each NormalizedUnit carries exclusive self time
(``tottime * 1e6``), matching exclusive hotspot ranking and making
``summarize_report``'s ``coverage_pct_of_total_duration`` mathematically
additive across the profile. Cumulative time (including callees) is exposed
alongside it as ``cumtime_us`` / ``cumtime_pct``.
"""

from __future__ import annotations

# standard term -> cProfile / pstats source field (for the `expand` hint)
STANDARD_TO_VENDOR: dict[str, str] = {
    "tottime_us": "inlinetime * 1e6 (self/exclusive time in microseconds)",
    "cumtime_us": "totaltime * 1e6 (cumulative/inclusive time in microseconds)",
    "tottime_pct": "inlinetime / total_tt * 100",
    "cumtime_pct": "totaltime / total_tt * 100",
    "calls": "callcount (nc; total calls including recursive calls)",
    "primitive_calls": "callcount - reccallcount (cc; non-recursive calls)",
    "recursive_calls": "reccallcount (nc - cc)",
    "percall_self_us": "tottime_us / calls",
    "percall_cum_us": "cumtime_us / primitive_calls",
    "callers_count": "len(callers) (binary .prof only; absent in pstats text exports)",
}

# What get_metrics(metrics=None) returns for a cProfile unit.
DEFAULT_CORE_SET: list[str] = [
    "tottime_us",
    "cumtime_us",
    "tottime_pct",
    "cumtime_pct",
    "calls",
    "primitive_calls",
    "recursive_calls",
    "percall_self_us",
    "percall_cum_us",
    "callers_count",
]
