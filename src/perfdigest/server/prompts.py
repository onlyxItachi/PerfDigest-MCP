"""The usage convention (MCP prompt primitive) — behavioral, not sandboxed.

The value comes from a well-behaved agent following this convention; the OS does
not enforce it. The convention now states the **two operations explicitly** —
digesting is always available, capturing must be verified first — and composes
each registered backend's own one-liner so the agent learns the whole surface.
"""

from __future__ import annotations

from perfdigest.adapters import registry
from perfdigest.server.app import mcp

_HEADER = """\
You have perfdigest: token-efficient access to the development loop's report
artifacts across four feedback channels — performance profilers (NVIDIA, AMD
HIP, CPU perf, Python cProfile, Apple Metal, torch/Chrome traces), build tools (ptxas codegen,
clang -ftime-trace, cmake configure profiles, ninja logs, cargo diagnostics,
criterion benchmarks), CI run logs (GitHub Actions), and repo change state
(git numstat). It is a translator, not a judge — it returns clean numbers;
deciding "memory-bound?"/"build-bottlenecked?"/"release-ready?" is YOUR job.

perfdigest has TWO operations — keep them separate:

A) DIGEST (read a report) — ALWAYS available on every machine, regardless of local
   hardware. A report captured anywhere (a CI/remote GPU runner, a teammate) can be
   digested here. This is how you do e.g. CUDA work on a Mac: capture on a GPU
   runner, digest the report locally.
     1. summarize_report(report_ref, format) -> the N hottest units + core metrics
        in one call. Or list_kernels(...) when you only need the unit names.
        Top-N ranks UNITS, and one name can have many units (repeated kernel
        launches, repeated build edges), so a whole name can fall outside the
        top N — 'distinct_names_omitted' says how many did. Raise top_n or call
        list_kernels before concluding the report holds only what you were shown.
     2. get_metrics(report_ref, format, kernel=...) -> reason on one unit's digest.
        'not_available_in_this_export' means NOT MEASURED — it is NOT zero.
     3. In a measure->edit->measure loop: compare_metrics(report_a, report_b, ...)
        -> {a, b, delta, delta_pct} per metric (delta = b - a), instead of holding
        two full digests in context. 'undefined_baseline_is_zero' means measured
        but a == 0 (a percentage is undefined) — distinct from not-measured.
        A pairing assumes the unit means the SAME THING on both sides. When the
        change restructured the work — a compiler fused N kernels into M, a
        build rebuilt only some targets, a job was renamed — check the unit
        counts on each side first and sum whole groups when the mapping is not
        1:1. A correct delta can still answer the wrong question, and it will
        not look wrong: a measured case reported +101% where the honest
        group-vs-group comparison was -12.3%.
     4. Only if insufficient: expand(section=...) for raw vendor counters. NEVER
        read/cat a report file directly — expand is strictly cheaper and structured.

B) CAPTURE (produce a report) — must be VERIFIED for this host first.
     1. platform_capabilities() -> see can_capture_here (gated) vs can_digest (all).
     2. suggest_profile_command(backend, target) -> the correct, platform-aware
        invocation, or a refusal that tells you to capture elsewhere then digest here.
   Always capture ONCE, wide, writing to a file (never let profiler stdout flood
   your context). One wide capture answers all follow-up get_metrics questions.

Per-backend conventions (pass `format` = what you produced):"""


def build_usage_convention() -> str:
    lines = [_HEADER]
    for b in registry.readable_backends():
        fmts = ", ".join(sorted(b.formats))
        lines.append(f"\n• {b.name} ({b.domain}) — formats: {fmts}\n  {b.usage_prompt}")
    return "\n".join(lines)


@mcp.prompt()
def perfdigest_usage() -> str:
    """The perfdigest usage convention to inject at session start."""
    return build_usage_convention()
