"""Python ``cProfile`` / ``pstats`` backend registration (CPU Python hotspots).

Digest is pure Python (stdlib-only, using a bounded safe marshal-subset reader
for binary ``.prof`` files — never CPython's ``marshal.loads()``). Capture uses
stdlib ``python -m cProfile -o report.prof <script>``, which is available on
every host where Python runs.
"""

from __future__ import annotations

import importlib.util
import shutil
import sys

from perfdigest.adapters import registry
from perfdigest.adapters.cprofile import cprofile_reader, mapping
from perfdigest.core.backend import Backend, CapabilityReport
from perfdigest.platform import shell
from perfdigest.platform.detect import PlatformInfo, detect

_PLATFORMS = frozenset({"linux", "darwin", "win32"})

CPROFILE_OVERHEAD_WARNING = (
    "cProfile adds deterministic Python call-hook instrumentation overhead; "
    "reported timings are not uninstrumented wall time and do not break down "
    "time spent inside native C/C++/Rust extensions."
)

CPROFILE_USAGE = (
    "Python cProfile / pstats digest (CPU function hotspots). Capture ONCE to a "
    "binary .prof file (suppresses stdout and preserves the caller graph):\n"
    "  python -m cProfile -o report.prof <script.py>   "
    "(formats: cprofile, pstats, cprofile-prof, cprofile-txt)\n"
    "Also digests saved pstats.Stats.print_stats() text tables (.profile.txt). "
    "duration_us carries exclusive self time (tottime * 1e6), so summarize_report "
    "ranks self-time hotspots and coverage_pct_of_total_duration is additive; "
    "cumtime_us / cumtime_pct carry inclusive time (overlapping across callers). "
    "On text pstats exports, callers_count is honestly 'not_available_in_this_export' "
    "(no caller graph in text tables); use binary .prof + expand(section='caller') "
    "for caller breakdowns. Caveat: cProfile adds deterministic Python call-hook "
    "overhead — timings are not uninstrumented wall time and native C/C++/Rust "
    "extension calls appear only as opaque leaf entries."
)


def _probe() -> CapabilityReport:
    if importlib.util.find_spec("cProfile") is None:
        return CapabilityReport(
            False,
            "Python stdlib cProfile module is not available in this interpreter",
            None,
        )
    info = detect()
    exe = (
        info.profilers_on_path.get("cprofile")
        or shutil.which("python3")
        or shutil.which("python")
        or sys.executable
    )
    return CapabilityReport(
        True,
        "python stdlib cProfile present (capture via `python -m cProfile -o report.prof`)",
        exe,
        notes=(
            CPROFILE_OVERHEAD_WARNING,
            "Prefer binary `.prof` (`-o report.prof`) over text tables so stdout "
            "stays clean and expand(section='caller') has full caller breakdowns.",
        ),
    )


def _capture_command(target: str, info: PlatformInfo) -> str:
    return shell.join(
        ["python", "-m", "cProfile", "-o", "report.prof", target],
        info.shell,
    )


registry.register(
    Backend(
        name="cprofile",
        formats=frozenset({"cprofile", "pstats", "cprofile-prof", "cprofile-txt"}),
        suffixes=(".prof", ".pstats", ".profile.txt", ".cprofile.txt"),
        domain="cpu_function",
        platforms=_PLATFORMS,
        standard_to_vendor=mapping.STANDARD_TO_VENDOR,
        default_core_set=tuple(mapping.DEFAULT_CORE_SET),
        usage_prompt=CPROFILE_USAGE,
        load_units=cprofile_reader.load_units,
        raw_metrics=cprofile_reader.raw_metrics,
        probe=_probe,
        reader_available=lambda: True,  # pure Python, stdlib-only
        capture_command=_capture_command,
        warnings=(CPROFILE_OVERHEAD_WARNING,),
    )
)
