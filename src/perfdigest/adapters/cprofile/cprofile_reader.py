"""Read Python ``cProfile`` / ``pstats`` artifacts -> NormalizedUnit (cpu_function).

Pure Python, stdlib-only, zero ``marshal.loads()`` calls.

Supports BOTH artifact shapes produced by Python's standard profilers:
  * Binary ``.prof`` files written by ``cProfile.Profile.dump_stats()`` /
    ``python -m cProfile -o report.prof ...`` (parsed via our bounded pure-Python
    marshal-subset reader in ``safe_marshal.py`` — never CPython's unsafe
    ``marshal.loads``).
  * Text tables exported by ``pstats.Stats.print_stats()`` (``.profile.txt`` /
    redirected stdout), including recursive ``total/prim`` call counts like
    ``12/4`` and blank ``percall`` columns when ``nc == 0`` or ``cc == 0``.

Honesty rules:
  * ``duration_us`` is exclusive self time (``tottime * 1e6``), matching
    exclusive hotspot ranking and keeping ``summarize_report``'s duration
    coverage additive across functions. Cumulative time is reported alongside
    it as ``cumtime_us`` / ``cumtime_pct``.
  * ``callers_count`` is measured (including genuine ``0.0`` for roots) on
    binary ``.prof`` files, and stays ``None`` (-> ``not_available_in_this_export``)
    on text ``pstats`` exports where the caller graph is absent — NEVER ``0.0``.
  * ``percall_self_us`` / ``percall_cum_us`` stay ``None`` when their divisor
    is zero; ``tottime_pct`` / ``cumtime_pct`` stay ``None`` when total profiled
    time is zero.
"""

from __future__ import annotations

import heapq
import math
import re
from typing import Any

from perfdigest.adapters.cprofile.safe_marshal import (
    MAX_FILE_BYTES,
    TYPE_CODE,
    read_bounded_bytes,
    safe_marshal_loads,
)
from perfdigest.core.metrics import DOMAIN_CPU_FUNCTION, NormalizedUnit

# Cap caller breakdown entries in expand() so a hot builtin called from hundreds
# of sites cannot balloon the raw payload.
_MAX_RAW_CALLERS = 32

# Hard cap on total caller edges across a binary profile to defeat marshal
# TYPE_REF graph-amplification payloads.
_MAX_TOTAL_CALLER_EDGES = 1_000_000

# Path normalization patterns (operating on forward-slash-normalized paths).
_SITE_PACKAGES_RE = re.compile(r"^.*/(?:site|dist)-packages/(.+)$", re.IGNORECASE)
_POSIX_STDLIB_RE = re.compile(r"^.*/lib/python\d+\.\d+t?/(.+)$", re.IGNORECASE)
_WIN_STDLIB_RE = re.compile(r"^(?:[a-z]:)?/(?:.*/)?python\d+(?:\.\d+t?)?/lib/(.+)$", re.IGNORECASE)
_WIN_DRIVE_RE = re.compile(r"^[a-zA-Z]:/")

# Text pstats grammar.
_HEADER_CALLS_RE = re.compile(
    r"^\s*(?P<total_calls>\d+)\s+function\s+calls?"
    r"(?:\s+\((?P<prim_calls>\d+)\s+primitive\s+calls?\))?"
    r"\s+in\s+(?P<total_s>\d+(?:\.\d+)?)\s+(?:CPU\s+)?seconds\b"
)
_LIST_REDUCED_RE = re.compile(
    r"^\s*List reduced from\s+(?P<from_n>\d+)\s+to\s+(?P<to_n>\d+)\b"
)
_TABLE_HEADER_RE = re.compile(
    r"^\s*ncalls\s+tottime\s+percall\s+cumtime\s+percall\s+filename:lineno\(function\)\s*$"
)
_ROW_5_RE = re.compile(
    r"^\s*(?P<ncalls>\d+(?:/\d+)?)\s+"
    r"(?P<tottime>\d+(?:\.\d+)?)\s+"
    r"(?P<percall_self>\d+(?:\.\d+)?)\s+"
    r"(?P<cumtime>\d+(?:\.\d+)?)\s+"
    r"(?P<percall_cum>\d+(?:\.\d+)?)\s+"
    r"(?P<func>\S.*)$"
)
# When nc == 0 (and cc == 0), pstats prints 8 blank spaces for both percall columns.
_ROW_ZERO_CALLS_RE = re.compile(
    r"^\s*(?P<ncalls>0(?:/0)?)\s+"
    r"(?P<tottime>\d+(?:\.\d+)?)\s+"
    r"(?P<cumtime>\d+(?:\.\d+)?)\s+"
    r"(?P<func>\S.*)$"
)
# When nc > 0 and cc == 0, pstats prints percall_self but blanks percall_cum.
_ROW_ZERO_PRIM_RE = re.compile(
    r"^\s*(?P<ncalls>\d+/0)\s+"
    r"(?P<tottime>\d+(?:\.\d+)?)\s+"
    r"(?P<percall_self>\d+(?:\.\d+)?)\s+"
    r"(?P<cumtime>\d+(?:\.\d+)?)\s+"
    r"(?P<func>\S.*)$"
)
_FUNC_LOC_RE = re.compile(r"^(?P<file>.+):(?P<lineno>\d+)\((?P<func>.*)\)$")


def _is_real_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def _coerce_str(val: Any, label: str, path: str) -> str:
    if isinstance(val, str):
        return val
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="replace")
    raise ValueError(
        f"{path}: expected string for {label} in cProfile entry, got {type(val).__name__}"
    )


def _validate_func_key(key: Any, path: str) -> tuple[str, int, str]:
    if not isinstance(key, tuple) or len(key) != 3:
        raise ValueError(
            f"{path}: expected (filename, lineno, funcname) 3-tuple key in cProfile stats, "
            f"got {type(key).__name__}"
        )
    raw_file, lineno, funcname = key
    if not _is_real_int(lineno):
        raise ValueError(
            f"{path}: expected int lineno in cProfile key, got {type(lineno).__name__}"
        )
    return (
        _coerce_str(raw_file, "filename", path),
        int(lineno),
        _coerce_str(funcname, "funcname", path),
    )


def _is_abs_path(posix_path: str) -> bool:
    return (
        posix_path.startswith("/")
        or posix_path.startswith("//")
        or bool(_WIN_DRIVE_RE.match(posix_path))
    )


def _short_filename(raw_filename: str) -> tuple[str, bool]:
    """Return ``(normalized_display_name, was_shortened_abs_path)``."""
    if not raw_filename or raw_filename == "~":
        return raw_filename, False
    if raw_filename.startswith("<") and raw_filename.endswith(">"):
        return raw_filename, False

    posix = raw_filename.replace("\\", "/")
    # Collapse duplicate slashes while preserving UNC prefix if any.
    if posix.startswith("//"):
        posix = "//" + re.sub(r"/+", "/", posix[2:])
    else:
        posix = re.sub(r"/+", "/", posix)

    for pattern in (_SITE_PACKAGES_RE, _POSIX_STDLIB_RE, _WIN_STDLIB_RE):
        m = pattern.match(posix)
        if m:
            return m.group(1), False

    if _is_abs_path(posix):
        trimmed = posix.rstrip("/")
        parts = [p for p in trimmed.split("/") if p and not re.fullmatch(r"[a-zA-Z]:", p)]
        if parts:
            return parts[-1], True
        return posix, False

    if posix.startswith("./"):
        posix = posix[2:]
    return posix, False


def _build_filename_map(raw_filenames: set[str]) -> dict[str, str]:
    """Map raw filenames -> clean canonical display names, disambiguating collisions."""
    base_map: dict[str, str] = {}
    shortened_abs: set[str] = set()
    for raw in raw_filenames:
        short, was_abs = _short_filename(raw)
        base_map[raw] = short
        if was_abs:
            shortened_abs.add(raw)

    # Group distinct raw files that collided onto the same shortened name.
    by_display: dict[str, list[str]] = {}
    for raw, disp in base_map.items():
        by_display.setdefault(disp, []).append(raw)

    for disp, group in by_display.items():
        if len(group) <= 1:
            continue
        # Only expand paths that were actually shortened from absolute paths.
        abs_group = [r for r in group if r in shortened_abs]
        if not abs_group:
            continue
        split_parts = {
            r: [
                p
                for p in re.sub(r"/+", "/", r.replace("\\", "/")).rstrip("/").split("/")
                if p and not re.fullmatch(r"[a-zA-Z]:", p)
            ]
            for r in abs_group
        }
        max_len = max((len(v) for v in split_parts.values()), default=1)
        depth = 2
        while depth <= max_len:
            candidates = {
                r: "/".join(split_parts[r][-depth:]) if len(split_parts[r]) >= depth else "/".join(split_parts[r])
                for r in abs_group
            }
            # Ensure no collisions within abs_group or against non-abs members in group.
            fixed_names = {base_map[r] for r in group if r not in shortened_abs}
            all_vals = list(candidates.values())
            if len(set(all_vals)) == len(all_vals) and fixed_names.isdisjoint(all_vals):
                base_map.update(candidates)
                break
            depth += 1
        else:
            for r in abs_group:
                base_map[r] = "/".join(split_parts[r]) if split_parts[r] else r

    return base_map


def _format_unit_name(raw_file: str, lineno: int, funcname: str, file_map: dict[str, str]) -> str:
    """Format a cProfile function entry canonically, matching ``pstats.func_std_string``."""
    if raw_file == "~" and lineno == 0:
        if funcname.startswith("<") and funcname.endswith(">"):
            return "{" + funcname[1:-1] + "}"
        return funcname
    display_file = file_map.get(raw_file, raw_file)
    return f"{display_file}:{lineno}({funcname})"


def _decode_utf16_bom(data: bytes, path: str) -> str | None:
    """Decode UTF-16 LE/BE text files (e.g. PowerShell redirection) when BOM-marked."""
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            return data.decode("utf-16")
        except UnicodeDecodeError as exc:
            raise ValueError(f"{path}: invalid UTF-16 text in cProfile report ({exc})") from exc
    return None


def _looks_like_binary_marshal(data: bytes) -> bool:
    """Decide whether a byte buffer should be parsed as binary marshal vs text pstats."""
    if not data:
        return False
    first = data[0]
    # Marshal v3/v4 dict (0xfb) or code (0xe3) with FLAG_REF is never valid UTF-8.
    if first in (0xFB, 0xE3):
        return True
    # Any NUL byte indicates binary data (all marshal v0-v4 ints/refs/code contain NULs).
    if b"\x00" in data:
        return True
    # Small/empty marshal v0-v2 dict: '{' alone or '{' followed by marshal key/null opcode.
    if first == ord("{"):
        if len(data) == 1:
            return True
        if data[1] in (ord("("), ord(")"), 0xA8, 0xA9, ord("0"), ord("r"), ord("c"), 0xE3):
            return True
    try:
        data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return True
    return False


def _validate_callers_dict(raw_callers: dict[Any, Any], funcname: str, path: str) -> None:
    """Validate every caller entry in-place without allocating per-edge objects."""
    for caller_key, caller_val in raw_callers.items():
        _validate_func_key(caller_key, path)
        if _is_real_int(caller_val) and caller_val >= 0:
            continue
        if isinstance(caller_val, tuple) and len(caller_val) == 4:
            # cProfile stores callers as (nc, cc, tt, ct) — total calls FIRST!
            c_nc, c_cc, c_tt, c_ct = caller_val
            if not (_is_real_int(c_nc) and _is_real_int(c_cc)) or c_nc < 0 or c_cc < 0:
                raise ValueError(
                    f"{path}: invalid caller counts ({c_nc!r}, {c_cc!r}) for {funcname!r}"
                )
            if not (_is_finite_number(c_tt) and _is_finite_number(c_ct)) or c_tt < 0 or c_ct < 0:
                raise ValueError(
                    f"{path}: invalid caller timings ({c_tt!r}, {c_ct!r}) for {funcname!r}"
                )
            continue
        raise ValueError(
            f"{path}: invalid caller entry value {type(caller_val).__name__} for {funcname!r}"
        )


def _materialize_top_callers(
    raw_callers: dict[Any, Any],
    file_map: dict[str, str],
    raw_filenames: set[str],
    path: str,
) -> list[dict[str, Any]]:
    """Lazily format ONLY the top ``_MAX_RAW_CALLERS`` callers for a single unit."""
    if not raw_callers:
        return []

    def _rank_item(item: tuple[Any, Any]) -> tuple[float, float, int, str, int, str]:
        c_key, c_val = item
        c_file, c_line, c_func = _validate_func_key(c_key, path)
        if isinstance(c_val, tuple):
            c_nc, _c_cc, c_tt, c_ct = c_val
            return (-(float(c_ct) + 0.0), -(float(c_tt) + 0.0), -int(c_nc), c_file, c_line, c_func)
        return (1.0, 1.0, -int(c_val), c_file, c_line, c_func)

    if len(raw_callers) > _MAX_RAW_CALLERS:
        selected = heapq.nsmallest(_MAX_RAW_CALLERS, raw_callers.items(), key=_rank_item)
    else:
        selected = list(raw_callers.items())

    caller_files = {_validate_func_key(k, path)[0] for k, _ in selected}
    if not caller_files <= raw_filenames:
        effective_map = _build_filename_map(raw_filenames | caller_files)
    else:
        effective_map = file_map

    formatted: list[dict[str, Any]] = []
    for caller_key, caller_val in selected:
        c_file, c_line, c_func = _validate_func_key(caller_key, path)
        caller_name = _format_unit_name(c_file, c_line, c_func, effective_map)
        if isinstance(caller_val, tuple):
            c_nc, c_cc, c_tt, c_ct = caller_val
            formatted.append(
                {
                    "caller": caller_name,
                    "calls": int(c_nc),
                    "primitive_calls": int(c_cc),
                    "tottime_us": float(c_tt) * 1e6 + 0.0,
                    "cumtime_us": float(c_ct) * 1e6 + 0.0,
                }
            )
        else:
            formatted.append(
                {
                    "caller": caller_name,
                    "calls": int(caller_val),
                    "primitive_calls": None,
                    "tottime_us": None,
                    "cumtime_us": None,
                }
            )

    formatted.sort(
        key=lambda c: (
            -(c["cumtime_us"] if c["cumtime_us"] is not None else -1.0),
            -(c["tottime_us"] if c["tottime_us"] is not None else -1.0),
            -c["calls"],
            c["caller"],
        )
    )
    return formatted


def _parse_binary_prof(data: bytes, path: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    raw = safe_marshal_loads(data)
    if not isinstance(raw, dict):
        raise ValueError(
            f"{path}: expected top-level dict in cProfile .prof file, got {type(raw).__name__}"
        )
    if not raw:
        raise ValueError(f"{path}: cProfile .prof report contains no profiled functions")

    parsed_entries: list[dict[str, Any]] = []
    raw_filenames: set[str] = set()
    validated_callers_ids: set[int] = set()
    total_caller_edges = 0

    for raw_key, raw_val in raw.items():
        raw_file, lineno, funcname = _validate_func_key(raw_key, path)
        if not isinstance(raw_val, tuple) or len(raw_val) != 5:
            raise ValueError(
                f"{path}: expected (cc, nc, tt, ct, callers) 5-tuple value in cProfile stats, "
                f"got {type(raw_val).__name__}"
            )
        cc, nc, tt, ct, raw_callers = raw_val
        if not (_is_real_int(cc) and _is_real_int(nc)) or cc < 0 or nc < 0:
            raise ValueError(
                f"{path}: invalid call counts (cc={cc!r}, nc={nc!r}) for {funcname!r}"
            )
        if cc > nc:
            raise ValueError(
                f"{path}: primitive call count ({cc}) exceeds total call count ({nc}) for {funcname!r}"
            )
        if not (_is_finite_number(tt) and _is_finite_number(ct)) or tt < 0 or ct < 0:
            raise ValueError(
                f"{path}: invalid timing values (tt={tt!r}, ct={ct!r}) for {funcname!r}"
            )
        if not isinstance(raw_callers, dict):
            raise ValueError(
                f"{path}: expected callers dict for {funcname!r}, got {type(raw_callers).__name__}"
            )

        total_caller_edges += len(raw_callers)
        if total_caller_edges > _MAX_TOTAL_CALLER_EDGES:
            raise ValueError(
                f"{path}: cProfile caller graph exceeds maximum allowed edge count "
                f"({_MAX_TOTAL_CALLER_EDGES})"
            )

        # Validate each unique callers dict ONCE (memoized by object id so a
        # TYPE_REF-shared callers dict is O(1) on reuse instead of O(M * K)).
        callers_id = id(raw_callers)
        if callers_id not in validated_callers_ids:
            _validate_callers_dict(raw_callers, funcname, path)
            validated_callers_ids.add(callers_id)

        raw_filenames.add(raw_file)
        parsed_entries.append(
            {
                "raw_filename": raw_file,
                "lineno": lineno,
                "function": funcname,
                "calls": int(nc),
                "primitive_calls": int(cc),
                "recursive_calls": int(nc - cc),
                "tottime_s": float(tt) + 0.0,
                "cumtime_s": float(ct) + 0.0,
                "callers_count": len(raw_callers),
                "_raw_callers": raw_callers,
            }
        )

    file_map = _build_filename_map(raw_filenames)
    total_tt = math.fsum(e["tottime_s"] for e in parsed_entries)
    total_calls = sum(e["calls"] for e in parsed_entries)
    prim_calls = sum(e["primitive_calls"] for e in parsed_entries)

    records: list[dict[str, Any]] = []
    for e in parsed_entries:
        unit_name = _format_unit_name(e["raw_filename"], e["lineno"], e["function"], file_map)
        tt_s = e["tottime_s"]
        ct_s = e["cumtime_s"]
        tt_us = tt_s * 1e6
        ct_us = ct_s * 1e6
        nc = e["calls"]
        cc = e["primitive_calls"]

        records.append(
            {
                "source_format": "binary_prof",
                "unit_name": unit_name,
                "display_filename": file_map.get(e["raw_filename"], e["raw_filename"]),
                "lineno": e["lineno"],
                "function": e["function"],
                "calls": nc,
                "primitive_calls": cc,
                "recursive_calls": e["recursive_calls"],
                "tottime_s": tt_s,
                "cumtime_s": ct_s,
                "tottime_us": tt_us,
                "cumtime_us": ct_us,
                "tottime_pct": (tt_s / total_tt * 100.0) if total_tt > 0.0 else None,
                "cumtime_pct": (ct_s / total_tt * 100.0) if total_tt > 0.0 else None,
                "percall_self_us": (tt_us / nc) if nc > 0 else None,
                "percall_cum_us": (ct_us / cc) if cc > 0 else None,
                "callers_count": e["callers_count"],
                "_raw_callers": e["_raw_callers"],
            }
        )

    records.sort(key=lambda r: (-r["tottime_s"], -r["cumtime_s"], r["unit_name"]))
    meta = {
        "source_format": "binary_prof",
        "report_total_tottime_s": total_tt,
        "report_total_calls": total_calls,
        "report_primitive_calls": prim_calls,
        "report_truncated": False,
        "_file_map": file_map,
        "_raw_filenames": raw_filenames,
    }
    return records, meta


def _parse_ncalls(spec: str) -> tuple[int, int]:
    """Parse ``'12/4'`` -> ``(nc=12, cc=4)`` or ``'100'`` -> ``(100, 100)``."""
    if "/" in spec:
        left, _, right = spec.partition("/")
        nc, cc = int(left), int(right)
    else:
        nc = int(spec)
        cc = nc
    if cc > nc:
        raise ValueError(f"invalid ncalls '{spec}': primitive calls ({cc}) exceed total calls ({nc})")
    return nc, cc


def _split_text_func(func_spec: str) -> tuple[str, int, str]:
    """Parse ``pstats.func_std_string`` text back into ``(raw_filename, lineno, function)``."""
    spec = func_spec.strip()
    m = _FUNC_LOC_RE.match(spec)
    if m:
        return m.group("file"), int(m.group("lineno")), m.group("func")
    # Built-in entry printed as `{built-in method ...}` or bare name.
    if spec.startswith("{") and spec.endswith("}"):
        return "~", 0, "<" + spec[1:-1] + ">"
    return "~", 0, spec


def _parse_text_pstats(text: str, path: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    header_total_s: float | None = None
    header_total_calls: int | None = None
    header_prim_calls: int | None = None
    report_truncated = False

    saw_table_header = False
    in_table = False
    raw_rows: list[dict[str, Any]] = []

    for line in text.splitlines():
        if not in_table:
            mh = _HEADER_CALLS_RE.match(line)
            if mh:
                header_total_calls = int(mh.group("total_calls"))
                header_prim_calls = (
                    int(mh.group("prim_calls"))
                    if mh.group("prim_calls") is not None
                    else header_total_calls
                )
                header_total_s = float(mh.group("total_s"))
                continue
            if _LIST_REDUCED_RE.match(line):
                report_truncated = True
                continue
            if _TABLE_HEADER_RE.match(line):
                saw_table_header = True
                in_table = True
                continue
            # Also tolerate bare headerless pstats tables whose rows have all 5 numeric columns.
            m5 = _ROW_5_RE.match(line)
            if m5:
                func_spec = m5.group("func").strip()
                if _FUNC_LOC_RE.match(func_spec) or (
                    func_spec.startswith("{") and func_spec.endswith("}")
                ):
                    in_table = True
                    nc, cc = _parse_ncalls(m5.group("ncalls"))
                    raw_file, lineno, funcname = _split_text_func(func_spec)
                    raw_rows.append(
                        {
                            "raw_filename": raw_file,
                            "lineno": lineno,
                            "function": funcname,
                            "calls": nc,
                            "primitive_calls": cc,
                            "recursive_calls": nc - cc,
                            "tottime_s": float(m5.group("tottime")) + 0.0,
                            "cumtime_s": float(m5.group("cumtime")) + 0.0,
                        }
                    )
            continue

        # Inside the stats table: stop cleanly at the trailing blank line so
        # subsequent print_callers()/print_callees() sections are not misparsed.
        if not line.strip():
            if raw_rows:
                break
            continue

        m = _ROW_5_RE.match(line)
        if m is None and saw_table_header:
            m = _ROW_ZERO_CALLS_RE.match(line) or _ROW_ZERO_PRIM_RE.match(line)
        if m is None:
            if raw_rows:
                break
            continue

        nc, cc = _parse_ncalls(m.group("ncalls"))
        raw_file, lineno, funcname = _split_text_func(m.group("func"))
        raw_rows.append(
            {
                "raw_filename": raw_file,
                "lineno": lineno,
                "function": funcname,
                "calls": nc,
                "primitive_calls": cc,
                "recursive_calls": nc - cc,
                "tottime_s": float(m.group("tottime")) + 0.0,
                "cumtime_s": float(m.group("cumtime")) + 0.0,
            }
        )

    if not raw_rows:
        raise ValueError(
            f"{path} is not a valid cProfile binary (.prof) or pstats text table — "
            "expected a binary cProfile.dump_stats() file or a pstats.Stats.print_stats() "
            "table ('ncalls  tottime  percall  cumtime  percall filename:lineno(function)')."
        )

    file_map = _build_filename_map({r["raw_filename"] for r in raw_rows})
    sum_tt = math.fsum(r["tottime_s"] for r in raw_rows)
    total_tt = header_total_s if (header_total_s is not None and header_total_s > 0.0) else sum_tt

    records: list[dict[str, Any]] = []
    for r in raw_rows:
        unit_name = _format_unit_name(r["raw_filename"], r["lineno"], r["function"], file_map)
        tt_s = r["tottime_s"]
        ct_s = r["cumtime_s"]
        tt_us = tt_s * 1e6
        ct_us = ct_s * 1e6
        nc = r["calls"]
        cc = r["primitive_calls"]

        records.append(
            {
                "source_format": "pstats_text",
                "unit_name": unit_name,
                "display_filename": file_map.get(r["raw_filename"], r["raw_filename"]),
                "lineno": r["lineno"],
                "function": r["function"],
                "calls": nc,
                "primitive_calls": cc,
                "recursive_calls": r["recursive_calls"],
                "tottime_s": tt_s,
                "cumtime_s": ct_s,
                "tottime_us": tt_us,
                "cumtime_us": ct_us,
                "tottime_pct": (tt_s / total_tt * 100.0) if total_tt > 0.0 else None,
                "cumtime_pct": (ct_s / total_tt * 100.0) if total_tt > 0.0 else None,
                "percall_self_us": (tt_us / nc) if nc > 0 else None,
                "percall_cum_us": (ct_us / cc) if cc > 0 else None,
                # Text pstats.print_stats() tables carry NO caller graph: honest
                # absence (None -> not_available_in_this_export), NEVER 0.0.
                "callers_count": None,
                "_raw_callers": None,
            }
        )

    records.sort(key=lambda r: (-r["tottime_s"], -r["cumtime_s"], r["unit_name"]))
    meta = {
        "source_format": "pstats_text",
        "report_total_tottime_s": total_tt,
        "report_total_calls": (
            header_total_calls if header_total_calls is not None else sum(r["calls"] for r in raw_rows)
        ),
        "report_primitive_calls": (
            header_prim_calls
            if header_prim_calls is not None
            else sum(r["primitive_calls"] for r in raw_rows)
        ),
        "report_truncated": report_truncated,
    }
    return records, meta


def _parse_report(report_path: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    data = read_bounded_bytes(report_path, max_bytes=MAX_FILE_BYTES)
    if not data:
        raise ValueError(
            f"{report_path} is empty; expected a cProfile .prof binary or pstats text table"
        )
    # Detect UTF-16 LE/BE BOM (e.g. PowerShell redirection) BEFORE binary NUL sniff.
    utf16_text = _decode_utf16_bom(data, report_path)
    if utf16_text is not None:
        return _parse_text_pstats(utf16_text, report_path)

    if _looks_like_binary_marshal(data):
        return _parse_binary_prof(data, report_path)

    text = data.decode("utf-8-sig")
    try:
        return _parse_text_pstats(text, report_path)
    except ValueError:
        # If a crafted non-NUL payload starts with TYPE_CODE ('c'), surface the
        # explicit safe-marshal rejection rather than a generic text error.
        if (data[0] & 0x7F) == TYPE_CODE:
            safe_marshal_loads(data)
        raise


def load_units(report_path: str) -> list[NormalizedUnit]:
    """Parse a binary ``.prof`` or text ``pstats`` export into NormalizedUnits."""
    records, _ = _parse_report(report_path)
    units: list[NormalizedUnit] = []
    for index, rec in enumerate(records):
        metrics: dict[str, float | None] = {
            "tottime_us": rec["tottime_us"],
            "cumtime_us": rec["cumtime_us"],
            "tottime_pct": rec["tottime_pct"],
            "cumtime_pct": rec["cumtime_pct"],
            "calls": float(rec["calls"]),
            "primitive_calls": float(rec["primitive_calls"]),
            "recursive_calls": float(rec["recursive_calls"]),
            "percall_self_us": rec["percall_self_us"],
            "percall_cum_us": rec["percall_cum_us"],
            "callers_count": (
                float(rec["callers_count"]) if rec["callers_count"] is not None else None
            ),
        }
        units.append(
            NormalizedUnit(
                name=rec["unit_name"],
                index=index,
                duration_us=rec["tottime_us"],  # self/exclusive time for additive hotspot ranking
                raw_ref=report_path,
                metrics=metrics,
                domain=DOMAIN_CPU_FUNCTION,
            )
        )
    return units


def raw_metrics(report_path: str, kernel_index: int, name_filter: str) -> dict[str, Any]:
    """Detailed per-function stats + bounded caller breakdown (binary .prof), for ``expand``."""
    records, meta = _parse_report(report_path)
    if kernel_index < 0 or kernel_index >= len(records):
        raise IndexError(f"unit index {kernel_index} not present in {report_path}")
    rec = records[kernel_index]

    out: dict[str, Any] = {
        "source_format": rec["source_format"],
        "filename": rec["display_filename"],
        "lineno": rec["lineno"],
        "function": rec["function"],
        "calls": rec["calls"],
        "primitive_calls": rec["primitive_calls"],
        "recursive_calls": rec["recursive_calls"],
        "tottime_s": rec["tottime_s"],
        "cumtime_s": rec["cumtime_s"],
        "tottime_us": rec["tottime_us"],
        "cumtime_us": rec["cumtime_us"],
        "tottime_pct": rec["tottime_pct"],
        "cumtime_pct": rec["cumtime_pct"],
        "percall_self_us": rec["percall_self_us"],
        "percall_cum_us": rec["percall_cum_us"],
        "callers_count": rec["callers_count"],
        "report_total_tottime_s": meta["report_total_tottime_s"],
        "report_total_calls": meta["report_total_calls"],
    }
    if meta["report_truncated"]:
        out["report_truncated"] = True

    raw_callers = rec["_raw_callers"]
    if raw_callers is not None:
        out["callers_available"] = True
        out["callers"] = _materialize_top_callers(
            raw_callers,
            meta.get("_file_map", {}),
            meta.get("_raw_filenames", set()),
            report_path,
        )
        if len(raw_callers) > _MAX_RAW_CALLERS:
            out["callers_truncated"] = len(raw_callers) - _MAX_RAW_CALLERS
    else:
        # Honest absence for text pstats exports — never fabricate an empty caller list.
        out["callers_available"] = False
        out["callers"] = None

    wanted = None if name_filter.lower() == "all" else name_filter.lower()
    if wanted is not None:
        out = {k: v for k, v in out.items() if wanted in k.lower()}
    return out
