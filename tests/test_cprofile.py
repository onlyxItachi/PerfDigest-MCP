"""cProfile / pstats backend tests — binary .prof, text tables, and marshal safety.

Covers:
  * Binary `.prof` parsing via our bounded pure-Python safe marshal-subset reader
    (explicitly proving CPython's `marshal.loads` is NEVER invoked).
  * Marshal versions 0–4, FLAG_REF shared objects, TYPE_LONG (>32-bit calls),
    TYPE_INT64, TYPE_FLOAT, TYPE_STRINGREF, pure-Python `profile` int callers.
  * Fail-closed rejection of hostile/malformed marshal payloads (TYPE_CODE,
    truncated streams, deep recursion, oversized inputs, cyclic refs, ref bombs).
  * Text `pstats.Stats.print_stats()` parsing (recursive `total/prim` calls,
    blank `percall` on zero calls, `List reduced`, zero total time, honest
    `callers_count == NOT_AVAILABLE` vs binary `.prof`).
  * Path normalization, collision disambiguation, warnings, expand callers,
    and before/after `compare_metrics`.
"""

from __future__ import annotations

import cProfile
import io
import marshal
import pstats
import struct
from pathlib import Path

import pytest

from perfdigest.adapters import registry
from perfdigest.adapters.cprofile import cprofile_reader, safe_marshal
from perfdigest.core.digest import NOT_AVAILABLE
from perfdigest.platform.detect import PlatformInfo
from perfdigest.server import tools


def _write_prof_from_stats(path: Path, stats_dict: dict, version: int = 4) -> str:
    path.write_bytes(marshal.dumps(stats_dict, version))
    return str(path)


def _sample_stats(scale: float = 1.0) -> dict:
    """Synthetic pstats dict exercising builtins, site-packages, recursion, and callers."""
    root = ("/opt/work/app/runner.py", 10, "main")
    hot = ("/opt/env/lib/python3.14/site-packages/demo_pkg/core.py", 42, "compute")
    rec = ("/opt/work/app/runner.py", 25, "walk_tree")
    builtin = ("~", 0, "<built-in method builtins.len>")
    return {
        root: (1, 1, 0.010 * scale, 0.500 * scale, {}),
        hot: (
            1000,
            1000,
            0.300 * scale,
            0.350 * scale,
            {root: (1000, 1000, 0.300 * scale, 0.350 * scale)},
        ),
        rec: (
            4,
            12,
            0.140 * scale,
            0.140 * scale,
            {
                root: (4, 4, 0.040 * scale, 0.140 * scale),
                rec: (8, 0, 0.100 * scale, 0.100 * scale),
            },
        ),
        builtin: (
            5000,
            5000,
            0.050 * scale,
            0.050 * scale,
            {hot: (5000, 5000, 0.050 * scale, 0.050 * scale)},
        ),
    }


# ------------------------------------------------ registry & capture advisory


@pytest.mark.parametrize("fmt", ["cprofile", "pstats", "cprofile-prof", "cprofile-txt", "CPROFILE"])
def test_cprofile_formats_resolve_to_backend(fmt):
    b = registry.get_backend(fmt)
    assert b.name == "cprofile"
    assert b.domain == "cpu_function"
    assert b in registry.readable_backends()


def test_cprofile_platform_capabilities_and_suggest_command():
    caps = tools.platform_capabilities()
    digest_entry = next(d for d in caps["can_digest"] if d["backend"] == "cprofile")
    assert digest_entry["domain"] == "cpu_function"
    assert {"cprofile", "pstats", "cprofile-prof", "cprofile-txt"} <= set(digest_entry["formats"])

    cap_entry = next(c for c in caps["can_capture_here"] if c["backend"] == "cprofile")
    assert cap_entry["capturable"] is True
    assert any("instrumentation overhead" in n for n in cap_entry["notes"])

    suggestion = tools.suggest_profile_command("cprofile", "bench script.py")
    assert suggestion["ok"] is True
    assert suggestion["backend"] == "cprofile"
    assert "-m cProfile -o report.prof" in suggestion["command"]
    assert "'bench script.py'" in suggestion["command"]
    assert any("instrumentation overhead" in n for n in suggestion["notes"])

    # PowerShell quoting check
    b = registry.get_by_name("cprofile")
    ps_info = PlatformInfo(
        os="win32", is_wsl=False, shell="powershell",
        machine_model=None, cpu=None, gpu_vendors=(), profilers_on_path={},
    )
    ps_cmd = b.capture_command("bench script.py", ps_info)
    assert ps_cmd == "python -m cProfile -o report.prof 'bench script.py'"


# ----------------------------------------- binary .prof & safe marshal reader


def test_real_cprofile_dump_stats_and_no_marshal_loads_called(tmp_path, monkeypatch):
    def _fib(n: int) -> int:
        if n <= 1:
            return n
        return _fib(n - 1) + _fib(n - 2)

    prof_file = tmp_path / "real.prof"
    pr = cProfile.Profile()
    pr.enable()
    assert _fib(12) == 144
    pr.disable()
    pr.dump_stats(str(prof_file))

    # Prove production reader NEVER touches CPython's unsafe marshal.loads / load.
    def _forbid(*args, **kwargs):
        raise AssertionError("CPython marshal.load/loads must never be called!")

    monkeypatch.setattr(marshal, "loads", _forbid)
    monkeypatch.setattr(marshal, "load", _forbid)

    summary = tools.summarize_report(str(prof_file), "cprofile", top_n=5)
    assert summary["domain"] == "cpu_function"
    assert summary["sorted_by"] == "duration_us"
    assert summary["total_units"] >= 2
    assert summary["warnings"]
    assert "instrumentation overhead" in summary["warnings"][0]
    assert "native C/C++/Rust" in summary["warnings"][0]

    units = tools.list_kernels(str(prof_file), "cprofile")
    fib_unit = next(u for u in units if "(_fib)" in u["name"])
    digest = tools.get_metrics(str(prof_file), "cprofile", fib_unit["name"])
    assert digest["warnings"]
    m = digest["metrics"]
    assert m["calls"] == 465.0  # fib(12) makes 465 total calls
    assert m["primitive_calls"] == 1.0
    assert m["recursive_calls"] == 464.0
    assert m["tottime_us"] == pytest.approx(fib_unit["duration_us"])
    assert m["cumtime_us"] >= m["tottime_us"]
    assert m["callers_count"] >= 1.0

    expanded = tools.expand(str(prof_file), "cprofile", fib_unit["name"], "caller")
    assert expanded["metrics"]["callers_available"] is True
    assert expanded["metrics"]["callers_count"] >= 1
    assert any("(_fib)" in c["caller"] for c in expanded["metrics"]["callers"])


@pytest.mark.parametrize("marshal_version", [0, 1, 2, 3, 4])
def test_safe_marshal_decodes_all_versions_and_flag_ref(tmp_path, marshal_version):
    stats = _sample_stats()
    # Add a huge >32-bit call count (TYPE_LONG) and non-ASCII filename (TYPE_UNICODE).
    stats[("/opt/work/caf\u00e9.py", 99, "unicode_fn")] = (
        2**35,
        2**35 + 7,
        0.002,
        0.005,
        {("/opt/work/app/runner.py", 10, "main"): 42},  # pure-Python profile int caller
    )
    prof_path = _write_prof_from_stats(tmp_path / f"v{marshal_version}.prof", stats, version=marshal_version)

    units = tools.list_kernels(prof_path, "cprofile-prof")
    assert len(units) == 5
    # Sorted by self time descending: demo_pkg/core.py:42(compute) is #0 (300ms)
    assert units[0]["name"] == "demo_pkg/core.py:42(compute)"
    assert units[0]["duration_us"] == pytest.approx(300_000.0)

    # Check recursive function metrics
    rec_m = tools.get_metrics(prof_path, "cprofile", "walk_tree")["metrics"]
    assert rec_m["calls"] == 12.0
    assert rec_m["primitive_calls"] == 4.0
    assert rec_m["recursive_calls"] == 8.0
    assert rec_m["percall_self_us"] == pytest.approx(140_000.0 / 12.0)
    assert rec_m["percall_cum_us"] == pytest.approx(140_000.0 / 4.0)
    assert rec_m["callers_count"] == 2.0

    # Check root function has genuine measured 0.0 callers_count (NOT absent!)
    root_m = tools.get_metrics(prof_path, "cprofile", "runner.py:10(main)")["metrics"]
    assert root_m["callers_count"] == 0.0

    # Check builtin canonical name matches pstats.func_std_string
    builtin_m = tools.get_metrics(prof_path, "cprofile", "{built-in method builtins.len}")["metrics"]
    assert builtin_m["calls"] == 5000.0

    # Check >32-bit TYPE_LONG + non-ASCII filename + legacy profile int caller
    uni_m = tools.get_metrics(prof_path, "cprofile", "unicode_fn")["metrics"]
    assert uni_m["primitive_calls"] == float(2**35)
    assert uni_m["recursive_calls"] == 7.0
    uni_exp = tools.expand(prof_path, "cprofile", "unicode_fn", "caller")["metrics"]
    assert uni_exp["callers"] == [
        {
            "caller": "runner.py:10(main)",
            "calls": 42,
            "primitive_calls": None,
            "tottime_us": None,
            "cumtime_us": None,
        }
    ]


def test_safe_marshal_legacy_opcodes_int64_stringref_and_py2_bytes():
    # TYPE_INT64 ('I') + None
    buf_i64 = b"I" + struct.pack("<q", 10**12)
    assert safe_marshal.safe_marshal_loads(buf_i64) == 10**12
    assert safe_marshal.safe_marshal_loads(b"N") is None

    # TYPE_INTERNED ('t') + TYPE_STRINGREF ('R') (marshal v1/v2 interned table)
    s = b"shared_mod.py"
    buf_sref = b"(" + struct.pack("<i", 2) + b"t" + struct.pack("<i", len(s)) + s + b"R" + struct.pack("<i", 0)
    assert safe_marshal.safe_marshal_loads(buf_sref) == ("shared_mod.py", "shared_mod.py")

    # Legacy Python 2 TYPE_STRING ('s') bytes filenames in a pstats dict
    key_bytes = (
        b"(" + struct.pack("<i", 3)
        + b"s" + struct.pack("<i", 6) + b"mod.py"
        + b"i" + struct.pack("<i", 7)
        + b"s" + struct.pack("<i", 3) + b"foo"
    )
    val_bytes = (
        b"(" + struct.pack("<i", 5)
        + b"i" + struct.pack("<i", 2)
        + b"i" + struct.pack("<i", 2)
        + b"g" + struct.pack("<d", 0.25)
        + b"g" + struct.pack("<d", 0.25)
        + b"{0"
    )
    prof_bytes = b"{" + key_bytes + val_bytes + b"0"
    records, _ = cprofile_reader._parse_binary_prof(prof_bytes, "py2.prof")
    assert len(records) == 1
    assert records[0]["unit_name"] == "mod.py:7(foo)"
    assert records[0]["tottime_us"] == pytest.approx(250_000.0)


# ----------------------------------------- hostile & malformed marshal safety


@pytest.mark.parametrize("marshal_version", [0, 2, 4])
def test_rejects_hostile_type_code_top_level(tmp_path, marshal_version):
    code_obj = compile("1 + 1", "<hostile>", "exec")
    bad = tmp_path / f"code_v{marshal_version}.prof"
    bad.write_bytes(marshal.dumps(code_obj, marshal_version))
    with pytest.raises(ValueError, match="TYPE_CODE"):
        tools.list_kernels(str(bad), "cprofile")


def test_rejects_hostile_type_code_nested_in_dict(tmp_path):
    code_obj = compile("x = 1", "<hostile>", "exec")
    bad = tmp_path / "nested_code.prof"
    bad.write_bytes(marshal.dumps({("a.py", 1, "f"): code_obj}, 4))
    with pytest.raises(ValueError, match="TYPE_CODE"):
        tools.list_kernels(str(bad), "cprofile")


def test_rejects_bare_type_code_byte(tmp_path):
    bad = tmp_path / "bare_c.prof"
    bad.write_bytes(b"c")
    with pytest.raises(ValueError, match="TYPE_CODE"):
        tools.list_kernels(str(bad), "cprofile")


_VALID_KEY_BYTES = b")\x03z\x04a.pyi\x01\x00\x00\x00z\x01f"


@pytest.mark.parametrize(
    "payload,match",
    [
        (b"", "Empty marshal"),
        (b"\xfb", "Truncated marshal"),
        (b"\xfb\xa9\x03\xda\x01~", "Truncated marshal"),
        (b"{(\x03\x00", "Truncated marshal"),
        (b"[\x00\x00\x00\x00", "Unsupported or disallowed marshal opcode"),
        (b"(\x01\x00\x00\x00" * 20 + b"N", "recursion depth limit"),
        (b"\xfb" + _VALID_KEY_BYTES + b"r\x00\x00\x00\x000", "Cyclic or unresolved marshal reference"),
        (b"r\x05\x00\x00\x00", "Invalid marshal reference index"),
        (b"R\x00\x00\x00\x00", "Invalid marshal stringref index"),
        (b"l" + struct.pack("<i", 1000), "digit count"),
        (b"l" + struct.pack("<iH", 1, 0x8000), "Invalid 15-bit marshal long digit"),
        (b"{0EXTRA", "trailing bytes"),
        (b"\xb0", "FLAG_REF is not permitted on TYPE_NULL"),
        (b"0", "Unexpected TYPE_NULL"),
    ],
)
def test_safe_marshal_rejects_malformed_and_hostile_payloads(payload, match):
    with pytest.raises(ValueError, match=match):
        safe_marshal.safe_marshal_loads(payload)


def test_safe_marshal_rejects_int_tuple_hashdos_keys_before_dict_insertion(tmp_path):
    # CPython's tuple hash is non-randomized for int-only tuples; safe_marshal
    # must reject non-pstats dict keys (such as int-only tuples) BEFORE inserting
    # into a dict, defeating offline HashDoS payloads immediately on key #0.
    int_tuple_dict = marshal.dumps({(1, 2, 3): (1, 1, 0.1, 0.1, {})}, 4)
    with pytest.raises(ValueError, match="Disallowed marshal dict key shape"):
        safe_marshal.safe_marshal_loads(int_tuple_dict)

    # Even a large dict of pure-int 3-tuples fails immediately on the first key.
    many_int_keys = {(i, i + 1, i + 2): i for i in range(5000)}
    bad_prof = tmp_path / "hashdos.prof"
    bad_prof.write_bytes(marshal.dumps(many_int_keys, 4))
    with pytest.raises(ValueError, match="Disallowed marshal dict key shape"):
        tools.list_kernels(str(bad_prof), "cprofile")

    # Non-3-tuple, wrong-element-type, negative lineno, and Mersenne-prime (2**61-1)
    # colliding lineno keys are all rejected BEFORE dict insertion.
    mersenne = (1 << 61) - 1
    for bad_obj in (
        {"bare_str": 1},
        {("a.py", 1): 1},
        {("a.py", 1.5, "f"): 1},
        {("a.py", None, "f"): 1},
        {("a.py", -1, "f"): 1},
        {("a.py", -2, "f"): 1},
        {("a.py", 1 << 31, "f"): 1},
        {("a.py", 1 + mersenne, "f"): 1},
    ):
        with pytest.raises(ValueError, match="Disallowed marshal dict key shape"):
            safe_marshal.safe_marshal_loads(marshal.dumps(bad_obj, 2))

    # Multi-key Mersenne-prime collision attack payload fails immediately on key #0.
    mersenne_attack = {("a.py", 1 + k * mersenne, "f"): (1, 1, 0.0, 0.0, {}) for k in range(1, 513)}
    mersenne_prof = tmp_path / "mersenne_hashdos.prof"
    mersenne_prof.write_bytes(marshal.dumps(mersenne_attack, 2))
    with pytest.raises(ValueError, match="Disallowed marshal dict key shape"):
        tools.list_kernels(str(mersenne_prof), "cprofile")

    # Bool elements are rejected even earlier by the opcode allowlist (TYPE_TRUE).
    with pytest.raises(ValueError, match="Unsupported or disallowed marshal opcode"):
        safe_marshal.safe_marshal_loads(marshal.dumps({("a.py", True, "f"): 1}, 2))


def test_safe_marshal_enforces_size_object_and_collection_caps(tmp_path):
    with pytest.raises(ValueError, match="exceeds maximum allowed"):
        safe_marshal.safe_marshal_loads(b"{0", max_bytes=1)

    big = tmp_path / "oversized.prof"
    big.write_bytes(b"\x00" * 200)
    with pytest.raises(ValueError, match="exceeds maximum allowed"):
        safe_marshal.read_bounded_bytes(str(big), max_bytes=100)

    # Duplicate valid pstats keys in one dict still bounded by max_collection_len.
    dup_dict = b"{" + ((_VALID_KEY_BYTES + b"i\x01\x00\x00\x00") * 10) + b"0"
    with pytest.raises(ValueError, match="dict length exceeds limit"):
        safe_marshal.safe_marshal_loads(dup_dict, max_collection_len=5)

    with pytest.raises(ValueError, match="object count limit"):
        safe_marshal.safe_marshal_loads(dup_dict, max_objects=5)


def test_binary_prof_rejects_invalid_pstats_structure_and_nonfinite(tmp_path):
    # Empty dict -> explicit error
    empty = _write_prof_from_stats(tmp_path / "empty.prof", {})
    with pytest.raises(ValueError, match="no profiled functions"):
        tools.list_kernels(empty, "cprofile")

    # NaN timing -> rejected
    nan_prof = _write_prof_from_stats(
        tmp_path / "nan.prof",
        {("a.py", 1, "f"): (1, 1, float("nan"), 0.1, {})},
    )
    with pytest.raises(ValueError, match="invalid timing"):
        tools.list_kernels(nan_prof, "cprofile")

    # cc > nc -> rejected
    bad_counts = _write_prof_from_stats(
        tmp_path / "bad_counts.prof",
        {("a.py", 1, "f"): (5, 2, 0.1, 0.1, {})},
    )
    with pytest.raises(ValueError, match="exceeds total call count"):
        tools.list_kernels(bad_counts, "cprofile")

    # Ref-amplification guard: shared callers dict exceeding total edge limit.
    shared_callers = {(f"c{i}.py", i, f"c{i}"): (1, 1, 0.0, 0.0) for i in range(10)}
    amp_stats = {(f"f{i}.py", i, f"f{i}"): (1, 1, 0.0, 0.0, shared_callers) for i in range(10)}
    amp_bytes = marshal.dumps(amp_stats, 4)
    old_cap = cprofile_reader._MAX_TOTAL_CALLER_EDGES
    cprofile_reader._MAX_TOTAL_CALLER_EDGES = 50
    try:
        with pytest.raises(ValueError, match="maximum allowed edge count"):
            cprofile_reader._parse_binary_prof(amp_bytes, "amp.prof")
    finally:
        cprofile_reader._MAX_TOTAL_CALLER_EDGES = old_cap


def test_shared_callers_type_ref_validates_once_and_materializes_lazily(tmp_path, monkeypatch):
    # 10 functions sharing ONE 2,000-entry callers dict via marshal v4 TYPE_REF
    # (20,000 logical edges, well under the 1M edge cap). Validation must run
    # once per unique callers dict (not 10x), load_units must not eagerly format
    # caller dicts, and expand() must lazily return only the bounded top-32 callers.
    shared_callers = {
        (f"/opt/callers/c_{i:04d}.py", i + 1, f"caller_{i:04d}"): (i + 1, i + 1, 0.0001, (i + 1) * 0.0001)
        for i in range(2000)
    }
    stats = {
        (f"/opt/funcs/f_{j}.py", j + 1, f"fn_{j}"): (1, 1, 0.01 * (10 - j), 0.1, shared_callers)
        for j in range(10)
    }
    prof_path = _write_prof_from_stats(tmp_path / "shared_ref.prof", stats, version=4)

    validate_calls = 0
    real_validate = cprofile_reader._validate_callers_dict

    def _counting_validate(raw_callers, funcname, path):
        nonlocal validate_calls
        validate_calls += 1
        return real_validate(raw_callers, funcname, path)

    monkeypatch.setattr(cprofile_reader, "_validate_callers_dict", _counting_validate)

    units = cprofile_reader.load_units(prof_path)
    assert len(units) == 10
    assert validate_calls == 1  # memoized by id(raw_callers) despite 10 functions!
    assert all(u.metrics["callers_count"] == 2000.0 for u in units)

    exp = tools.expand(prof_path, "cprofile", "0", "caller")
    assert exp["warnings"]
    assert exp["metrics"]["callers_count"] == 2000
    assert len(exp["metrics"]["callers"]) == 32
    assert exp["metrics"]["callers_truncated"] == 1968
    assert exp["metrics"]["callers"][0]["caller"] == "c_1999.py:2000(caller_1999)"


# ----------------------------------------- text pstats parsing & honesty rules


def test_text_pstats_export_recursive_and_honest_null_callers(tmp_path):
    stats_dict = _sample_stats()
    prof_path = _write_prof_from_stats(tmp_path / "sample.prof", stats_dict)

    # Render genuine stdlib pstats text table (plus trailing callers section).
    buf = io.StringIO()
    st = pstats.Stats(prof_path, stream=buf)
    st.sort_stats("cumulative").print_stats()
    st.print_callers()
    txt_path = tmp_path / "sample.profile.txt"
    txt_path.write_text(buf.getvalue(), encoding="utf-8")

    summary = tools.summarize_report(str(txt_path), "cprofile-txt", top_n=4)
    assert summary["total_units"] == 4
    assert summary["units"][0]["name"] == "demo_pkg/core.py:42(compute)"
    assert summary["warnings"]

    # Honest null != 0: text table has NO caller graph -> NOT_AVAILABLE (never 0.0!)
    m_hot = tools.get_metrics(str(txt_path), "pstats", "demo_pkg/core.py:42(compute)")["metrics"]
    assert m_hot["callers_count"] == NOT_AVAILABLE
    assert m_hot["calls"] == 1000.0
    assert m_hot["tottime_us"] == pytest.approx(300_000.0)
    assert m_hot["percall_self_us"] == pytest.approx(300.0)

    # Recursive 12/4 notation parsed cleanly
    m_rec = tools.get_metrics(str(txt_path), "pstats", "walk_tree")["metrics"]
    assert m_rec["calls"] == 12.0
    assert m_rec["primitive_calls"] == 4.0
    assert m_rec["recursive_calls"] == 8.0
    assert m_rec["callers_count"] == NOT_AVAILABLE

    # expand(section='caller') surfaces explicit null / False, not fake empty list
    exp = tools.expand(str(txt_path), "pstats", "walk_tree", "caller")["metrics"]
    assert exp == {"callers_count": None, "callers_available": False, "callers": None}


def test_text_pstats_truncated_zero_calls_and_zero_total_time(tmp_path):
    truncated_txt = tmp_path / "trunc.profile.txt"
    truncated_txt.write_text(
        """\
         500 function calls (480 primitive calls) in 2.000 seconds

   Ordered by: internal time
   List reduced from 50 to 2 due to restriction <2>

   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
     25/5    0.500    0.020    1.000    0.200 /srv/proj/worker.py:12(step)
        0    0.000             0.000          /srv/proj/worker.py:40(unentered)
""",
        encoding="utf-8",
    )
    m_step = tools.get_metrics(str(truncated_txt), "cprofile", "step")["metrics"]
    # Uses header total (2.000s), not sum of truncated rows (0.500s) -> 25.0%, not 100%!
    assert m_step["tottime_pct"] == pytest.approx(25.0)
    assert m_step["cumtime_pct"] == pytest.approx(50.0)
    assert m_step["calls"] == 25.0
    assert m_step["primitive_calls"] == 5.0
    assert m_step["recursive_calls"] == 20.0
    assert m_step["callers_count"] == NOT_AVAILABLE

    exp_step = tools.expand(str(truncated_txt), "cprofile", "step", "all")["metrics"]
    assert exp_step["report_truncated"] is True

    m_zero = tools.get_metrics(str(truncated_txt), "cprofile", "unentered")["metrics"]
    assert m_zero["calls"] == 0.0
    assert m_zero["percall_self_us"] == NOT_AVAILABLE
    assert m_zero["percall_cum_us"] == NOT_AVAILABLE

    # Zero total time: percentages are undefined (NOT_AVAILABLE), never 0.0!
    zero_total = tmp_path / "zero.profile.txt"
    zero_total.write_text(
        """\
         1 function calls in 0.000 seconds

   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        1    0.000    0.000    0.000    0.000 <string>:1(<module>)
""",
        encoding="utf-8",
    )
    m_zt = tools.get_metrics(str(zero_total), "cprofile", "<module>")["metrics"]
    assert m_zt["tottime_us"] == 0.0
    assert m_zt["tottime_pct"] == NOT_AVAILABLE
    assert m_zt["cumtime_pct"] == NOT_AVAILABLE


def test_text_pstats_utf16_bom_and_utf8_bom_exports(tmp_path):
    table = (
        "         120 function calls (100 primitive calls) in 0.500 seconds\r\n"
        "\r\n"
        "   Ordered by: internal time\r\n"
        "\r\n"
        "   ncalls  tottime  percall  cumtime  percall filename:lineno(function)\r\n"
        "     20/5    0.400    0.020    0.500    0.100 C:\\Dev\\proj\\hot.py:18(work)\r\n"
        "      100    0.100    0.001    0.100    0.001 {built-in method builtins.len}\r\n"
    )
    for name, encoding in (
        ("ps5_utf16le.profile.txt", "utf-16"),       # PowerShell 5.1 default (LE + BOM)
        ("ps5_utf16be.profile.txt", "utf-16-be"),    # tested with explicit BE BOM below
        ("utf8_bom.profile.txt", "utf-8-sig"),
    ):
        p = tmp_path / name
        if encoding == "utf-16-be":
            p.write_bytes(b"\xfe\xff" + table.encode("utf-16-be"))
        else:
            p.write_bytes(table.encode(encoding))
        units = tools.list_kernels(str(p), "cprofile-txt")
        assert [u["name"] for u in units] == ["hot.py:18(work)", "{built-in method builtins.len}"]
        m = tools.get_metrics(str(p), "cprofile-txt", "hot.py:18(work)")["metrics"]
        assert m["calls"] == 20.0
        assert m["primitive_calls"] == 5.0
        assert m["recursive_calls"] == 15.0
        assert m["tottime_pct"] == pytest.approx(80.0)
        assert m["callers_count"] == NOT_AVAILABLE


def test_text_pstats_rejects_non_pstats_text(tmp_path):
    garbage = tmp_path / "notes.txt"
    garbage.write_text("just some unrelated log text\nline 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not a valid cProfile"):
        tools.list_kernels(str(garbage), "cprofile")


# ------------------------------------ path normalization & compare_metrics


def test_path_normalization_collisions_and_windows_paths(tmp_path):
    stats = {
        ("/opt/repo/alpha/util.py", 10, "run"): (1, 1, 0.3, 0.3, {}),
        ("/opt/repo/beta/util.py", 10, "run"): (1, 1, 0.2, 0.2, {}),
        (r"C:\Python312\Lib\json\decoder.py", 332, "raw_decode"): (5, 5, 0.1, 0.1, {}),
        (r"C:\Dev\venv\Lib\site-packages\mypkg\ops.py", 8, "fast"): (2, 2, 0.05, 0.05, {}),
    }
    prof_path = _write_prof_from_stats(tmp_path / "paths.prof", stats)
    names = [u["name"] for u in tools.list_kernels(prof_path, "cprofile")]
    assert names == [
        "alpha/util.py:10(run)",
        "beta/util.py:10(run)",
        "json/decoder.py:332(raw_decode)",
        "mypkg/ops.py:8(fast)",
    ]
    # expand() exposes canonical sanitized filename only — never raw absolute host paths.
    expanded = tools.expand(prof_path, "cprofile", "alpha/util.py:10(run)", "all")
    assert expanded["warnings"]
    raw = expanded["metrics"]
    assert raw["filename"] == "alpha/util.py"
    assert "raw_filename" not in raw
    assert "/opt/repo/" not in str(raw)


def test_compare_metrics_before_after_and_binary_vs_text_asymmetry(tmp_path):
    before = _write_prof_from_stats(tmp_path / "before.prof", _sample_stats(scale=1.0))
    after = _write_prof_from_stats(tmp_path / "after.prof", _sample_stats(scale=0.5))

    cmp = tools.compare_metrics(before, after, "cprofile", "demo_pkg/core.py:42(compute)")
    assert cmp["sign_convention"] == "delta = b - a"
    assert cmp["warnings"]
    assert cmp["metrics"]["tottime_us"]["delta"] == pytest.approx(-150_000.0)
    assert cmp["metrics"]["tottime_us"]["delta_pct"] == pytest.approx(-50.0)
    assert cmp["metrics"]["callers_count"]["a"] == 1.0
    assert cmp["metrics"]["callers_count"]["b"] == 1.0
    assert cmp["metrics"]["callers_count"]["delta"] == 0.0

    # Comparing binary .prof against text .profile.txt preserves honest caller asymmetry
    buf = io.StringIO()
    pstats.Stats(after, stream=buf).print_stats()
    after_txt = tmp_path / "after.profile.txt"
    after_txt.write_text(buf.getvalue(), encoding="utf-8")

    cmp_mixed = tools.compare_metrics(before, str(after_txt), "cprofile", "demo_pkg/core.py:42(compute)")
    cc = cmp_mixed["metrics"]["callers_count"]
    assert cc["a"] == 1.0
    assert cc["b"] == NOT_AVAILABLE
    assert cc["delta"] == NOT_AVAILABLE
    assert cc["delta_pct"] == NOT_AVAILABLE


def test_expand_bounds_large_caller_lists_and_directory_resolution(tmp_path):
    # 40 distinct callers -> bounded to 32 in expand() with callers_truncated = 8.
    many_callers = {
        (f"/opt/callers/mod_{i:02d}.py", i + 1, f"caller_{i:02d}"): (i + 1, i + 1, 0.001, (i + 1) * 0.001)
        for i in range(40)
    }
    stats = {
        ("~", 0, "<built-in method builtins.len>"): (820, 820, 0.05, 0.05, many_callers),
    }
    prof_path = _write_prof_from_stats(tmp_path / "many.prof", stats)

    # Directory report_ref resolves newest matching .prof file automatically.
    units = tools.list_kernels(str(tmp_path), "cprofile")
    assert len(units) == 1
    assert units[0]["name"] == "{built-in method builtins.len}"

    exp = tools.expand(prof_path, "cprofile", "0", "caller")["metrics"]
    assert exp["callers_count"] == 40
    assert len(exp["callers"]) == 32
    assert exp["callers_truncated"] == 8
    # Sorted descending by cumtime_us -> caller_39 is first
    assert exp["callers"][0]["caller"] == "mod_39.py:40(caller_39)"

    # Out-of-vocabulary typo triggers hint while duration_us and all core terms are valid.
    typo = tools.get_metrics(prof_path, "cprofile", "0", ["duration_us", "tottime_us", "bogus_metric"])
    assert typo["metrics"]["bogus_metric"] == NOT_AVAILABLE
    assert typo["unknown_metrics"]["requested_but_not_in_vocabulary"] == ["bogus_metric"]


def test_directory_resolution_ignores_bare_txt_while_explicit_txt_still_works(tmp_path):
    # A directory containing only an unrelated requirements.txt must NOT match cprofile auto-glob.
    req_dir = tmp_path / "only_unrelated"
    req_dir.mkdir()
    (req_dir / "requirements.txt").write_text("pytest>=8\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        tools.list_kernels(str(req_dir), "cprofile")

    # Passing an explicit .txt pstats export file path directly STILL works.
    explicit_txt = tmp_path / "custom_dump.txt"
    explicit_txt.write_text(
        "         5 function calls in 0.100 seconds\n\n"
        "   ncalls  tottime  percall  cumtime  percall filename:lineno(function)\n"
        "        5    0.100    0.020    0.100    0.020 app.py:1(main)\n",
        encoding="utf-8",
    )
    units = tools.list_kernels(str(explicit_txt), "cprofile")
    assert [u["name"] for u in units] == ["app.py:1(main)"]
