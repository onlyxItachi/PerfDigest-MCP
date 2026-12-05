"""Bounded pure-Python reader for the CPython marshal subset used by ``pstats``.

CPython's ``marshal`` module is explicitly documented as unsafe on untrusted
input (it can construct arbitrary code objects, crash on malformed streams, or
trigger huge allocations). ``cProfile.Profile.dump_stats()`` only ever writes a
small primitive subset: dicts, tuples, ints/longs, floats, strings, ``None``,
and ``FLAG_REF`` / ``TYPE_REF`` back-references across marshal versions 0–4.

This module parses ONLY that primitive subset with strict caps on file size,
recursion depth, total objects, string byte length, integer digit count, and
collection length. ``TYPE_CODE`` ('c') and all unexpected opcodes are rejected
with a clear ``ValueError`` before any object is constructed.
"""

from __future__ import annotations

import os
import struct
from typing import Any

# Hard resource caps — generous for real production profiles, fail-closed on
# hostile or corrupted streams.
MAX_FILE_BYTES: int = 64 * 1024 * 1024  # 64 MiB
MAX_DEPTH: int = 16
MAX_OBJECTS: int = 5_000_000
MAX_COLLECTION_LEN: int = 500_000
MAX_STRING_BYTES: int = 1_048_576  # 1 MiB per single string
MAX_LONG_DIGITS: int = 8  # up to 120-bit signed integers (15 bits/digit)
MAX_LINENO: int = 0x7FFF_FFFF  # non-negative 32-bit C int line numbers (below 2**61-1 hash modulus)

FLAG_REF = 0x80

TYPE_NULL = ord("0")
TYPE_NONE = ord("N")
TYPE_INT = ord("i")
TYPE_INT64 = ord("I")
TYPE_LONG = ord("l")
TYPE_FLOAT = ord("f")
TYPE_BINARY_FLOAT = ord("g")
TYPE_STRING = ord("s")
TYPE_INTERNED = ord("t")
TYPE_STRINGREF = ord("R")
TYPE_UNICODE = ord("u")
TYPE_ASCII = ord("a")
TYPE_ASCII_INTERNED = ord("A")
TYPE_SHORT_ASCII = ord("z")
TYPE_SHORT_ASCII_INTERNED = ord("Z")
TYPE_TUPLE = ord("(")
TYPE_SMALL_TUPLE = ord(")")
TYPE_DICT = ord("{")
TYPE_REF = ord("r")
TYPE_CODE = ord("c")

_NULL = object()
_UNRESOLVED = object()


def _validate_dict_key(key: Any, offset: int) -> None:
    """Allow ONLY pstats-shaped 3-tuple keys ``(str|bytes, int, str|bytes)`` with bounded lineno.

    CPython's tuple hash is non-randomized for int-only tuples, and CPython's
    int hash reduces modulo ``2**61 - 1`` (so ``(s, 1 + k*(2**61 - 1), f)``
    collides regardless of the per-process string seed, and ``hash(-1) == hash(-2)``).
    Requiring SipHash-randomized ``str``/``bytes`` elements AND a non-negative
    32-bit line number ``0 <= lineno <= 2**31 - 1`` before dict insertion
    defeats offline HashDoS collision construction completely.
    """
    if (
        isinstance(key, tuple)
        and len(key) == 3
        and isinstance(key[0], (str, bytes))
        and isinstance(key[1], int)
        and not isinstance(key[1], bool)
        and 0 <= key[1] <= MAX_LINENO
        and isinstance(key[2], (str, bytes))
    ):
        return
    raise ValueError(
        f"Disallowed marshal dict key shape at offset {offset}: "
        f"expected (str|bytes, 0<=lineno<={MAX_LINENO}, str|bytes) 3-tuple"
    )


class _SafeMarshalReader:
    """Stateful bounded decoder for one marshal byte buffer."""

    __slots__ = (
        "_data",
        "_len",
        "_pos",
        "_refs",
        "_interned",
        "_obj_count",
        "_max_depth",
        "_max_objects",
        "_max_collection_len",
        "_max_string_bytes",
        "_max_long_digits",
    )

    def __init__(
        self,
        data: bytes,
        *,
        max_depth: int = MAX_DEPTH,
        max_objects: int = MAX_OBJECTS,
        max_collection_len: int = MAX_COLLECTION_LEN,
        max_string_bytes: int = MAX_STRING_BYTES,
        max_long_digits: int = MAX_LONG_DIGITS,
    ) -> None:
        self._data = data
        self._len = len(data)
        self._pos = 0
        self._refs: list[Any] = []
        self._interned: list[str] = []
        self._obj_count = 0
        self._max_depth = max_depth
        self._max_objects = max_objects
        self._max_collection_len = max_collection_len
        self._max_string_bytes = max_string_bytes
        self._max_long_digits = max_long_digits

    def _read_exact(self, n: int) -> bytes:
        if n < 0 or self._pos + n > self._len:
            raise ValueError(
                f"Truncated marshal data at offset {self._pos}: "
                f"needed {n} bytes, only {self._len - self._pos} remaining"
            )
        start = self._pos
        self._pos = start + n
        return self._data[start : self._pos]

    def _read_u8(self) -> int:
        if self._pos >= self._len:
            raise ValueError(f"Truncated marshal data at offset {self._pos}: unexpected EOF")
        val = self._data[self._pos]
        self._pos += 1
        return val

    def _read_i32(self) -> int:
        raw = self._read_exact(4)
        return struct.unpack("<i", raw)[0]

    def _read_i64(self) -> int:
        raw = self._read_exact(8)
        return struct.unpack("<q", raw)[0]

    def _read_f64(self) -> float:
        raw = self._read_exact(8)
        return struct.unpack("<d", raw)[0]

    def _read_str_len(self, short: bool) -> int:
        n = self._read_u8() if short else self._read_i32()
        if n < 0 or n > self._max_string_bytes:
            raise ValueError(
                f"Marshal string length {n} out of allowed bounds [0, {self._max_string_bytes}]"
            )
        return n

    def _decode_ascii(self, raw: bytes, offset: int) -> str:
        try:
            return raw.decode("ascii")
        except UnicodeDecodeError as exc:
            raise ValueError(f"Invalid ASCII bytes in marshal string at offset {offset}") from exc

    def _read_object(self, depth: int, *, allow_null: bool = False) -> Any:
        if depth > self._max_depth:
            raise ValueError(f"Marshal recursion depth limit ({self._max_depth}) exceeded")
        self._obj_count += 1
        if self._obj_count > self._max_objects:
            raise ValueError(f"Marshal object count limit ({self._max_objects}) exceeded")

        offset = self._pos
        raw_code = self._read_u8()
        flag = bool(raw_code & FLAG_REF)
        code = raw_code & 0x7F

        if code == TYPE_NULL:
            if flag:
                raise ValueError(f"FLAG_REF is not permitted on TYPE_NULL at offset {offset}")
            if not allow_null:
                raise ValueError(f"Unexpected TYPE_NULL sentinel at offset {offset}")
            return _NULL

        if code == TYPE_CODE:
            raise ValueError(
                f"Refusing to parse marshal TYPE_CODE ('c') opcode at offset {offset}: "
                "code objects are disallowed in cProfile reports"
            )

        if code == TYPE_NONE:
            if flag:
                raise ValueError(f"FLAG_REF is not permitted on TYPE_NONE at offset {offset}")
            return None

        if code == TYPE_INT:
            val: Any = self._read_i32()
            if flag:
                self._refs.append(val)
            return val

        if code == TYPE_INT64:
            val = self._read_i64()
            if flag:
                self._refs.append(val)
            return val

        if code == TYPE_LONG:
            n = self._read_i32()
            size = abs(n)
            if size > self._max_long_digits:
                raise ValueError(
                    f"Marshal integer digit count {size} exceeds limit ({self._max_long_digits})"
                )
            if size == 0:
                val = 0
            else:
                raw_digits = self._read_exact(2 * size)
                digits = struct.unpack(f"<{size}H", raw_digits)
                acc = 0
                for d in reversed(digits):
                    if d >= 0x8000:
                        raise ValueError(
                            f"Invalid 15-bit marshal long digit 0x{d:04x} at offset {offset}"
                        )
                    acc = (acc << 15) | d
                val = -acc if n < 0 else acc
            if flag:
                self._refs.append(val)
            return val

        if code == TYPE_FLOAT:
            n = self._read_u8()
            text = self._decode_ascii(self._read_exact(n), offset)
            try:
                val = float(text)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid ASCII float {text!r} in marshal stream at offset {offset}"
                ) from exc
            if flag:
                self._refs.append(val)
            return val

        if code == TYPE_BINARY_FLOAT:
            val = self._read_f64()
            if flag:
                self._refs.append(val)
            return val

        if code == TYPE_STRING:
            n = self._read_str_len(short=False)
            val = self._read_exact(n)
            if flag:
                self._refs.append(val)
            return val

        if code == TYPE_INTERNED:
            n = self._read_str_len(short=False)
            val = self._read_exact(n).decode("utf-8", errors="replace")
            self._interned.append(val)
            if flag:
                self._refs.append(val)
            return val

        if code == TYPE_STRINGREF:
            if flag:
                raise ValueError(f"FLAG_REF is not permitted on TYPE_STRINGREF at offset {offset}")
            idx = self._read_i32()
            if idx < 0 or idx >= len(self._interned):
                raise ValueError(
                    f"Invalid marshal stringref index {idx} (table size {len(self._interned)}) "
                    f"at offset {offset}"
                )
            return self._interned[idx]

        if code == TYPE_UNICODE:
            n = self._read_str_len(short=False)
            val = self._read_exact(n).decode("utf-8", errors="replace")
            if flag:
                self._refs.append(val)
            return val

        if code in (TYPE_ASCII, TYPE_ASCII_INTERNED):
            n = self._read_str_len(short=False)
            val = self._decode_ascii(self._read_exact(n), offset)
            if flag:
                self._refs.append(val)
            return val

        if code in (TYPE_SHORT_ASCII, TYPE_SHORT_ASCII_INTERNED):
            n = self._read_str_len(short=True)
            val = self._decode_ascii(self._read_exact(n), offset)
            if flag:
                self._refs.append(val)
            return val

        if code in (TYPE_TUPLE, TYPE_SMALL_TUPLE):
            n = self._read_u8() if code == TYPE_SMALL_TUPLE else self._read_i32()
            if n < 0 or n > self._max_collection_len:
                raise ValueError(
                    f"Marshal tuple length {n} out of allowed bounds [0, {self._max_collection_len}]"
                )
            ref_idx: int | None = None
            if flag:
                ref_idx = len(self._refs)
                self._refs.append(_UNRESOLVED)
            items = [self._read_object(depth + 1) for _ in range(n)]
            val = tuple(items)
            if ref_idx is not None:
                self._refs[ref_idx] = val
            return val

        if code == TYPE_DICT:
            ref_idx = None
            if flag:
                ref_idx = len(self._refs)
                self._refs.append(_UNRESOLVED)
            out: dict[Any, Any] = {}
            entries = 0
            while True:
                key_offset = self._pos
                key = self._read_object(depth + 1, allow_null=True)
                if key is _NULL:
                    break
                if entries >= self._max_collection_len:
                    raise ValueError(
                        f"Marshal dict length exceeds limit ({self._max_collection_len})"
                    )
                _validate_dict_key(key, key_offset)
                value = self._read_object(depth + 1)
                out[key] = value
                entries += 1
            if ref_idx is not None:
                self._refs[ref_idx] = out
            return out

        if code == TYPE_REF:
            if flag:
                raise ValueError(f"FLAG_REF is not permitted on TYPE_REF at offset {offset}")
            idx = self._read_i32()
            if idx < 0 or idx >= len(self._refs):
                raise ValueError(
                    f"Invalid marshal reference index {idx} (table size {len(self._refs)}) "
                    f"at offset {offset}"
                )
            val = self._refs[idx]
            if val is _UNRESOLVED:
                raise ValueError(
                    f"Cyclic or unresolved marshal reference {idx} at offset {offset}"
                )
            return val

        label = repr(chr(code)) if 32 <= code < 127 else "?"
        raise ValueError(
            f"Unsupported or disallowed marshal opcode 0x{code:02x} ({label}) at offset {offset}"
        )

    def read_root(self) -> Any:
        if self._len == 0:
            raise ValueError("Empty marshal payload")
        value = self._read_object(0)
        if self._pos != self._len:
            raise ValueError(
                f"Unexpected trailing bytes in marshal payload: "
                f"consumed {self._pos} of {self._len} bytes"
            )
        return value


def safe_marshal_loads(
    data: bytes,
    *,
    max_bytes: int = MAX_FILE_BYTES,
    max_depth: int = MAX_DEPTH,
    max_objects: int = MAX_OBJECTS,
    max_collection_len: int = MAX_COLLECTION_LEN,
    max_string_bytes: int = MAX_STRING_BYTES,
    max_long_digits: int = MAX_LONG_DIGITS,
) -> Any:
    """Decode a bounded pstats-compatible marshal payload without calling ``marshal.loads``."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise ValueError(f"Expected bytes-like marshal input, got {type(data).__name__}")
    raw = bytes(data)
    if len(raw) > max_bytes:
        raise ValueError(
            f"Marshal payload size ({len(raw)} bytes) exceeds maximum allowed ({max_bytes} bytes)"
        )
    return _SafeMarshalReader(
        raw,
        max_depth=max_depth,
        max_objects=max_objects,
        max_collection_len=max_collection_len,
        max_string_bytes=max_string_bytes,
        max_long_digits=max_long_digits,
    ).read_root()


def read_bounded_bytes(path: str, *, max_bytes: int = MAX_FILE_BYTES) -> bytes:
    """Read a file safely with a strict upper bound on byte size."""
    try:
        size = os.path.getsize(path)
    except OSError:
        size = None
    if size is not None and size > max_bytes:
        raise ValueError(
            f"{path} size ({size} bytes) exceeds maximum allowed cProfile report size "
            f"({max_bytes} bytes)"
        )
    with open(path, "rb") as fh:
        data = fh.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError(
            f"{path} exceeds maximum allowed cProfile report size ({max_bytes} bytes)"
        )
    return data
