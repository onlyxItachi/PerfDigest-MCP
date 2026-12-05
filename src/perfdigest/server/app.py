"""app — MCPServer instance + entry point.

The ``mcp`` instance is created here; ``tools`` and ``prompts`` import it and
register against it via decorators. ``main`` imports those modules for their
registration side effects before running, so a bare ``uv run perfdigest``
serves the full tool + prompt surface.
"""
from __future__ import annotations

import argparse
import json
from typing import Any, Sequence

from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError, UnexpectedToolError
from mcp.types import CallToolResult, InputRequiredResult

from perfdigest.platform.runtime import get_server_version


class PerfDigestServer(MCPServer):
    """Keep actionable report/input errors visible across SDK versions.

    SDK 2 masks ordinary exceptions. Our readers deliberately use ValueError,
    IndexError and file/import errors to explain how to correct a report request.
    Translate those at the MCP boundary; direct Python calls keep their original
    exception types, and unexpected crashes retain the SDK's safe error handling.
    """

    async def call_tool(
        self, name: str, arguments: dict[str, Any], context: Context | None = None,
    ) -> CallToolResult | InputRequiredResult:
        try:
            return await super().call_tool(name, arguments, context)
        except UnexpectedToolError as exc:
            cause = exc.__cause__
            if isinstance(cause, (ValueError, IndexError, OSError, ImportError)):
                raise ToolError(f"Error executing tool {name}: {cause}") from cause
            raise


mcp = PerfDigestServer("perfdigest", version=get_server_version())


def _register_backends() -> None:
    """Import every adapter for its registry side effect (registry.register)."""
    from perfdigest.adapters.cargo_diag import backend as _cargo_diag  # noqa: F401
    from perfdigest.adapters.chrome_trace import backend as _chrome  # noqa: F401
    from perfdigest.adapters.clang_time_trace import backend as _clang_tt  # noqa: F401
    from perfdigest.adapters.cmake_profile import backend as _cmake_profile  # noqa: F401
    from perfdigest.adapters.cprofile import backend as _cprofile  # noqa: F401
    from perfdigest.adapters.criterion import backend as _criterion  # noqa: F401
    from perfdigest.adapters.gha_log import backend as _gha_log  # noqa: F401
    from perfdigest.adapters.git_numstat import backend as _git_numstat  # noqa: F401
    from perfdigest.adapters.linux_perf import backend as _perf  # noqa: F401
    from perfdigest.adapters.metal import backend as _metal  # noqa: F401
    from perfdigest.adapters.ninja_log import backend as _ninja_log  # noqa: F401
    from perfdigest.adapters.nsight import backend as _nsight  # noqa: F401
    from perfdigest.adapters.ptxas import backend as _ptxas  # noqa: F401
    from perfdigest.adapters.rocm import backend as _rocm  # noqa: F401


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="perfdigest-mcp",
        description=(
            "Local multi-backend profiler & dev-loop report digester MCP server. "
            "Invoke with no arguments to run the stdio MCP server."
        ),
    )
    parser.add_argument(
        "--version",
        "-V",
        action="store_true",
        help="Print perfdigest-mcp version and exit.",
    )
    subparsers = parser.add_subparsers(dest="command")
    doctor_parser = subparsers.add_parser(
        "doctor",
        help="Run a fast, zero-network local engine and backend health checkup.",
    )
    doctor_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit a single structured JSON object (schema perfdigest.doctor.v1).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the perfdigest MCP server over stdio, or handle CLI utility flags."""
    args = _build_parser().parse_args(list(argv) if argv is not None else None)

    if args.version:
        print(f"perfdigest-mcp {get_server_version()}")
        return 0

    if args.command == "doctor":
        _register_backends()
        from perfdigest.platform.doctor import doctor_report, format_doctor_text

        report = doctor_report()
        if args.as_json:
            print(json.dumps(report, indent=2))
        else:
            print(format_doctor_text(report))
        return 0 if report["healthy"] else 1

    # Side-effect imports: executing these modules runs the registry.register()
    # calls (backends) and the @mcp.tool() / @mcp.prompt() decorators (surface).
    _register_backends()
    from perfdigest.server import prompts, tools  # noqa: F401

    mcp.run(transport="stdio")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
