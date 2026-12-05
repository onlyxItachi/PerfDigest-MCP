"""Single source of truth for perfdigest runtime and SDK version metadata.

Shared by ``perfdigest.__version__``, MCP ``platform_capabilities()``,
``perfdigest-mcp --version``, and ``perfdigest-mcp doctor [--json]``.
Zero-network, stdlib-only, and safe even when invoked outside an installed
distribution.
"""

from __future__ import annotations

import platform as stdplatform
from importlib.metadata import PackageNotFoundError, version as _dist_version

PACKAGE_NAME = "perfdigest-mcp"
MCP_SDK_PACKAGE = "mcp"
UNKNOWN_VERSION = "0.0.0+unknown"


def get_server_version() -> str:
    """Installed ``perfdigest-mcp`` distribution version."""
    try:
        return _dist_version(PACKAGE_NAME)
    except PackageNotFoundError:
        return UNKNOWN_VERSION


def get_mcp_sdk_version() -> str | None:
    """Installed ``mcp`` SDK distribution version, or ``None`` if absent."""
    try:
        return _dist_version(MCP_SDK_PACKAGE)
    except PackageNotFoundError:
        return None


def get_python_version() -> str:
    """Running Python interpreter version string (e.g. ``'3.12.7'``)."""
    return stdplatform.python_version()


def runtime_versions() -> dict[str, str | None]:
    """Unified version fields shared across MCP capabilities and CLI doctor."""
    return {
        "server_version": get_server_version(),
        "python_version": get_python_version(),
        "mcp_sdk_version": get_mcp_sdk_version(),
    }
