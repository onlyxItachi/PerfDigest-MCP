"""Fast, zero-network local engine health checkup (``perfdigest-mcp doctor``).

Designed to serve both human operators and downstream integrators (such as
``perfdigest-plugin init`` or CI health checks) without spawning a full MCP
stdio session or making network requests.
"""

from __future__ import annotations

import importlib.util
import sys
from typing import Any

from perfdigest.adapters import registry
from perfdigest.platform import capabilities
from perfdigest.platform.detect import PlatformInfo, detect
from perfdigest.platform.runtime import UNKNOWN_VERSION, runtime_versions

DOCTOR_SCHEMA = "perfdigest.doctor.v1"


def _mcp_server_importable() -> bool:
    try:
        return importlib.util.find_spec("mcp.server.mcpserver") is not None
    except (ImportError, ValueError):
        return False


def doctor_report(info: PlatformInfo | None = None) -> dict[str, Any]:
    """Build a structured, zero-network local health checkup payload."""
    info = info or detect()
    versions = runtime_versions()
    issues: list[dict[str, str]] = []

    server_version = versions["server_version"]
    mcp_sdk_version = versions["mcp_sdk_version"]

    if server_version == UNKNOWN_VERSION:
        issues.append(
            {
                "severity": "warning",
                "component": "package_metadata",
                "message": "perfdigest-mcp package metadata not found; running from raw source tree",
            }
        )

    if mcp_sdk_version is None or not _mcp_server_importable():
        issues.append(
            {
                "severity": "error",
                "component": "mcp_sdk",
                "message": (
                    "MCP Python SDK ('mcp.server.mcpserver') is not importable; "
                    "reinstall perfdigest-mcp with mcp[cli]>=2.3,<3"
                ),
            }
        )

    all_b = registry.all_backends()
    backends: dict[str, dict[str, Any]] = {}
    readable_backends: list[str] = []
    capturable_backends: list[str] = []

    if not all_b:
        issues.append(
            {
                "severity": "error",
                "component": "registry",
                "message": "No backends are registered in the perfdigest registry",
            }
        )
    else:
        for b in all_b:
            readable, reader_diag = registry.reader_status(b)
            backend_issues: list[str] = []
            if readable:
                readable_backends.append(b.name)
            else:
                msg = reader_diag or "reader unavailable"
                backend_issues.append(msg)
                issues.append(
                    {
                        "severity": "warning",
                        "component": f"backend:{b.name}",
                        "message": msg,
                    }
                )

            try:
                cap = capabilities.capture_report(b, info, offline=True)
                capturable = cap.available
                capture_reason = cap.reason
                tool = cap.tool
            except Exception as exc:  # noqa: BLE001 — surface probe failure cleanly
                capturable = False
                capture_reason = f"probe raised {type(exc).__name__}: {exc}"
                tool = None
                backend_issues.append(capture_reason)
                issues.append(
                    {
                        "severity": "warning",
                        "component": f"backend:{b.name}",
                        "message": capture_reason,
                    }
                )

            if capturable:
                capturable_backends.append(b.name)

            backends[b.name] = {
                "domain": b.domain,
                "formats": sorted(b.formats),
                "readable": readable,
                "capturable": capturable,
                "capture_reason": capture_reason,
                "tool": tool,
                "issues": backend_issues,
            }

        if not readable_backends:
            issues.append(
                {
                    "severity": "error",
                    "component": "registry",
                    "message": "Zero readable backends are available in this environment",
                }
            )

    healthy = not any(item["severity"] == "error" for item in issues)
    return {
        "schema": DOCTOR_SCHEMA,
        "version": server_version,
        "python_version": versions["python_version"],
        "mcp_sdk_version": mcp_sdk_version,
        "executable": sys.executable,
        "transport": "stdio",
        "healthy": healthy,
        "readable_backends": sorted(readable_backends),
        "capturable_backends": sorted(capturable_backends),
        "backends": backends,
        "issues": issues,
    }


def format_doctor_text(report: dict[str, Any]) -> str:
    """Render a concise human-readable summary of ``doctor_report()``."""
    status = "healthy" if report["healthy"] else "UNHEALTHY"
    total = len(report["backends"])
    readable = report["readable_backends"]
    capturable = report["capturable_backends"]
    sdk = report["mcp_sdk_version"] or "missing"

    lines = [
        f"perfdigest-mcp {report['version']} ({status})",
        f"  python:     {report['python_version']} ({report['executable']})",
        f"  mcp sdk:    {sdk}",
        f"  transport:  {report['transport']}",
        f"  readable:   {len(readable)}/{total} backends ({', '.join(readable) or 'none'})",
        f"  capturable: {len(capturable)}/{total} backends ({', '.join(capturable) or 'none'})",
    ]
    errors = [i for i in report["issues"] if i["severity"] == "error"]
    warnings = [i for i in report["issues"] if i["severity"] != "error"]
    if errors:
        lines.append("  errors:")
        for item in errors:
            lines.append(f"    - [{item['component']}] {item['message']}")
    if warnings:
        lines.append("  warnings:")
        for item in warnings:
            lines.append(f"    - [{item['component']}] {item['message']}")
    return "\n".join(lines)
