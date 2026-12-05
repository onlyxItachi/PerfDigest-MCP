"""CLI --version, doctor [--json], and platform_capabilities parity tests."""

from __future__ import annotations

import json
import platform as stdplatform
import subprocess
import sys
from importlib.metadata import version as dist_version
from pathlib import Path

from perfdigest import __version__
from perfdigest.adapters import registry
from perfdigest.adapters.gha_log import backend as gha_backend
from perfdigest.platform import capabilities, doctor
from perfdigest.platform.detect import PlatformInfo
from perfdigest.server import app, tools


def _cli_executable() -> list[str]:
    scripts = Path(sys.executable).parent
    exe = scripts / ("perfdigest-mcp.exe" if sys.platform == "win32" else "perfdigest-mcp")
    if exe.is_file():
        return [str(exe)]
    return [sys.executable, "-m", "perfdigest.server.app"]


def test_package_dunder_version_matches_metadata():
    assert __version__ == dist_version("perfdigest-mcp")


def test_cli_version_flag_outputs_clean_version_and_exits_zero():
    proc = subprocess.run(
        [*_cli_executable(), "--version"],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert proc.returncode == 0
    assert proc.stdout.strip() == f"perfdigest-mcp {dist_version('perfdigest-mcp')}"
    assert proc.stderr == ""


def test_cli_doctor_human_readable_summary():
    proc = subprocess.run(
        [*_cli_executable(), "doctor"],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert proc.returncode == 0
    assert f"perfdigest-mcp {dist_version('perfdigest-mcp')} (healthy)" in proc.stdout
    assert "transport:  stdio" in proc.stdout
    assert "cprofile" in proc.stdout
    assert proc.stderr == ""


def test_cli_doctor_json_schema_and_platform_capabilities_parity():
    proc = subprocess.run(
        [*_cli_executable(), "doctor", "--json"],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert proc.returncode == 0
    assert proc.stderr == ""

    report = json.loads(proc.stdout)
    assert report["schema"] == "perfdigest.doctor.v1"
    assert report["version"] == dist_version("perfdigest-mcp")
    assert report["python_version"] == stdplatform.python_version()
    assert report["mcp_sdk_version"] == dist_version("mcp")
    assert report["executable"]
    assert report["transport"] == "stdio"
    assert report["healthy"] is True

    assert report["readable_backends"] == sorted(report["readable_backends"])
    assert report["capturable_backends"] == sorted(report["capturable_backends"])
    assert "cprofile" in report["readable_backends"]
    assert "cprofile" in report["capturable_backends"]

    assert isinstance(report["backends"], dict)
    assert set(report["backends"]) == {b.name for b in registry.all_backends()}
    for name, entry in report["backends"].items():
        assert isinstance(entry["readable"], bool)
        assert isinstance(entry["capturable"], bool)
        assert isinstance(entry["issues"], list)
        assert (name in report["readable_backends"]) == entry["readable"]
        assert (name in report["capturable_backends"]) == entry["capturable"]

    assert isinstance(report["issues"], list)
    assert not any(i["severity"] == "error" for i in report["issues"])

    # Exact single-source-of-truth parity with MCP platform_capabilities()
    caps = tools.platform_capabilities()
    assert caps["server_version"] == report["version"]
    assert caps["python_version"] == report["python_version"]
    assert caps["mcp_sdk_version"] == report["mcp_sdk_version"]


def test_doctor_is_strictly_zero_network_even_when_gh_is_present(monkeypatch):
    def _forbid_auth_probe(*args, **kwargs):
        raise AssertionError("doctor must never invoke gha_log network auth probe")

    fake_info = PlatformInfo(
        os=sys.platform,
        is_wsl=False,
        shell="powershell" if sys.platform == "win32" else "posix",
        machine_model="TestBox",
        cpu="TestCPU",
        gpu_vendors=(),
        profilers_on_path={"gha_log": "/usr/bin/gh", "cprofile": sys.executable},
    )
    monkeypatch.setattr(gha_backend, "_auth_probe", _forbid_auth_probe)
    monkeypatch.setattr(gha_backend, "detect", lambda: fake_info)

    report = doctor.doctor_report(info=fake_info)
    assert report["healthy"] is True
    assert report["backends"]["gha_log"]["readable"] is True
    assert report["backends"]["gha_log"]["capturable"] is False
    assert "offline doctor mode" in report["backends"]["gha_log"]["capture_reason"]


def test_doctor_exits_nonzero_when_mcp_sdk_missing(monkeypatch, capsys):
    monkeypatch.setattr(
        doctor,
        "runtime_versions",
        lambda: {
            "server_version": dist_version("perfdigest-mcp"),
            "python_version": stdplatform.python_version(),
            "mcp_sdk_version": None,
        },
    )
    monkeypatch.setattr(doctor, "_mcp_server_importable", lambda: False)

    rc = app.main(["doctor", "--json"])
    assert rc == 1
    out = json.loads(capsys.readouterr().out)
    assert out["healthy"] is False
    assert any(i["severity"] == "error" and i["component"] == "mcp_sdk" for i in out["issues"])


def test_doctor_exits_nonzero_when_registry_is_empty(monkeypatch, capsys):
    monkeypatch.setattr(registry, "all_backends", lambda: [])
    rc = app.main(["doctor", "--json"])
    assert rc == 1
    out = json.loads(capsys.readouterr().out)
    assert out["healthy"] is False
    assert any(i["severity"] == "error" and i["component"] == "registry" for i in out["issues"])


def test_doctor_exits_nonzero_when_zero_backends_readable(monkeypatch, capsys):
    monkeypatch.setattr(registry, "reader_status", lambda b: (False, "broken"))
    rc = app.main(["doctor", "--json"])
    assert rc == 1
    out = json.loads(capsys.readouterr().out)
    assert out["healthy"] is False
    assert out["readable_backends"] == []
    assert any(i["severity"] == "error" and i["component"] == "registry" for i in out["issues"])


def test_capabilities_and_doctor_share_runtime_helper(monkeypatch):
    sentinel = {
        "server_version": "9.9.9-test",
        "python_version": "3.99.0",
        "mcp_sdk_version": "2.99.0",
    }
    monkeypatch.setattr(capabilities, "runtime_versions", lambda: sentinel)
    monkeypatch.setattr(doctor, "runtime_versions", lambda: sentinel)

    caps = capabilities.capability_summary()
    doc = doctor.doctor_report()
    assert caps["server_version"] == doc["version"] == "9.9.9-test"
    assert caps["python_version"] == doc["python_version"] == "3.99.0"
    assert caps["mcp_sdk_version"] == doc["mcp_sdk_version"] == "2.99.0"


def test_stdio_platform_capabilities_matches_cli_doctor_json():
    import asyncio
    from mcp import Client, StdioServerParameters

    proc = subprocess.run(
        [*_cli_executable(), "doctor", "--json"],
        capture_output=True,
        text=True,
        check=True,
        timeout=20,
    )
    doc = json.loads(proc.stdout)

    async def _query_stdio():
        cmd = _cli_executable()
        server = StdioServerParameters(command=cmd[0], args=cmd[1:])
        async with Client(server) as client:
            res = await client.call_tool("platform_capabilities", {})
            assert not res.is_error
            return json.loads(res.content[0].text)

    caps = asyncio.run(_query_stdio())
    assert caps["server_version"] == doc["version"]
    assert caps["python_version"] == doc["python_version"]
    assert caps["mcp_sdk_version"] == doc["mcp_sdk_version"]
    assert "cprofile" in {d["backend"] for d in caps["can_digest"]}
