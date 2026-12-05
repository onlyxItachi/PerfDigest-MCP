# Connecting perfdigest to Claude Code and OpenAI Codex

perfdigest is a local **stdio** MCP server. Run the published package from
PyPI with `uvx perfdigest-mcp` (no clone, no manual venv). Both clients below speak
stdio MCP; the only difference is the config file format.

Version 1.3.0 uses SDK 2 with the same command and seven tools. Legacy
clients still initialize normally; modern clients can use `server/discover`
and protocol 2026-07-28. See the [compatibility evidence](mcp-sdk-v2-migration.md).

## Install (downloadable)

```bash
uvx perfdigest-mcp            # run on demand from PyPI (recommended)
# or pin backends' optional deps:
uv tool install "perfdigest-mcp[nvidia]"   # adds NVIDIA's native binary reader (Linux/Windows)
```

Backends whose readers are pure Python (AMD rocprof CSV, Linux perf, Python
cProfile/pstats, Metal JSON, and the NVIDIA **CSV** path) need no extra — they
work everywhere, so a Mac can digest an NVIDIA report captured on a CI/remote
GPU runner.

## Verify installation (local health checkup)

> **Note:** `--version` and `doctor [--json]` are available on `main` (source
> checkouts and upcoming releases). They are not present in the published
> `1.3.0` PyPI package, where extra CLI arguments are ignored and the stdio MCP
> server starts instead.

Before wiring up a client, you can verify the installed engine without opening
an MCP session (fast, zero-network):

```bash
perfdigest-mcp --version
perfdigest-mcp doctor
perfdigest-mcp doctor --json    # machine-readable perfdigest.doctor.v1 payload
```

## Claude Code

Project scope — commit `.mcp.json` at the repo root (already provided here):

```json
{
  "mcpServers": {
    "perfdigest": { "type": "stdio", "command": "uvx", "args": ["perfdigest-mcp"] }
  }
}
```

Or add it from the CLI (pick a scope: `local` | `project` | `user`):

```bash
claude mcp add perfdigest --scope user -- uvx perfdigest-mcp
```

Then inject the workflow convention once per session via the MCP prompt
`perfdigest_usage`, and call `/mcp` to confirm all seven tools are listed: the
five digest tools (`summarize_report`, `list_kernels`, `get_metrics`,
`compare_metrics`, `expand`) plus `platform_capabilities` and
`suggest_profile_command`.

## OpenAI Codex

Codex stores MCP servers in `~/.codex/config.toml` (or a trusted project's
`.codex/config.toml`):

```toml
[mcp_servers.perfdigest]
command = "uvx"
args = ["perfdigest-mcp"]
```

Or from the CLI:

```bash
codex mcp add perfdigest -- uvx perfdigest-mcp
```

Confirm with `/mcp` inside Codex.

## Local development (from source, before publishing)

Point either client at the working tree instead of PyPI:

```bash
# Claude Code
claude mcp add perfdigest --scope local -- uv --directory /abs/path/to/PerfDigest-MCP run perfdigest-mcp
```
```toml
# Codex ~/.codex/config.toml
[mcp_servers.perfdigest]
command = "uv"
args = ["--directory", "/abs/path/to/PerfDigest-MCP", "run", "perfdigest-mcp"]
```
