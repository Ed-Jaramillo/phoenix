"""Connection settings for the PXI Loom tools, backed by a loom-mcp server.

Unlike the Loom chat backend (``backend.py``), which hands a whole turn to a
Loom agent, these settings let Phoenix's own assistant call Loom as a toolset:
list agents and workflows, read sessions, artifacts and traces, and ask a Loom
agent a question. The server is deployment-wide, so it is configured from the
environment rather than per user.
"""

from __future__ import annotations

from dataclasses import dataclass

from pydantic import SecretStr

from phoenix.config import (
    get_env_phoenix_agents_loom_mcp_token,
    get_env_phoenix_agents_loom_mcp_url,
)


@dataclass(frozen=True)
class LoomMCPConfig:
    """Connection parameters for the Loom MCP toolset of a single agent run."""

    url: str
    token: SecretStr | None = None


def resolve_loom_mcp_config() -> LoomMCPConfig | None:
    """The configured loom-mcp connection, or ``None`` when the Loom tools are off."""
    url = get_env_phoenix_agents_loom_mcp_url()
    if url is None:
        return None
    token = get_env_phoenix_agents_loom_mcp_token()
    return LoomMCPConfig(url=url, token=SecretStr(token) if token else None)
