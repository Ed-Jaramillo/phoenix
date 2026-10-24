"""Loom tools for PXI, backed by a loom-mcp server (Streamable HTTP).

The toolset carries the configured bearer token as transport auth, so the token
never appears in a tool argument, tool result, or span. Only an allowlist of
Loom tools is exposed: read tools that inspect agents, workflows, sessions,
artifacts and traces, and run tools that ask a Loom agent or workflow to do
work. Run tools execute Loom agents with their own tools (shell, files, web),
so they require explicit user approval unless the turn runs with edit
permission ``bypass``, and they are filtered out of headless runs nobody can
approve.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import httpx
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import ModelRetry, ToolFailed
from pydantic_ai.mcp import CallToolFunc, MCPToolset, ToolResult
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai.toolsets import (
    AbstractToolset,
    AgentToolset,
    ApprovalRequiredToolset,
    FilteredToolset,
)
from typing_extensions import Self, override

from phoenix.server.agents.loom.mcp import LoomMCPConfig

logger = logging.getLogger(__name__)

# Tool names on loom-mcp (cmd/loom-mcp in the Loom repository). Admin tools
# (create/delete agents, schedules, skills, tool registration) are never exposed.
LOOM_READ_TOOLS = frozenset(
    {
        "loom_get_health",
        "loom_list_agents",
        "loom_get_agent",
        "loom_list_workflows",
        "loom_list_workflow_executions",
        "loom_get_workflow_execution",
        "loom_list_sessions",
        "loom_get_session",
        "loom_get_conversation_history",
        "loom_get_trace",
        "loom_list_artifacts",
        "loom_get_artifact",
        "loom_get_artifact_content",
        "loom_search_artifacts",
    }
)
LOOM_RUN_TOOLS = frozenset({"loom_weave", "loom_execute_workflow"})
LOOM_TOOL_ALLOWLIST = LOOM_READ_TOOLS | LOOM_RUN_TOOLS
_NON_RETRYABLE_STATUS_CODES = frozenset({401, 403})

_RUNS_UNAVAILABLE_NOTE = (
    "<loom_runs_unavailable>Running Loom agents or workflows is not available in "
    "this run; only the Loom read tools are exposed.</loom_runs_unavailable>"
)

_INIT_TIMEOUT_SECONDS = 10.0
# A Loom agent turn can run many LLM rounds and tools.
_READ_TIMEOUT_SECONDS = 600.0


class LoomMCPToolset(MCPToolset[AgentDepsT]):
    """Per-run MCP transport to a loom-mcp server.

    A connect failure degrades the run instead of failing it: the toolset
    reports no tools and the turn proceeds without Loom.
    """

    def __init__(self, config: LoomMCPConfig, **kwargs: Any) -> None:
        super().__init__(
            config.url,
            id="loom",
            auth=config.token.get_secret_value() if config.token is not None else None,
            init_timeout=_INIT_TIMEOUT_SECONDS,
            read_timeout=_READ_TIMEOUT_SECONDS,
            process_tool_call=_call_tool_with_sanitized_errors,
            **kwargs,
        )
        self._unavailable = False

    @override
    async def __aenter__(self) -> Self:
        if self._unavailable:
            return self
        try:
            await super().__aenter__()
        except Exception as exc:
            # Only the failure class: transport errors can echo the auth header.
            logger.warning(
                "Loom MCP server connection failed (%s); continuing the turn without Loom tools",
                type(exc).__name__,
            )
            self._unavailable = True
        return self

    @override
    async def __aexit__(self, *args: Any) -> bool | None:
        if self._unavailable:
            return None
        return await super().__aexit__(*args)

    @override
    async def get_tools(self, ctx: RunContext[AgentDepsT]) -> dict[str, Any]:
        if self._unavailable:
            return {}
        return await super().get_tools(ctx)


async def _call_tool_with_sanitized_errors(
    ctx: RunContext[Any],
    call_tool: CallToolFunc,
    name: str,
    args: dict[str, Any],
) -> ToolResult:
    """Invoke the remote tool, reducing transport failures to their class name.

    Raw httpx/MCP transport exception text can embed request headers — and so
    the bearer token — which must never reach the model or a tool span.
    """
    try:
        return await call_tool(name, args)
    except ModelRetry:
        raise
    except httpx.HTTPStatusError as exc:
        status_code = exc.response.status_code
        if status_code in _NON_RETRYABLE_STATUS_CODES:
            raise ToolFailed(
                f"Loom MCP request failed with HTTP {status_code}: Phoenix's Loom "
                "credential is not authorized. An admin needs to check "
                "PHOENIX_AGENTS_LOOM_MCP_TOKEN against the loom-mcp server's auth settings."
            ) from None
        raise ModelRetry(f"Loom MCP request failed with HTTP {status_code}") from None
    except httpx.HTTPError as exc:
        raise ModelRetry(f"Loom MCP request failed: {type(exc).__name__}") from None


@dataclass
class LoomMCPCapability(AbstractCapability[AgentDepsT]):
    """Pairs the Loom MCP toolset with its guidance text."""

    toolset: AgentToolset[AgentDepsT]
    instructions: str

    def get_toolset(self) -> AgentToolset[AgentDepsT] | None:
        return self.toolset

    def get_instructions(self) -> str:
        return self.instructions


def build_loom_mcp_capability(
    config: LoomMCPConfig,
    *,
    instructions: str,
    allow_runs: bool,
    require_run_approval: bool,
) -> LoomMCPCapability[AgentDepsT]:
    """Assemble the Loom capability for one agent run.

    Args:
        config: The loom-mcp endpoint and token.
        instructions: Guidance text paired with the toolset.
        allow_runs: Whether Loom agents and workflows may be run at all this
            run. When False (a headless run without edit-permission bypass,
            where nobody can answer an approval request), run tools are
            filtered out so the model never sees a tool guaranteed to dead-end.
        require_run_approval: Whether runs must be approved by the user first.
    """
    allowed_tools = LOOM_TOOL_ALLOWLIST if allow_runs else LOOM_READ_TOOLS
    if not allow_runs:
        instructions = f"{instructions.rstrip()}\n{_RUNS_UNAVAILABLE_NOTE}"
    toolset: AbstractToolset[AgentDepsT] = FilteredToolset(
        wrapped=LoomMCPToolset[AgentDepsT](config),
        filter_func=lambda _ctx, tool_def: tool_def.name in allowed_tools,
    )
    if allow_runs and require_run_approval:
        toolset = ApprovalRequiredToolset(
            wrapped=toolset,
            approval_required_func=lambda _ctx, tool_def, _args: tool_def.name in LOOM_RUN_TOOLS,
        )
    return LoomMCPCapability(toolset=toolset, instructions=instructions)
