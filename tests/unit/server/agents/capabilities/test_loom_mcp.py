from __future__ import annotations

from typing import Any
from unittest.mock import Mock

import httpx
import pytest
from pydantic import SecretStr
from pydantic_ai.exceptions import ModelRetry, ToolFailed
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import ApprovalRequiredToolset, FilteredToolset

from phoenix.config import ENV_PHOENIX_AGENTS_LOOM_MCP_TOKEN, ENV_PHOENIX_AGENTS_LOOM_MCP_URL
from phoenix.server.agents.capabilities.loom_mcp import (
    LOOM_READ_TOOLS,
    LOOM_RUN_TOOLS,
    LOOM_TOOL_ALLOWLIST,
    LoomMCPToolset,
    _call_tool_with_sanitized_errors,
    build_loom_mcp_capability,
)
from phoenix.server.agents.loom.mcp import LoomMCPConfig, resolve_loom_mcp_config
from phoenix.server.agents.prompts import AgentPrompts

_TOKEN = "loom_secret_token_value"  # noqa: S105


def _config() -> LoomMCPConfig:
    # A closed port: connect attempts fail fast without leaving the host.
    return LoomMCPConfig(url="http://127.0.0.1:9/", token=SecretStr(_TOKEN))


def _tool_def(name: str) -> ToolDefinition:
    return ToolDefinition(name=name)


def _filter_allows(toolset: FilteredToolset[Any], name: str) -> bool:
    allowed = toolset.filter_func(Mock(), _tool_def(name))
    assert isinstance(allowed, bool)
    return allowed


class TestResolveConfig:
    def test_unset_url_disables_the_tools(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv(ENV_PHOENIX_AGENTS_LOOM_MCP_URL, raising=False)
        monkeypatch.setenv(ENV_PHOENIX_AGENTS_LOOM_MCP_TOKEN, _TOKEN)
        assert resolve_loom_mcp_config() is None

    def test_url_and_token_from_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(ENV_PHOENIX_AGENTS_LOOM_MCP_URL, " http://172.18.0.1:8765/ ")
        monkeypatch.setenv(ENV_PHOENIX_AGENTS_LOOM_MCP_TOKEN, _TOKEN)
        config = resolve_loom_mcp_config()
        assert config is not None
        assert config.url == "http://172.18.0.1:8765/"
        assert config.token is not None and config.token.get_secret_value() == _TOKEN
        assert _TOKEN not in repr(config)

    def test_token_is_optional(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(ENV_PHOENIX_AGENTS_LOOM_MCP_URL, "http://127.0.0.1:8765/")
        monkeypatch.delenv(ENV_PHOENIX_AGENTS_LOOM_MCP_TOKEN, raising=False)
        config = resolve_loom_mcp_config()
        assert config is not None and config.token is None


class TestToolsetComposition:
    def test_runs_with_approval_gates_only_run_tools(self) -> None:
        capability = build_loom_mcp_capability(
            _config(), instructions="instructions", allow_runs=True, require_run_approval=True
        )
        toolset = capability.get_toolset()
        assert isinstance(toolset, ApprovalRequiredToolset)
        for name in LOOM_RUN_TOOLS:
            assert toolset.approval_required_func(Mock(), _tool_def(name), {})
        for name in LOOM_READ_TOOLS:
            assert not toolset.approval_required_func(Mock(), _tool_def(name), {})
        filtered = toolset.wrapped
        assert isinstance(filtered, FilteredToolset)
        for name in LOOM_TOOL_ALLOWLIST:
            assert _filter_allows(filtered, name)

    @pytest.mark.parametrize(
        "admin_tool",
        ["loom_delete_agent", "loom_create_agent", "loom_register_tool", "loom_schedule_workflow"],
    )
    def test_admin_tools_are_never_exposed(self, admin_tool: str) -> None:
        capability = build_loom_mcp_capability(
            _config(), instructions="instructions", allow_runs=True, require_run_approval=False
        )
        toolset = capability.get_toolset()
        assert isinstance(toolset, FilteredToolset)
        assert not _filter_allows(toolset, admin_tool)

    def test_no_runs_filters_run_tools_out_and_says_so(self) -> None:
        capability = build_loom_mcp_capability(
            _config(),
            instructions=AgentPrompts().loom_tools,
            allow_runs=False,
            require_run_approval=False,
        )
        toolset = capability.get_toolset()
        assert isinstance(toolset, FilteredToolset)
        for name in LOOM_READ_TOOLS:
            assert _filter_allows(toolset, name)
        for name in LOOM_RUN_TOOLS:
            assert not _filter_allows(toolset, name)
        instructions = capability.get_instructions()
        assert instructions.startswith(AgentPrompts().loom_tools.rstrip())
        assert "<loom_runs_unavailable>" in instructions


class TestDegradeOnConnectFailure:
    async def test_unreachable_server_degrades_instead_of_raising(self) -> None:
        toolset: LoomMCPToolset[Any] = LoomMCPToolset(_config())
        async with toolset:
            assert await toolset.get_tools(Mock()) == {}
        async with toolset:
            assert await toolset.get_tools(Mock()) == {}


class TestErrorSanitization:
    @staticmethod
    def _failing_call(status_code: int) -> Any:
        async def call_tool(name: str, args: dict[str, Any], **_: Any) -> Any:
            request = httpx.Request(
                "POST", "http://127.0.0.1:8765/", headers={"Authorization": f"Bearer {_TOKEN}"}
            )
            raise httpx.HTTPStatusError(
                f"{status_code} for url with Authorization: Bearer {_TOKEN}",
                request=request,
                response=httpx.Response(status_code, request=request),
            )

        return call_tool

    @pytest.mark.parametrize("status_code", [500, 502, 429])
    async def test_retryable_status_reduces_to_status_code(self, status_code: int) -> None:
        with pytest.raises(ModelRetry) as exc_info:
            await _call_tool_with_sanitized_errors(
                Mock(), self._failing_call(status_code), "loom_list_agents", {}
            )
        assert _TOKEN not in str(exc_info.value)
        assert str(status_code) in str(exc_info.value)

    @pytest.mark.parametrize("status_code", [401, 403])
    async def test_authorization_failure_is_terminal(self, status_code: int) -> None:
        with pytest.raises(ToolFailed) as exc_info:
            await _call_tool_with_sanitized_errors(
                Mock(), self._failing_call(status_code), "loom_weave", {}
            )
        message = str(exc_info.value)
        assert _TOKEN not in message
        assert str(status_code) in message
        assert not isinstance(exc_info.value, ModelRetry)

    async def test_transport_error_reduces_to_class_name(self) -> None:
        async def call_tool(name: str, args: dict[str, Any], **_: Any) -> Any:
            raise httpx.ConnectError(f"connect failed, headers: Bearer {_TOKEN}")

        with pytest.raises(ModelRetry) as exc_info:
            await _call_tool_with_sanitized_errors(Mock(), call_tool, "loom_get_health", {})
        assert _TOKEN not in str(exc_info.value)
        assert "ConnectError" in str(exc_info.value)

    async def test_successful_call_returns_result(self) -> None:
        async def call_tool(name: str, args: dict[str, Any], **_: Any) -> Any:
            return {"ok": True}

        assert await _call_tool_with_sanitized_errors(Mock(), call_tool, "loom_get_health", {}) == {
            "ok": True
        }
