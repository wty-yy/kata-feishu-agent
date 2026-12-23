"""Scoped local MCP server exposing Feishu Docx/Wiki/media tools with tiered write protection."""

from __future__ import annotations

from feishu_agent.mcp_server.server import create_mcp_server, run_mcp_server

__all__ = ["create_mcp_server", "run_mcp_server"]
