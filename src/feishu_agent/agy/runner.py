"""Headless Google Antigravity CLI (`agy`) subprocess runner and stream-json parser."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import logging
import os
import time
from collections.abc import AsyncIterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from feishu_agent.config import Settings, build_effective_permissions
from feishu_agent.exceptions import AgyCancelledError, AgyExecutionError, AgyTimeoutError
from feishu_agent.models import (
    AgyEventType,
    AgyStreamEvent,
    AgyTurnResult,
    EffectiveFileAccess,
    EffectivePermissions,
)
from feishu_agent.protocols import StreamEventCallback

_MCP_DOC_READ_TOOLS: tuple[str, ...] = (
    "list_docs",
    "resolve_doc",
    "read_doc",
    "get_doc_outline",
    "check_approval_status",
    "get_drive_root",
    "list_drive_files",
    "search_drive_docs",
    "list_wiki_spaces",
    "list_wiki_nodes",
    "get_spreadsheet_info",
    "read_sheet",
    "find_in_sheet",
)
_MCP_DOC_WRITE_TOOLS: tuple[str, ...] = (
    "append_markdown",
    "upload_image_to_doc",
    "upload_file_to_drive",
    "create_drive_folder",
    "create_docx",
    "propose_replace_block",
    "propose_delete_blocks",
    "propose_move_drive_file",
    "propose_delete_drive_file",
    "import_file_to_sheet",
    "create_spreadsheet",
    "update_spreadsheet_title",
    "write_sheet",
    "append_sheet_rows",
    "style_sheet",
    "manage_sheet_tabs",
    "manage_sheet_dimensions",
    "manage_sheet_filter",
    "replace_in_sheet",
    "propose_delete_sheet_tab",
    "propose_delete_sheet_dimension",
)
_MCP_CHAT_IMAGE_TOOLS: tuple[str, ...] = ("send_image_to_chat",)
_MCP_LOCAL_FILE_UPLOAD_TOOLS: tuple[str, ...] = (
    "upload_image_to_doc",
    "upload_file_to_drive",
    "import_file_to_sheet",
)
_MCP_LOCAL_CONV_TOOLS: tuple[str, ...] = (
    "list_local_conversations",
    "read_local_conversation",
    "send_to_local_conversation",
)
_MCP_GOAL_TOOLS: tuple[str, ...] = (
    "start_feishu_goal",
    "schedule_feishu_alarm",
    "list_feishu_alarms",
    "cancel_feishu_alarm",
)
_MCP_SWARM_TOOLS: tuple[str, ...] = ("start_feishu_swarm",)
_MCP_GROUP_ADMIN_READ_TOOLS: tuple[str, ...] = (
    "list_managed_groups",
    "get_group_policy",
)
_MCP_GROUP_ADMIN_WRITE_TOOLS: tuple[str, ...] = (
    "update_group_policy",
    "update_group_member_role",
)

logger = logging.getLogger(__name__)

STREAM_READER_LIMIT = 4 * 1024 * 1024  # 4 MiB to handle large `init` JSON lines safely.
MAX_CAPTURED_STDERR_BYTES = 256 * 1024
MAX_SUMMARY_CHARS = 200
MAX_ERROR_STDERR_SNIPPET = 1500


def _as_opt_str(value: Any) -> str | None:
    if isinstance(value, str) and value:
        return value
    return None


def _first_str(*values: Any) -> str | None:
    for value in values:
        if isinstance(value, str) and value:
            return value
    return None


def _to_float(value: Any, *, default: float) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return default


def _to_int(value: Any, *, default: int) -> int:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return default


def _truncate_text(text: str, limit: int = MAX_SUMMARY_CHARS) -> str:
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3] + "..."


def _classify_tool_step(step_type: str | None, state: str | None = None) -> AgyEventType | None:
    if not step_type:
        return None
    lower = step_type.lower()
    is_tool_like = any(token in lower for token in ("tool", "function", "mcp"))
    if not is_tool_like:
        return None
    if any(token in lower for token in ("result", "output", "response")):
        return "tool_result"
    if (state or "").strip().upper() in ("DONE", "ERROR", "FAILED", "CANCELLED"):
        return "tool_result"
    return "tool_call"


def _shorten_path_for_status(raw_path: str) -> str:
    cleaned = (raw_path or "").strip().strip('"').strip("'")
    if not cleaned:
        return ""
    p = Path(cleaned)
    if p.parent.name and p.parent.name not in ("/", ".", ""):
        return f"{p.parent.name}/{p.name}"
    return p.name or cleaned


def _format_tool_parameters(tool_name: str, params: dict[str, Any]) -> str:
    """Extract a concise, CLI-style human-readable summary from `tool_info.parameters`."""
    if not params:
        return ""
    lower_name = (tool_name or "").strip().lower()

    if lower_name in ("run_command", "bash", "shell"):
        summary = _first_str(params.get("toolSummary"), params.get("summary"), params.get("description"))
        if summary:
            return _truncate_text(summary, 80)
        cmd = _first_str(params.get("CommandLine"), params.get("command"), params.get("cmd"))
        if cmd:
            return _truncate_text(cmd, 80)

    if lower_name == "call_mcp_tool":
        srv = _first_str(params.get("ServerName"), params.get("server_name")) or ""
        tname = _first_str(params.get("ToolName"), params.get("tool_name")) or ""
        head = f"{srv}/{tname}".strip("/")
        raw_args = params.get("Arguments") or params.get("arguments")
        args_dict: dict[str, Any] = {}
        if isinstance(raw_args, dict):
            args_dict = raw_args
        elif isinstance(raw_args, str) and raw_args.strip().startswith("{"):
            try:
                parsed = json.loads(raw_args)
                if isinstance(parsed, dict):
                    args_dict = parsed
            except json.JSONDecodeError:
                pass
        hint = _first_str(
            args_dict.get("target_or_alias"),
            args_dict.get("query"),
            args_dict.get("local_image_path"),
            args_dict.get("title"),
            args_dict.get("conversation_id"),
            args_dict.get("file_name"),
            args_dict.get("folder_token"),
        )
        if hint and ("/" in hint or "\\" in hint):
            hint = _shorten_path_for_status(hint)
        if head and hint:
            return _truncate_text(f"{head} ({hint})", 88)
        return _truncate_text(head, 88)

    if lower_name in (
        "read_file",
        "view_file",
        "write_file",
        "write_to_file",
        "edit_file",
        "replace_file_content",
        "multi_replace_file_content",
        "sed_file",
        "notebook_edit",
    ):
        raw_path = _first_str(
            params.get("Path"),
            params.get("TargetFile"),
            params.get("AbsolutePath"),
            params.get("path"),
            params.get("file_path"),
        )
        if raw_path:
            return _truncate_text(_shorten_path_for_status(raw_path), 80)

    if lower_name in ("grep_search", "find_by_name", "list_dir"):
        val = _first_str(
            params.get("Query"),
            params.get("Pattern"),
            params.get("DirectoryPath"),
            params.get("SearchPath"),
        )
        if val:
            if "/" in val and lower_name == "list_dir":
                val = _shorten_path_for_status(val)
            return _truncate_text(val, 80)

    if lower_name in ("search_web", "read_url_content", "open_browser_url"):
        val = _first_str(params.get("query"), params.get("Url"), params.get("url"))
        if val:
            return _truncate_text(val, 80)

    if lower_name == "swarm":
        action = _first_str(params.get("action")) or ""
        name = _first_str(params.get("name")) or ""
        title = _first_str(params.get("title")) or ""
        model = _first_str(params.get("model")) or ""
        if action == "title" and title:
            return _truncate_text(f"命名「{title}」", 80)
        if action == "add" and name:
            ws = _first_str(params.get("workspace"))
            ws_hint = f" [{ws}]" if ws and ws != "inherit" else ""
            return _truncate_text(f"新增成员 @{name}{ws_hint}", 80)
        if action == "kill" and name:
            return _truncate_text(f"移除成员 @{name}", 80)
        if action == "model" and (name or model):
            target = f"@{name}" if name else "成员"
            return _truncate_text(f"切换 {target} 模型 → {model}", 80)
        if action:
            return _truncate_text(action, 80)

    if lower_name == "read_board":
        since = params.get("since")
        if isinstance(since, int) and since > 0:
            return f"since #{since}"
        return "查看留言板"

    if lower_name == "post_message":
        text = _first_str(params.get("text"), params.get("message"))
        if text:
            return _truncate_text(text, 80)

    if lower_name == "invoke_subagent":
        role = _first_str(params.get("Role"), params.get("TypeName"))
        if role:
            return _truncate_text(role, 80)

    if lower_name == "generate_image":
        val = _first_str(params.get("ImageName"), params.get("Prompt"))
        if val:
            return _truncate_text(val, 80)

    generic = _first_str(
        params.get("toolSummary"),
        params.get("summary"),
        params.get("title"),
        params.get("query"),
        params.get("Path"),
        params.get("CommandLine"),
    )
    return _truncate_text(generic, 80) if generic else ""


def _humanize_non_tool_step(step_type: str | None, state: str | None) -> str:
    low_type = (step_type or "").strip().lower()
    up_state = (state or "").strip().upper()
    if not low_type:
        return ""
    if low_type in ("user_input", "system_message"):
        return ""
    if "thinking" in low_type:
        return "思考中..."
    if low_type == "agent_response":
        if up_state == "DONE":
            return "规划完成，准备下一步..."
        return "正在思考与规划..."
    if "checkpoint" in low_type or "compact" in low_type:
        return "上下文压缩完成" if up_state == "DONE" else "正在压缩上下文..."
    if up_state:
        return f"{step_type} ({state})"
    return step_type or ""


def _extract_step_summary(step: dict[str, Any]) -> str:
    nested_dicts = [
        step.get(key)
        for key in ("tool_info", "tool_call", "tool_use", "tool_result", "tool", "metadata")
        if isinstance(step.get(key), dict)
    ]

    tool_name = _first_str(
        step.get("tool_name"),
        step.get("name"),
        *(d.get("tool_name") for d in nested_dicts),
        *(d.get("name") for d in nested_dicts),
    )

    param_detail = ""
    tool_info = step.get("tool_info")
    if isinstance(tool_info, dict) and isinstance(tool_info.get("parameters"), dict):
        param_detail = _format_tool_parameters(tool_name or "", tool_info["parameters"])

    detail = param_detail or _first_str(
        step.get("summary"),
        step.get("title"),
        step.get("description"),
        step.get("message"),
        step.get("command"),
        *(d.get("summary") for d in nested_dicts),
        *(d.get("message") for d in nested_dicts),
        *(d.get("status") for d in nested_dicts),
    )

    if tool_name and detail and detail != tool_name:
        return _truncate_text(f"{tool_name}: {detail}")
    if tool_name:
        return _truncate_text(tool_name)
    if detail:
        return _truncate_text(detail)

    return _humanize_non_tool_step(_as_opt_str(step.get("step_type")), _as_opt_str(step.get("state")))


def parse_stream_json_line(line: str) -> AgyStreamEvent | None:
    """Parse a single NDJSON line emitted by `agy --output-format stream-json`.

    Blank lines and non-JSON noise return ``None``.
    """
    stripped = line.strip()
    if not stripped:
        return None

    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError:
        return None

    if not isinstance(payload, dict):
        return None

    event_name = payload.get("event")
    if not isinstance(event_name, str) or not event_name:
        return None

    if event_name == "init":
        init_data = payload.get("init") if isinstance(payload.get("init"), dict) else {}
        conversation_id = _first_str(
            payload.get("conversation_id"),
            init_data.get("conversation_id"),
        )
        return AgyStreamEvent(
            event_type="init",
            conversation_id=conversation_id,
            raw=payload,
        )

    if event_name == "step_update":
        step = payload.get("step_update") if isinstance(payload.get("step_update"), dict) else {}
        conversation_id = _first_str(
            step.get("conversation_id"),
            payload.get("conversation_id"),
        )
        step_type = _as_opt_str(step.get("step_type"))
        state = _as_opt_str(step.get("state"))
        text_delta = step.get("text_delta")

        # Never expose chain-of-thought deltas as user-visible text_delta events.
        if step_type and "thinking" in step_type.lower():
            return AgyStreamEvent(
                event_type="status",
                conversation_id=conversation_id,
                text=_extract_step_summary(step),
                step_type=step_type,
                state=state,
                raw=payload,
            )

        if isinstance(text_delta, str) and text_delta != "":
            return AgyStreamEvent(
                event_type="text_delta",
                conversation_id=conversation_id,
                text=text_delta,
                step_type=step_type,
                state=state,
                raw=payload,
            )

        tool_event_type = _classify_tool_step(step_type, state)
        if tool_event_type is not None:
            return AgyStreamEvent(
                event_type=tool_event_type,
                conversation_id=conversation_id,
                text=_extract_step_summary(step),
                step_type=step_type,
                state=state,
                raw=payload,
            )

        return AgyStreamEvent(
            event_type="status",
            conversation_id=conversation_id,
            text=_extract_step_summary(step),
            step_type=step_type,
            state=state,
            raw=payload,
        )

    if event_name == "result":
        result_data = payload.get("result") if isinstance(payload.get("result"), dict) else payload
        conversation_id = _first_str(
            result_data.get("conversation_id"),
            payload.get("conversation_id"),
        )
        response_val = result_data.get("response")
        response_text = response_val if isinstance(response_val, str) else ""
        return AgyStreamEvent(
            event_type="result",
            conversation_id=conversation_id,
            text=response_text,
            raw=result_data,
        )

    if event_name == "error":
        raw_error = payload.get("error")
        if isinstance(raw_error, dict):
            error_text = (
                _first_str(
                    raw_error.get("message"),
                    raw_error.get("error"),
                    raw_error.get("detail"),
                    raw_error.get("reason"),
                    payload.get("message"),
                )
                or ""
            )
            conversation_id = _first_str(
                raw_error.get("conversation_id"),
                payload.get("conversation_id"),
            )
            raw_dict = raw_error
        else:
            error_text = _first_str(raw_error, payload.get("message")) or ""
            conversation_id = _as_opt_str(payload.get("conversation_id"))
            raw_dict = payload
        return AgyStreamEvent(
            event_type="error",
            conversation_id=conversation_id,
            text=error_text,
            raw=raw_dict,
        )

    # Defensive fallback for any future or auxiliary event types.
    return AgyStreamEvent(
        event_type="status",
        conversation_id=_as_opt_str(payload.get("conversation_id")),
        text=_first_str(payload.get("message"), event_name) or "",
        raw=payload,
    )


def build_sanitized_env(
    base_env: Mapping[str, str],
    strip_prefixes: Sequence[str],
) -> dict[str, str]:
    """Return a copy of ``base_env`` with secret prefixes stripped (case-insensitive)."""
    normalized = tuple(prefix.upper() for prefix in strip_prefixes if prefix)
    if not normalized:
        return dict(base_env)
    return {
        key: value
        for key, value in base_env.items()
        if not key.upper().startswith(normalized)
    }


async def _iter_lines(stream: asyncio.StreamReader) -> AsyncIterator[str]:
    """Yield decoded lines from an asyncio StreamReader, surviving lines larger than limit."""
    buffer = bytearray()
    while True:
        try:
            chunk = await stream.readuntil(b"\n")
        except asyncio.IncompleteReadError as exc:
            if exc.partial:
                buffer.extend(exc.partial)
            if buffer:
                yield buffer.decode("utf-8", errors="replace")
                buffer.clear()
            break
        except asyncio.LimitOverrunError as exc:
            # Drain buffered bytes when a single NDJSON line exceeds STREAM_READER_LIMIT.
            buffer.extend(await stream.readexactly(exc.consumed))
            continue

        buffer.extend(chunk)
        yield buffer.decode("utf-8", errors="replace")
        buffer.clear()


async def _drain_stream(stream: asyncio.StreamReader, max_bytes: int) -> str:
    """Drain a stream completely to EOF while capping retained memory."""
    kept = bytearray()
    truncated = False
    while True:
        chunk = await stream.read(65536)
        if not chunk:
            break
        remaining = max_bytes - len(kept)
        if remaining > 0:
            kept.extend(chunk[:remaining])
            if len(chunk) > remaining:
                truncated = True
        else:
            truncated = True
    text = kept.decode("utf-8", errors="replace")
    if truncated:
        text += "\n... [stderr truncated]"
    return text


async def _terminate_process(
    proc: asyncio.subprocess.Process,
    *,
    grace_seconds: float,
) -> None:
    """Terminate a subprocess cleanly with SIGTERM, escalating to SIGKILL after grace period."""
    if proc.returncode is not None:
        return
    try:
        proc.terminate()
    except ProcessLookupError:
        return

    try:
        await asyncio.wait_for(proc.wait(), timeout=grace_seconds)
        return
    except TimeoutError:
        pass

    if proc.returncode is None:
        try:
            proc.kill()
        except ProcessLookupError:
            return
        await proc.wait()


class AgyRunner:
    """Headless Google Antigravity CLI (`agy`) executor implementing ``AgyRunnerProtocol``."""

    _wall_timeout_grace_seconds: float = 15.0
    _terminate_grace_seconds: float = 3.0

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def build_command(
        self,
        *,
        prompt: str,
        conversation_id: str | None = None,
        model: str | None = None,
        binary: str | None = None,
        allow_slash_commands: bool = False,
        timeout_seconds: int | None = None,
        permissions: EffectivePermissions | None = None,
        workspace_path: Path | None = None,
        file_access: EffectiveFileAccess | None = None,
    ) -> list[str]:
        """Build the exact `agy` CLI argv list for a single headless turn."""
        agy_cfg = self.settings.agy
        effective_binary = (binary or agy_cfg.binary).strip() or agy_cfg.binary
        cmd: list[str] = [effective_binary]

        group_restricted = bool(
            file_access is not None
            and (file_access.enforced_by_group or file_access.restrict_to_allowed_dirs)
        )
        is_group_turn = bool(file_access is not None and file_access.is_group_turn)

        is_unrestricted_admin = (not group_restricted) and (
            permissions is None
            or (
                permissions.is_admin
                and permissions.can_use_local_files
                and permissions.can_run_commands
                and permissions.can_access_feishu_docs
                and permissions.can_write_feishu_docs
                and permissions.can_use_local_conversations
                and permissions.can_manage_goals
                and permissions.can_use_swarm
            )
        )

        # Resolve effective capabilities and allowed directories for restricted turns
        eff_perms: EffectivePermissions = (
            permissions if permissions is not None else build_effective_permissions("admin")
        )
        if file_access is not None:
            can_read_files = bool(file_access.can_read_files and eff_perms.can_use_local_files)
            can_write_files = bool(
                file_access.can_write_files and can_read_files and eff_perms.can_use_local_files
            )
            can_run_commands = bool(file_access.can_run_commands and eff_perms.can_run_commands)
            effective_scope = file_access.scope
        else:
            can_read_files = bool(eff_perms.can_use_local_files)
            can_write_files = can_read_files
            can_run_commands = bool(eff_perms.can_run_commands)
            effective_scope = "workspace_rw" if can_read_files else "none"

        resolved_allowed_dirs: list[str] = []
        if file_access is not None and file_access.allowed_dirs:
            resolved_allowed_dirs = list(
                dict.fromkeys(
                    str(Path(d).expanduser().resolve())
                    for d in file_access.allowed_dirs
                    if str(d or "").strip()
                )
            )
        elif workspace_path is not None:
            resolved_allowed_dirs = [str(Path(workspace_path).expanduser().resolve())]

        primary_ws_str = ""
        if file_access is not None and file_access.primary_workspace:
            primary_ws_str = str(Path(file_access.primary_workspace).expanduser().resolve())
        elif workspace_path is not None:
            primary_ws_str = str(Path(workspace_path).expanduser().resolve())
        elif resolved_allowed_dirs:
            primary_ws_str = resolved_allowed_dirs[0]

        if is_unrestricted_admin:
            if agy_cfg.sandbox:
                cmd.append("--sandbox")

            if agy_cfg.mode:
                cmd.extend(["--mode", agy_cfg.mode])

            if agy_cfg.dangerously_skip_permissions:
                cmd.append("--dangerously-skip-permissions")

            seen_dirs: set[str] = set()
            for raw_dir in agy_cfg.add_dirs:
                cleaned_dir = (raw_dir or "").strip()
                if not cleaned_dir:
                    continue
                resolved_dir = str(Path(cleaned_dir).expanduser().resolve())
                if resolved_dir not in seen_dirs:
                    seen_dirs.add(resolved_dir)
                    cmd.extend(["--add-dir", resolved_dir])
        else:
            # Never pass --dangerously-skip-permissions or host-wide agy.add_dirs for restricted turns.
            if not can_read_files:
                if agy_cfg.sandbox and can_run_commands:
                    cmd.append("--sandbox")
                cmd.extend(["--mode", "plan"])
            elif not can_write_files:
                cmd.extend(["--mode", "plan"])
            elif not can_run_commands:
                cmd.extend(["--mode", "accept-edits"])
            else:
                if agy_cfg.sandbox:
                    cmd.append("--sandbox")
                safe_mode = (
                    agy_cfg.mode
                    if agy_cfg.mode in ("accept-edits", "plan")
                    else "accept-edits"
                )
                cmd.extend(["--mode", safe_mode])

            if can_read_files:
                for allowed_dir in resolved_allowed_dirs:
                    if allowed_dir != primary_ws_str:
                        cmd.extend(["--add-dir", allowed_dir])

        effective_timeout = (
            timeout_seconds
            if timeout_seconds is not None and timeout_seconds >= 0
            else agy_cfg.timeout_seconds
        )
        cmd.extend(["--output-format", "stream-json"])
        cmd.extend(["--print-timeout", f"{effective_timeout}s"])

        if agy_cfg.disable_slash_commands and not allow_slash_commands:
            cmd.append("--disable-slash-commands")

        if is_unrestricted_admin:
            raw_allows: list[str] = [f"mcp({agy_cfg.mcp_server_name}/*)"]
            if agy_cfg.allow_all_local_files:
                raw_allows.extend(
                    [
                        "read_file(*)",
                        "write_file(*)",
                        "command(*)",
                        "read_url(*)",
                        "execute_url(*)",
                    ]
                )
            for rule in agy_cfg.extra_permission_allows:
                cleaned_rule = (rule or "").strip()
                if cleaned_rule:
                    raw_allows.append(cleaned_rule)
            dedup_allows = list(dict.fromkeys(raw_allows))

            perms_block: dict[str, Any] = {
                "allow": dedup_allows,
            }
            if is_group_turn:
                # Never permit group turns (even unrestricted admin turns) to mutate group policies
                # via MCP; group policies must be edited from P2P private chat or interactive cards.
                perms_block["deny"] = [
                    f"mcp({agy_cfg.mcp_server_name}/{t})"
                    for t in _MCP_GROUP_ADMIN_WRITE_TOOLS
                ]
            settings_override: dict[str, Any] = {
                "permissions": perms_block,
            }
        else:
            mcp_srv = agy_cfg.mcp_server_name
            raw_allows = []
            raw_denies: list[str] = ["execute_url(*)", "download_url(*)"]
            if not can_read_files and not can_run_commands:
                raw_denies.append("read_url(*)")

            if can_read_files:
                for allowed_dir in resolved_allowed_dirs:
                    raw_allows.append(f"read_file({allowed_dir})")
                if can_write_files:
                    for allowed_dir in resolved_allowed_dirs:
                        raw_allows.append(f"write_file({allowed_dir})")
                else:
                    raw_denies.append("write_file(*)")
            else:
                raw_denies.extend(["read_file(*)", "write_file(*)"])

            if can_run_commands:
                raw_allows.append("command(*)")
            else:
                raw_denies.append("command(*)")

            allow_mcp_srv = (
                eff_perms.has_any_mcp_capability
                or eff_perms.can_admin_commands
                or can_read_files
            )
            if allow_mcp_srv:
                raw_allows.append(f"mcp({mcp_srv}/*)")
                if not eff_perms.can_access_feishu_docs:
                    raw_denies.extend(f"mcp({mcp_srv}/{t})" for t in _MCP_DOC_READ_TOOLS)
                if not eff_perms.can_write_feishu_docs:
                    # Always deny every doc/drive/sheet write tool (including `manage_sheet_filter`) at
                    # CLI layer so a prompt-injected non-admin cannot invoke destructive actions with an
                    # empty turn_token.
                    raw_denies.extend(f"mcp({mcp_srv}/{t})" for t in _MCP_DOC_WRITE_TOOLS)
                if not can_read_files:
                    raw_denies.extend(f"mcp({mcp_srv}/{t})" for t in _MCP_CHAT_IMAGE_TOOLS)
                    raw_denies.extend(f"mcp({mcp_srv}/{t})" for t in _MCP_LOCAL_FILE_UPLOAD_TOOLS)
                elif effective_scope == "workspace_ro" or not can_write_files:
                    # In read-only file scope, deny local file/image upload/import MCP tools.
                    # `send_image_to_chat` stays gated strictly to `allowed_dirs` + turn media by MCP.
                    raw_denies.extend(f"mcp({mcp_srv}/{t})" for t in _MCP_LOCAL_FILE_UPLOAD_TOOLS)
                if not eff_perms.can_use_local_conversations or group_restricted:
                    raw_denies.extend(f"mcp({mcp_srv}/{t})" for t in _MCP_LOCAL_CONV_TOOLS)
                if not eff_perms.can_manage_goals:
                    raw_denies.extend(f"mcp({mcp_srv}/{t})" for t in _MCP_GOAL_TOOLS)
                if not eff_perms.can_use_swarm:
                    raw_denies.extend(f"mcp({mcp_srv}/{t})" for t in _MCP_SWARM_TOOLS)
                if not eff_perms.can_admin_commands:
                    raw_denies.extend(f"mcp({mcp_srv}/{t})" for t in _MCP_GROUP_ADMIN_READ_TOOLS)
                    raw_denies.extend(f"mcp({mcp_srv}/{t})" for t in _MCP_GROUP_ADMIN_WRITE_TOOLS)
                elif is_group_turn:
                    raw_denies.extend(f"mcp({mcp_srv}/{t})" for t in _MCP_GROUP_ADMIN_WRITE_TOOLS)
            else:
                raw_denies.append("mcp(*)")

            dedup_allows = list(dict.fromkeys(raw_allows))
            dedup_denies = list(dict.fromkeys(raw_denies))
            settings_override = {
                # Antigravity CLI permissions engine:
                # - `strict` prompts before EVERY tool action even when an `allow` rule matches
                #   (appropriate only when zero tools are allowed, e.g. `member`).
                # - `request-review` evaluates Deny > Ask > Allow (auto-allows explicit `allow` rules
                #   while rejecting unallowed tools / other MCP servers in headless `-p` mode).
                "toolPermission": "strict" if not dedup_allows else "request-review",
                "allowNonWorkspaceAccess": False,
                "permissions": {
                    "allow": dedup_allows,
                    "deny": dedup_denies,
                },
            }

        cmd.extend(["--settings", json.dumps(settings_override, separators=(",", ":"))])

        if conversation_id:
            cmd.extend(["--conversation", conversation_id])

        effective_model = (model or agy_cfg.model).strip()
        if effective_model:
            cmd.extend(["--model", effective_model])

        effort = agy_cfg.effort.strip()
        if effort:
            cmd.extend(["--effort", effort])

        cmd.extend(["-p", prompt])
        return cmd

    async def run_turn(
        self,
        *,
        prompt: str,
        workspace_path: Path,
        conversation_id: str | None = None,
        model: str | None = None,
        binary: str | None = None,
        on_event: StreamEventCallback | None = None,
        cancel_event: asyncio.Event | None = None,
        allow_slash_commands: bool = False,
        timeout_seconds: int | None = None,
        permissions: EffectivePermissions | None = None,
        file_access: EffectiveFileAccess | None = None,
    ) -> AgyTurnResult:
        """Execute a single headless `agy` turn with streaming events, cancel, and timeout."""
        if (
            file_access is not None
            and (file_access.enforced_by_group or file_access.restrict_to_allowed_dirs)
            and file_access.primary_workspace
        ):
            ws_path = Path(file_access.primary_workspace).expanduser().resolve()
        else:
            ws_path = Path(workspace_path)
        if not ws_path.is_dir():
            raise AgyExecutionError(f"Workspace directory does not exist: {ws_path}")

        if cancel_event is not None and cancel_event.is_set():
            raise AgyCancelledError("Agy turn was cancelled before execution started.")

        effective_timeout = (
            timeout_seconds
            if timeout_seconds is not None and timeout_seconds >= 0
            else self.settings.agy.timeout_seconds
        )
        effective_binary = (binary or self.settings.agy.binary).strip() or self.settings.agy.binary
        cmd = self.build_command(
            prompt=prompt,
            conversation_id=conversation_id,
            model=model,
            binary=effective_binary,
            allow_slash_commands=allow_slash_commands,
            timeout_seconds=effective_timeout,
            permissions=permissions,
            workspace_path=ws_path,
            file_access=file_access,
        )
        sanitized_env = build_sanitized_env(os.environ, self.settings.agy.strip_env_prefixes)
        started_at = time.monotonic()

        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=str(ws_path),
                env=sanitized_env,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                limit=STREAM_READER_LIMIT,
            )
        except OSError as exc:
            raise AgyExecutionError(
                f"Failed to start agy binary '{effective_binary}': {exc}"
            ) from exc

        assert proc.stdout is not None
        assert proc.stderr is not None

        resolved_conversation_id: str | None = conversation_id
        delta_chunks: list[str] = []
        result_payload: dict[str, Any] | None = None
        error_messages: list[str] = []

        async def _dispatch_event(event: AgyStreamEvent) -> None:
            if on_event is None:
                return
            try:
                maybe_awaitable = on_event(event)
                if inspect.isawaitable(maybe_awaitable):
                    await maybe_awaitable
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Stream event callback failed for %s: %s", event.event_type, exc)

        async def _read_stdout() -> None:
            nonlocal resolved_conversation_id, result_payload
            assert proc.stdout is not None
            async for line in _iter_lines(proc.stdout):
                event = parse_stream_json_line(line)
                if event is None:
                    continue
                if event.conversation_id:
                    resolved_conversation_id = event.conversation_id
                if event.event_type == "text_delta":
                    step_type_lower = (event.step_type or "").lower()
                    if "thinking" not in step_type_lower:
                        delta_chunks.append(event.text)
                elif event.event_type == "result":
                    result_payload = event.raw
                elif event.event_type == "error" and event.text:
                    error_messages.append(event.text)
                await _dispatch_event(event)

        async def _run_io_and_wait() -> tuple[int, str]:
            assert proc.stderr is not None
            stdout_task = asyncio.create_task(_read_stdout())
            stderr_task = asyncio.create_task(
                _drain_stream(proc.stderr, MAX_CAPTURED_STDERR_BYTES)
            )
            try:
                await stdout_task
                stderr_text = await stderr_task
                returncode = await proc.wait()
                return returncode, stderr_text
            except BaseException:
                for task in (stdout_task, stderr_task):
                    if not task.done():
                        task.cancel()
                await asyncio.gather(stdout_task, stderr_task, return_exceptions=True)
                raise

        wall_timeout: float | None = (
            float(effective_timeout) + self._wall_timeout_grace_seconds
            if effective_timeout > 0
            else None
        )
        io_task = asyncio.create_task(_run_io_and_wait())
        cancel_task: asyncio.Task[bool] | None = (
            asyncio.create_task(cancel_event.wait()) if cancel_event is not None else None
        )

        wait_tasks: set[asyncio.Task[Any]] = {io_task}
        if cancel_task is not None:
            wait_tasks.add(cancel_task)

        try:
            done, _pending = await asyncio.wait(
                wait_tasks,
                timeout=wall_timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )

            if not done:
                await _terminate_process(proc, grace_seconds=self._terminate_grace_seconds)
                io_task.cancel()
                await asyncio.gather(io_task, return_exceptions=True)
                timeout_label = f"{wall_timeout:.0f}s" if wall_timeout is not None else "configured"
                raise AgyTimeoutError(
                    f"Agy turn exceeded wall-clock timeout of {timeout_label}."
                )

            if cancel_task is not None and cancel_task in done and io_task not in done:
                await _terminate_process(proc, grace_seconds=self._terminate_grace_seconds)
                io_task.cancel()
                await asyncio.gather(io_task, return_exceptions=True)
                raise AgyCancelledError("Agy turn was cancelled.")

            returncode, stderr_text = io_task.result()
        except BaseException:
            try:
                if not io_task.done():
                    await _terminate_process(proc, grace_seconds=self._terminate_grace_seconds)
                    io_task.cancel()
                    await asyncio.gather(io_task, return_exceptions=True)
            finally:
                if proc.returncode is None:
                    with contextlib.suppress(ProcessLookupError):
                        proc.kill()
            raise
        finally:
            if cancel_task is not None and not cancel_task.done():
                cancel_task.cancel()
                await asyncio.gather(cancel_task, return_exceptions=True)

        elapsed = time.monotonic() - started_at
        return self._build_turn_result(
            result_payload=result_payload,
            delta_chunks=delta_chunks,
            error_messages=error_messages,
            resolved_conversation_id=resolved_conversation_id,
            stderr_text=stderr_text,
            returncode=returncode,
            elapsed=elapsed,
        )

    def _build_turn_result(
        self,
        *,
        result_payload: dict[str, Any] | None,
        delta_chunks: list[str],
        error_messages: list[str],
        resolved_conversation_id: str | None,
        stderr_text: str,
        returncode: int,
        elapsed: float,
    ) -> AgyTurnResult:
        stderr_snippet = stderr_text.strip()
        if len(stderr_snippet) > MAX_ERROR_STDERR_SNIPPET:
            stderr_snippet = stderr_snippet[:MAX_ERROR_STDERR_SNIPPET] + "..."

        if result_payload is not None:
            raw_status = result_payload.get("status")
            status = (
                raw_status
                if isinstance(raw_status, str) and raw_status
                else ("SUCCESS" if returncode == 0 else "ERROR")
            )
            status_upper = status.upper()

            if status_upper in {"TIMEOUT", "TIMED_OUT", "DEADLINE_EXCEEDED"}:
                detail = _first_str(result_payload.get("error"), result_payload.get("response"))
                raise AgyTimeoutError(
                    f"Agy turn timed out (status={status})"
                    + (f": {detail}" if detail else ".")
                )

            if status_upper == "CANCELLED":
                raise AgyCancelledError("Agy turn reported CANCELLED status.")

            if returncode != 0 and status_upper != "SUCCESS":
                parts = [f"Agy exited with code {returncode} (status={status})"]
                if error_messages:
                    parts.append(f"errors={'; '.join(error_messages)}")
                if stderr_snippet:
                    parts.append(f"stderr={stderr_snippet}")
                raise AgyExecutionError(" | ".join(parts))

            if status_upper not in {"SUCCESS", "OK", "COMPLETED"}:
                detail = _first_str(
                    result_payload.get("error"),
                    result_payload.get("message"),
                    "; ".join(error_messages) if error_messages else None,
                    stderr_snippet or None,
                )
                raise AgyExecutionError(
                    f"Agy turn failed with status={status}"
                    + (f" | {detail}" if detail else "")
                )

            raw_response = result_payload.get("response")
            response = (
                raw_response
                if isinstance(raw_response, str) and raw_response
                else "".join(delta_chunks)
            )
            conv_id = _first_str(
                result_payload.get("conversation_id"),
                resolved_conversation_id,
            )
            usage = (
                result_payload.get("usage")
                if isinstance(result_payload.get("usage"), dict)
                else {}
            )
            return AgyTurnResult(
                conversation_id=conv_id,
                status=status,
                response=response,
                duration_seconds=_to_float(
                    result_payload.get("duration_seconds"),
                    default=elapsed,
                ),
                num_turns=_to_int(result_payload.get("num_turns"), default=1),
                usage=usage,
                stderr=stderr_text,
                returncode=returncode,
            )

        if returncode != 0:
            joined_errors = "; ".join(error_messages)
            combined_diag = f"{joined_errors}\n{stderr_snippet}".lower()
            if "print_timeout" in combined_diag or "deadline_exceeded" in combined_diag:
                detail = joined_errors or stderr_snippet
                raise AgyTimeoutError(
                    f"Agy print mode timed out (exit={returncode}): {detail}"
                )
            parts = [f"Agy exited with code {returncode} without a valid result"]
            if error_messages:
                parts.append(f"errors={joined_errors}")
            if stderr_snippet:
                parts.append(f"stderr={stderr_snippet}")
            raise AgyExecutionError(" | ".join(parts))

        if error_messages and not delta_chunks:
            raise AgyExecutionError(
                f"Agy reported error without result: {'; '.join(error_messages)}"
            )

        return AgyTurnResult(
            conversation_id=resolved_conversation_id,
            status="SUCCESS",
            response="".join(delta_chunks),
            duration_seconds=elapsed,
            num_turns=1,
            usage={},
            stderr=stderr_text,
            returncode=returncode,
        )
