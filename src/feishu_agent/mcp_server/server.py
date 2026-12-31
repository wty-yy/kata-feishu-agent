"""Scoped local MCP server exposing Feishu Docx/Wiki/media tools with tiered write protection."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import hmac
import logging
import re
import socket
import sys
import threading
import time
from collections.abc import Awaitable
from datetime import timedelta
from pathlib import Path
from typing import Any, Literal

import httpx
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from feishu_agent.agy.conversations import LocalConversationsService
from feishu_agent.agy.runtime_info import format_iso_local
from feishu_agent.config import (
    ROLE_PRESETS,
    GroupPolicyConfig,
    Settings,
    build_effective_permissions,
    load_settings,
    normalize_group_session_scope,
    validate_group_allowed_paths,
)
from feishu_agent.exceptions import AuthorizationError, FeishuAgentError
from feishu_agent.goals import (
    DEFAULT_GOAL_INTERVAL_SECONDS,
    MAX_ALARM_DELAY_SECONDS,
    format_duration_cn,
    parse_duration_seconds,
    parse_schedule_run_at,
    resolve_goal_model_alias,
)
from feishu_agent.models import (
    ActiveTurn,
    ApprovalActionType,
    ChatSession,
    EffectivePermissions,
    MemberRole,
    PendingApproval,
)
from feishu_agent.protocols import DocsServiceProtocol
from feishu_agent.storage.store import StateStore, iso_utc, utc_now

logger = logging.getLogger(__name__)

_RASTER_IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".tif", ".tiff"}
)
_ALLOWED_IMAGE_EXTENSIONS: frozenset[str] = _RASTER_IMAGE_EXTENSIONS | {".svg"}
_BLOCKED_SENSITIVE_FILENAMES: frozenset[str] = frozenset(
    {"id_rsa", "id_ed25519", "id_ecdsa", "id_dsa", ".netrc", "config.yaml"}
)
_BLOCKED_SENSITIVE_SUFFIXES: frozenset[str] = frozenset(
    {".pem", ".key", ".p12", ".pfx", ".db", ".sqlite", ".sqlite3"}
)
_BLOCKED_SENSITIVE_ENDINGS: tuple[str, ...] = (".db-wal", ".db-shm", ".db-journal")
_GROUP_ROLE_ALIASES: dict[str, MemberRole] = {
    "admin": "admin",
    "管理员": "admin",
    "trusted_member": "trusted_member",
    "trusted": "trusted_member",
    "信任成员": "trusted_member",
    "信任": "trusted_member",
    "member": "member",
    "普通成员": "member",
    "成员": "member",
    "readonly": "readonly",
    "ro": "readonly",
    "只读成员": "readonly",
    "只读": "readonly",
}
_GROUP_CAPABILITY_ALIASES: dict[str, str] = {
    "chat": "can_chat",
    "can_chat": "can_chat",
    "files": "can_use_local_files",
    "file": "can_use_local_files",
    "local_files": "can_use_local_files",
    "can_use_local_files": "can_use_local_files",
    "cmd": "can_run_commands",
    "command": "can_run_commands",
    "commands": "can_run_commands",
    "shell": "can_run_commands",
    "can_run_commands": "can_run_commands",
    "docs": "can_access_feishu_docs",
    "doc": "can_access_feishu_docs",
    "docs_read": "can_access_feishu_docs",
    "can_access_feishu_docs": "can_access_feishu_docs",
    "docs_write": "can_write_feishu_docs",
    "doc_write": "can_write_feishu_docs",
    "write_docs": "can_write_feishu_docs",
    "can_write_feishu_docs": "can_write_feishu_docs",
    "local_conv": "can_use_local_conversations",
    "conv": "can_use_local_conversations",
    "convs": "can_use_local_conversations",
    "can_use_local_conversations": "can_use_local_conversations",
    "goals": "can_manage_goals",
    "goal": "can_manage_goals",
    "can_manage_goals": "can_manage_goals",
    "swarm": "can_use_swarm",
    "can_use_swarm": "can_use_swarm",
    "admin_cmd": "can_admin_commands",
    "admin_commands": "can_admin_commands",
    "can_admin_commands": "can_admin_commands",
}
_VALID_FILE_SCOPES: frozenset[str] = frozenset(
    {"", "none", "workspace_ro", "workspace_rw", "unrestricted"}
)
_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "::1", "::ffff:127.0.0.1"})
_STORE_CONV_REF_RE = re.compile(r"^[A-Za-z0-9_-]{6,128}$")
_LOCAL_BRIDGE_HTTP_TIMEOUT_SECONDS = 15.0
_MAX_SOURCE_LABEL_CHARS = 80


def _sanitize_source_label(source_label: str | None) -> str | None:
    """Normalize whitespace and clamp an optional cross-session prompt-echo header label."""
    cleaned = " ".join((source_label or "").split()).strip()
    if not cleaned:
        return None
    if len(cleaned) > _MAX_SOURCE_LABEL_CHARS:
        return cleaned[: _MAX_SOURCE_LABEL_CHARS - 1].rstrip() + "…"
    return cleaned


def compute_local_bridge_token(app_secret: str) -> str:
    """Derive the shared loopback-bridge auth token from `FEISHU_APP_SECRET`."""
    return hashlib.sha256(f"feishu-local-bridge:{app_secret}".encode()).hexdigest()


async def _run_on_orch_loop(
    loop: asyncio.AbstractEventLoop,
    coro: Awaitable[Any],
    *,
    timeout: float,
) -> Any:
    """Run an orchestrator coroutine on `loop` safely whether same-loop or cross-thread."""
    running_loop = asyncio.get_running_loop()
    if running_loop is loop:
        return await asyncio.wait_for(coro, timeout=timeout)
    cf_future = asyncio.run_coroutine_threadsafe(coro, loop)
    try:
        return await asyncio.wait_for(asyncio.wrap_future(cf_future), timeout=timeout)
    except TimeoutError:
        cf_future.cancel()
        raise


def _build_cross_session_source_label(
    caller_session: ChatSession | None,
    current_conv_id: str | None,
) -> str:
    """Build a sanitized prompt-echo header label for cross-session Feishu bridge delivery."""
    caller_topic = (
        (caller_session.topic_title or "").strip() if caller_session is not None else ""
    )
    if caller_topic:
        raw = f"🤖 来自会话 {caller_topic}"
    elif current_conv_id and current_conv_id.strip():
        raw = f"🤖 来自本地会话 {current_conv_id.strip()[:8]}"
    else:
        raw = "🤖 来自本地会话"
    return _sanitize_source_label(raw) or "🤖 来自本地会话"


async def _post_to_loopback_bridge(
    settings: Settings,
    *,
    chat_id: str,
    text: str,
    source_label: str,
    sender_open_id: str | None = None,
) -> dict[str, Any] | None:
    """Forward a cross-session message to the live daemon's loopback bridge (standalone stdio MCP)."""
    app_secret = (settings.secrets.app_secret or "").strip()
    if not app_secret:
        logger.warning(
            "Loopback Feishu bridge unavailable (FEISHU_APP_SECRET is empty); "
            "falling back to direct local conversation dispatch for %s.",
            chat_id,
        )
        return None

    url = f"{settings.mcp.base_url}/api/local/sessions/send"
    headers = {"X-Feishu-Agent-Token": compute_local_bridge_token(app_secret)}
    payload: dict[str, Any] = {
        "chat_id": chat_id,
        "text": text,
        "mode": "queue",
        "source_label": source_label,
    }
    if sender_open_id:
        payload["sender_open_id"] = sender_open_id

    try:
        async with httpx.AsyncClient(
            timeout=_LOCAL_BRIDGE_HTTP_TIMEOUT_SECONDS,
            trust_env=False,
        ) as client:
            resp = await client.post(url, json=payload, headers=headers)
    except (httpx.HTTPError, OSError) as exc:
        logger.warning(
            "Loopback Feishu bridge at %s unreachable (%s); "
            "falling back to direct local conversation dispatch.",
            url,
            exc,
        )
        return None

    if resp.status_code != 200:
        logger.warning(
            "Loopback Feishu bridge at %s returned HTTP %s (%s); "
            "falling back to direct local conversation dispatch.",
            url,
            resp.status_code,
            resp.text[:200],
        )
        return None

    try:
        data = resp.json()
    except ValueError as exc:
        logger.warning(
            "Loopback Feishu bridge at %s returned non-JSON body (%s); "
            "falling back to direct local conversation dispatch.",
            url,
            exc,
        )
        return None

    if not isinstance(data, dict) or data.get("ok") is not True:
        logger.warning(
            "Loopback Feishu bridge at %s returned unexpected payload; "
            "falling back to direct local conversation dispatch.",
            url,
        )
        return None
    return data


async def _post_swarm_to_loopback_bridge(
    settings: Settings,
    *,
    session_key: str,
    task_prompt: str,
    requester_open_id: str | None = None,
    reply_to_message_id: str | None = None,
    reply_in_thread: bool = False,
    source_turn_token: str = "",
) -> dict[str, Any] | None:
    """Forward a `start_feishu_swarm` request to the live daemon's loopback bridge (standalone stdio MCP)."""
    app_secret = (settings.secrets.app_secret or "").strip()
    if not app_secret:
        return None

    url = f"{settings.mcp.base_url}/api/local/sessions/swarm"
    headers = {"X-Feishu-Agent-Token": compute_local_bridge_token(app_secret)}
    payload: dict[str, Any] = {
        "session_key": session_key,
        "task_prompt": task_prompt,
        "reply_in_thread": bool(reply_in_thread),
        "source_turn_token": source_turn_token,
    }
    if requester_open_id:
        payload["requester_open_id"] = requester_open_id
    if reply_to_message_id:
        payload["reply_to_message_id"] = reply_to_message_id

    try:
        async with httpx.AsyncClient(
            timeout=_LOCAL_BRIDGE_HTTP_TIMEOUT_SECONDS,
            trust_env=False,
        ) as client:
            resp = await client.post(url, json=payload, headers=headers)
    except (httpx.HTTPError, OSError) as exc:
        logger.warning("Loopback Feishu Swarm bridge at %s unreachable: %s", url, exc)
        return None

    if resp.status_code != 200:
        logger.warning(
            "Loopback Feishu Swarm bridge at %s returned HTTP %s (%s)",
            url,
            resp.status_code,
            resp.text[:200],
        )
        return None

    try:
        data = resp.json()
    except ValueError:
        return None
    if not isinstance(data, dict) or data.get("ok") is not True:
        return None
    return data

LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
_VALID_LOG_LEVELS: dict[str, LogLevel] = {
    "DEBUG": "DEBUG",
    "INFO": "INFO",
    "WARNING": "WARNING",
    "ERROR": "ERROR",
    "CRITICAL": "CRITICAL",
}

_SERVER_INSTRUCTIONS = (
    "Scoped Feishu Cloud Docs, Spreadsheets (Sheets), Cloud Drive, Wiki & IM Image MCP server for feishu-agent.\n"
    "- Read-only tools: list_docs, resolve_doc, read_doc, get_doc_outline, check_approval_status, "
    "get_drive_root, list_drive_files, search_drive_docs, list_wiki_spaces, list_wiki_nodes, "
    "get_spreadsheet_info, read_sheet, find_in_sheet.\n"
    "- Low-risk additive/direct writes (execute directly): append_markdown, upload_image_to_doc, "
    "send_image_to_chat, start_feishu_swarm, start_feishu_goal, schedule_feishu_alarm, list_feishu_alarms, cancel_feishu_alarm, "
    "create_drive_folder, upload_file_to_drive, create_docx, "
    "import_file_to_sheet (import local .xlsx/.xls/.csv into a native Feishu Spreadsheet via Drive Import), "
    "create_spreadsheet, update_spreadsheet_title, write_sheet, append_sheet_rows, style_sheet, "
    "manage_sheet_tabs, manage_sheet_dimensions, manage_sheet_filter, replace_in_sheet. "
    "Pass the turn_token from the user prompt "
    "when available for audit attribution. upload_image_to_doc accepts images inside configured workspaces "
    "or media_dir; upload_file_to_drive uploads local files (images, PDFs, docs, archives, <=200MB) directly "
    "into a Feishu Cloud Drive folder with optional remote `file_name` rename; send_image_to_chat requires a "
    "valid turn_token and sends a raster image (PNG/JPEG/GIF/WebP/BMP/TIFF, "
    "<=10MB) directly into the active Feishu chat/thread; start_feishu_swarm launches a native persistent ACP "
    "Swarm (with the live Feishu Swarm board card and auto collaboration graph) when the user asks in natural "
    "language to use Swarm collaboration without typing `/swarm`; start_feishu_goal is the DEFAULT tool for ongoing task "
    "supervision and asynchronous follow-ups until completion (visible bottom Goal check-in cards with live control buttons); "
    "schedule_feishu_alarm is for explicit timed reminders and clock-based/fixed-schedule alarms (survives restarts).\n"
    "- High-risk edits (tiered approval required): propose_replace_block, propose_delete_blocks, "
    "propose_move_drive_file, propose_delete_drive_file, propose_delete_sheet_tab, propose_delete_sheet_dimension. "
    "These MUST include a valid turn_token, NEVER mutate the doc/drive/sheet immediately, and return "
    "status='pending_approval' with an approval_id. Never claim a proposed edit/move/deletion has been applied "
    "until the user confirms in Feishu.\n"
    "- Local Antigravity CLI & App conversations (when enabled — use ONLY when the user explicitly asks "
    "to inspect or message another conversation/tmux pane; solve normal tasks directly yourself): "
    "list_local_conversations (also reports live `tmux_pane` when open in tmux), read_local_conversation, "
    "send_to_local_conversation (defaults to non-blocking `wait=False, delivery='auto'`: injects directly "
    "into the target conversation's live tmux pane if open, routes through the Feishu bridge when targeting "
    "a Feishu-bound conversation so both prompt and reply render in Feishu, else spawns a detached background "
    "process so long tasks never hit MCP timeouts or abort the target session; use `wait=True` / `delivery='sync'` "
    "only for tiny quick replies).\n"
    "- Admin group access-control plane: list_managed_groups, get_group_policy (read-only for admins), "
    "update_group_policy, update_group_member_role (STRICTLY P2P private-chat admin turns with a valid "
    "turn_token — rejected on all group turns and for non-admins)."
)


def _normalize_log_level(level: str) -> LogLevel:
    return _VALID_LOG_LEVELS.get((level or "INFO").strip().upper(), "INFO")


def configure_stderr_logging(log_level: str = "INFO") -> None:
    """Force Python logging (including third-party loggers like lark_oapi) strictly to stderr.

    MCP over stdio reserves stdout exclusively for JSON-RPC frames; any stray stdout
    logging corrupts the protocol stream.
    """
    level_name = _normalize_log_level(log_level)
    logging.basicConfig(
        level=level_name,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
        force=True,
    )
    all_loggers: list[logging.Logger] = [logging.getLogger()]
    for existing in list(logging.Logger.manager.loggerDict.values()):
        if isinstance(existing, logging.Logger):
            all_loggers.append(existing)
    for log_obj in all_loggers:
        for handler in log_obj.handlers:
            if isinstance(handler, logging.StreamHandler) and handler.stream is sys.stdout:
                handler.setStream(sys.stderr)


def _is_turn_file_scope_enforced(active_turn: ActiveTurn | None) -> bool:
    if active_turn is None:
        return False
    return (active_turn.file_scope or "").strip() in ("none", "workspace_ro", "workspace_rw")


def _enforce_turn_file_scope(
    store: StateStore,
    active_turn: ActiveTurn | None,
    *,
    action: str,
    target: str = "",
    allow_in_workspace_ro: bool = False,
) -> None:
    """Enforce per-group file_scope restrictions on local-file MCP tools."""
    if active_turn is None:
        return
    scope = (active_turn.file_scope or "").strip()
    if scope == "none":
        store.append_audit_log(
            actor_open_id=active_turn.requester_open_id,
            chat_id=active_turn.chat_id,
            action=action,
            target=target,
            status="denied",
            detail={"reason": "group_file_scope:none", "file_scope": scope},
        )
        raise ToolError(
            f"Permission denied: group file_scope is 'none'; local file tool '{action}' is blocked."
        )
    if scope == "workspace_ro" and not allow_in_workspace_ro:
        store.append_audit_log(
            actor_open_id=active_turn.requester_open_id,
            chat_id=active_turn.chat_id,
            action=action,
            target=target,
            status="denied",
            detail={"reason": "group_file_scope:workspace_ro", "file_scope": scope},
        )
        raise ToolError(
            f"Permission denied: group file_scope is 'workspace_ro' (read-only); "
            f"local file tool '{action}' is blocked."
        )


def _enforce_no_local_conv_under_file_scope(
    store: StateStore,
    active_turn: ActiveTurn | None,
    *,
    action: str,
    target: str = "",
) -> None:
    """Deny host-wide local conversation tools during file_scope-restricted turns."""
    if active_turn is None or not _is_turn_file_scope_enforced(active_turn):
        return
    scope = (active_turn.file_scope or "").strip()
    store.append_audit_log(
        actor_open_id=active_turn.requester_open_id,
        chat_id=active_turn.chat_id,
        action=action,
        target=target,
        status="denied",
        detail={
            "reason": f"group_file_scope:{scope}:local_conversations_blocked",
            "file_scope": scope,
        },
    )
    raise ToolError(
        f"Permission denied: group file_scope '{scope}' disables local conversation "
        f"tool '{action}' to prevent cross-session sandbox escape."
    )


def _is_group_active_turn(turn: ActiveTurn) -> bool:
    """Return True unless `turn` is explicitly an unrestricted non-thread P2P turn (fail-closed)."""
    if (turn.chat_type or "").strip().lower() != "p2p":
        return True
    return bool(
        "::thread::" in turn.chat_id
        or turn.reply_in_thread
        or _is_turn_file_scope_enforced(turn)
    )


def _update_delta_lists(
    override: dict[str, Any],
    *,
    add_key: str,
    remove_key: str,
    item: str,
    mode: Literal["add", "remove", "clear"],
) -> None:
    """Maintain `*_add` / `*_remove` delta lists in a group policy runtime override."""
    add_list = [str(x).strip() for x in (override.get(add_key) or []) if str(x).strip()]
    rem_list = [str(x).strip() for x in (override.get(remove_key) or []) if str(x).strip()]
    add_list = [x for x in add_list if x != item]
    rem_list = [x for x in rem_list if x != item]
    if mode == "add":
        add_list.append(item)
    elif mode == "remove":
        rem_list.append(item)
    if add_list:
        override[add_key] = add_list
    else:
        override.pop(add_key, None)
    if rem_list:
        override[remove_key] = rem_list
    else:
        override.pop(remove_key, None)


def _allowed_local_roots(
    settings: Settings,
    *,
    active_turn: ActiveTurn | None = None,
) -> list[Path]:
    """Return canonical allowed root directories for local file/image uploads.

    When bound to a file-scope-enforced turn (`none`, `workspace_ro`, `workspace_rw`),
    strictly confine access to `active_turn.allowed_paths` (or the turn workspace if empty)
    and that turn's dedicated media folder (`media_dir/<turn_token>`).
    When bound to an active Feishu turn without file_scope override, scope to the turn's
    workspace and turn media folder.
    When invoked locally without a turn_token, confine to configured workspaces
    and the configured media directory.
    """
    media_root = settings.resolved_media_dir.resolve()
    if active_turn is not None:
        scope = (active_turn.file_scope or "").strip()
        if scope == "none":
            return []

        roots: list[Path] = []
        if scope in ("workspace_ro", "workspace_rw") and active_turn.allowed_paths:
            for raw_p in active_turn.allowed_paths:
                cleaned = str(raw_p or "").strip()
                if not cleaned:
                    continue
                try:
                    roots.append(Path(cleaned).expanduser().resolve())
                except OSError:
                    continue
        if not roots:
            try:
                ws_root = settings.resolve_workspace_path(active_turn.workspace_name).resolve()
                roots.append(ws_root)
            except AuthorizationError as exc:
                raise ToolError(str(exc)) from exc

        turn_media_root = (media_root / active_turn.turn_token).resolve()
        if turn_media_root != media_root and turn_media_root.is_relative_to(media_root):
            roots.append(turn_media_root)

        deduped: list[Path] = []
        seen: set[Path] = set()
        for r in roots:
            if r not in seen:
                seen.add(r)
                deduped.append(r)
        return deduped

    roots = [
        settings.resolve_workspace_path(ws_name).resolve()
        for ws_name in settings.workspaces.items
    ]
    roots.append(media_root)
    return roots


def _allowed_chat_image_roots(
    settings: Settings,
    *,
    active_turn: ActiveTurn,
) -> list[Path]:
    """Return canonical allowed root directories for `send_image_to_chat`."""
    candidates: list[Path] = _allowed_local_roots(settings, active_turn=active_turn)
    for raw_app_dir in settings.conversations.app_data_dirs:
        cleaned = (raw_app_dir or "").strip()
        if not cleaned:
            continue
        try:
            brain_dir = (Path(cleaned).expanduser() / "brain").resolve()
            candidates.append(brain_dir)
        except OSError:
            continue
    for raw_extra in settings.feishu.send_image_allowed_dirs:
        cleaned = (raw_extra or "").strip()
        if not cleaned:
            continue
        try:
            candidates.append(Path(cleaned).expanduser().resolve())
        except OSError:
            continue

    deduped: list[Path] = []
    seen: set[Path] = set()
    for root in candidates:
        if root not in seen:
            seen.add(root)
            deduped.append(root)
    return deduped


def _has_valid_image_magic(path: Path, *, allow_svg: bool = True) -> bool:
    """Verify file extension and magic bytes match a supported image format."""
    suffix = path.suffix.lower()
    allowed_exts = _ALLOWED_IMAGE_EXTENSIONS if allow_svg else _RASTER_IMAGE_EXTENSIONS
    if suffix not in allowed_exts:
        return False

    try:
        with path.open("rb") as fh:
            header = fh.read(512)
    except OSError:
        return False

    if not header:
        return False

    if suffix == ".svg":
        if b"\x00" in header:
            return False
        text = header.decode("utf-8", errors="ignore").lstrip("\ufeff \t\r\n")
        lowered = text.lower()
        return lowered.startswith("<svg") or (
            lowered.startswith(("<?xml", "<!doctype svg", "<!--")) and "<svg" in lowered
        )

    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        return True
    if header.startswith(b"\xff\xd8\xff"):
        return True
    if header.startswith((b"GIF87a", b"GIF89a")):
        return True
    if len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WEBP":
        return True
    if header.startswith(b"BM"):
        return True
    return header.startswith((b"II*\x00", b"MM\x00*"))


def _resolve_turn_permissions(active_turn: ActiveTurn) -> EffectivePermissions:
    if active_turn.permissions is not None:
        return active_turn.permissions
    return build_effective_permissions(active_turn.role)


def _is_admin_turn(active_turn: ActiveTurn | None) -> bool:
    if active_turn is None:
        return True
    return _resolve_turn_permissions(active_turn).is_admin


def _require_turn_permission(
    store: StateStore,
    active_turn: ActiveTurn | None,
    *,
    capability: str,
    action: str,
    target: str = "",
) -> None:
    """Enforce per-member RBAC capability on Feishu turns (no-op for standalone local CLI)."""
    if active_turn is None:
        return
    perms = _resolve_turn_permissions(active_turn)
    if getattr(perms, capability, False):
        return
    store.append_audit_log(
        actor_open_id=active_turn.requester_open_id,
        chat_id=active_turn.chat_id,
        action=action,
        target=target,
        status="denied",
        detail={
            "reason": f"missing_capability:{capability}",
            "role": active_turn.role,
        },
    )
    raise ToolError(
        f"Permission denied: role '{active_turn.role}' does not have '{capability}' "
        f"permission for '{action}'."
    )


def _resolve_actor_for_tool(
    store: StateStore,
    turn_token: str,
    *,
    action: str,
    target: str = "",
    capability: str | None = None,
) -> tuple[str, str, ActiveTurn | None]:
    """Validate optional `turn_token` and enforce RBAC capability when bound to a Feishu turn."""
    clean_token = (turn_token or "").strip()
    if not clean_token:
        return "local_mcp", "", None
    turn = store.get_active_turn(clean_token)
    if turn is None:
        store.append_audit_log(
            actor_open_id="unknown",
            chat_id="",
            action=action,
            target=target,
            status="rejected",
            detail={"reason": "invalid_or_expired_turn_token"},
        )
        raise ToolError("Refused: provided turn_token is invalid or expired.")
    if capability:
        _require_turn_permission(
            store,
            turn,
            capability=capability,
            action=action,
            target=target,
        )
    return turn.requester_open_id, turn.chat_id, turn


def _validate_local_image_path(
    settings: Settings,
    local_image_path: str,
    *,
    active_turn: ActiveTurn | None = None,
    allowed_roots: list[Path] | None = None,
    allow_svg: bool = True,
) -> Path:
    raw = (local_image_path or "").strip()
    if not raw:
        raise ToolError("local_image_path must not be empty.")

    try:
        candidate = Path(raw).expanduser().resolve()
    except OSError as exc:
        raise ToolError(f"Invalid local_image_path '{local_image_path}': {exc}") from exc

    scope_enforced = _is_turn_file_scope_enforced(active_turn)
    enforce_roots = (
        (not settings.agy.allow_all_local_files)
        or (active_turn is not None and not _is_admin_turn(active_turn))
        or scope_enforced
    )
    if enforce_roots:
        resolved_roots = (
            allowed_roots
            if allowed_roots is not None
            else _allowed_local_roots(settings, active_turn=active_turn)
        )
        is_allowed = any(
            candidate != root and candidate.is_relative_to(root) for root in resolved_roots
        )
        if not is_allowed:
            if scope_enforced and active_turn is not None:
                raise ToolError(
                    f"Refused: group file_scope '{active_turn.file_scope}' restricts image "
                    "access strictly to the group's allowed directories or active turn media directory."
                )
            if active_turn is not None and not _is_admin_turn(active_turn):
                raise ToolError(
                    "Refused: non-admin turns may only access images inside the active workspace "
                    "or the active turn's media directory."
                )
            if allowed_roots is not None:
                raise ToolError(
                    "Refused: local_image_path must resolve inside the active workspace, "
                    "turn media directory, conversation brain directory, or feishu.send_image_allowed_dirs."
                )
            if active_turn is not None:
                raise ToolError(
                    "Refused: local_image_path must resolve inside the active turn's "
                    "configured workspace or turn media directory."
                )
            raise ToolError(
                "Refused: local_image_path must resolve inside a configured workspace "
                "or the configured media directory."
            )

    if active_turn is not None:
        media_root = settings.resolved_media_dir.resolve()
        turn_media_root = (media_root / active_turn.turn_token).resolve()
        if candidate.is_relative_to(media_root) and not candidate.is_relative_to(turn_media_root):
            raise ToolError(
                "Refused: local_image_path inside media_dir must belong to the active turn."
            )

    if not candidate.is_file():
        raise ToolError(f"Local image file does not exist or is not a regular file: {candidate}")

    if not _has_valid_image_magic(candidate, allow_svg=allow_svg):
        fmt_hint = (
            "PNG, JPEG, GIF, WebP, BMP, TIFF, SVG"
            if allow_svg
            else "PNG, JPEG, GIF, WebP, BMP, TIFF"
        )
        raise ToolError(
            f"Refused: '{candidate.name}' is not a supported image file "
            f"(allowed: {fmt_hint} with matching image signature)."
        )

    if _is_sensitive_local_file(settings, candidate):
        raise ToolError(
            f"Refused: '{candidate.name}' is a protected secret/state file and cannot be accessed."
        )

    return candidate


def _is_sensitive_local_file(settings: Settings, candidate: Path) -> bool:
    """Return True for credential/secret files, SQLite databases, or feishu-agent's own state/config."""
    name_lower = candidate.name.lower()
    if name_lower == ".env" or (name_lower.startswith(".env.") and name_lower != ".env.example"):
        return True
    if name_lower in _BLOCKED_SENSITIVE_FILENAMES:
        return True
    if candidate.suffix.lower() in _BLOCKED_SENSITIVE_SUFFIXES:
        return True
    if name_lower.endswith(_BLOCKED_SENSITIVE_ENDINGS):
        return True

    home = Path.home().expanduser().resolve()
    for sens_dir in (
        home / ".ssh",
        home / ".gnupg",
        home / ".aws",
        home / ".config" / "gcloud",
    ):
        for resolved_dir in (sens_dir, sens_dir.resolve()):
            if candidate == resolved_dir or candidate.is_relative_to(resolved_dir):
                return True

    db_path = settings.resolved_db_path.resolve()
    protected_paths = {
        db_path,
        Path(f"{db_path}-wal"),
        Path(f"{db_path}-shm"),
        Path(f"{db_path}-journal"),
        Path(f"{db_path}.oauth.lock"),
    }
    if getattr(settings, "config_path", None) is not None:
        protected_paths.add(settings.config_path.expanduser().resolve())
    return candidate in protected_paths


def _validate_local_drive_file_path(
    settings: Settings,
    local_file_path: str,
    *,
    active_turn: ActiveTurn | None = None,
) -> Path:
    """Validate a local regular file path before uploading it to Feishu Cloud Drive."""
    raw = (local_file_path or "").strip()
    if not raw:
        raise ToolError("local_file_path must not be empty.")

    try:
        candidate = Path(raw).expanduser().resolve()
    except OSError as exc:
        raise ToolError(f"Invalid local_file_path '{local_file_path}': {exc}") from exc

    scope_enforced = _is_turn_file_scope_enforced(active_turn)
    enforce_roots = (
        (not settings.agy.allow_all_local_files)
        or (active_turn is not None and not _is_admin_turn(active_turn))
        or scope_enforced
    )
    if enforce_roots:
        resolved_roots = _allowed_local_roots(settings, active_turn=active_turn)
        is_allowed = any(
            candidate != root and candidate.is_relative_to(root) for root in resolved_roots
        )
        if not is_allowed:
            if scope_enforced and active_turn is not None:
                raise ToolError(
                    f"Refused: group file_scope '{active_turn.file_scope}' restricts file "
                    "uploads strictly to the group's allowed directories or active turn media directory."
                )
            if active_turn is not None and not _is_admin_turn(active_turn):
                raise ToolError(
                    "Refused: non-admin turns may only upload files inside the active workspace "
                    "or the active turn's media directory."
                )
            if active_turn is not None:
                raise ToolError(
                    "Refused: local_file_path must resolve inside the active turn's "
                    "configured workspace or turn media directory."
                )
            raise ToolError(
                "Refused: local_file_path must resolve inside a configured workspace "
                "or the configured media directory."
            )

    if active_turn is not None:
        media_root = settings.resolved_media_dir.resolve()
        turn_media_root = (media_root / active_turn.turn_token).resolve()
        if candidate.is_relative_to(media_root) and not candidate.is_relative_to(turn_media_root):
            raise ToolError(
                "Refused: local_file_path inside media_dir must belong to the active turn."
            )

    if not candidate.is_file():
        raise ToolError(f"Local file does not exist or is not a regular file: {candidate}")

    if _is_sensitive_local_file(settings, candidate):
        raise ToolError(
            f"Refused: '{candidate.name}' is a protected secret/state file and cannot be uploaded."
        )

    return candidate


def _resolve_actor(store: StateStore, turn_token: str) -> tuple[str, str, ActiveTurn | None]:
    token = (turn_token or "").strip()
    if token:
        turn = store.get_active_turn(token)
        if turn is not None:
            return turn.requester_open_id, turn.chat_id, turn
    return "local_mcp", "", None


def _require_active_turn(
    store: StateStore,
    turn_token: str,
    *,
    action: str,
    target: str,
) -> ActiveTurn:
    token = (turn_token or "").strip()
    turn = store.get_active_turn(token) if token else None
    if turn is None:
        store.append_audit_log(
            actor_open_id="unknown",
            chat_id="",
            action=action,
            target=target,
            status="rejected",
            detail={"reason": "invalid_or_expired_turn_token"},
        )
        raise ToolError(
            f"Refused: {action} requires a valid, non-expired turn_token from an active "
            "Feishu conversation turn."
        )
    return turn


def _build_default_docs_service(settings: Settings, store: StateStore) -> DocsServiceProtocol:
    # Lazy imports so tests and callers injecting a fake DocsServiceProtocol do not
    # require lark_oapi or Feishu runtime modules at import time.
    from feishu_agent.feishu.client import LarkFeishuClient
    from feishu_agent.feishu.docs_service import FeishuDocService
    from feishu_agent.feishu.oauth import FeishuUserAuthManager

    user_auth = FeishuUserAuthManager(settings, store)
    client = LarkFeishuClient(settings, user_auth=user_auth)
    return FeishuDocService(client, settings)


def _format_approval_message(approval_id: str) -> str:
    return (
        "Staged for user approval in Feishu. Inform the user to click Confirm "
        f"on the approval card or send /confirm {approval_id} (or /confirm all for batch)."
    )


def _finalize_high_risk_proposal(
    *,
    settings: Settings,
    store: StateStore,
    docs_service: DocsServiceProtocol,
    turn: ActiveTurn,
    action_type: ApprovalActionType,
    audit_action: str,
    document_id: str,
    doc_label: str,
    summary: str,
    preview_before: str,
    preview_after: str,
    payload: dict[str, Any],
    extra_audit_detail: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute immediately if auto-approved for this session/config (admin turns only), otherwise stage PendingApproval."""
    session = store.get_session(turn.chat_id)
    session_override = session.auto_approve_mode if session is not None else None
    if _is_admin_turn(turn) and settings.is_action_auto_approved(
        action_type,
        session_override=session_override,
    ):
        now_iso = iso_utc()
        transient = PendingApproval(
            approval_id="auto_approved",
            chat_id=turn.chat_id,
            requester_open_id=turn.requester_open_id,
            action_type=action_type,
            document_id=document_id,
            doc_label=doc_label,
            summary=summary,
            preview_before=preview_before,
            preview_after=preview_after,
            payload=payload,
            status="approved",
            created_at=now_iso,
            expires_at=now_iso,
            updated_at=now_iso,
        )
        try:
            exec_result = docs_service.execute_approved_action(transient)
        except FeishuAgentError as exc:
            store.append_audit_log(
                actor_open_id=turn.requester_open_id,
                chat_id=turn.chat_id,
                action=f"auto_{audit_action}",
                target=document_id,
                status="failed",
                detail={"error": str(exc), **(extra_audit_detail or {})},
            )
            raise ToolError(str(exc)) from exc
        store.append_audit_log(
            actor_open_id=turn.requester_open_id,
            chat_id=turn.chat_id,
            action=f"auto_{audit_action}",
            target=document_id,
            status="auto_executed",
            detail={"result": exec_result, **(extra_audit_detail or {})},
        )
        return {
            "status": "executed",
            "auto_approved": True,
            "action_type": action_type,
            "doc_label": doc_label,
            "summary": summary,
            "result": exec_result,
            "message": "Executed immediately (auto-approve is enabled for this action).",
        }

    approval = store.create_pending_approval(
        chat_id=turn.chat_id,
        requester_open_id=turn.requester_open_id,
        action_type=action_type,
        document_id=document_id,
        doc_label=doc_label,
        summary=summary,
        preview_before=preview_before,
        preview_after=preview_after,
        payload=payload,
        ttl_minutes=settings.feishu.approval_ttl_minutes,
    )
    store.append_audit_log(
        actor_open_id=turn.requester_open_id,
        chat_id=turn.chat_id,
        action=audit_action,
        target=document_id,
        status="pending",
        detail={"approval_id": approval.approval_id, **(extra_audit_detail or {})},
    )
    return {
        "status": "pending_approval",
        "approval_id": approval.approval_id,
        "doc_label": approval.doc_label,
        "preview_before": approval.preview_before,
        "preview_after": approval.preview_after,
        "expires_at": approval.expires_at,
        "message": _format_approval_message(approval.approval_id),
    }


def create_mcp_server(
    settings: Settings,
    docs_service: DocsServiceProtocol | None = None,
    store: StateStore | None = None,
    conversations_service: LocalConversationsService | None = None,
    *,
    orchestrator: Any | None = None,
    orchestrator_loop: asyncio.AbstractEventLoop | None = None,
) -> MCPServer:
    """Create and configure the scoped Feishu Docs & Local Conversations MCP server (stdio-ready)."""
    resolved_store = store if store is not None else StateStore(settings.resolved_db_path)
    resolved_docs = (
        docs_service
        if docs_service is not None
        else _build_default_docs_service(settings, resolved_store)
    )
    resolved_convs = (
        conversations_service
        if conversations_service is not None
        else LocalConversationsService(settings)
    )

    server = MCPServer(
        name=settings.agy.mcp_server_name or "feishu-docs",
        title="Feishu Docs MCP Server",
        instructions=_SERVER_INSTRUCTIONS,
        log_level=_normalize_log_level(settings.app.log_level),
    )

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        )
    )
    def list_docs(turn_token: str = "") -> dict[str, Any]:
        """List configured Feishu document aliases and the default document alias."""
        _resolve_actor_for_tool(
            resolved_store,
            turn_token,
            action="list_docs",
            target="configured_docs",
            capability="can_access_feishu_docs",
        )
        try:
            docs = resolved_docs.list_configured_docs()
        except FeishuAgentError as exc:
            raise ToolError(str(exc)) from exc
        return {
            "default_alias": settings.get_default_doc_alias(),
            "restrict_writes_to_configured": settings.docs.restrict_writes_to_configured,
            "docs": docs,
        }

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=True,
        )
    )
    def resolve_doc(target_or_alias: str, turn_token: str = "") -> dict[str, Any]:
        """Resolve a configured alias, Feishu Docx URL, Wiki URL, or token into a DocRef."""
        target = (target_or_alias or "").strip()
        if not target:
            raise ToolError("target_or_alias must not be empty.")
        _resolve_actor_for_tool(
            resolved_store,
            turn_token,
            action="resolve_doc",
            target=target,
            capability="can_access_feishu_docs",
        )
        try:
            doc_ref = resolved_docs.resolve_doc(target)
        except FeishuAgentError as exc:
            raise ToolError(str(exc)) from exc
        return doc_ref.model_dump(mode="json")

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=True,
        )
    )
    def read_doc(
        target_or_alias: str,
        max_chars: int = 30000,
        turn_token: str = "",
    ) -> dict[str, Any]:
        """Read a Feishu document's metadata, Markdown content, raw text, and block summaries."""
        target = (target_or_alias or "").strip()
        if not target:
            raise ToolError("target_or_alias must not be empty.")
        if max_chars < 1:
            raise ToolError("max_chars must be a positive integer.")
        _resolve_actor_for_tool(
            resolved_store,
            turn_token,
            action="read_doc",
            target=target,
            capability="can_access_feishu_docs",
        )
        try:
            content = resolved_docs.read_doc(target, max_chars=max_chars)
        except FeishuAgentError as exc:
            raise ToolError(str(exc)) from exc
        return content.model_dump(mode="json")

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=True,
        )
    )
    def get_doc_outline(target_or_alias: str, turn_token: str = "") -> dict[str, Any]:
        """Return document metadata, headings, and block IDs for targeted navigation or edits."""
        target = (target_or_alias or "").strip()
        if not target:
            raise ToolError("target_or_alias must not be empty.")
        _resolve_actor_for_tool(
            resolved_store,
            turn_token,
            action="get_doc_outline",
            target=target,
            capability="can_access_feishu_docs",
        )
        try:
            outline = resolved_docs.get_outline(target)
        except FeishuAgentError as exc:
            raise ToolError(str(exc)) from exc
        return dict(outline)

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=False,
            open_world_hint=True,
        )
    )
    def append_markdown(
        target_or_alias: str,
        markdown: str,
        turn_token: str = "",
        parent_block_id: str = "",
        after_block_id: str = "",
    ) -> dict[str, Any]:
        """Low-risk write: append Markdown blocks directly to a Feishu document and record audit log."""
        target = (target_or_alias or "").strip()
        if not target:
            raise ToolError("target_or_alias must not be empty.")
        if not (markdown or "").strip():
            raise ToolError("markdown must not be empty.")

        actor_open_id, chat_id, _ = _resolve_actor_for_tool(
            resolved_store,
            turn_token,
            action="append_markdown",
            target=target,
            capability="can_write_feishu_docs",
        )
        clean_parent = parent_block_id.strip() or None
        clean_after = after_block_id.strip() or None

        try:
            result = resolved_docs.append_markdown(
                target,
                markdown,
                parent_block_id=clean_parent,
                after_block_id=clean_after,
            )
        except FeishuAgentError as exc:
            resolved_store.append_audit_log(
                actor_open_id=actor_open_id,
                chat_id=chat_id,
                action="append_markdown",
                target=target,
                status="failed",
                detail={
                    "error": str(exc),
                    "parent_block_id": clean_parent,
                    "after_block_id": clean_after,
                },
            )
            raise ToolError(str(exc)) from exc

        resolved_store.append_audit_log(
            actor_open_id=actor_open_id,
            chat_id=chat_id,
            action="append_markdown",
            target=str(result.get("document_id") or target),
            status="ok",
            detail={
                "target_or_alias": target,
                "parent_block_id": clean_parent,
                "after_block_id": clean_after,
                "markdown_chars": len(markdown),
                "created_count": result.get("created_count"),
            },
        )
        return dict(result)

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=False,
            open_world_hint=True,
        )
    )
    def upload_image_to_doc(
        target_or_alias: str,
        local_image_path: str,
        caption: str = "",
        turn_token: str = "",
        parent_block_id: str = "",
    ) -> dict[str, Any]:
        """Low-risk write: upload a local image from an allowed workspace or media_dir into a Feishu doc."""
        target = (target_or_alias or "").strip()
        if not target:
            raise ToolError("target_or_alias must not be empty.")

        clean_token = (turn_token or "").strip()
        actor_open_id, chat_id, active_turn = _resolve_actor_for_tool(
            resolved_store,
            clean_token,
            action="upload_image_to_doc",
            target=target,
            capability="can_write_feishu_docs",
        )
        if active_turn is not None and not _is_admin_turn(active_turn):
            _require_turn_permission(
                resolved_store,
                active_turn,
                capability="can_use_local_files",
                action="upload_image_to_doc",
                target=target,
            )
        _enforce_turn_file_scope(
            resolved_store,
            active_turn,
            action="upload_image_to_doc",
            target=target,
            allow_in_workspace_ro=False,
        )

        try:
            verified_path = _validate_local_image_path(
                settings,
                local_image_path,
                active_turn=active_turn,
            )
        except ToolError as exc:
            resolved_store.append_audit_log(
                actor_open_id=actor_open_id,
                chat_id=chat_id,
                action="upload_image_to_doc",
                target=target,
                status="rejected",
                detail={
                    "reason": str(exc),
                    "requested_path": local_image_path,
                },
            )
            raise

        clean_caption = caption.strip() or None
        clean_parent = parent_block_id.strip() or None

        try:
            result = resolved_docs.upload_image_to_doc(
                target,
                str(verified_path),
                caption=clean_caption,
                parent_block_id=clean_parent,
            )
        except (FeishuAgentError, OSError, ValueError) as exc:
            resolved_store.append_audit_log(
                actor_open_id=actor_open_id,
                chat_id=chat_id,
                action="upload_image_to_doc",
                target=target,
                status="failed",
                detail={
                    "error": str(exc),
                    "local_image_path": str(verified_path),
                },
            )
            raise ToolError(str(exc)) from exc

        resolved_store.append_audit_log(
            actor_open_id=actor_open_id,
            chat_id=chat_id,
            action="upload_image_to_doc",
            target=str(result.get("document_id") or target),
            status="ok",
            detail={
                "target_or_alias": target,
                "local_image_path": str(verified_path),
                "caption": clean_caption,
                "parent_block_id": clean_parent,
                "image_block_id": result.get("image_block_id"),
            },
        )
        return dict(result)

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=False,
            open_world_hint=True,
        )
    )
    def send_image_to_chat(
        local_image_path: str,
        turn_token: str,
        caption: str = "",
    ) -> dict[str, Any]:
        """Upload a local raster image (PNG/JPEG/GIF/WebP/BMP/TIFF, <=10MB) and send it directly into the active Feishu chat or thread."""
        turn = _require_active_turn(
            resolved_store,
            turn_token,
            action="send_image_to_chat",
            target=(local_image_path or "").strip(),
        )
        target_chat_id = turn.chat_id.split("::thread::", 1)[0]

        if not _is_admin_turn(turn):
            _require_turn_permission(
                resolved_store,
                turn,
                capability="can_use_local_files",
                action="send_image_to_chat",
                target=target_chat_id,
            )
        _enforce_turn_file_scope(
            resolved_store,
            turn,
            action="send_image_to_chat",
            target=target_chat_id,
            allow_in_workspace_ro=True,
        )

        try:
            allowed_roots = (
                _allowed_chat_image_roots(settings, active_turn=turn)
                if (_is_admin_turn(turn) and not _is_turn_file_scope_enforced(turn))
                else _allowed_local_roots(settings, active_turn=turn)
            )
            verified_path = _validate_local_image_path(
                settings,
                local_image_path,
                active_turn=turn,
                allowed_roots=allowed_roots,
                allow_svg=False,
            )
        except ToolError as exc:
            resolved_store.append_audit_log(
                actor_open_id=turn.requester_open_id,
                chat_id=turn.chat_id,
                action="send_image_to_chat",
                target=target_chat_id,
                status="rejected",
                detail={
                    "reason": str(exc),
                    "requested_path": local_image_path,
                },
            )
            raise

        clean_caption = caption.strip() or None
        send_fn = getattr(resolved_docs, "send_image_to_chat", None)
        if not callable(send_fn):
            raise ToolError("send_image_to_chat is not supported by the active Feishu service.")

        try:
            result = send_fn(
                target_chat_id,
                str(verified_path),
                caption=clean_caption,
                reply_to_message_id=turn.reply_to_message_id,
                reply_in_thread=turn.reply_in_thread,
            )
        except (FeishuAgentError, OSError, ValueError) as exc:
            resolved_store.append_audit_log(
                actor_open_id=turn.requester_open_id,
                chat_id=turn.chat_id,
                action="send_image_to_chat",
                target=target_chat_id,
                status="failed",
                detail={
                    "error": str(exc),
                    "local_image_path": str(verified_path),
                },
            )
            raise ToolError(str(exc)) from exc

        resolved_store.append_audit_log(
            actor_open_id=turn.requester_open_id,
            chat_id=turn.chat_id,
            action="send_image_to_chat",
            target=target_chat_id,
            status="ok",
            detail={
                "local_image_path": str(verified_path),
                "caption": clean_caption,
                "image_key": result.get("image_key"),
                "message_id": result.get("message_id"),
                "reply_in_thread": turn.reply_in_thread,
            },
        )
        return dict(result)

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=False,
            open_world_hint=True,
        )
    )
    def propose_replace_block(
        target_or_alias: str,
        block_id: str,
        new_markdown: str,
        turn_token: str,
        reason: str = "",
    ) -> dict[str, Any]:
        """High-risk write (approval required): stage replacing an existing block without mutating the doc."""
        target = (target_or_alias or "").strip()
        turn = _require_active_turn(
            resolved_store,
            turn_token,
            action="propose_replace_block",
            target=target or "(empty)",
        )
        _require_turn_permission(
            resolved_store,
            turn,
            capability="can_write_feishu_docs",
            action="propose_replace_block",
            target=target or "(empty)",
        )

        clean_block_id = (block_id or "").strip()
        if not target:
            raise ToolError("target_or_alias must not be empty.")
        if not clean_block_id:
            raise ToolError("block_id must not be empty.")
        if not (new_markdown or "").strip():
            raise ToolError("new_markdown must not be empty.")

        try:
            prepared = resolved_docs.prepare_replace_block(target, clean_block_id, new_markdown)
        except FeishuAgentError as exc:
            resolved_store.append_audit_log(
                actor_open_id=turn.requester_open_id,
                chat_id=turn.chat_id,
                action="propose_replace_block",
                target=target,
                status="failed",
                detail={"block_id": clean_block_id, "error": str(exc)},
            )
            raise ToolError(str(exc)) from exc

        payload = dict(prepared.get("payload") or {})
        document_id = str(prepared.get("document_id") or payload.get("document_id") or "")
        doc_label = str(prepared.get("doc_label") or target)
        preview_before = str(prepared.get("preview_before") or "")
        preview_after = str(prepared.get("preview_after") or new_markdown)
        base_summary = str(
            prepared.get("summary") or f"Replace block {clean_block_id} in {doc_label}"
        )
        clean_reason = (reason or "").strip()
        summary = f"{base_summary} (Reason: {clean_reason})" if clean_reason else base_summary

        return _finalize_high_risk_proposal(
            settings=settings,
            store=resolved_store,
            docs_service=resolved_docs,
            turn=turn,
            action_type="replace_block",
            audit_action="propose_replace_block",
            document_id=document_id or target,
            doc_label=doc_label,
            summary=summary,
            preview_before=preview_before,
            preview_after=preview_after,
            payload=payload,
            extra_audit_detail={
                "block_id": clean_block_id,
                "doc_label": doc_label,
                "reason": clean_reason,
            },
        )

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=False,
            open_world_hint=True,
        )
    )
    def propose_delete_blocks(
        target_or_alias: str,
        block_ids: list[str],
        turn_token: str,
        reason: str = "",
    ) -> dict[str, Any]:
        """High-risk write (approval required): stage deleting existing blocks without mutating the doc."""
        target = (target_or_alias or "").strip()
        turn = _require_active_turn(
            resolved_store,
            turn_token,
            action="propose_delete_blocks",
            target=target or "(empty)",
        )
        _require_turn_permission(
            resolved_store,
            turn,
            capability="can_write_feishu_docs",
            action="propose_delete_blocks",
            target=target or "(empty)",
        )

        clean_ids = [b.strip() for b in block_ids if isinstance(b, str) and b.strip()]
        if not target:
            raise ToolError("target_or_alias must not be empty.")
        if not clean_ids:
            raise ToolError("block_ids must be a non-empty list of block IDs.")

        try:
            prepared = resolved_docs.prepare_delete_blocks(target, clean_ids)
        except FeishuAgentError as exc:
            resolved_store.append_audit_log(
                actor_open_id=turn.requester_open_id,
                chat_id=turn.chat_id,
                action="propose_delete_blocks",
                target=target,
                status="failed",
                detail={"block_ids": clean_ids, "error": str(exc)},
            )
            raise ToolError(str(exc)) from exc

        payload = dict(prepared.get("payload") or {})
        document_id = str(prepared.get("document_id") or payload.get("document_id") or "")
        doc_label = str(prepared.get("doc_label") or target)
        preview_before = str(prepared.get("preview_before") or "")
        preview_after = str(prepared.get("preview_after") or "(blocks deleted)")
        base_summary = str(
            prepared.get("summary") or f"Delete {len(clean_ids)} block(s) in {doc_label}"
        )
        clean_reason = (reason or "").strip()
        summary = f"{base_summary} (Reason: {clean_reason})" if clean_reason else base_summary

        return _finalize_high_risk_proposal(
            settings=settings,
            store=resolved_store,
            docs_service=resolved_docs,
            turn=turn,
            action_type="delete_blocks",
            audit_action="propose_delete_blocks",
            document_id=document_id or target,
            doc_label=doc_label,
            summary=summary,
            preview_before=preview_before,
            preview_after=preview_after,
            payload=payload,
            extra_audit_detail={
                "block_ids": clean_ids,
                "doc_label": doc_label,
                "reason": clean_reason,
            },
        )

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        )
    )
    def check_approval_status(approval_id: str, turn_token: str = "") -> dict[str, Any]:
        """Check the current approval status and execution result for a staged pending approval."""
        clean_id = (approval_id or "").strip()
        if not clean_id:
            raise ToolError("approval_id must not be empty.")
        _resolve_actor_for_tool(
            resolved_store,
            turn_token,
            action="check_approval_status",
            target=clean_id,
            capability="can_access_feishu_docs",
        )

        resolved_store.expire_stale_approvals()
        approval = resolved_store.get_pending_approval(clean_id)
        if approval is None:
            return {
                "approval_id": clean_id,
                "status": "not_found",
                "result_message": f"Approval '{clean_id}' not found.",
            }

        return {
            "approval_id": approval.approval_id,
            "status": approval.status,
            "action_type": approval.action_type,
            "document_id": approval.document_id,
            "doc_label": approval.doc_label,
            "summary": approval.summary,
            "result_message": approval.result_message or "",
            "created_at": approval.created_at,
            "expires_at": approval.expires_at,
            "updated_at": approval.updated_at,
        }

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        )
    )
    def list_local_conversations(
        query: str = "",
        limit: int = 20,
        status: str = "",
        turn_token: str = "",
    ) -> dict[str, Any]:
        """List local `agy` CLI and Antigravity App conversations on this host (newest first)."""
        if limit < 1 or limit > 100:
            raise ToolError("limit must be between 1 and 100.")
        _, _, active_turn = _resolve_actor_for_tool(
            resolved_store,
            turn_token,
            action="list_local_conversations",
            target=query or "*",
            capability="can_use_local_conversations",
        )
        _enforce_no_local_conv_under_file_scope(
            resolved_store,
            active_turn,
            action="list_local_conversations",
            target=query or "*",
        )
        try:
            items = resolved_convs.list_conversations(query=query, limit=limit, status=status)
        except FeishuAgentError as exc:
            raise ToolError(str(exc)) from exc
        return {
            "count": len(items),
            "conversations": [item.model_dump(mode="json") for item in items],
        }

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        )
    )
    def read_local_conversation(
        conversation_id: str,
        last_n_turns: int = 10,
        max_chars: int = 20000,
        include_tool_names: bool = False,
        turn_token: str = "",
    ) -> dict[str, Any]:
        """Read recent user/assistant turns from a local `agy` CLI or Antigravity App conversation."""
        target = (conversation_id or "").strip()
        if not target:
            raise ToolError("conversation_id must not be empty.")
        if last_n_turns < 1 or last_n_turns > 100:
            raise ToolError("last_n_turns must be between 1 and 100.")
        if max_chars < 500:
            raise ToolError("max_chars must be at least 500.")
        _, _, active_turn = _resolve_actor_for_tool(
            resolved_store,
            turn_token,
            action="read_local_conversation",
            target=target,
            capability="can_use_local_conversations",
        )
        _enforce_no_local_conv_under_file_scope(
            resolved_store,
            active_turn,
            action="read_local_conversation",
            target=target,
        )
        try:
            transcript = resolved_convs.read_conversation(
                target,
                last_n_turns=last_n_turns,
                max_chars=max_chars,
                include_tool_names=include_tool_names,
            )
        except FeishuAgentError as exc:
            raise ToolError(str(exc)) from exc
        return transcript.model_dump(mode="json")

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=False,
            open_world_hint=True,
        )
    )
    async def send_to_local_conversation(
        conversation_id: str = "",
        message: str = "",
        turn_token: str = "",
        wait: bool = False,
        delivery: Literal["auto", "tmux", "async", "sync"] = "auto",
        tmux_pane: str = "",
        timeout_seconds: int = 0,
    ) -> dict[str, Any]:
        """Send a follow-up message into an existing local `agy` / Antigravity App conversation.

        - Non-blocking by default (`wait=False`, `delivery="auto"`): injects directly into the
          target conversation's live tmux pane if open; otherwise, if the target conversation is
          bound to a Feishu chat/topic, routes through the Feishu bridge so both the prompt card
          and reply render inside the target Feishu thread; otherwise spawns a detached async
          background turn so long-running tasks never hang on MCP timeouts.
        - `delivery="tmux"` (or passing explicit `tmux_pane`, e.g. `"host:4.1"`): inject directly
          into the live tmux `agy` pane immediately.
        - `delivery="async"`: non-blocking dispatch (routes via Feishu bridge for Feishu-bound
          targets, or launches a detached background headless `agy` turn otherwise).
        - `wait=True` or `delivery="sync"`: block and wait for reply (ONLY for quick questions).
        """
        target = (conversation_id or "").strip()
        clean_pane = (tmux_pane or "").strip()
        clean_msg = (message or "").strip()
        if not target and not clean_pane:
            raise ToolError("conversation_id (or tmux_pane) must not be empty.")
        if not clean_msg:
            raise ToolError("message must not be empty.")
        if timeout_seconds < 0 or timeout_seconds > 3600:
            raise ToolError("timeout_seconds must be between 0 and 3600.")

        actor_open_id, chat_id, active_turn = _resolve_actor_for_tool(
            resolved_store,
            turn_token,
            action="send_to_local_conversation",
            target=target or clean_pane,
            capability="can_use_local_conversations",
        )
        _enforce_no_local_conv_under_file_scope(
            resolved_store,
            active_turn,
            action="send_to_local_conversation",
            target=target or clean_pane,
        )
        ws_path = None
        current_conv_id = None
        caller_session = None
        if active_turn is not None:
            try:
                ws_path = settings.resolve_workspace_path(active_turn.workspace_name)
            except AuthorizationError:
                ws_path = None
            caller_session = resolved_store.get_session(active_turn.chat_id)
            if caller_session is not None:
                current_conv_id = caller_session.agy_conversation_id

        started = time.monotonic()

        try:
            resolved_convs._require_send_enabled()

            if not clean_pane and wait is not True and delivery in ("auto", "async"):
                resolved_summary = None
                resolve_err: FeishuAgentError | None = None
                try:
                    resolved_summary = resolved_convs.resolve_conversation(target)
                except FeishuAgentError as exc:
                    resolve_err = exc

                if resolved_summary is not None:
                    resolved_conv_id = resolved_summary.conversation_id
                    resolved_title = resolved_summary.title
                    target_session = resolved_store.find_session_by_conversation_id(
                        resolved_conv_id
                    )
                else:
                    assert resolve_err is not None
                    if "ambiguous" in str(resolve_err).lower():
                        raise resolve_err
                    target_session = (
                        resolved_store.find_session_by_conversation_id(target, allow_prefix=True)
                        if _STORE_CONV_REF_RE.match(target)
                        else None
                    )
                    if target_session is not None and target_session.agy_conversation_id:
                        resolved_conv_id = target_session.agy_conversation_id
                        resolved_title = (target_session.topic_title or "").strip() or "(untitled)"
                    else:
                        raise resolve_err

                if (
                    current_conv_id
                    and resolved_conv_id
                    and current_conv_id.strip().lower() == resolved_conv_id.strip().lower()
                ):
                    raise FeishuAgentError(
                        "Refused: cannot send a recursive message to the currently executing conversation."
                    )
                if (
                    active_turn is not None
                    and target_session is not None
                    and target_session.chat_id == active_turn.chat_id
                ):
                    raise FeishuAgentError(
                        "Refused: cannot send a recursive message to the currently executing Feishu chat/thread."
                    )

                live_pane = (
                    resolved_convs.find_tmux_pane(conversation_id=resolved_conv_id)
                    if delivery == "auto"
                    else None
                )
                if live_pane is None and target_session is not None:
                    source_label = _build_cross_session_source_label(
                        caller_session, current_conv_id
                    )
                    bridge_sender_open_id = (
                        actor_open_id if actor_open_id.startswith("ou_") else None
                    )
                    bridge_res: dict[str, Any] | None = None
                    if orchestrator is not None:
                        orch_loop = orchestrator_loop or getattr(orchestrator, "_loop", None)
                        try:
                            if orch_loop is not None:
                                if orch_loop.is_closed() or not orch_loop.is_running():
                                    raise FeishuAgentError(
                                        "Feishu bridge orchestrator loop is not running."
                                    )
                                bridge_res = await _run_on_orch_loop(
                                    orch_loop,
                                    orchestrator.submit_local_message(
                                        chat_id=target_session.chat_id,
                                        text=clean_msg,
                                        mode="queue",
                                        source_label=source_label,
                                        sender_open_id=bridge_sender_open_id,
                                    ),
                                    timeout=20.0,
                                )
                            else:
                                bridge_res = await asyncio.wait_for(
                                    orchestrator.submit_local_message(
                                        chat_id=target_session.chat_id,
                                        text=clean_msg,
                                        mode="queue",
                                        source_label=source_label,
                                        sender_open_id=bridge_sender_open_id,
                                    ),
                                    timeout=20.0,
                                )
                        except (ValueError, RuntimeError, TimeoutError) as exc:
                            raise FeishuAgentError(
                                f"Failed to route message through Feishu bridge: {exc}"
                            ) from exc
                    else:
                        bridge_res = await _post_to_loopback_bridge(
                            settings,
                            chat_id=target_session.chat_id,
                            text=clean_msg,
                            source_label=source_label,
                            sender_open_id=bridge_sender_open_id,
                        )

                    if bridge_res is not None:
                        topic_title = (target_session.topic_title or "").strip()
                        display_title = (
                            topic_title
                            if (not resolved_title or resolved_title == "(untitled)") and topic_title
                            else resolved_title
                        )
                        queued = bool(bridge_res.get("queued", False))
                        queue_length = int(bridge_res.get("queue_length", 0))
                        duration_seconds = round(time.monotonic() - started, 3)
                        target_label = topic_title or target_session.chat_id
                        action_phrase = (
                            f"Queued via Feishu bridge into session `{target_label}` "
                            f"(queue_length={queue_length}, non-blocking)."
                            if queued
                            else f"Dispatched via Feishu bridge into session `{target_label}` (non-blocking)."
                        )
                        bridge_result: dict[str, Any] = {
                            "conversation_id": resolved_conv_id,
                            "short_id": resolved_conv_id[:8],
                            "title": display_title,
                            "status": "queued_feishu_bridge" if queued else "dispatched_feishu_bridge",
                            "delivery": "feishu_bridge",
                            "waited": False,
                            "target_chat_id": target_session.chat_id,
                            "topic_title": topic_title,
                            "mode": "queue",
                            "queued": queued,
                            "queue_length": queue_length,
                            "source_label": source_label,
                            "response": "",
                            "duration_seconds": duration_seconds,
                            "message": (
                                f"{action_phrase} Both the prompt card and reply will render directly "
                                "in the target Feishu chat/thread. Use `start_feishu_goal` by default "
                                "to supervise progress until completion (or `read_local_conversation` "
                                "to inspect later)."
                            ),
                        }
                        resolved_store.append_audit_log(
                            actor_open_id=actor_open_id,
                            chat_id=chat_id,
                            action="send_to_local_conversation",
                            target=resolved_conv_id,
                            status="ok",
                            detail={
                                "title": display_title,
                                "delivery": "feishu_bridge",
                                "waited": False,
                                "target_chat_id": target_session.chat_id,
                                "topic_title": topic_title,
                                "source_label": source_label,
                                "mode": "queue",
                                "queued": queued,
                                "queue_length": queue_length,
                                "message_preview": clean_msg[:120],
                                "duration_seconds": duration_seconds,
                            },
                        )
                        return bridge_result

            if active_turn is not None and target:
                maybe_target_session = resolved_store.find_session_by_conversation_id(
                    target,
                    allow_prefix=_STORE_CONV_REF_RE.match(target) is not None,
                )
                if (
                    maybe_target_session is not None
                    and maybe_target_session.chat_id == active_turn.chat_id
                ):
                    raise FeishuAgentError(
                        "Refused: cannot send a recursive message to the currently executing Feishu chat/thread."
                    )

            result = await resolved_convs.send_to_conversation(
                target,
                clean_msg,
                workspace_path=ws_path,
                current_conversation_id=current_conv_id,
                wait=wait,
                delivery=delivery,
                tmux_pane=clean_pane,
                timeout_seconds=timeout_seconds or None,
            )
        except FeishuAgentError as exc:
            resolved_store.append_audit_log(
                actor_open_id=actor_open_id,
                chat_id=chat_id,
                action="send_to_local_conversation",
                target=target or clean_pane,
                status="failed",
                detail={
                    "error": str(exc),
                    "delivery": delivery,
                    "wait": wait,
                    "tmux_pane": clean_pane,
                    "message_preview": clean_msg[:120],
                },
            )
            raise ToolError(str(exc)) from exc

        resolved_store.append_audit_log(
            actor_open_id=actor_open_id,
            chat_id=chat_id,
            action="send_to_local_conversation",
            target=str(result.get("conversation_id") or target or clean_pane),
            status="ok",
            detail={
                "title": result.get("title", ""),
                "delivery": result.get("delivery", delivery),
                "waited": result.get("waited", False),
                "tmux_pane": result.get("tmux_pane", ""),
                "message_preview": clean_msg[:120],
                "duration_seconds": result.get("duration_seconds", 0.0),
            },
        )
        return result

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=True,
        )
    )
    def get_drive_root(turn_token: str = "") -> dict[str, Any]:
        """Get the authorized user's Feishu My Space (云空间) root folder metadata and folder token."""
        _resolve_actor_for_tool(
            resolved_store,
            turn_token,
            action="get_drive_root",
            target="root",
            capability="can_access_feishu_docs",
        )
        try:
            return dict(resolved_docs.get_drive_root())
        except FeishuAgentError as exc:
            raise ToolError(str(exc)) from exc

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=True,
        )
    )
    def list_drive_files(
        folder_token: str = "",
        page_size: int = 50,
        page_token: str = "",
        turn_token: str = "",
    ) -> dict[str, Any]:
        """List files and subfolders in Feishu Cloud Drive (pass empty folder_token for My Space root)."""
        if page_size < 1 or page_size > 200:
            raise ToolError("page_size must be between 1 and 200.")
        _resolve_actor_for_tool(
            resolved_store,
            turn_token,
            action="list_drive_files",
            target=folder_token or "root",
            capability="can_access_feishu_docs",
        )
        try:
            return dict(
                resolved_docs.list_drive_files(
                    folder_token=folder_token,
                    page_size=page_size,
                    page_token=page_token,
                )
            )
        except FeishuAgentError as exc:
            raise ToolError(str(exc)) from exc

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=True,
        )
    )
    def search_drive_docs(
        query: str,
        doc_types: list[str] | None = None,
        count: int = 20,
        offset: int = 0,
        turn_token: str = "",
    ) -> dict[str, Any]:
        """Search cloud documents across the authorized user's Feishu Cloud Space."""
        if not (query or "").strip():
            raise ToolError("query must not be empty.")
        _resolve_actor_for_tool(
            resolved_store,
            turn_token,
            action="search_drive_docs",
            target=query,
            capability="can_access_feishu_docs",
        )
        try:
            return dict(
                resolved_docs.search_drive_docs(
                    query,
                    doc_types=doc_types,
                    count=count,
                    offset=offset,
                )
            )
        except FeishuAgentError as exc:
            raise ToolError(str(exc)) from exc

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=True,
        )
    )
    def list_wiki_spaces(
        page_size: int = 20,
        page_token: str = "",
        turn_token: str = "",
    ) -> dict[str, Any]:
        """List Feishu Wiki knowledge spaces visible to the authorized user."""
        _resolve_actor_for_tool(
            resolved_store,
            turn_token,
            action="list_wiki_spaces",
            target="wiki_spaces",
            capability="can_access_feishu_docs",
        )
        try:
            return dict(resolved_docs.list_wiki_spaces(page_size=page_size, page_token=page_token))
        except FeishuAgentError as exc:
            raise ToolError(str(exc)) from exc

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=True,
        )
    )
    def list_wiki_nodes(
        space_id: str,
        parent_node_token: str = "",
        page_size: int = 50,
        page_token: str = "",
        turn_token: str = "",
    ) -> dict[str, Any]:
        """List child nodes inside a Feishu Wiki space (omit parent_node_token for top-level nodes)."""
        if not (space_id or "").strip():
            raise ToolError("space_id must not be empty.")
        _resolve_actor_for_tool(
            resolved_store,
            turn_token,
            action="list_wiki_nodes",
            target=space_id,
            capability="can_access_feishu_docs",
        )
        try:
            return dict(
                resolved_docs.list_wiki_nodes(
                    space_id,
                    parent_node_token=parent_node_token,
                    page_size=page_size,
                    page_token=page_token,
                )
            )
        except FeishuAgentError as exc:
            raise ToolError(str(exc)) from exc

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=False,
            open_world_hint=True,
        )
    )
    def create_drive_folder(
        name: str,
        parent_folder_token: str = "",
        turn_token: str = "",
    ) -> dict[str, Any]:
        """Low-risk write: create a new folder in Feishu Cloud Drive (defaults to My Space root)."""
        clean_name = (name or "").strip()
        if not clean_name:
            raise ToolError("name must not be empty.")
        actor_open_id, chat_id, _ = _resolve_actor_for_tool(
            resolved_store,
            turn_token,
            action="create_drive_folder",
            target=parent_folder_token or "root",
            capability="can_write_feishu_docs",
        )
        try:
            result = resolved_docs.create_drive_folder(
                clean_name,
                parent_folder_token=parent_folder_token.strip(),
            )
        except FeishuAgentError as exc:
            resolved_store.append_audit_log(
                actor_open_id=actor_open_id,
                chat_id=chat_id,
                action="create_drive_folder",
                target=parent_folder_token or "root",
                status="failed",
                detail={"name": clean_name, "error": str(exc)},
            )
            raise ToolError(str(exc)) from exc
        resolved_store.append_audit_log(
            actor_open_id=actor_open_id,
            chat_id=chat_id,
            action="create_drive_folder",
            target=str(result.get("token") or clean_name),
            status="ok",
            detail=result,
        )
        return dict(result)

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=False,
            open_world_hint=True,
        )
    )
    def upload_file_to_drive(
        local_file_path: str,
        folder_token: str = "",
        file_name: str = "",
        turn_token: str = "",
    ) -> dict[str, Any]:
        """Low-risk write: upload a local file (image, PDF, doc, archive, etc.) into a Feishu Cloud Drive folder.

        Pass `folder_token` (empty = My Space root) and optional `file_name` to rename the uploaded
        file in Feishu Drive without modifying the local source file.
        """
        clean_token = (turn_token or "").strip()
        target_folder = (folder_token or "").strip()
        actor_open_id, chat_id, active_turn = _resolve_actor_for_tool(
            resolved_store,
            clean_token,
            action="upload_file_to_drive",
            target=target_folder or "root",
            capability="can_write_feishu_docs",
        )
        if active_turn is not None and not _is_admin_turn(active_turn):
            _require_turn_permission(
                resolved_store,
                active_turn,
                capability="can_use_local_files",
                action="upload_file_to_drive",
                target=target_folder or "root",
            )
        _enforce_turn_file_scope(
            resolved_store,
            active_turn,
            action="upload_file_to_drive",
            target=target_folder or "root",
            allow_in_workspace_ro=False,
        )

        try:
            verified_path = _validate_local_drive_file_path(
                settings,
                local_file_path,
                active_turn=active_turn,
            )
        except ToolError as exc:
            resolved_store.append_audit_log(
                actor_open_id=actor_open_id,
                chat_id=chat_id,
                action="upload_file_to_drive",
                target=target_folder or "root",
                status="rejected",
                detail={
                    "reason": str(exc),
                    "requested_path": local_file_path,
                },
            )
            raise

        upload_fn = getattr(resolved_docs, "upload_file_to_drive", None)
        if not callable(upload_fn):
            raise ToolError("upload_file_to_drive is not supported by the active Feishu service.")

        clean_name = (file_name or "").strip()
        try:
            result = upload_fn(
                str(verified_path),
                folder_token=target_folder,
                file_name=clean_name,
            )
        except (FeishuAgentError, OSError, ValueError) as exc:
            resolved_store.append_audit_log(
                actor_open_id=actor_open_id,
                chat_id=chat_id,
                action="upload_file_to_drive",
                target=target_folder or "root",
                status="failed",
                detail={
                    "error": str(exc),
                    "local_file_path": str(verified_path),
                    "file_name": clean_name or verified_path.name,
                },
            )
            raise ToolError(str(exc)) from exc

        resolved_store.append_audit_log(
            actor_open_id=actor_open_id,
            chat_id=chat_id,
            action="upload_file_to_drive",
            target=str(result.get("file_token") or target_folder or "root"),
            status="ok",
            detail={
                "local_file_path": str(verified_path),
                "folder_token": result.get("folder_token", target_folder),
                "file_name": result.get("file_name", clean_name or verified_path.name),
                "size_bytes": result.get("size_bytes"),
                "url": result.get("url", ""),
            },
        )
        return dict(result)

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=False,
            open_world_hint=True,
        )
    )
    def create_docx(
        title: str,
        folder_token: str = "",
        initial_markdown: str = "",
        turn_token: str = "",
    ) -> dict[str, Any]:
        """Low-risk write: create a new Feishu Docx document (optionally in a folder with initial Markdown)."""
        clean_title = (title or "").strip()
        if not clean_title:
            raise ToolError("title must not be empty.")
        actor_open_id, chat_id, _ = _resolve_actor_for_tool(
            resolved_store,
            turn_token,
            action="create_docx",
            target=folder_token or "root",
            capability="can_write_feishu_docs",
        )
        try:
            result = resolved_docs.create_docx(
                clean_title,
                folder_token=folder_token.strip(),
                initial_markdown=initial_markdown,
            )
        except FeishuAgentError as exc:
            resolved_store.append_audit_log(
                actor_open_id=actor_open_id,
                chat_id=chat_id,
                action="create_docx",
                target=folder_token or "root",
                status="failed",
                detail={"title": clean_title, "error": str(exc)},
            )
            raise ToolError(str(exc)) from exc
        resolved_store.append_audit_log(
            actor_open_id=actor_open_id,
            chat_id=chat_id,
            action="create_docx",
            target=str(result.get("document_id") or clean_title),
            status="ok",
            detail=result,
        )
        return dict(result)

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=False,
            open_world_hint=True,
        )
    )
    def propose_move_drive_file(
        file_token: str,
        file_type: str,
        target_folder_token: str,
        turn_token: str,
        file_name: str = "",
        target_folder_name: str = "",
        reason: str = "",
    ) -> dict[str, Any]:
        """High-risk Cloud Drive move (approval required): stage moving a file/folder without moving immediately."""
        clean_file = (file_token or "").strip()
        turn = _require_active_turn(
            resolved_store,
            turn_token,
            action="propose_move_drive_file",
            target=clean_file,
        )
        _require_turn_permission(
            resolved_store,
            turn,
            capability="can_write_feishu_docs",
            action="propose_move_drive_file",
            target=clean_file,
        )
        try:
            prepared = resolved_docs.prepare_move_drive_file(
                clean_file,
                file_type,
                target_folder_token,
                file_name=file_name,
                target_folder_name=target_folder_name,
            )
        except FeishuAgentError as exc:
            resolved_store.append_audit_log(
                actor_open_id=turn.requester_open_id,
                chat_id=turn.chat_id,
                action="propose_move_drive_file",
                target=clean_file,
                status="failed",
                detail={"error": str(exc)},
            )
            raise ToolError(str(exc)) from exc

        clean_reason = (reason or "").strip()
        summary = str(prepared["summary"])
        if clean_reason:
            summary = f"{summary} (Reason: {clean_reason})"

        return _finalize_high_risk_proposal(
            settings=settings,
            store=resolved_store,
            docs_service=resolved_docs,
            turn=turn,
            action_type="move_drive_file",
            audit_action="propose_move_drive_file",
            document_id=str(prepared["document_id"]),
            doc_label=str(prepared["doc_label"]),
            summary=summary,
            preview_before=str(prepared["preview_before"]),
            preview_after=str(prepared["preview_after"]),
            payload=dict(prepared["payload"]),
            extra_audit_detail={"payload": dict(prepared["payload"])},
        )

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=False,
            destructive_hint=True,
            idempotent_hint=False,
            open_world_hint=True,
        )
    )
    def propose_delete_drive_file(
        file_token: str,
        file_type: str,
        turn_token: str,
        file_name: str = "",
        reason: str = "",
    ) -> dict[str, Any]:
        """High-risk Cloud Drive deletion (approval required): stage moving a file/folder to trash without deleting immediately."""
        clean_file = (file_token or "").strip()
        turn = _require_active_turn(
            resolved_store,
            turn_token,
            action="propose_delete_drive_file",
            target=clean_file,
        )
        _require_turn_permission(
            resolved_store,
            turn,
            capability="can_write_feishu_docs",
            action="propose_delete_drive_file",
            target=clean_file,
        )
        try:
            prepared = resolved_docs.prepare_delete_drive_file(
                clean_file,
                file_type,
                file_name=file_name,
            )
        except FeishuAgentError as exc:
            resolved_store.append_audit_log(
                actor_open_id=turn.requester_open_id,
                chat_id=turn.chat_id,
                action="propose_delete_drive_file",
                target=clean_file,
                status="failed",
                detail={"error": str(exc)},
            )
            raise ToolError(str(exc)) from exc

        clean_reason = (reason or "").strip()
        summary = str(prepared["summary"])
        if clean_reason:
            summary = f"{summary} (Reason: {clean_reason})"

        return _finalize_high_risk_proposal(
            settings=settings,
            store=resolved_store,
            docs_service=resolved_docs,
            turn=turn,
            action_type="delete_drive_file",
            audit_action="propose_delete_drive_file",
            document_id=str(prepared["document_id"]),
            doc_label=str(prepared["doc_label"]),
            summary=summary,
            preview_before=str(prepared["preview_before"]),
            preview_after=str(prepared["preview_after"]),
            payload=dict(prepared["payload"]),
            extra_audit_detail={"payload": dict(prepared["payload"])},
        )

    # ------------------------------------------------------------------
    # Feishu Spreadsheets (电子表格 / Sheets v2 + v3 + Drive Import)
    # ------------------------------------------------------------------
    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=False,
            open_world_hint=True,
        )
    )
    def import_file_to_sheet(
        local_file_path: str,
        folder_token: str = "",
        title: str = "",
        turn_token: str = "",
    ) -> dict[str, Any]:
        """Low-risk write: import a local .xlsx/.xls/.csv directly into a native Feishu Spreadsheet (电子表格).

        Uses Feishu Cloud Drive Import (`drive/v1/import_tasks`) so existing formatting, merges, widths,
        and formulas are converted into a live online Feishu Sheet inside `folder_token` (empty = My Space root).
        """
        clean_token = (turn_token or "").strip()
        target_folder = (folder_token or "").strip()
        actor_open_id, chat_id, active_turn = _resolve_actor_for_tool(
            resolved_store,
            clean_token,
            action="import_file_to_sheet",
            target=target_folder or "root",
            capability="can_write_feishu_docs",
        )
        if active_turn is not None and not _is_admin_turn(active_turn):
            _require_turn_permission(
                resolved_store,
                active_turn,
                capability="can_use_local_files",
                action="import_file_to_sheet",
                target=target_folder or "root",
            )
        _enforce_turn_file_scope(
            resolved_store,
            active_turn,
            action="import_file_to_sheet",
            target=target_folder or "root",
            allow_in_workspace_ro=False,
        )

        try:
            verified_path = _validate_local_drive_file_path(
                settings,
                local_file_path,
                active_turn=active_turn,
            )
        except ToolError as exc:
            resolved_store.append_audit_log(
                actor_open_id=actor_open_id,
                chat_id=chat_id,
                action="import_file_to_sheet",
                target=target_folder or "root",
                status="rejected",
                detail={"reason": str(exc), "requested_path": local_file_path},
            )
            raise

        import_fn = getattr(resolved_docs, "import_file_to_sheet", None)
        if not callable(import_fn):
            raise ToolError("import_file_to_sheet is not supported by the active Feishu service.")

        clean_title = (title or "").strip()
        try:
            result = import_fn(
                str(verified_path),
                folder_token=target_folder,
                title=clean_title,
            )
        except (FeishuAgentError, OSError, ValueError) as exc:
            resolved_store.append_audit_log(
                actor_open_id=actor_open_id,
                chat_id=chat_id,
                action="import_file_to_sheet",
                target=target_folder or "root",
                status="failed",
                detail={"error": str(exc), "local_file_path": str(verified_path)},
            )
            raise ToolError(str(exc)) from exc

        resolved_store.append_audit_log(
            actor_open_id=actor_open_id,
            chat_id=chat_id,
            action="import_file_to_sheet",
            target=str(result.get("spreadsheet_token") or target_folder or "root"),
            status="ok",
            detail={
                "local_file_path": str(verified_path),
                "folder_token": result.get("folder_token", target_folder),
                "title": result.get("title", clean_title),
                "url": result.get("url", ""),
            },
        )
        return dict(result)

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=False,
            open_world_hint=True,
        )
    )
    def create_spreadsheet(
        title: str,
        folder_token: str = "",
        initial_sheet_title: str = "",
        initial_values: list[list[Any]] | None = None,
        header_style: bool = False,
        freeze_header_row: bool = False,
        turn_token: str = "",
    ) -> dict[str, Any]:
        """Low-risk write: create a new native Feishu Spreadsheet (电子表格) with optional initial tab name, rows, header styling, and frozen header row."""
        clean_title = (title or "").strip()
        if not clean_title:
            raise ToolError("title must not be empty.")
        actor_open_id, chat_id, _ = _resolve_actor_for_tool(
            resolved_store,
            turn_token,
            action="create_spreadsheet",
            target=folder_token or "root",
            capability="can_write_feishu_docs",
        )
        try:
            result = resolved_docs.create_spreadsheet(
                clean_title,
                folder_token=(folder_token or "").strip(),
                initial_sheet_title=(initial_sheet_title or "").strip(),
                initial_values=initial_values,
                header_style=header_style,
                freeze_header_row=freeze_header_row,
            )
        except FeishuAgentError as exc:
            resolved_store.append_audit_log(
                actor_open_id=actor_open_id,
                chat_id=chat_id,
                action="create_spreadsheet",
                target=folder_token or "root",
                status="failed",
                detail={"title": clean_title, "error": str(exc)},
            )
            raise ToolError(str(exc)) from exc
        resolved_store.append_audit_log(
            actor_open_id=actor_open_id,
            chat_id=chat_id,
            action="create_spreadsheet",
            target=str(result.get("spreadsheet_token") or clean_title),
            status="ok",
            detail=result,
        )
        return dict(result)

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=True,
        )
    )
    def get_spreadsheet_info(target_or_token: str, turn_token: str = "") -> dict[str, Any]:
        """Read-only: inspect a Feishu Spreadsheet (/sheets/ URL, /wiki/ sheet URL, or token) and list all worksheet tabs and grid sizes."""
        _resolve_actor_for_tool(
            resolved_store,
            turn_token,
            action="get_spreadsheet_info",
            target=target_or_token,
            capability="can_access_feishu_docs",
        )
        try:
            return dict(resolved_docs.get_spreadsheet_info(target_or_token))
        except FeishuAgentError as exc:
            raise ToolError(str(exc)) from exc

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=True,
        )
    )
    def update_spreadsheet_title(
        target_or_token: str,
        title: str,
        turn_token: str = "",
    ) -> dict[str, Any]:
        """Low-risk write: rename a Feishu Spreadsheet."""
        actor_open_id, chat_id, _ = _resolve_actor_for_tool(
            resolved_store,
            turn_token,
            action="update_spreadsheet_title",
            target=target_or_token,
            capability="can_write_feishu_docs",
        )
        try:
            result = resolved_docs.update_spreadsheet_title(target_or_token, title)
        except FeishuAgentError as exc:
            resolved_store.append_audit_log(
                actor_open_id=actor_open_id,
                chat_id=chat_id,
                action="update_spreadsheet_title",
                target=target_or_token,
                status="failed",
                detail={"title": title, "error": str(exc)},
            )
            raise ToolError(str(exc)) from exc
        resolved_store.append_audit_log(
            actor_open_id=actor_open_id,
            chat_id=chat_id,
            action="update_spreadsheet_title",
            target=str(result.get("spreadsheet_token") or target_or_token),
            status="ok",
            detail=result,
        )
        return dict(result)

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=True,
        )
    )
    def read_sheet(
        target_or_token: str,
        sheet_id_or_name: str = "",
        cell_range: str = "",
        ranges: list[str] | None = None,
        value_render_option: Literal["ToString", "FormattedValue", "UnformattedValue", "Formula"] = "ToString",
        date_time_render_option: str = "FormattedString",
        max_rows: int = 500,
        turn_token: str = "",
    ) -> dict[str, Any]:
        """Read-only: read cell values from one range (e.g. sheet_id_or_name='Sheet1', cell_range='A1:F50') or batch `ranges`.

        Accepts Feishu /sheets/ URL, /wiki/ sheet URL, or raw token. Tab name or sheet_id both work (empty = first tab).
        """
        _resolve_actor_for_tool(
            resolved_store,
            turn_token,
            action="read_sheet",
            target=target_or_token,
            capability="can_access_feishu_docs",
        )
        try:
            return dict(
                resolved_docs.read_sheet(
                    target_or_token,
                    sheet_id_or_name=sheet_id_or_name,
                    cell_range=cell_range,
                    ranges=ranges,
                    value_render_option=value_render_option,
                    date_time_render_option=date_time_render_option,
                    max_rows=max_rows,
                )
            )
        except FeishuAgentError as exc:
            raise ToolError(str(exc)) from exc

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=True,
        )
    )
    def write_sheet(
        target_or_token: str,
        sheet_id_or_name: str = "",
        cell_range: str = "",
        values: list[list[Any]] | None = None,
        value_ranges: list[dict[str, Any]] | None = None,
        turn_token: str = "",
    ) -> dict[str, Any]:
        """Low-risk write: write a 2D `values` matrix into a Feishu Sheet range (auto-expands anchor like 'A1') or batch-write `value_ranges`. Supports formulas (e.g. '=SUM(B2:B10)')."""
        actor_open_id, chat_id, _ = _resolve_actor_for_tool(
            resolved_store,
            turn_token,
            action="write_sheet",
            target=target_or_token,
            capability="can_write_feishu_docs",
        )
        try:
            result = resolved_docs.write_sheet(
                target_or_token,
                sheet_id_or_name=sheet_id_or_name,
                cell_range=cell_range,
                values=values,
                value_ranges=value_ranges,
            )
        except FeishuAgentError as exc:
            resolved_store.append_audit_log(
                actor_open_id=actor_open_id,
                chat_id=chat_id,
                action="write_sheet",
                target=target_or_token,
                status="failed",
                detail={"cell_range": cell_range, "error": str(exc)},
            )
            raise ToolError(str(exc)) from exc
        resolved_store.append_audit_log(
            actor_open_id=actor_open_id,
            chat_id=chat_id,
            action="write_sheet",
            target=str(result.get("spreadsheet_token") or target_or_token),
            status="ok",
            detail={
                "range": result.get("updated_range") or cell_range,
                "rows": result.get("updated_rows"),
                "ranges_count": result.get("ranges_count"),
            },
        )
        return dict(result)

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=False,
            open_world_hint=True,
        )
    )
    def append_sheet_rows(
        target_or_token: str,
        values: list[list[Any]],
        sheet_id_or_name: str = "",
        cell_range: str = "",
        prepend: bool = False,
        insert_data_option: Literal["INSERT_ROWS", "OVERWRITE"] = "INSERT_ROWS",
        turn_token: str = "",
    ) -> dict[str, Any]:
        """Low-risk write: append rows to the end of a Feishu Sheet (`prepend=False`) or insert rows at the top (`prepend=True`)."""
        actor_open_id, chat_id, _ = _resolve_actor_for_tool(
            resolved_store,
            turn_token,
            action="append_sheet_rows",
            target=target_or_token,
            capability="can_write_feishu_docs",
        )
        try:
            result = resolved_docs.append_sheet_rows(
                target_or_token,
                values,
                sheet_id_or_name=sheet_id_or_name,
                cell_range=cell_range,
                prepend=prepend,
                insert_data_option=insert_data_option,
            )
        except FeishuAgentError as exc:
            resolved_store.append_audit_log(
                actor_open_id=actor_open_id,
                chat_id=chat_id,
                action="append_sheet_rows",
                target=target_or_token,
                status="failed",
                detail={"prepend": prepend, "error": str(exc)},
            )
            raise ToolError(str(exc)) from exc
        resolved_store.append_audit_log(
            actor_open_id=actor_open_id,
            chat_id=chat_id,
            action="append_sheet_rows",
            target=str(result.get("spreadsheet_token") or target_or_token),
            status="ok",
            detail={"rows_added": len(values), "prepend": prepend},
        )
        return dict(result)

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=True,
        )
    )
    def style_sheet(
        target_or_token: str,
        sheet_id_or_name: str = "",
        cell_range: str = "",
        style: dict[str, Any] | None = None,
        batch_styles: list[dict[str, Any]] | None = None,
        bold: bool | None = None,
        italic: bool | None = None,
        font_size: str = "",
        text_decoration: str = "",
        fore_color: str = "",
        back_color: str = "",
        h_align: str = "",
        v_align: str = "",
        border_type: str = "",
        border_color: str = "",
        formatter: str | None = None,
        clean: bool | None = None,
        merge_type: str = "",
        unmerge: bool = False,
        turn_token: str = "",
    ) -> dict[str, Any]:
        """Low-risk write: format cells (bold, italic, font_size, fore_color, back_color, h_align='left'|'center'|'right', v_align='top'|'middle'|'bottom', border_type, border_color, formatter, clean, or `batch_styles`) and/or merge/unmerge (`merge_type='MERGE_ALL'|'MERGE_ROWS'|'MERGE_COLUMNS'`, `unmerge=True`)."""
        actor_open_id, chat_id, _ = _resolve_actor_for_tool(
            resolved_store,
            turn_token,
            action="style_sheet",
            target=target_or_token,
            capability="can_write_feishu_docs",
        )
        try:
            result = resolved_docs.style_sheet(
                target_or_token,
                sheet_id_or_name=sheet_id_or_name,
                cell_range=cell_range,
                style=style,
                batch_styles=batch_styles,
                bold=bold,
                italic=italic,
                font_size=font_size or None,
                text_decoration=text_decoration or None,
                fore_color=fore_color or None,
                back_color=back_color or None,
                h_align=h_align or None,
                v_align=v_align or None,
                border_type=border_type or None,
                border_color=border_color or None,
                formatter=formatter,
                clean=clean,
                merge_type=merge_type,
                unmerge=unmerge,
            )
        except FeishuAgentError as exc:
            resolved_store.append_audit_log(
                actor_open_id=actor_open_id,
                chat_id=chat_id,
                action="style_sheet",
                target=target_or_token,
                status="failed",
                detail={"cell_range": cell_range, "error": str(exc)},
            )
            raise ToolError(str(exc)) from exc
        resolved_store.append_audit_log(
            actor_open_id=actor_open_id,
            chat_id=chat_id,
            action="style_sheet",
            target=str(result.get("spreadsheet_token") or target_or_token),
            status="ok",
            detail={"actions": result.get("actions", []), "range": result.get("range", "")},
        )
        return dict(result)

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=False,
            open_world_hint=True,
        )
    )
    def manage_sheet_tabs(
        target_or_token: str,
        action: Literal["add", "copy", "rename", "update_properties"],
        sheet_id_or_name: str = "",
        title: str = "",
        index: int | None = None,
        hidden: bool | None = None,
        frozen_row_count: int | None = None,
        frozen_col_count: int | None = None,
        protect_lock: str = "",
        protect_info: str = "",
        turn_token: str = "",
    ) -> dict[str, Any]:
        """Low-risk write: add, copy, rename, reorder, hide/unhide, freeze rows/columns, or lock/unlock a Feishu Sheet tab. (Use `propose_delete_sheet_tab` to delete a tab.)"""
        actor_open_id, chat_id, _ = _resolve_actor_for_tool(
            resolved_store,
            turn_token,
            action="manage_sheet_tabs",
            target=target_or_token,
            capability="can_write_feishu_docs",
        )
        try:
            result = resolved_docs.manage_sheet_tabs(
                target_or_token,
                action,
                sheet_id_or_name=sheet_id_or_name,
                title=title,
                index=index,
                hidden=hidden,
                frozen_row_count=frozen_row_count,
                frozen_col_count=frozen_col_count,
                protect_lock=protect_lock,
                protect_info=protect_info,
            )
        except FeishuAgentError as exc:
            resolved_store.append_audit_log(
                actor_open_id=actor_open_id,
                chat_id=chat_id,
                action="manage_sheet_tabs",
                target=target_or_token,
                status="failed",
                detail={"tab_action": action, "error": str(exc)},
            )
            raise ToolError(str(exc)) from exc
        resolved_store.append_audit_log(
            actor_open_id=actor_open_id,
            chat_id=chat_id,
            action="manage_sheet_tabs",
            target=str(result.get("spreadsheet_token") or target_or_token),
            status="ok",
            detail={"tab_action": action, "title": title, "sheet_id": result.get("sheet_id", "")},
        )
        return dict(result)

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=False,
            open_world_hint=True,
        )
    )
    def manage_sheet_dimensions(
        target_or_token: str,
        action: Literal["add", "insert", "update", "move"],
        major_dimension: Literal["ROWS", "COLUMNS"],
        sheet_id_or_name: str = "",
        start_index: int | None = None,
        end_index: int | None = None,
        length: int | None = None,
        fixed_size: int | None = None,
        visible: bool | None = None,
        destination_index: int | None = None,
        inherit_style: str = "",
        turn_token: str = "",
    ) -> dict[str, Any]:
        """Low-risk write: add, insert, resize/hide (`update`), or move rows/columns using consistent 1-based inclusive indices (`start_index >= 1`). (Use `propose_delete_sheet_dimension` to delete rows/columns.)"""
        actor_open_id, chat_id, _ = _resolve_actor_for_tool(
            resolved_store,
            turn_token,
            action="manage_sheet_dimensions",
            target=target_or_token,
            capability="can_write_feishu_docs",
        )
        try:
            result = resolved_docs.manage_sheet_dimensions(
                target_or_token,
                action,
                major_dimension,
                sheet_id_or_name=sheet_id_or_name,
                start_index=start_index,
                end_index=end_index,
                length=length,
                fixed_size=fixed_size,
                visible=visible,
                destination_index=destination_index,
                inherit_style=inherit_style,
            )
        except FeishuAgentError as exc:
            resolved_store.append_audit_log(
                actor_open_id=actor_open_id,
                chat_id=chat_id,
                action="manage_sheet_dimensions",
                target=target_or_token,
                status="failed",
                detail={"dim_action": action, "major_dimension": major_dimension, "error": str(exc)},
            )
            raise ToolError(str(exc)) from exc
        resolved_store.append_audit_log(
            actor_open_id=actor_open_id,
            chat_id=chat_id,
            action="manage_sheet_dimensions",
            target=str(result.get("spreadsheet_token") or target_or_token),
            status="ok",
            detail={
                "dim_action": action,
                "major_dimension": major_dimension,
                "start_index": start_index,
                "end_index": end_index,
                "length": length,
            },
        )
        return dict(result)

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=False,
            open_world_hint=True,
        )
    )
    def manage_sheet_filter(
        target_or_token: str,
        action: Literal["get", "create", "update", "delete"],
        sheet_id_or_name: str = "",
        cell_range: str = "",
        col: str = "",
        condition: dict[str, Any] | None = None,
        turn_token: str = "",
    ) -> dict[str, Any]:
        """Get, create, update, or remove a worksheet auto-filter (`sheets/v3/.../filter`)."""
        req_cap = "can_access_feishu_docs" if action == "get" else "can_write_feishu_docs"
        actor_open_id, chat_id, _ = _resolve_actor_for_tool(
            resolved_store,
            turn_token,
            action="manage_sheet_filter",
            target=target_or_token,
            capability=req_cap,
        )
        try:
            result = resolved_docs.manage_sheet_filter(
                target_or_token,
                action,
                sheet_id_or_name=sheet_id_or_name,
                cell_range=cell_range,
                col=col,
                condition=condition,
            )
        except FeishuAgentError as exc:
            if action != "get":
                resolved_store.append_audit_log(
                    actor_open_id=actor_open_id,
                    chat_id=chat_id,
                    action="manage_sheet_filter",
                    target=target_or_token,
                    status="failed",
                    detail={"filter_action": action, "error": str(exc)},
                )
            raise ToolError(str(exc)) from exc
        if action != "get":
            resolved_store.append_audit_log(
                actor_open_id=actor_open_id,
                chat_id=chat_id,
                action="manage_sheet_filter",
                target=str(result.get("spreadsheet_token") or target_or_token),
                status="ok",
                detail={"filter_action": action, "range": result.get("range", "")},
            )
        return dict(result)

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=True,
        )
    )
    def find_in_sheet(
        target_or_token: str,
        find_text: str,
        sheet_id_or_name: str = "",
        cell_range: str = "",
        match_case: bool = False,
        match_entire_cell: bool = False,
        search_by_regex: bool = False,
        include_formulas: bool = False,
        turn_token: str = "",
    ) -> dict[str, Any]:
        """Read-only: find cells matching text or regex inside a Feishu Sheet worksheet or range."""
        _resolve_actor_for_tool(
            resolved_store,
            turn_token,
            action="find_in_sheet",
            target=target_or_token,
            capability="can_access_feishu_docs",
        )
        try:
            return dict(
                resolved_docs.find_in_sheet(
                    target_or_token,
                    find_text,
                    sheet_id_or_name=sheet_id_or_name,
                    cell_range=cell_range,
                    match_case=match_case,
                    match_entire_cell=match_entire_cell,
                    search_by_regex=search_by_regex,
                    include_formulas=include_formulas,
                )
            )
        except FeishuAgentError as exc:
            raise ToolError(str(exc)) from exc

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=False,
            open_world_hint=True,
        )
    )
    def replace_in_sheet(
        target_or_token: str,
        find_text: str,
        replacement: str,
        sheet_id_or_name: str = "",
        cell_range: str = "",
        match_case: bool = False,
        match_entire_cell: bool = False,
        search_by_regex: bool = False,
        include_formulas: bool = False,
        turn_token: str = "",
    ) -> dict[str, Any]:
        """Low-risk write: find and replace text/regex inside a Feishu Sheet worksheet or range."""
        actor_open_id, chat_id, _ = _resolve_actor_for_tool(
            resolved_store,
            turn_token,
            action="replace_in_sheet",
            target=target_or_token,
            capability="can_write_feishu_docs",
        )
        try:
            result = resolved_docs.replace_in_sheet(
                target_or_token,
                find_text,
                replacement,
                sheet_id_or_name=sheet_id_or_name,
                cell_range=cell_range,
                match_case=match_case,
                match_entire_cell=match_entire_cell,
                search_by_regex=search_by_regex,
                include_formulas=include_formulas,
            )
        except FeishuAgentError as exc:
            resolved_store.append_audit_log(
                actor_open_id=actor_open_id,
                chat_id=chat_id,
                action="replace_in_sheet",
                target=target_or_token,
                status="failed",
                detail={"find_text": find_text, "error": str(exc)},
            )
            raise ToolError(str(exc)) from exc
        resolved_store.append_audit_log(
            actor_open_id=actor_open_id,
            chat_id=chat_id,
            action="replace_in_sheet",
            target=str(result.get("spreadsheet_token") or target_or_token),
            status="ok",
            detail={"find_text": find_text, "rows_count": result.get("rows_count", 0)},
        )
        return dict(result)

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=False,
            destructive_hint=True,
            idempotent_hint=False,
            open_world_hint=True,
        )
    )
    def propose_delete_sheet_tab(
        target_or_token: str,
        sheet_id_or_name: str,
        turn_token: str,
        reason: str = "",
    ) -> dict[str, Any]:
        """High-risk Sheet deletion (approval required): stage deleting a worksheet tab without deleting immediately."""
        clean_target = (target_or_token or "").strip()
        turn = _require_active_turn(
            resolved_store,
            turn_token,
            action="propose_delete_sheet_tab",
            target=clean_target,
        )
        _require_turn_permission(
            resolved_store,
            turn,
            capability="can_write_feishu_docs",
            action="propose_delete_sheet_tab",
            target=clean_target,
        )
        try:
            prepared = resolved_docs.prepare_delete_sheet_tab(clean_target, sheet_id_or_name)
        except FeishuAgentError as exc:
            resolved_store.append_audit_log(
                actor_open_id=turn.requester_open_id,
                chat_id=turn.chat_id,
                action="propose_delete_sheet_tab",
                target=clean_target,
                status="failed",
                detail={"sheet_id_or_name": sheet_id_or_name, "error": str(exc)},
            )
            raise ToolError(str(exc)) from exc

        clean_reason = (reason or "").strip()
        summary = str(prepared["summary"])
        if clean_reason:
            summary = f"{summary} (Reason: {clean_reason})"

        return _finalize_high_risk_proposal(
            settings=settings,
            store=resolved_store,
            docs_service=resolved_docs,
            turn=turn,
            action_type="delete_sheet_tab",
            audit_action="propose_delete_sheet_tab",
            document_id=str(prepared["document_id"]),
            doc_label=str(prepared["doc_label"]),
            summary=summary,
            preview_before=str(prepared["preview_before"]),
            preview_after=str(prepared["preview_after"]),
            payload=dict(prepared["payload"]),
            extra_audit_detail={"payload": dict(prepared["payload"])},
        )

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=False,
            destructive_hint=True,
            idempotent_hint=False,
            open_world_hint=True,
        )
    )
    def propose_delete_sheet_dimension(
        target_or_token: str,
        major_dimension: Literal["ROWS", "COLUMNS"],
        start_index: int,
        end_index: int,
        turn_token: str,
        sheet_id_or_name: str = "",
        reason: str = "",
    ) -> dict[str, Any]:
        """High-risk Sheet deletion (approval required): stage deleting 1-based inclusive rows/columns without deleting immediately."""
        clean_target = (target_or_token or "").strip()
        turn = _require_active_turn(
            resolved_store,
            turn_token,
            action="propose_delete_sheet_dimension",
            target=clean_target,
        )
        _require_turn_permission(
            resolved_store,
            turn,
            capability="can_write_feishu_docs",
            action="propose_delete_sheet_dimension",
            target=clean_target,
        )
        try:
            prepared = resolved_docs.prepare_delete_sheet_dimension(
                clean_target,
                major_dimension,
                start_index,
                end_index,
                sheet_id_or_name=sheet_id_or_name,
            )
        except FeishuAgentError as exc:
            resolved_store.append_audit_log(
                actor_open_id=turn.requester_open_id,
                chat_id=turn.chat_id,
                action="propose_delete_sheet_dimension",
                target=clean_target,
                status="failed",
                detail={
                    "major_dimension": major_dimension,
                    "start_index": start_index,
                    "end_index": end_index,
                    "error": str(exc),
                },
            )
            raise ToolError(str(exc)) from exc

        clean_reason = (reason or "").strip()
        summary = str(prepared["summary"])
        if clean_reason:
            summary = f"{summary} (Reason: {clean_reason})"

        return _finalize_high_risk_proposal(
            settings=settings,
            store=resolved_store,
            docs_service=resolved_docs,
            turn=turn,
            action_type="delete_sheet_dimension",
            audit_action="propose_delete_sheet_dimension",
            document_id=str(prepared["document_id"]),
            doc_label=str(prepared["doc_label"]),
            summary=summary,
            preview_before=str(prepared["preview_before"]),
            preview_after=str(prepared["preview_after"]),
            payload=dict(prepared["payload"]),
            extra_audit_detail={"payload": dict(prepared["payload"])},
        )

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=False,
            open_world_hint=False,
        )
    )
    def schedule_feishu_alarm(
        message_or_prompt: str,
        turn_token: str,
        delay: str = "",
        run_at: str = "",
        mode: Literal["agent", "remind"] = "agent",
        repeat_every: str = "",
        model: str = "",
    ) -> dict[str, Any]:
        """Schedule a persistent Feishu alarm/reminder or autonomous follow-up check in the active chat/thread.

        - Pass either `delay` (e.g. '10m', '30m', '2h', '90s') OR `run_at` (local time e.g. '08:30', '2026-12-18 09:00', or ISO-8601).
        - `mode='remind'`: pushes a direct reminder card when due (zero LLM cost).
        - `mode='agent'`: wakes up Antigravity in this exact Feishu chat/thread when due to run tools/checks and reply to the user.
        - Optional `repeat_every` (e.g. '30m', '1h', '24h') makes it recurring; leave empty for a one-shot alarm.
        - Optional `model`: override the model for `mode='agent'` alarm turns ONLY (e.g. `'he'` / `'gemini-helium-xhigh'` for routine status/code checks; leave empty for milestone/deep analysis to inherit the session default).
        - For full `/goal`-style autonomous supervision of a long-running task until it completes
          (e.g. "用 goal 盯着训练直到跑完"), use `start_feishu_goal` instead: it renders a persistent
          interactive Goal card with control buttons and updates it in-place on every check-in.
        """
        clean_prompt = (message_or_prompt or "").strip()
        if not clean_prompt:
            raise ToolError("message_or_prompt must not be empty.")

        turn = _require_active_turn(
            resolved_store,
            turn_token,
            action="schedule_feishu_alarm",
            target=clean_prompt[:80],
        )
        _require_turn_permission(
            resolved_store,
            turn,
            capability="can_manage_goals",
            action="schedule_feishu_alarm",
            target=clean_prompt[:80],
        )
        run_dt = parse_schedule_run_at(delay=delay, run_at=run_at)
        if run_dt is None:
            raise ToolError(
                "Must provide a valid `delay` (e.g. '10m', '1h', '90s') or `run_at` "
                "(e.g. '08:30', '2026-12-18 09:00', or ISO-8601)."
            )

        interval_seconds = 0
        max_iterations = 1
        clean_repeat = (repeat_every or "").strip()
        if clean_repeat:
            parsed_rep = parse_duration_seconds(
                clean_repeat,
                min_seconds=60,
                max_seconds=MAX_ALARM_DELAY_SECONDS,
            )
            if parsed_rep is None:
                raise ToolError(f"Invalid repeat_every duration: '{repeat_every}'.")
            interval_seconds = parsed_rep
            max_iterations = 0

        target_chat_id = turn.chat_id.split("::thread::", 1)[0]
        task_kind: Literal["reminder", "agent_alarm"] = (
            "reminder" if mode == "remind" else "agent_alarm"
        )
        resolved_model_override = (
            resolve_goal_model_alias(model) if task_kind == "agent_alarm" else None
        )
        created = resolved_store.create_goal_task(
            session_key=turn.chat_id,
            feishu_chat_id=target_chat_id,
            requester_open_id=turn.requester_open_id,
            goal_prompt=clean_prompt,
            task_kind=task_kind,
            model_override=resolved_model_override,
            interval_seconds=interval_seconds,
            max_iterations=max_iterations,
            reply_to_message_id=turn.reply_to_message_id,
            reply_in_thread=turn.reply_in_thread,
            next_run_at=iso_utc(run_dt),
        )
        resolved_store.append_audit_log(
            actor_open_id=turn.requester_open_id,
            chat_id=turn.chat_id,
            action="schedule_feishu_alarm",
            target=created.goal_id,
            status="ok",
            detail={
                "task_kind": task_kind,
                "model_override": created.model_override,
                "next_run_at": created.next_run_at,
                "interval_seconds": interval_seconds,
                "max_iterations": max_iterations,
            },
        )
        return {
            "status": "scheduled",
            "alarm_id": created.goal_id,
            "mode": mode,
            "task_kind": task_kind,
            "model_override": created.model_override or "",
            "next_run_at": created.next_run_at,
            "next_run_local": format_iso_local(created.next_run_at),
            "recurring": max_iterations == 0,
            "repeat_interval": format_duration_cn(interval_seconds) if interval_seconds else "",
            "reply_in_thread": created.reply_in_thread,
        }

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=False,
            open_world_hint=False,
        )
    )
    async def start_feishu_swarm(
        task_prompt: str,
        turn_token: str,
    ) -> dict[str, Any]:
        """Launch a native Feishu `/swarm` multi-agent ACP session with live board card updates.

        Use this whenever the user asks in natural language inside Feishu to run a task with Swarm
        (e.g. "用 swarm 并行审计…", "开个 swarm 帮我做…") WITHOUT explicitly typing `/swarm`.
        Once this returns `status == "scheduled_swarm_launch"`, stop calling other tools, briefly
        acknowledge in 1-2 sentences, and finish the current turn immediately so the bridge hands
        off into the persistent ACP Swarm session (showing the live `🐝 Swarm 正在启动...` card,
        real-time member roster/board, non-interruptible follow-ups, and final collaboration graph).

        - `task_prompt`: clear self-contained Swarm task brief (include relevant file paths/constraints).
        - `turn_token`: active turn token from the prompt header.
        """
        clean_task = (task_prompt or "").strip()
        if not clean_task:
            raise ToolError("task_prompt must not be empty.")

        turn = _require_active_turn(
            resolved_store,
            turn_token,
            action="start_feishu_swarm",
            target=clean_task[:80],
        )
        _require_turn_permission(
            resolved_store,
            turn,
            capability="can_use_swarm",
            action="start_feishu_swarm",
            target=clean_task[:80],
        )

        bridge_res: dict[str, Any] | None = None
        if orchestrator is not None:
            orch_loop = orchestrator_loop or getattr(orchestrator, "_loop", None)
            try:
                coro = orchestrator.request_feishu_swarm(
                    session_key=turn.chat_id,
                    task_prompt=clean_task,
                    requester_open_id=turn.requester_open_id,
                    reply_to_message_id=turn.reply_to_message_id,
                    reply_in_thread=turn.reply_in_thread,
                    source_turn_token=turn.turn_token,
                )
                if orch_loop is not None:
                    if orch_loop.is_closed() or not orch_loop.is_running():
                        raise FeishuAgentError("Feishu bridge orchestrator loop is not running.")
                    bridge_res = await _run_on_orch_loop(orch_loop, coro, timeout=20.0)
                else:
                    bridge_res = await asyncio.wait_for(coro, timeout=20.0)
            except (ValueError, RuntimeError, TimeoutError, FeishuAgentError) as exc:
                resolved_store.append_audit_log(
                    actor_open_id=turn.requester_open_id,
                    chat_id=turn.chat_id,
                    action="start_feishu_swarm",
                    target=turn.chat_id,
                    status="failed",
                    detail={"error": str(exc), "preview": clean_task[:120]},
                )
                raise ToolError(f"Failed to launch Feishu Swarm: {exc}") from exc
        else:
            bridge_res = await _post_swarm_to_loopback_bridge(
                settings,
                session_key=turn.chat_id,
                task_prompt=clean_task,
                requester_open_id=turn.requester_open_id,
                reply_to_message_id=turn.reply_to_message_id,
                reply_in_thread=turn.reply_in_thread,
                source_turn_token=turn.turn_token,
            )

        if bridge_res is None:
            resolved_store.append_audit_log(
                actor_open_id=turn.requester_open_id,
                chat_id=turn.chat_id,
                action="start_feishu_swarm",
                target=turn.chat_id,
                status="failed",
                detail={"error": "Feishu bridge unavailable", "preview": clean_task[:120]},
            )
            raise ToolError(
                "Feishu bridge orchestrator is not reachable to launch a native Swarm. "
                "Ensure `feishu-agent run` is active or ask the user to send `/swarm <task>`."
            )

        resolved_store.append_audit_log(
            actor_open_id=turn.requester_open_id,
            chat_id=turn.chat_id,
            action="start_feishu_swarm",
            target=turn.chat_id,
            status=str(bridge_res.get("status") or "ok"),
            detail={
                "mode": bridge_res.get("mode", ""),
                "reply_in_thread": bool(bridge_res.get("reply_in_thread", turn.reply_in_thread)),
                "preview": clean_task[:120],
            },
        )
        return bridge_res

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=False,
            open_world_hint=False,
        )
    )
    def start_feishu_goal(
        goal_prompt: str,
        turn_token: str,
        interval: str = "15m",
        first_check_delay: str = "",
        initial_summary: str = "",
        max_iterations: int = 0,
        replace_existing: bool = False,
        model: str = "",
    ) -> dict[str, Any]:
        """Start a persistent `/goal` autonomous supervision task in the active Feishu chat/thread.

        Use when the user wants a long-running job (training, build, deploy, crawl...) continuously
        monitored until completion. Antigravity is woken every `interval` in this exact chat/thread
        to inspect progress, and Feishu shows one persistent interactive Goal card (立即巡检 /
        暂停监督 / 停止目标) that is updated in-place on each check-in.

        - `goal_prompt`: what to supervise and the completion criteria.
        - `interval`: check-in period, e.g. '5m', '15m', '1h' (clamped to 1m..4h; default 15m).
        - `first_check_delay`: empty = first auto check after `interval` (you already inspected
          now); 'now' = trigger Check #1 right after this turn; or a delay like '5m'.
        - `initial_summary`: status found by your immediate inspection in this turn (shown on card).
        - `max_iterations`: 0 = unlimited until the goal is completed/stopped.
        - `replace_existing`: cancel an existing active/paused goal in this chat and start this one.
        - `model`: optional model override for scheduled goal check-in turns ONLY (e.g. `'he'` /
          `'gemini-helium-xhigh'` for routine status/code/training polling; leave empty for
          milestone/deep-analysis supervision to inherit the session default).
        """
        clean_prompt = (goal_prompt or "").strip()
        if not clean_prompt:
            raise ToolError("goal_prompt must not be empty.")

        turn = _require_active_turn(
            resolved_store,
            turn_token,
            action="start_feishu_goal",
            target=clean_prompt[:80],
        )
        _require_turn_permission(
            resolved_store,
            turn,
            capability="can_manage_goals",
            action="start_feishu_goal",
            target=clean_prompt[:80],
        )

        clean_interval = (interval or "").strip()
        if not clean_interval:
            interval_seconds = DEFAULT_GOAL_INTERVAL_SECONDS
        else:
            parsed_interval = parse_duration_seconds(clean_interval)
            if parsed_interval is None:
                raise ToolError(
                    f"Invalid interval duration: '{interval}'. Use e.g. '5m', '15m', '1h'."
                )
            interval_seconds = parsed_interval

        clean_delay = (first_check_delay or "").strip()
        if not clean_delay:
            run_dt = utc_now() + timedelta(seconds=interval_seconds)
        elif clean_delay.lower() in ("now", "0", "0s", "immediately"):
            run_dt = utc_now()
        else:
            parsed_dt = parse_schedule_run_at(delay=clean_delay)
            if parsed_dt is None:
                raise ToolError(
                    f"Invalid first_check_delay: '{first_check_delay}'. "
                    "Use '' (after interval), 'now', or a delay like '5m'."
                )
            run_dt = parsed_dt

        existing_goals = [
            t
            for t in resolved_store.list_goal_tasks(
                session_key=turn.chat_id,
                statuses=("active", "paused"),
                limit=200,
            )
            if t.task_kind == "goal"
        ]
        replaced_goal_ids: list[str] = []
        if existing_goals and not replace_existing:
            first = existing_goals[0]
            raise ToolError(
                f"An existing /goal '{first.goal_id}' (status={first.status}) is already "
                f"supervising this chat: '{first.goal_prompt[:80]}'. Pass replace_existing=True "
                "to replace it, or cancel it first via cancel_feishu_alarm."
            )
        for old in existing_goals:
            resolved_store.update_goal_task(
                old.goal_id,
                status="cancelled",
                last_note="Replaced via start_feishu_goal",
            )
            replaced_goal_ids.append(old.goal_id)

        clean_max = max(0, int(max_iterations or 0))
        clean_summary = (initial_summary or "").strip()[:800]
        phase_history: list[dict[str, Any]] = []
        if clean_summary:
            phase_history.append(
                {
                    "iter": 0,
                    "at": iso_utc(),
                    "outcome": "startup",
                    "summary": clean_summary[:600],
                    "duration_seconds": 0.0,
                    "tool_calls_count": 0,
                }
            )
        target_chat_id = turn.chat_id.split("::thread::", 1)[0]
        resolved_model_override = resolve_goal_model_alias(model)
        created = resolved_store.create_goal_task(
            session_key=turn.chat_id,
            feishu_chat_id=target_chat_id,
            requester_open_id=turn.requester_open_id,
            goal_prompt=clean_prompt,
            task_kind="goal",
            model_override=resolved_model_override,
            interval_seconds=interval_seconds,
            max_iterations=clean_max,
            reply_to_message_id=turn.reply_to_message_id,
            reply_in_thread=turn.reply_in_thread,
            next_run_at=iso_utc(run_dt),
            last_summary=clean_summary,
            phase_history=phase_history,
        )
        resolved_store.append_audit_log(
            actor_open_id=turn.requester_open_id,
            chat_id=turn.chat_id,
            action="start_feishu_goal",
            target=created.goal_id,
            status="ok",
            detail={
                "model_override": created.model_override,
                "next_run_at": created.next_run_at,
                "interval_seconds": interval_seconds,
                "max_iterations": clean_max,
                "replaced_goal_ids": replaced_goal_ids,
            },
        )
        return {
            "status": "started",
            "goal_id": created.goal_id,
            "task_kind": "goal",
            "model_override": created.model_override or "",
            "interval_seconds": interval_seconds,
            "interval_human": format_duration_cn(interval_seconds),
            "next_run_at": created.next_run_at,
            "next_run_local": format_iso_local(created.next_run_at),
            "max_iterations": clean_max,
            "replaced_goal_ids": replaced_goal_ids,
            "reply_in_thread": created.reply_in_thread,
            "note": (
                "Goal started. Feishu will automatically show a persistent interactive Goal card "
                "(立即巡检 / 暂停监督 / 停止目标) in this chat and update it in-place on each "
                "check-in; no need to create local cron/sleep loops or extra alarms. Briefly tell "
                "the user the goal is running and when the next check happens."
            ),
        }

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        )
    )
    def list_feishu_alarms(turn_token: str) -> dict[str, Any]:
        """List active and paused Feishu alarms, reminders, and `/goal` tasks for the current requester."""
        turn = _require_active_turn(
            resolved_store,
            turn_token,
            action="list_feishu_alarms",
            target="list",
        )
        _require_turn_permission(
            resolved_store,
            turn,
            capability="can_manage_goals",
            action="list_feishu_alarms",
            target="list",
        )
        tasks = resolved_store.list_goal_tasks(statuses=("active", "paused"), limit=30)
        owned = [t for t in tasks if t.requester_open_id == turn.requester_open_id]
        return {
            "count": len(owned),
            "items": [
                {
                    "alarm_id": t.goal_id,
                    "task_kind": t.task_kind,
                    "status": t.status,
                    "in_current_session": t.session_key == turn.chat_id,
                    "prompt": t.goal_prompt,
                    "iteration_count": t.iteration_count,
                    "model_override": t.model_override or "",
                    "recurring": t.max_iterations == 0,
                    "interval_seconds": t.interval_seconds,
                    "next_run_local": format_iso_local(t.next_run_at),
                    "card_message_id": t.card_message_id,
                }
                for t in owned
            ],
        }

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        )
    )
    def cancel_feishu_alarm(alarm_id: str, turn_token: str) -> dict[str, Any]:
        """Cancel an active or paused Feishu alarm, reminder, or `/goal` task belonging to the requester."""
        clean_id = (alarm_id or "").strip()
        if not clean_id:
            raise ToolError("alarm_id must not be empty.")
        turn = _require_active_turn(
            resolved_store,
            turn_token,
            action="cancel_feishu_alarm",
            target=clean_id,
        )
        _require_turn_permission(
            resolved_store,
            turn,
            capability="can_manage_goals",
            action="cancel_feishu_alarm",
            target=clean_id,
        )
        existing = resolved_store.get_goal_task(clean_id)
        if existing is None:
            raise ToolError(f"Alarm/goal '{clean_id}' not found.")
        if existing.requester_open_id != turn.requester_open_id:
            raise ToolError("Refused: only the original requester can cancel this alarm/goal.")
        updated = resolved_store.update_goal_task(
            clean_id,
            status="cancelled",
            last_note="Cancelled via MCP tool",
        )
        resolved_store.append_audit_log(
            actor_open_id=turn.requester_open_id,
            chat_id=turn.chat_id,
            action="cancel_feishu_alarm",
            target=clean_id,
            status="cancelled",
            detail={"task_kind": existing.task_kind},
        )
        return {
            "status": "cancelled",
            "alarm_id": clean_id,
            "task_kind": existing.task_kind,
            "previous_status": existing.status,
            "new_status": updated.status if updated else "cancelled",
        }

    # ------------------------------------------------------------------
    # Admin Control Plane: Per-Group Policy & Member RBAC Management
    # ------------------------------------------------------------------
    def _get_feishu_client() -> Any | None:
        for owner in (orchestrator, resolved_docs):
            if owner is None:
                continue
            for attr in ("feishu_client", "client"):
                cand = getattr(owner, attr, None)
                if cand is not None:
                    return cand
        return None

    def _list_bot_chats_safe() -> dict[str, dict[str, Any]]:
        client = _get_feishu_client()
        fn = getattr(client, "list_bot_chats", None) if client is not None else None
        if not callable(fn):
            return {}
        try:
            raw_chats = fn()
        except Exception as exc:
            logger.warning("list_bot_chats failed in MCP control plane: %s", exc)
            return {}
        out: dict[str, dict[str, Any]] = {}
        if isinstance(raw_chats, list):
            for entry in raw_chats:
                if not isinstance(entry, dict):
                    continue
                cid = str(entry.get("chat_id") or "").strip()
                if cid:
                    out[cid] = dict(entry)
        return out

    def _effective_workspace_for_policy(policy: GroupPolicyConfig) -> tuple[str, Path]:
        ws_name = policy.workspace.strip() or settings.workspaces.default
        if ws_name and ws_name in settings.workspaces.items:
            return ws_name, settings.resolve_workspace_path(ws_name)
        if settings.workspaces.default and settings.workspaces.default in settings.workspaces.items:
            return settings.workspaces.default, settings.resolve_workspace_path(
                settings.workspaces.default
            )
        return ws_name, settings.base_dir.resolve()

    def _build_group_summary(
        cid: str,
        *,
        bot_chats: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        rt_override = resolved_store.get_group_policy_override(cid)
        policy = (
            settings.get_group_policy(cid, runtime_override=rt_override)
            or GroupPolicyConfig()
        )
        bot_meta = bot_chats.get(cid) or {}
        eff_name = policy.name.strip() or str(bot_meta.get("name") or "").strip()
        eff_ws_name, eff_ws_path = _effective_workspace_for_policy(policy)
        admin_access = settings.resolve_group_effective_file_access(
            chat_id=cid,
            chat_type="group",
            permissions=build_effective_permissions("admin"),
            workspace_path=eff_ws_path,
            runtime_group_override=rt_override,
        )
        if policy.default_member_overrides.can_use_local_files is not None:
            default_local_files = bool(policy.default_member_overrides.can_use_local_files)
        else:
            default_local_files = bool(
                ROLE_PRESETS[policy.default_member_role].can_use_local_files
            )
        eff_session_scope = policy.session_scope or settings.feishu.group_session_scope
        eff_require_mention = (
            policy.require_mention
            if policy.require_mention is not None
            else settings.feishu.require_group_mention
        )
        return {
            "chat_id": cid,
            "name": eff_name,
            "description": str(bot_meta.get("description") or "").strip(),
            "enabled": policy.enabled,
            "file_scope": policy.file_scope or "unrestricted",
            "configured_file_scope": policy.file_scope,
            "workspace": policy.workspace,
            "effective_workspace": eff_ws_name,
            "allowed_paths": list(policy.allowed_paths),
            "effective_allowed_dirs": list(admin_access.allowed_dirs),
            "primary_workspace": admin_access.primary_workspace,
            "enforce_scope_for_admins": policy.enforce_scope_for_admins,
            "allow_all_members": policy.allow_all_members,
            "default_member_role": policy.default_member_role,
            "default_member_can_use_local_files": default_local_files,
            "context_enabled": policy.context_enabled,
            "context_max_messages": policy.context_max_messages,
            "session_scope": eff_session_scope,
            "require_mention": eff_require_mention,
            "cached_messages_count": resolved_store.count_group_messages(cid),
            "has_runtime_override": bool(rt_override),
        }

    def _collect_managed_groups() -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
        bot_chats = _list_bot_chats_safe()
        chat_ids: set[str] = set(bot_chats.keys())
        for cid in settings.feishu.groups:
            clean = str(cid or "").strip()
            if clean and clean != "*":
                chat_ids.add(clean)
        for cid in settings.feishu.allowed_chat_ids:
            clean = str(cid or "").strip()
            if clean and clean != "*":
                chat_ids.add(clean)
        for cid in resolved_store.list_known_group_chat_ids():
            clean = str(cid or "").strip()
            if clean and clean != "*":
                chat_ids.add(clean)

        summaries = [
            _build_group_summary(cid, bot_chats=bot_chats) for cid in sorted(chat_ids)
        ]
        summaries.sort(
            key=lambda g: (
                0 if g["name"] else 1,
                g["name"].lower(),
                g["chat_id"],
            )
        )
        return summaries, bot_chats

    def _can_actor_admin_group(open_id: str, cid: str) -> bool:
        clean_oid = (open_id or "").strip()
        if not clean_oid:
            return False
        if settings.is_global_admin(clean_oid):
            return True
        rt_ov = resolved_store.get_group_policy_override(cid)
        target_perms = settings.resolve_member_permissions(
            clean_oid,
            chat_id=cid,
            chat_type="group",
            runtime_group_override=rt_ov,
        )
        return bool(target_perms is not None and target_perms.can_admin_commands)

    def _require_target_group_admin(
        active_turn: ActiveTurn | None,
        cid: str,
        *,
        action: str,
    ) -> None:
        """Enforce target-group admin authorization for non-global admins."""
        if active_turn is None:
            return
        if _can_actor_admin_group(active_turn.requester_open_id, cid):
            return
        resolved_store.append_audit_log(
            actor_open_id=active_turn.requester_open_id,
            chat_id=active_turn.chat_id,
            action=action,
            target=cid,
            status="denied",
            detail={
                "reason": "target_group_admin_denied",
                "target_chat_id": cid,
            },
        )
        raise ToolError(
            f"Permission denied: you do not have admin permissions for group '{cid}'."
        )

    def _resolve_group_target(
        chat_id_or_name: str,
        *,
        active_turn: ActiveTurn | None = None,
        action: str = "group_admin",
    ) -> tuple[str | None, dict[str, Any] | None, dict[str, dict[str, Any]]]:
        """Resolve `chat_id_or_name` to `(chat_id, ambiguous_response, bot_chats)` with target-group scoping."""
        query = (chat_id_or_name or "").strip()
        if not query:
            raise ToolError("chat_id_or_name must not be empty.")
        summaries, bot_chats = _collect_managed_groups()

        restrict_to_actor = (
            active_turn is not None
            and not settings.is_global_admin(active_turn.requester_open_id)
        )
        actor_oid = active_turn.requester_open_id if active_turn is not None else ""

        def _filter_authorized(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
            if not restrict_to_actor:
                return items
            return [g for g in items if _can_actor_admin_group(actor_oid, g["chat_id"])]

        for g in summaries:
            if g["chat_id"] == query:
                _require_target_group_admin(active_turn, g["chat_id"], action=action)
                return g["chat_id"], None, bot_chats

        q_low = query.lower()
        exact_name = [g for g in summaries if g["name"] and g["name"].lower() == q_low]
        if exact_name:
            auth_exact = _filter_authorized(exact_name)
            if not auth_exact:
                _require_target_group_admin(active_turn, exact_name[0]["chat_id"], action=action)
            if len(auth_exact) == 1:
                return auth_exact[0]["chat_id"], None, bot_chats
            return (
                None,
                {
                    "status": "ambiguous",
                    "query": query,
                    "candidates": [
                        {
                            "chat_id": g["chat_id"],
                            "name": g["name"],
                            "file_scope": g["file_scope"],
                            "workspace": g["effective_workspace"],
                        }
                        for g in auth_exact
                    ],
                    "message": f"Multiple groups match '{query}'. Specify the exact chat_id.",
                },
                bot_chats,
            )

        partial_name = [g for g in summaries if g["name"] and q_low in g["name"].lower()]
        if partial_name:
            auth_partial = _filter_authorized(partial_name)
            if not auth_partial:
                _require_target_group_admin(active_turn, partial_name[0]["chat_id"], action=action)
            if len(auth_partial) == 1:
                return auth_partial[0]["chat_id"], None, bot_chats
            return (
                None,
                {
                    "status": "ambiguous",
                    "query": query,
                    "candidates": [
                        {
                            "chat_id": g["chat_id"],
                            "name": g["name"],
                            "file_scope": g["file_scope"],
                            "workspace": g["effective_workspace"],
                        }
                        for g in auth_partial
                    ],
                    "message": f"Multiple groups partially match '{query}'. Specify the exact chat_id.",
                },
                bot_chats,
            )

        if query.startswith("oc_"):
            _require_target_group_admin(active_turn, query, action=action)
            return query, None, bot_chats

        visible_summaries = _filter_authorized(summaries)
        known_hint = ", ".join(
            f"{g['name']} ({g['chat_id']})" if g["name"] else g["chat_id"]
            for g in visible_summaries[:10]
        )
        raise ToolError(
            f"Group '{query}' not found. Known groups: {known_hint or '(none)'}."
        )

    def _collect_group_members(
        cid: str,
        *,
        policy: GroupPolicyConfig,
        rt_override: dict[str, Any],
        eff_ws_path: Path,
    ) -> list[dict[str, Any]]:
        speakers = resolved_store.list_recent_group_speakers(cid, limit=50)
        speaker_names = {
            str(s["open_id"]): str(s.get("display_name") or "").strip()
            for s in speakers
            if s.get("open_id")
        }
        member_ids: list[str] = []
        seen: set[str] = set()
        for source in (
            settings.feishu.allowed_open_ids,
            policy.admins,
            list(policy.members.keys()),
            policy.blocked_open_ids,
            list(settings.feishu.members.keys()),
            [str(s["open_id"]) for s in speakers if s.get("open_id")],
        ):
            for raw_oid in source:
                oid = str(raw_oid or "").strip()
                if oid and oid not in seen:
                    seen.add(oid)
                    member_ids.append(oid)

        members_out: list[dict[str, Any]] = []
        for oid in member_ids:
            perms = settings.resolve_member_permissions(
                oid,
                chat_id=cid,
                chat_type="group",
                runtime_group_override=rt_override,
            )
            cached_name = resolved_store.get_cached_user_name(oid) or ""
            display_name = (
                (perms.display_name if perms is not None else "")
                or speaker_names.get(oid, "")
                or cached_name
                or (policy.members[oid].display_name if oid in policy.members else "")
                or (
                    settings.feishu.members[oid].display_name
                    if oid in settings.feishu.members
                    else ""
                )
            ).strip()
            file_access = (
                settings.resolve_group_effective_file_access(
                    chat_id=cid,
                    chat_type="group",
                    permissions=perms,
                    workspace_path=eff_ws_path,
                    runtime_group_override=rt_override,
                )
                if perms is not None
                else None
            )
            members_out.append(
                {
                    "open_id": oid,
                    "display_name": display_name,
                    "is_global_admin": settings.is_global_admin(oid),
                    "is_group_admin": oid in policy.admins,
                    "is_blocked": oid in policy.blocked_open_ids,
                    "permissions": perms.model_dump(mode="json") if perms is not None else None,
                    "effective_file_access": (
                        file_access.model_dump(mode="json") if file_access is not None else None
                    ),
                }
            )
        return members_out

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=True,
        )
    )
    def list_managed_groups(turn_token: str = "") -> dict[str, Any]:
        """List all known Feishu groups managed by this bot along with effective file_scope, workspace, allowed_paths, and RBAC settings.

        Requires admin (`can_admin_commands`) permission. Merges live `im/v1/chats` groups,
        configured `feishu.groups`, `allowed_chat_ids`, and SQLite-observed groups.
        Non-global admins only see groups where they hold `can_admin_commands`.
        """
        _, _, active_turn = _resolve_actor_for_tool(
            resolved_store,
            turn_token,
            action="list_managed_groups",
            target="*",
            capability="can_admin_commands",
        )
        summaries, _ = _collect_managed_groups()
        if active_turn is not None and not settings.is_global_admin(active_turn.requester_open_id):
            summaries = [
                g
                for g in summaries
                if _can_actor_admin_group(active_turn.requester_open_id, g["chat_id"])
            ]
        available_workspaces = [
            {
                "name": name,
                "path": str(settings.resolve_workspace_path(name)),
                "description": entry.description,
            }
            for name, entry in sorted(settings.workspaces.items.items())
        ]
        return {
            "count": len(summaries),
            "default_workspace": settings.workspaces.default,
            "available_workspaces": available_workspaces,
            "groups": summaries,
        }

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=True,
        )
    )
    def get_group_policy(
        chat_id_or_name: str,
        turn_token: str = "",
    ) -> dict[str, Any]:
        """Inspect full effective policy, allowed directories, file access rules, and member permissions for a Feishu group.

        Requires admin (`can_admin_commands`) permission. Accepts exact `chat_id` or case-insensitive
        group name (returns a `status="ambiguous"` candidate list when multiple groups match).
        """
        _, _, active_turn = _resolve_actor_for_tool(
            resolved_store,
            turn_token,
            action="get_group_policy",
            target=(chat_id_or_name or "").strip(),
            capability="can_admin_commands",
        )
        cid, ambiguous, bot_chats = _resolve_group_target(
            chat_id_or_name,
            active_turn=active_turn,
            action="get_group_policy",
        )
        if ambiguous is not None:
            return ambiguous
        assert cid is not None

        rt_override = resolved_store.get_group_policy_override(cid)
        policy = (
            settings.get_group_policy(cid, runtime_override=rt_override)
            or GroupPolicyConfig()
        )
        summary = _build_group_summary(cid, bot_chats=bot_chats)
        _, eff_ws_path = _effective_workspace_for_policy(policy)
        admin_access = settings.resolve_group_effective_file_access(
            chat_id=cid,
            chat_type="group",
            permissions=build_effective_permissions("admin"),
            workspace_path=eff_ws_path,
            runtime_group_override=rt_override,
        )
        default_member_perms = build_effective_permissions(
            policy.default_member_role,
            overrides=policy.default_member_overrides,
        )
        default_member_access = settings.resolve_group_effective_file_access(
            chat_id=cid,
            chat_type="group",
            permissions=default_member_perms,
            workspace_path=eff_ws_path,
            runtime_group_override=rt_override,
        )
        members = _collect_group_members(
            cid,
            policy=policy,
            rt_override=rt_override,
            eff_ws_path=eff_ws_path,
        )
        return {
            "status": "ok",
            "group": summary,
            "policy": policy.model_dump(mode="json"),
            "runtime_override": rt_override,
            "effective_allowed_dirs": list(admin_access.allowed_dirs),
            "primary_workspace": admin_access.primary_workspace,
            "effective_file_access": {
                "admin": admin_access.model_dump(mode="json"),
                "default_member": default_member_access.model_dump(mode="json"),
            },
            "members": members,
        }

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        )
    )
    def update_group_policy(
        chat_id_or_name: str,
        file_scope: str | None = None,
        workspace: str | None = None,
        allowed_paths: list[str] | None = None,
        enforce_scope_for_admins: bool | None = None,
        allow_all_members: bool | None = None,
        default_member_role: str | None = None,
        default_member_can_use_local_files: bool | None = None,
        context_enabled: bool | None = None,
        context_max_messages: int | None = None,
        session_scope: str | None = None,
        require_mention: bool | None = None,
        enabled: bool | None = None,
        turn_token: str = "",
    ) -> dict[str, Any]:
        """Update a Feishu group's file access scope, workspace/allowed directories, and RBAC settings (P2P admin only).

        SECURITY:
        - STRICTLY requires a valid, non-expired P2P private-chat admin `turn_token` with
          `can_admin_commands=True`. Rejected on ALL group turns (even for admins) and when
          `turn_token` is empty/forged/expired.

        USAGE GUIDE FOR P2P ADMIN ASSISTANT:
        - When the user asks to restrict a group so it can ONLY view files under a specific
          workspace or directory for all members: set `file_scope="workspace_ro"`, `workspace`
          (configured workspace name) or `allowed_paths` (existing absolute directory paths),
          `enforce_scope_for_admins=True`, and (if non-admin members should be able to read
          those workspace files) `default_member_can_use_local_files=True` (file writes and
          shell commands remain hard-denied by `workspace_ro`).
        - Valid `file_scope` values: `"none"` (no local files/commands), `"workspace_ro"`
          (read-only inside allowed dirs; writes & shell commands hard-denied), `"workspace_rw"`
          (read/write inside allowed dirs), `"unrestricted"` (no group ceiling), or `""` / `"inherit"`.
        - Valid `session_scope` values: `"hybrid"` (main group conversation + independent sub-topics
          for threads/`/topic`/`/fork`; aliases: `"混合"`, `"主对话+子话题"`), `"chat"` (single shared group
          conversation), `"thread"` (every topic/reply thread isolated), or `"inherit"` / `""`.
        - Pass `allowed_paths=[]` to clear custom directory paths and fall back to the bound workspace.
        - Pass `workspace=""` to reset the group workspace to the global default.
        """
        target_label = (chat_id_or_name or "").strip() or "(empty)"
        turn = _require_active_turn(
            resolved_store,
            turn_token,
            action="update_group_policy",
            target=target_label,
        )
        _require_turn_permission(
            resolved_store,
            turn,
            capability="can_admin_commands",
            action="update_group_policy",
            target=target_label,
        )
        if _is_group_active_turn(turn):
            resolved_store.append_audit_log(
                actor_open_id=turn.requester_open_id,
                chat_id=turn.chat_id,
                action="update_group_policy",
                target=target_label,
                status="denied",
                detail={
                    "reason": "group_turn_policy_mutation_forbidden",
                    "chat_type": turn.chat_type,
                },
            )
            raise ToolError(
                "Permission denied: update_group_policy cannot be called from a group turn. "
                "Manage group policies from your P2P private chat or interactive /group cards."
            )

        cid, ambiguous, bot_chats = _resolve_group_target(
            chat_id_or_name,
            active_turn=turn,
            action="update_group_policy",
        )
        if ambiguous is not None:
            return ambiguous
        assert cid is not None

        rt_override = resolved_store.get_group_policy_override(cid)
        updated = dict(rt_override)
        changes: dict[str, Any] = {}

        if file_scope is not None:
            clean_scope = file_scope.strip().lower()
            if clean_scope == "inherit":
                clean_scope = ""
            if clean_scope not in _VALID_FILE_SCOPES:
                raise ToolError(
                    f"Invalid file_scope '{file_scope}'. Must be one of: "
                    "none, workspace_ro, workspace_rw, unrestricted, inherit (or '')."
                )
            updated["file_scope"] = clean_scope
            changes["file_scope"] = clean_scope

        if workspace is not None:
            clean_ws = workspace.strip()
            if clean_ws and clean_ws not in settings.workspaces.items:
                avail = ", ".join(sorted(settings.workspaces.items)) or "(none)"
                raise ToolError(
                    f"Workspace '{clean_ws}' is not configured in workspaces.items. Available: {avail}."
                )
            updated["workspace"] = clean_ws
            changes["workspace"] = clean_ws

        if allowed_paths is not None:
            if not isinstance(allowed_paths, list):
                raise ToolError("allowed_paths must be a list of directory paths (or [] to clear).")
            if len(allowed_paths) == 0:
                updated["allowed_paths"] = []
                changes["allowed_paths"] = []
            else:
                try:
                    validated_paths = validate_group_allowed_paths(
                        [str(p) for p in allowed_paths],
                        require_existing=True,
                    )
                except ValueError as exc:
                    raise ToolError(str(exc)) from exc
                if not validated_paths:
                    raise ToolError(
                        "allowed_paths contained no valid directory entries; pass [] to clear."
                    )
                updated["allowed_paths"] = validated_paths
                changes["allowed_paths"] = validated_paths

        if enforce_scope_for_admins is not None:
            updated["enforce_scope_for_admins"] = bool(enforce_scope_for_admins)
            changes["enforce_scope_for_admins"] = bool(enforce_scope_for_admins)

        if allow_all_members is not None:
            updated["allow_all_members"] = bool(allow_all_members)
            changes["allow_all_members"] = bool(allow_all_members)

        if default_member_role is not None:
            norm_role = _GROUP_ROLE_ALIASES.get(default_member_role.strip().lower())
            if norm_role is None:
                raise ToolError(
                    f"Invalid default_member_role '{default_member_role}'. "
                    "Must be one of: admin, trusted_member, member, readonly "
                    "(or Chinese aliases: 管理员, 信任成员, 普通成员, 只读成员)."
                )
            updated["default_member_role"] = norm_role
            changes["default_member_role"] = norm_role

        if default_member_can_use_local_files is not None:
            dmo = dict(updated.get("default_member_overrides") or {})
            dmo["can_use_local_files"] = bool(default_member_can_use_local_files)
            updated["default_member_overrides"] = dmo
            changes["default_member_can_use_local_files"] = bool(
                default_member_can_use_local_files
            )

        if context_enabled is not None:
            updated["context_enabled"] = bool(context_enabled)
            changes["context_enabled"] = bool(context_enabled)

        if context_max_messages is not None:
            if not isinstance(context_max_messages, int) or isinstance(context_max_messages, bool):
                raise ToolError("context_max_messages must be an integer between 0 and 500.")
            if context_max_messages < 0 or context_max_messages > 500:
                raise ToolError("context_max_messages must be between 0 and 500.")
            updated["context_max_messages"] = context_max_messages
            changes["context_max_messages"] = context_max_messages

        if session_scope is not None:
            norm_ss = normalize_group_session_scope(session_scope)
            if norm_ss is None:
                raise ToolError(
                    f"Invalid session_scope '{session_scope}'. Must be 'hybrid' (or '混合'/'主对话+子话题'), "
                    "'chat', 'thread', 'inherit', or ''."
                )
            updated["session_scope"] = norm_ss
            changes["session_scope"] = norm_ss

        if require_mention is not None:
            updated["require_mention"] = bool(require_mention)
            changes["require_mention"] = bool(require_mention)

        if enabled is not None:
            updated["enabled"] = bool(enabled)
            changes["enabled"] = bool(enabled)

        if not changes:
            raise ToolError("At least one policy field must be provided to update.")

        # Validate complete merged policy before persisting
        try:
            merged_policy = (
                settings.get_group_policy(cid, runtime_override=updated)
                or GroupPolicyConfig()
            )
        except Exception as exc:
            raise ToolError(f"Invalid group policy update: {exc}") from exc

        resolved_store.set_group_policy_override(cid, updated)
        resolved_store.append_audit_log(
            actor_open_id=turn.requester_open_id,
            chat_id=cid,
            action="mcp_update_group_policy",
            target=cid,
            status="ok",
            detail={
                "source_chat_id": turn.chat_id,
                "changes": changes,
            },
        )

        group_summary = _build_group_summary(cid, bot_chats=bot_chats)
        change_desc = ", ".join(f"{k}={v!r}" for k, v in changes.items())
        return {
            "status": "ok",
            "chat_id": cid,
            "name": group_summary["name"],
            "changes": changes,
            "group": group_summary,
            "policy": merged_policy.model_dump(mode="json"),
            "effective_allowed_dirs": group_summary["effective_allowed_dirs"],
            "summary": f"Updated group '{group_summary['name'] or cid}': {change_desc}.",
        }

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        )
    )
    def update_group_member_role(
        chat_id_or_name: str,
        member_open_id_or_name: str,
        role: str | None = None,
        grant_capabilities: list[str] | None = None,
        revoke_capabilities: list[str] | None = None,
        blocked: bool | None = None,
        clear_override: bool = False,
        turn_token: str = "",
    ) -> dict[str, Any]:
        """Update a specific member's role, capability overrides, or block status in a Feishu group (P2P admin only).

        SECURITY:
        - STRICTLY requires a valid, non-expired P2P private-chat admin `turn_token` with
          `can_admin_commands=True`. Rejected on ALL group turns (even for admins) and when
          `turn_token` is empty/forged/expired.
        - Global super-admins (`feishu.allowed_open_ids`) cannot be demoted, modified, or blocked.
        """
        target_label = (chat_id_or_name or "").strip() or "(empty)"
        turn = _require_active_turn(
            resolved_store,
            turn_token,
            action="update_group_member_role",
            target=target_label,
        )
        _require_turn_permission(
            resolved_store,
            turn,
            capability="can_admin_commands",
            action="update_group_member_role",
            target=target_label,
        )
        if _is_group_active_turn(turn):
            resolved_store.append_audit_log(
                actor_open_id=turn.requester_open_id,
                chat_id=turn.chat_id,
                action="update_group_member_role",
                target=target_label,
                status="denied",
                detail={
                    "reason": "group_turn_member_mutation_forbidden",
                    "chat_type": turn.chat_type,
                },
            )
            raise ToolError(
                "Permission denied: update_group_member_role cannot be called from a group turn. "
                "Manage group member permissions from your P2P private chat or interactive /role cards."
            )

        member_query = (member_open_id_or_name or "").strip()
        if not member_query:
            raise ToolError("member_open_id_or_name must not be empty.")

        cid, ambiguous, bot_chats = _resolve_group_target(
            chat_id_or_name,
            active_turn=turn,
            action="update_group_member_role",
        )
        if ambiguous is not None:
            return ambiguous
        assert cid is not None

        rt_override = resolved_store.get_group_policy_override(cid)
        policy = (
            settings.get_group_policy(cid, runtime_override=rt_override)
            or GroupPolicyConfig()
        )
        _, eff_ws_path = _effective_workspace_for_policy(policy)
        known_members = _collect_group_members(
            cid,
            policy=policy,
            rt_override=rt_override,
            eff_ws_path=eff_ws_path,
        )

        # Resolve target member by exact open_id or case-insensitive display name
        target_open_id = ""
        target_display_name = ""
        for m in known_members:
            if m["open_id"] == member_query:
                target_open_id = m["open_id"]
                target_display_name = m["display_name"]
                break

        if not target_open_id:
            if member_query.startswith("ou_"):
                target_open_id = member_query
                target_display_name = resolved_store.get_cached_user_name(target_open_id) or ""
            else:
                q_low = member_query.lower()
                exact_m = [
                    m for m in known_members if m["display_name"] and m["display_name"].lower() == q_low
                ]
                if len(exact_m) == 1:
                    target_open_id = exact_m[0]["open_id"]
                    target_display_name = exact_m[0]["display_name"]
                elif len(exact_m) > 1:
                    return {
                        "status": "ambiguous",
                        "chat_id": cid,
                        "query": member_query,
                        "candidates": [
                            {"open_id": m["open_id"], "display_name": m["display_name"]}
                            for m in exact_m
                        ],
                        "message": f"Multiple members match '{member_query}'. Specify the exact open_id.",
                    }
                else:
                    partial_m = [
                        m for m in known_members if m["display_name"] and q_low in m["display_name"].lower()
                    ]
                    if len(partial_m) == 1:
                        target_open_id = partial_m[0]["open_id"]
                        target_display_name = partial_m[0]["display_name"]
                    elif len(partial_m) > 1:
                        return {
                            "status": "ambiguous",
                            "chat_id": cid,
                            "query": member_query,
                            "candidates": [
                                {"open_id": m["open_id"], "display_name": m["display_name"]}
                                for m in partial_m
                            ],
                            "message": f"Multiple members partially match '{member_query}'. Specify the exact open_id.",
                        }
                    else:
                        raise ToolError(
                            f"Member '{member_query}' not found in group '{cid}'. "
                            "Pass an exact `ou_...` open_id or inspect members via get_group_policy."
                        )

        if settings.is_global_admin(target_open_id):
            resolved_store.append_audit_log(
                actor_open_id=turn.requester_open_id,
                chat_id=cid,
                action="mcp_update_group_member_role",
                target=target_open_id,
                status="denied",
                detail={"reason": "global_super_admin_protected"},
            )
            raise ToolError(
                "Refused: cannot modify, demote, or block a global super-admin configured "
                "in feishu.allowed_open_ids."
            )

        normalized_role: MemberRole | None = None
        if role is not None:
            normalized_role = _GROUP_ROLE_ALIASES.get(role.strip().lower())
            if normalized_role is None:
                raise ToolError(
                    f"Invalid role '{role}'. Must be one of: admin, trusted_member, member, readonly "
                    "(or Chinese aliases: 管理员, 信任成员, 普通成员, 只读成员)."
                )

        grants: list[str] = []
        if grant_capabilities is not None:
            for raw_cap in grant_capabilities:
                cap = _GROUP_CAPABILITY_ALIASES.get(str(raw_cap or "").strip().lower())
                if cap is None:
                    raise ToolError(
                        f"Unknown capability '{raw_cap}' in grant_capabilities."
                    )
                if cap not in grants:
                    grants.append(cap)

        revokes: list[str] = []
        if revoke_capabilities is not None:
            for raw_cap in revoke_capabilities:
                cap = _GROUP_CAPABILITY_ALIASES.get(str(raw_cap or "").strip().lower())
                if cap is None:
                    raise ToolError(
                        f"Unknown capability '{raw_cap}' in revoke_capabilities."
                    )
                if cap not in revokes:
                    revokes.append(cap)

        overlap = set(grants) & set(revokes)
        if overlap:
            raise ToolError(
                f"Conflicting capabilities in grant_capabilities and revoke_capabilities: {sorted(overlap)}."
            )

        if (
            not clear_override
            and normalized_role is None
            and not grants
            and not revokes
            and blocked is None
        ):
            raise ToolError(
                "At least one of role, grant_capabilities, revoke_capabilities, blocked, "
                "or clear_override=True must be provided."
            )

        updated = dict(rt_override)
        members_map: dict[str, Any] = dict(updated.get("members") or {})

        if clear_override:
            _update_delta_lists(
                updated,
                add_key="admins_add",
                remove_key="admins_remove",
                item=target_open_id,
                mode="clear",
            )
            _update_delta_lists(
                updated,
                add_key="blocked_add",
                remove_key="blocked_remove",
                item=target_open_id,
                mode="clear",
            )
            members_map.pop(target_open_id, None)

        if blocked is True:
            _update_delta_lists(
                updated,
                add_key="blocked_add",
                remove_key="blocked_remove",
                item=target_open_id,
                mode="add",
            )
        elif blocked is False:
            _update_delta_lists(
                updated,
                add_key="blocked_add",
                remove_key="blocked_remove",
                item=target_open_id,
                mode="remove",
            )

        if normalized_role is not None:
            if blocked is None:
                _update_delta_lists(
                    updated,
                    add_key="blocked_add",
                    remove_key="blocked_remove",
                    item=target_open_id,
                    mode="remove",
                )
            if normalized_role == "admin" and not revokes:
                _update_delta_lists(
                    updated,
                    add_key="admins_add",
                    remove_key="admins_remove",
                    item=target_open_id,
                    mode="add",
                )
                members_map.pop(target_open_id, None)
            else:
                _update_delta_lists(
                    updated,
                    add_key="admins_add",
                    remove_key="admins_remove",
                    item=target_open_id,
                    mode="remove",
                )
                entry: dict[str, Any] = {"role": normalized_role}
                if target_display_name:
                    entry["display_name"] = target_display_name
                members_map[target_open_id] = entry

        if grants or revokes:
            existing_entry = members_map.get(target_open_id)
            cap_entry: dict[str, Any] = (
                dict(existing_entry) if isinstance(existing_entry, dict) else {}
            )
            if revokes and target_open_id in policy.admins and normalized_role is None:
                _update_delta_lists(
                    updated,
                    add_key="admins_add",
                    remove_key="admins_remove",
                    item=target_open_id,
                    mode="remove",
                )
                cap_entry.setdefault("role", "admin")
            if target_display_name:
                cap_entry.setdefault("display_name", target_display_name)
            for cap in grants:
                cap_entry[cap] = True
            for cap in revokes:
                cap_entry[cap] = False
            members_map[target_open_id] = cap_entry

        if members_map:
            updated["members"] = members_map
        else:
            updated.pop("members", None)

        resolved_store.set_group_policy_override(cid, updated)
        resolved_store.append_audit_log(
            actor_open_id=turn.requester_open_id,
            chat_id=cid,
            action="mcp_update_group_member_role",
            target=target_open_id,
            status="ok",
            detail={
                "source_chat_id": turn.chat_id,
                "role": normalized_role,
                "grant_capabilities": grants,
                "revoke_capabilities": revokes,
                "blocked": blocked,
                "clear_override": clear_override,
            },
        )

        new_policy = (
            settings.get_group_policy(cid, runtime_override=updated)
            or GroupPolicyConfig()
        )
        new_perms = settings.resolve_member_permissions(
            target_open_id,
            chat_id=cid,
            chat_type="group",
            runtime_group_override=updated,
        )
        new_file_access = (
            settings.resolve_group_effective_file_access(
                chat_id=cid,
                chat_type="group",
                permissions=new_perms,
                workspace_path=eff_ws_path,
                runtime_group_override=updated,
            )
            if new_perms is not None
            else None
        )
        group_summary = _build_group_summary(cid, bot_chats=bot_chats)
        return {
            "status": "ok",
            "chat_id": cid,
            "group_name": group_summary["name"],
            "member_open_id": target_open_id,
            "display_name": target_display_name or (new_perms.display_name if new_perms else ""),
            "is_blocked": target_open_id in new_policy.blocked_open_ids,
            "effective_permissions": (
                new_perms.model_dump(mode="json") if new_perms is not None else None
            ),
            "effective_file_access": (
                new_file_access.model_dump(mode="json") if new_file_access is not None else None
            ),
        }

    return server


def create_mcp_http_app(
    settings: Settings,
    *,
    docs_service: DocsServiceProtocol | None = None,
    store: StateStore | None = None,
    conversations_service: LocalConversationsService | None = None,
    orchestrator: Any | None = None,
    orchestrator_loop: asyncio.AbstractEventLoop | None = None,
    host: str | None = None,
    path: str | None = None,
    stateless: bool | None = None,
    json_response: bool | None = None,
) -> Any:
    """Build a Starlette ASGI app serving Streamable HTTP MCP + `/healthz` + loopback local bridge."""
    from starlette.requests import Request
    from starlette.responses import JSONResponse

    resolved_host = (host or settings.mcp.host).strip() or "127.0.0.1"
    resolved_path = (path or settings.mcp.path).strip() or "/mcp"
    if not resolved_path.startswith("/"):
        resolved_path = "/" + resolved_path
    resolved_stateless = settings.mcp.stateless if stateless is None else stateless
    resolved_json_response = (
        settings.mcp.json_response if json_response is None else json_response
    )

    server = create_mcp_server(
        settings,
        docs_service=docs_service,
        store=store,
        conversations_service=conversations_service,
        orchestrator=orchestrator,
        orchestrator_loop=orchestrator_loop,
    )
    app = server.streamable_http_app(
        streamable_http_path=resolved_path,
        json_response=resolved_json_response,
        stateless_http=resolved_stateless,
        host=resolved_host,
    )

    async def _healthz(_request: Request) -> JSONResponse:
        return JSONResponse(
            {
                "status": "ok",
                "service": "feishu-agent-mcp",
                "server_name": server.name,
                "transport": "streamable-http",
                "mcp_path": resolved_path,
                "stateless": resolved_stateless,
                "local_bridge": orchestrator is not None,
            }
        )

    def _guard_local_request(request: Request) -> JSONResponse | None:
        client = request.client
        client_host = (client.host if client is not None and client.host else "").strip()
        if client_host not in _LOOPBACK_HOSTS:
            return JSONResponse(
                {"ok": False, "error": "Forbidden: loopback access only"},
                status_code=403,
            )
        app_secret = (settings.secrets.app_secret or "").strip()
        if not app_secret:
            return JSONResponse(
                {"ok": False, "error": "Local bridge unavailable: FEISHU_APP_SECRET is empty"},
                status_code=503,
            )
        expected_token = compute_local_bridge_token(app_secret)
        provided_token = (request.headers.get("X-Feishu-Agent-Token") or "").strip()
        if not provided_token or not hmac.compare_digest(provided_token, expected_token):
            return JSONResponse(
                {"ok": False, "error": "Unauthorized: invalid or missing X-Feishu-Agent-Token"},
                status_code=401,
            )
        return None

    def _resolve_orchestrator_loop() -> tuple[Any, asyncio.AbstractEventLoop] | JSONResponse:
        if orchestrator is None:
            return JSONResponse(
                {"ok": False, "error": "Local bridge unavailable: orchestrator is not attached"},
                status_code=503,
            )
        loop = orchestrator_loop or getattr(orchestrator, "_loop", None)
        if loop is None or loop.is_closed() or not loop.is_running():
            return JSONResponse(
                {"ok": False, "error": "Local bridge unavailable: orchestrator loop is not running"},
                status_code=503,
            )
        return orchestrator, loop

    async def _parse_json_object(request: Request) -> dict[str, Any] | JSONResponse:
        try:
            body = await request.json()
        except Exception:
            return JSONResponse(
                {"ok": False, "error": "Invalid JSON body"},
                status_code=400,
            )
        if not isinstance(body, dict):
            return JSONResponse(
                {"ok": False, "error": "Request body must be a JSON object"},
                status_code=400,
            )
        return body

    async def _local_sessions_send(request: Request) -> JSONResponse:
        auth_err = _guard_local_request(request)
        if auth_err is not None:
            return auth_err
        orch_res = _resolve_orchestrator_loop()
        if isinstance(orch_res, JSONResponse):
            return orch_res
        orch, loop = orch_res

        payload = await _parse_json_object(request)
        if isinstance(payload, JSONResponse):
            return payload

        raw_chat_id = payload.get("chat_id")
        raw_text = payload.get("text")
        raw_mode = payload.get("mode", "queue")
        raw_source_label = payload.get("source_label")
        raw_sender_open_id = payload.get("sender_open_id")

        if not isinstance(raw_chat_id, str) or not raw_chat_id.strip():
            return JSONResponse(
                {"ok": False, "error": "chat_id must be a non-empty string"},
                status_code=400,
            )
        if not isinstance(raw_text, str) or not raw_text.strip():
            return JSONResponse(
                {"ok": False, "error": "text must be a non-empty string"},
                status_code=400,
            )
        if raw_mode is None:
            clean_mode = "queue"
        elif isinstance(raw_mode, str) and raw_mode.strip().lower() in ("queue", "steer"):
            clean_mode = raw_mode.strip().lower()
        else:
            return JSONResponse(
                {"ok": False, "error": "mode must be 'queue' or 'steer'"},
                status_code=400,
            )
        if raw_source_label is None:
            clean_source_label: str | None = None
        elif isinstance(raw_source_label, str):
            clean_source_label = _sanitize_source_label(raw_source_label)
        else:
            return JSONResponse(
                {"ok": False, "error": "source_label must be a string"},
                status_code=400,
            )
        if raw_sender_open_id is None:
            clean_sender_open_id: str | None = None
        elif isinstance(raw_sender_open_id, str):
            clean_sender_open_id = raw_sender_open_id.strip() or None
        else:
            return JSONResponse(
                {"ok": False, "error": "sender_open_id must be a string"},
                status_code=400,
            )

        try:
            result = await _run_on_orch_loop(
                loop,
                orch.submit_local_message(
                    chat_id=raw_chat_id.strip(),
                    text=raw_text.strip(),
                    mode=clean_mode,
                    source_label=clean_source_label,
                    sender_open_id=clean_sender_open_id,
                ),
                timeout=20.0,
            )
        except ValueError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
        except TimeoutError:
            return JSONResponse(
                {"ok": False, "error": "Timed out submitting message to orchestrator"},
                status_code=504,
            )
        except RuntimeError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=503)
        except Exception as exc:
            logger.exception("Error handling POST /api/local/sessions/send")
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=500)

        return JSONResponse(result, status_code=200)

    async def _local_sessions_cancel(request: Request) -> JSONResponse:
        auth_err = _guard_local_request(request)
        if auth_err is not None:
            return auth_err
        orch_res = _resolve_orchestrator_loop()
        if isinstance(orch_res, JSONResponse):
            return orch_res
        orch, loop = orch_res

        payload = await _parse_json_object(request)
        if isinstance(payload, JSONResponse):
            return payload

        raw_chat_id = payload.get("chat_id")
        if not isinstance(raw_chat_id, str) or not raw_chat_id.strip():
            return JSONResponse(
                {"ok": False, "error": "chat_id must be a non-empty string"},
                status_code=400,
            )
        clean_chat_id = raw_chat_id.strip()

        async def _cancel() -> bool:
            return bool(orch.request_cancel_turn(clean_chat_id))

        try:
            cancelled = await _run_on_orch_loop(loop, _cancel(), timeout=5.0)
        except TimeoutError:
            return JSONResponse(
                {"ok": False, "error": "Timed out requesting turn cancellation"},
                status_code=504,
            )
        except Exception as exc:
            logger.exception("Error handling POST /api/local/sessions/cancel")
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=500)

        return JSONResponse({"ok": True, "cancelled": bool(cancelled)}, status_code=200)

    async def _local_sessions_queue(request: Request) -> JSONResponse:
        auth_err = _guard_local_request(request)
        if auth_err is not None:
            return auth_err
        orch_res = _resolve_orchestrator_loop()
        if isinstance(orch_res, JSONResponse):
            return orch_res
        orch, loop = orch_res

        payload = await _parse_json_object(request)
        if isinstance(payload, JSONResponse):
            return payload

        raw_chat_id = payload.get("chat_id")
        raw_action = payload.get("action")
        if not isinstance(raw_chat_id, str) or not raw_chat_id.strip():
            return JSONResponse(
                {"ok": False, "error": "chat_id must be a non-empty string"},
                status_code=400,
            )
        if not isinstance(raw_action, str) or raw_action.strip().lower() not in (
            "steer",
            "clear",
            "remove",
        ):
            return JSONResponse(
                {"ok": False, "error": "action must be 'steer', 'clear', or 'remove'"},
                status_code=400,
            )

        clean_chat_id = raw_chat_id.strip()
        clean_action = raw_action.strip().lower()

        if clean_action == "remove":
            raw_item_id = payload.get("item_id")
            if not isinstance(raw_item_id, str) or not raw_item_id.strip():
                return JSONResponse(
                    {"ok": False, "error": "item_id must be a non-empty string for action='remove'"},
                    status_code=400,
                )
            coro = orch.remove_local_queue_item(clean_chat_id, raw_item_id.strip())
        elif clean_action == "steer":
            coro = orch.steer_local_queue(clean_chat_id)
        else:
            coro = orch.clear_local_queue(clean_chat_id)

        try:
            result = await _run_on_orch_loop(loop, coro, timeout=10.0)
        except TimeoutError:
            return JSONResponse(
                {"ok": False, "error": "Timed out executing queue action"},
                status_code=504,
            )
        except Exception as exc:
            logger.exception("Error handling POST /api/local/sessions/queue")
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=500)

        if clean_action == "remove" and not result.get("removed"):
            return JSONResponse(
                {"ok": False, "error": "Queued message not found"},
                status_code=404,
            )
        return JSONResponse(result, status_code=200)

    async def _local_sessions_state(request: Request) -> JSONResponse:
        auth_err = _guard_local_request(request)
        if auth_err is not None:
            return auth_err
        orch_res = _resolve_orchestrator_loop()
        if isinstance(orch_res, JSONResponse):
            return orch_res
        orch, loop = orch_res

        async def _snapshot() -> dict[str, Any]:
            return dict(orch.get_local_sessions_state())

        try:
            state = await _run_on_orch_loop(loop, _snapshot(), timeout=5.0)
        except TimeoutError:
            return JSONResponse(
                {"ok": False, "error": "Timed out reading orchestrator state"},
                status_code=504,
            )
        except Exception as exc:
            logger.exception("Error handling GET /api/local/sessions/state")
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=500)

        return JSONResponse(state, status_code=200)

    async def _local_sessions_swarm(request: Request) -> JSONResponse:
        auth_err = _guard_local_request(request)
        if auth_err is not None:
            return auth_err
        orch_res = _resolve_orchestrator_loop()
        if isinstance(orch_res, JSONResponse):
            return orch_res
        orch, loop = orch_res

        payload = await _parse_json_object(request)
        if isinstance(payload, JSONResponse):
            return payload

        raw_session_key = payload.get("session_key") or payload.get("chat_id")
        raw_task_prompt = payload.get("task_prompt")
        raw_requester = payload.get("requester_open_id")
        raw_reply_to = payload.get("reply_to_message_id")
        raw_in_thread = payload.get("reply_in_thread", False)
        raw_source_token = payload.get("source_turn_token") or ""

        if not isinstance(raw_session_key, str) or not raw_session_key.strip():
            return JSONResponse(
                {"ok": False, "error": "session_key must be a non-empty string"},
                status_code=400,
            )
        if not isinstance(raw_task_prompt, str) or not raw_task_prompt.strip():
            return JSONResponse(
                {"ok": False, "error": "task_prompt must be a non-empty string"},
                status_code=400,
            )
        if raw_requester is not None and not isinstance(raw_requester, str):
            return JSONResponse(
                {"ok": False, "error": "requester_open_id must be a string"},
                status_code=400,
            )
        if raw_reply_to is not None and not isinstance(raw_reply_to, str):
            return JSONResponse(
                {"ok": False, "error": "reply_to_message_id must be a string"},
                status_code=400,
            )
        if not isinstance(raw_source_token, str):
            return JSONResponse(
                {"ok": False, "error": "source_turn_token must be a string"},
                status_code=400,
            )

        try:
            result = await _run_on_orch_loop(
                loop,
                orch.request_feishu_swarm(
                    session_key=raw_session_key.strip(),
                    task_prompt=raw_task_prompt.strip(),
                    requester_open_id=(raw_requester.strip() or None) if isinstance(raw_requester, str) else None,
                    reply_to_message_id=(raw_reply_to.strip() or None) if isinstance(raw_reply_to, str) else None,
                    reply_in_thread=bool(raw_in_thread),
                    source_turn_token=raw_source_token.strip(),
                ),
                timeout=20.0,
            )
        except ValueError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
        except TimeoutError:
            return JSONResponse(
                {"ok": False, "error": "Timed out launching Swarm on orchestrator"},
                status_code=504,
            )
        except RuntimeError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=503)
        except Exception as exc:
            logger.exception("Error handling POST /api/local/sessions/swarm")
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=500)

        return JSONResponse(result, status_code=200)

    app.add_route("/healthz", _healthz, methods=["GET"])
    app.add_route("/api/local/sessions/send", _local_sessions_send, methods=["POST"])
    app.add_route("/api/local/sessions/swarm", _local_sessions_swarm, methods=["POST"])
    app.add_route("/api/local/sessions/cancel", _local_sessions_cancel, methods=["POST"])
    app.add_route("/api/local/sessions/queue", _local_sessions_queue, methods=["POST"])
    app.add_route("/api/local/sessions/state", _local_sessions_state, methods=["GET"])
    return app


def _bind_tcp_socket(host: str, port: int) -> socket.socket:
    """Create and bind a non-inheritable TCP listening socket (supports port=0 and IPv4/IPv6)."""
    infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE)
    last_exc: OSError | None = None
    for family, socktype, proto, _canonname, sockaddr in infos:
        sock = socket.socket(family, socktype, proto)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(sockaddr)
            sock.listen(128)
            sock.setblocking(False)
            return sock
        except OSError as exc:
            last_exc = exc
            sock.close()
    assert last_exc is not None
    raise last_exc


class EmbeddedMcpHttpServer:
    """Background-thread singleton Streamable HTTP MCP server embedded inside `feishu-agent run`."""

    def __init__(
        self,
        settings: Settings,
        *,
        docs_service: DocsServiceProtocol | None = None,
        store: StateStore | None = None,
        conversations_service: LocalConversationsService | None = None,
        orchestrator: Any | None = None,
        orchestrator_loop: asyncio.AbstractEventLoop | None = None,
        host: str | None = None,
        port: int | None = None,
        path: str | None = None,
        stateless: bool | None = None,
        json_response: bool | None = None,
    ) -> None:
        self.settings = settings
        self.docs_service = docs_service
        self.store = store
        self.conversations_service = conversations_service
        self.orchestrator = orchestrator
        self.orchestrator_loop = orchestrator_loop
        self.host = (host or settings.mcp.host).strip() or "127.0.0.1"
        self.port = settings.mcp.port if port is None else int(port)
        raw_path = (path or settings.mcp.path).strip() or "/mcp"
        self.path = raw_path if raw_path.startswith("/") else "/" + raw_path
        self.stateless = settings.mcp.stateless if stateless is None else stateless
        self.json_response = (
            settings.mcp.json_response if json_response is None else json_response
        )
        self._bound_port: int = self.port
        self._socket: socket.socket | None = None
        self._uvicorn_server: Any = None
        self._thread: threading.Thread | None = None
        self._error: BaseException | None = None

    @property
    def bound_port(self) -> int:
        return self._bound_port

    @property
    def base_url(self) -> str:
        connect_host = "127.0.0.1" if self.host in ("0.0.0.0", "::", "") else self.host
        if ":" in connect_host and not connect_host.startswith("["):
            connect_host = f"[{connect_host}]"
        return f"http://{connect_host}:{self._bound_port}"

    @property
    def endpoint_url(self) -> str:
        return f"{self.base_url}{self.path}"

    @property
    def health_url(self) -> str:
        return f"{self.base_url}/healthz"

    def start(self, *, startup_timeout: float = 10.0) -> None:
        if self._thread is not None and self._thread.is_alive():
            return

        import uvicorn

        class _NoSignalServer(uvicorn.Server):
            def install_signal_handlers(self) -> None:
                return

        app = create_mcp_http_app(
            self.settings,
            docs_service=self.docs_service,
            store=self.store,
            conversations_service=self.conversations_service,
            orchestrator=self.orchestrator,
            orchestrator_loop=self.orchestrator_loop,
            host=self.host,
            path=self.path,
            stateless=self.stateless,
            json_response=self.json_response,
        )
        sock = _bind_tcp_socket(self.host, self.port)
        self._socket = sock
        self._bound_port = int(sock.getsockname()[1])

        log_level = _normalize_log_level(self.settings.app.log_level).lower()
        config = uvicorn.Config(
            app,
            host=self.host,
            port=self._bound_port,
            log_level=log_level,
            log_config=None,
            access_log=(log_level == "debug"),
        )
        uv_server = _NoSignalServer(config)
        self._uvicorn_server = uv_server
        self._error = None

        def _serve_loop() -> None:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                loop.run_until_complete(uv_server.serve(sockets=[sock]))
            except BaseException as exc:  # pragma: no cover - defensive capture
                self._error = exc
                logger.exception("Embedded MCP HTTP server crashed: %s", exc)
            finally:
                with contextlib.suppress(OSError):
                    sock.close()
                loop.close()

        thread = threading.Thread(
            target=_serve_loop,
            name="feishu-agent-mcp-http",
            daemon=True,
        )
        self._thread = thread
        thread.start()

        deadline = time.monotonic() + startup_timeout
        while time.monotonic() < deadline:
            if self._error is not None:
                self.stop()
                raise RuntimeError(f"Embedded MCP HTTP server failed to start: {self._error}") from self._error
            if uv_server.started:
                return
            if not thread.is_alive():
                self.stop()
                raise RuntimeError("Embedded MCP HTTP server exited before becoming ready.")
            time.sleep(0.02)

        self.stop()
        raise TimeoutError(
            f"Embedded MCP HTTP server on {self.endpoint_url} did not start within {startup_timeout:.1f}s."
        )

    def stop(self, *, timeout: float = 5.0) -> None:
        uv_server = self._uvicorn_server
        if uv_server is not None:
            uv_server.should_exit = True
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
        sock = self._socket
        if sock is not None:
            with contextlib.suppress(OSError):
                sock.close()
        self._socket = None
        self._uvicorn_server = None
        self._thread = None

    def __enter__(self) -> EmbeddedMcpHttpServer:
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()


def run_mcp_server(
    settings: Settings,
    *,
    transport: Literal["stdio", "streamable-http", "http"] = "stdio",
    host: str | None = None,
    port: int | None = None,
    path: str | None = None,
    stateless: bool | None = None,
    json_response: bool | None = None,
) -> None:
    """Initialize dependencies and serve the scoped Feishu Docs MCP server over stdio or Streamable HTTP."""
    normalized = (transport or "stdio").strip().lower()
    if normalized == "stdio":
        configure_stderr_logging(settings.app.log_level)

    store = StateStore(settings.resolved_db_path)
    try:
        docs_service = _build_default_docs_service(settings, store)
        # Re-apply stderr redirection after lazy-importing lark_oapi (whose 'Lark'
        # logger attaches a StreamHandler(sys.stdout) at import time).
        configure_stderr_logging(settings.app.log_level)

        if normalized in ("streamable-http", "http"):
            import uvicorn

            resolved_host = (host or settings.mcp.host).strip() or "127.0.0.1"
            resolved_port = settings.mcp.port if port is None else int(port)
            raw_path = (path or settings.mcp.path).strip() or "/mcp"
            resolved_path = raw_path if raw_path.startswith("/") else "/" + raw_path
            resolved_stateless = settings.mcp.stateless if stateless is None else stateless
            resolved_json_response = (
                settings.mcp.json_response if json_response is None else json_response
            )
            app = create_mcp_http_app(
                settings,
                docs_service=docs_service,
                store=store,
                host=resolved_host,
                path=resolved_path,
                stateless=resolved_stateless,
                json_response=resolved_json_response,
            )
            log_level = _normalize_log_level(settings.app.log_level).lower()
            logger.info(
                "Starting Feishu Docs MCP server '%s' on Streamable HTTP http://%s:%d%s (stateless=%s)",
                settings.agy.mcp_server_name or "feishu-docs",
                resolved_host,
                resolved_port,
                resolved_path,
                resolved_stateless,
            )
            uvicorn.run(
                app,
                host=resolved_host,
                port=resolved_port,
                log_level=log_level,
                log_config=None,
                access_log=(log_level == "debug"),
            )
            return

        server = create_mcp_server(settings, docs_service=docs_service, store=store)
        configure_stderr_logging(settings.app.log_level)

        logger.info("Starting Feishu Docs MCP server '%s' on stdio", server.name)
        server.run(transport="stdio")
    finally:
        store.close()


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for `python -m feishu_agent.mcp_server.server`."""
    configure_stderr_logging("INFO")
    parser = argparse.ArgumentParser(
        prog="python -m feishu_agent.mcp_server.server",
        description="Run the scoped local Feishu Docs MCP server over stdio or Streamable HTTP.",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to config.yaml (defaults to $FEISHU_AGENT_CONFIG or ./config.yaml).",
    )
    parser.add_argument(
        "--env-file",
        default=None,
        help="Optional path to .env secrets file (defaults to .env next to config.yaml).",
    )
    parser.add_argument(
        "--transport",
        choices=("stdio", "streamable-http", "http"),
        default="stdio",
        help="MCP transport mode (default: stdio).",
    )
    parser.add_argument("--host", default=None, help="Bind host for Streamable HTTP mode.")
    parser.add_argument("--port", type=int, default=None, help="Bind port for Streamable HTTP mode.")
    parser.add_argument("--path", default=None, help="HTTP path for Streamable HTTP mode.")
    parser.add_argument(
        "--stateful",
        action="store_true",
        help="Use stateful MCP HTTP sessions instead of stateless mode.",
    )
    args = parser.parse_args(argv)
    settings = load_settings(config_path=args.config, env_file=args.env_file)
    run_mcp_server(
        settings,
        transport=args.transport,
        host=args.host,
        port=args.port,
        path=args.path,
        stateless=False if args.stateful else None,
    )


if __name__ == "__main__":
    main()
