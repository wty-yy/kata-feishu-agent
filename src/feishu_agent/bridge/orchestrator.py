"""Async turn orchestrator coordinating Feishu messages, per-chat FIFO, agy execution, and approvals."""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import inspect
import json
import logging
import re
import time
import uuid
from collections import deque
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from feishu_agent.agy.acp_client import AcpPromptHandle, AgyAcpClient, AgyAcpPool
from feishu_agent.agy.conversations import LocalConversationsService, clean_user_input
from feishu_agent.agy.prompt_builder import (
    compute_prompt_context_fingerprint,
    get_transcript_file_size,
    should_use_compact_prompt,
)
from feishu_agent.agy.runtime_info import (
    DEFAULT_ACCOUNT_SETTING_KEY,
    AgyRuntimeInfoService,
    EffectiveAccountInfo,
)
from feishu_agent.agy.swarm import SwarmInspectorService, render_live_swarm_section
from feishu_agent.agy.swarm_graph import render_swarm_graph_png
from feishu_agent.bridge.commands import CommandResponse, SlashCommandHandler
from feishu_agent.config import GroupPolicyConfig, Settings, build_effective_permissions
from feishu_agent.exceptions import (
    AgyCancelledError,
    AgyExecutionError,
    AgyTimeoutError,
    ApprovalExpiredError,
    ApprovalForbiddenError,
    ApprovalNotFoundError,
    ApprovalStateError,
    AuthorizationError,
    FeishuAgentError,
)
from feishu_agent.feishu.cards import (
    append_back_to_menu_button,
    build_accounts_card,
    build_all_usage_card,
    build_approval_card,
    build_approval_resolved_card,
    build_batch_approval_card,
    build_batch_approval_resolved_card,
    build_compact_result_card,
    build_context_card,
    build_error_card,
    build_goal_checkin_card,
    build_goal_list_card,
    build_goal_running_card,
    build_help_card,
    build_info_card,
    build_models_card,
    build_progress_collapsed_card,
    build_queue_list_card,
    build_queued_card,
    build_queued_resolved_card,
    build_reminder_fired_card,
    build_result_card,
    build_status_card,
    build_steered_partial_card,
    build_streaming_card,
    build_swarm_board_card,
    build_swarm_list_card,
    build_thinking_card,
    build_topic_root_card,
    build_web_prompt_card,
    format_card_summary,
    is_valid_open_id,
    sanitize_web_prompt_source_label,
    strip_goal_card_buttons,
)
from feishu_agent.feishu.ws_bridge import (
    is_bot_mentioned,
    render_mentions_as_names,
    strip_bot_mentions,
)
from feishu_agent.goals import (
    MAX_CONSECUTIVE_GOAL_FAILURES,
    build_alarm_turn_user_text,
    build_goal_turn_user_text,
    compute_anchored_next_run_at,
    parse_goal_directives,
    resolve_goal_model_alias,
)
from feishu_agent.models import (
    AgyStreamEvent,
    AgyTurnResult,
    AttachmentRef,
    CardActionEvent,
    ChatSession,
    EffectiveFileAccess,
    EffectivePermissions,
    GoalTask,
    GroupContextMessage,
    IncomingMessage,
    PendingApproval,
)
from feishu_agent.protocols import (
    AgyRunnerProtocol,
    DocsServiceProtocol,
    FeishuClientProtocol,
    StreamEventCallback,
)
from feishu_agent.storage.store import StateStore, iso_utc, utc_now

logger = logging.getLogger(__name__)

_CARD_CALLBACK_TIMEOUT_SECONDS = 2.5
_PROGRESS_HEARTBEAT_SECONDS = 3.0
_MAX_VISIBLE_PROGRESS_STEPS = 8
_LIVE_ARTIFACT_POLL_INTERVAL_SECONDS = 3.0
_LIVE_TRANSCRIPT_TAIL_BYTES = 96 * 1024
_LIVE_TASK_LOG_TAIL_BYTES = 8 * 1024
_LIVE_TASK_LOG_FALLBACK_MAX_AGE_SECONDS = 120.0
_LIVE_DESYNC_STREAM_IDLE_SECONDS = 4.0
_LIVE_DESYNC_STEP_MIN_AGE_SECONDS = 3.0
_MAX_LIVE_BG_TASKS_DISPLAY = 2
_SWARM_BOARD_POLL_INTERVAL_SECONDS = 3.0
_SWARM_BOARD_HEARTBEAT_SECONDS = 15.0
_SWARM_BOARD_WATCH_TTL_SECONDS = 21600.0
_MAX_ACTIVE_SWARM_BOARD_WATCHERS = 10
_UNLIMITED_TURN_TTL_SECONDS = 86400
_MAX_GOAL_CARD_CACHE_SIZE = 256
_MAX_PLAIN_TEXT_FALLBACK_BYTES = 12_000
_INVALID_REPLY_ANCHOR_CODES: frozenset[int] = frozenset({230002, 230008, 230011, 230014})
_CARD_AT_TAG_RE = re.compile(r"<at\b[^>]*>.*?</at>", re.IGNORECASE | re.DOTALL)

_TOOL_LABELS: dict[str, str] = {
    "run_command": "🔧 执行命令",
    "bash": "🔧 执行命令",
    "shell": "🔧 执行命令",
    "call_mcp_tool": "🔌 调用 MCP",
    "read_file": "📖 读取文件",
    "view_file": "📖 读取文件",
    "write_file": "📝 写入文件",
    "write_to_file": "📝 写入文件",
    "edit_file": "✏️ 编辑文件",
    "replace_file_content": "✏️ 编辑文件",
    "multi_replace_file_content": "✏️ 编辑文件",
    "sed_file": "✏️ 编辑文件",
    "grep_search": "🔍 搜索代码",
    "find_by_name": "🔍 查找文件",
    "list_dir": "📂 列出目录",
    "search_web": "🌐 联网搜索",
    "read_url_content": "🌐 读取网页",
    "open_browser_url": "🌐 打开网页",
    "browser_subagent": "🌐 浏览器操作",
    "invoke_subagent": "🤖 调用子代理",
    "manage_subagents": "🤖 管理子代理",
    "send_message": "📨 代理通信",
    "swarm": "🐝 调度 Swarm",
    "read_board": "📋 读取留言板",
    "post_message": "📣 发布留言板",
    "generate_image": "🎨 生成图片",
    "run_workflow": "⚡ 运行工作流",
}


@dataclass(slots=True)
class _ToolStepProgress:
    step_index: int
    tool_name: str
    detail: str
    state: Literal["ACTIVE", "DONE", "ERROR"] = "ACTIVE"
    started_at: float = 0.0
    duration_seconds: float | None = None


@dataclass(slots=True)
class _LiveBgTaskSnapshot:
    task_id: str
    description: str = ""
    log_mtime: float = 0.0
    log_lines: list[str] = field(default_factory=list)
    started_at_wall: float = 0.0


@dataclass(slots=True)
class _LiveTurnArtifacts:
    active_bg_tasks: list[_LiveBgTaskSnapshot] = field(default_factory=list)
    planner_responses: list[tuple[int, str, float]] = field(default_factory=list)


_ANSI_ESCAPE_RE = re.compile(
    r"\x1b(?:\][^\x07\x1b]*(?:\x07|\x1b\\)|\[[0-9;?]*[ -/]*[@-~]|[@-Z\\-_])"
)
_CTRL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_PURE_SEPARATOR_LINE_RE = re.compile(r"^[\s\-=_*~.#+|│─━┄┈═]+$")
_SAFE_CONV_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,80}$")
_BG_TASK_LAUNCH_RE = re.compile(
    r"Tool is running as a background task with task id:\s*(?:[^/\s\"']+/)?(task-\d+)\b",
    re.IGNORECASE,
)
_BG_TASK_DESC_RE = re.compile(r"^Task Description:\s*(.+)$", re.MULTILINE)
_BG_TASK_STATUS_RUNNING_RE = re.compile(
    r"Task:\s*(?:[^/\s\"']+/)?(task-\d+)\b.*?Status:\s*RUNNING\b",
    re.IGNORECASE | re.DOTALL,
)
_BG_TASK_STATUS_DONE_RE = re.compile(
    r"Task:\s*(?:[^/\s\"']+/)?(task-\d+)\b.*?Status:\s*(?:DONE|COMPLETED|FAILED|ERROR|CANCELLED|CANCELED|KILLED|STOPPED)\b",
    re.IGNORECASE | re.DOTALL,
)
_BG_TASK_NOT_RUNNING_RE = re.compile(
    r'Task\s+"(?:[^"/\s]+/)?(task-\d+)"\s+(?:is\s+not\s+running|cancelled|canceled|killed|stopped)\b',
    re.IGNORECASE,
)
_BG_TASK_SYS_DONE_RE = re.compile(
    r'Task id\s+"(?:[^"/\s]+/)?(task-\d+)"\s+(?:finished|completed|failed|cancelled|canceled|killed|exited|stopped|timed\s+out)\b',
    re.IGNORECASE,
)
_BG_TASK_SYS_SENDER_DONE_RE = re.compile(
    r"sender=(?:[^/\s]+/)?(task-\d+)\b.*?(?:finished\s+with\s+result|exited\s+with|cancelled|canceled|killed|failed|timed\s+out)\b",
    re.IGNORECASE | re.DOTALL,
)
_BG_TASK_FILE_RE = re.compile(r"^(task-\d+)\.log$", re.IGNORECASE)


def _parse_iso_epoch(raw: Any) -> float | None:
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    if not cleaned:
        return None
    if cleaned.endswith(("Z", "z")):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(cleaned)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.timestamp()


def _clean_bg_task_description(raw_desc: str, *, max_chars: int = 48) -> str:
    if not raw_desc:
        return ""
    first_line = next((ln.strip() for ln in raw_desc.splitlines() if ln.strip()), "")
    if not first_line:
        return ""
    cleaned = " ".join(first_line.split()).replace("`", "'")
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max(1, max_chars - 1)].rstrip() + "…"


def _sanitize_task_log_lines(
    raw_text: str,
    *,
    max_lines: int = 2,
    max_chars: int = 110,
) -> list[str]:
    """Extract the latest meaningful sanitized lines from a background task log tail."""
    if not raw_text or max_lines <= 0:
        return []
    stripped_ansi = _ANSI_ESCAPE_RE.sub("", raw_text)
    stripped_ctrl = _CTRL_CHAR_RE.sub("", stripped_ansi)
    meaningful: list[str] = []
    for raw_line in stripped_ctrl.replace("\r\n", "\n").split("\n"):
        if "\r" in raw_line:
            segments = [seg.strip() for seg in raw_line.split("\r") if seg.strip()]
            line = segments[-1] if segments else ""
        else:
            line = raw_line.strip()
        if not line or _PURE_SEPARATOR_LINE_RE.match(line):
            continue
        collapsed = " ".join(line.split()).replace("`", "'")
        if not collapsed:
            continue
        if len(collapsed) > max_chars:
            collapsed = collapsed[: max(1, max_chars - 1)].rstrip() + "…"
        if meaningful and meaningful[-1] == collapsed:
            continue
        meaningful.append(collapsed)
    return meaningful[-max_lines:]


def _format_bg_freshness(log_mtime: float, *, now_wall: float) -> str:
    if log_mtime <= 0.0:
        return "运行中"
    age = max(0, int(now_wall - log_mtime))
    if age <= 5:
        return "刚刚有输出"
    if age < 60:
        return f"{age}s 前有输出"
    mins, secs = divmod(age, 60)
    if mins < 60:
        return f"{mins}m {secs:02d}s 前有输出"
    hours, rem_mins = divmod(mins, 60)
    return f"{hours}h {rem_mins:02d}m 前有输出"


def _resolve_conv_sysgen_dir(conv_id: str, candidate_roots: Sequence[Path]) -> Path | None:
    cid = (conv_id or "").strip()
    if not cid or not _SAFE_CONV_ID_RE.fullmatch(cid):
        return None
    seen: set[Path] = set()
    for root in candidate_roots:
        try:
            resolved = root.expanduser().resolve()
        except OSError:
            continue
        if resolved in seen:
            continue
        seen.add(resolved)
        sysgen = resolved / "brain" / cid / ".system_generated"
        if sysgen.is_dir():
            return sysgen
    return None


def _read_file_tail_text(path: Path, *, max_bytes: int, drop_first_partial: bool = True) -> str:
    size = path.stat().st_size
    with path.open("rb") as fh:
        if size > max_bytes:
            fh.seek(size - max_bytes)
            raw_bytes = fh.read(max_bytes)
            text = raw_bytes.decode("utf-8", errors="replace")
            if drop_first_partial and "\n" in text:
                return text.split("\n", 1)[1]
            return text
        return fh.read().decode("utf-8", errors="replace")


def _inspect_live_turn_artifacts(
    conv_id: str,
    candidate_roots: Sequence[Path],
    *,
    turn_started_wall_ts: float,
    known_bg_task_ids: Sequence[str] = (),
    include_task_logs: bool = True,
    now_wall: float | None = None,
) -> _LiveTurnArtifacts:
    """Probe the active conversation's transcript tail and task logs for live bg tasks & desynced text."""
    sysgen_dir = _resolve_conv_sysgen_dir(conv_id, candidate_roots)
    if sysgen_dir is None:
        return _LiveTurnArtifacts()

    now_ts = now_wall if now_wall is not None else time.time()
    min_turn_ts = turn_started_wall_ts - 2.0

    entries: list[dict[str, Any]] = []
    logs_dir = sysgen_dir / "logs"
    for fname in ("transcript_full.jsonl", "transcript.jsonl"):
        tpath = logs_dir / fname
        if not tpath.is_file():
            continue
        try:
            raw_tail = _read_file_tail_text(
                tpath,
                max_bytes=_LIVE_TRANSCRIPT_TAIL_BYTES,
                drop_first_partial=True,
            )
        except OSError:
            continue
        for line in raw_tail.splitlines():
            line_clean = line.strip()
            if not line_clean:
                continue
            try:
                obj = json.loads(line_clean)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                entries.append(obj)
        break

    # Scope strictly to entries after the latest USER_INPUT (when present in tail)
    last_user_idx = -1
    for idx, obj in enumerate(entries):
        if str(obj.get("type") or "").upper() == "USER_INPUT":
            last_user_idx = idx
    turn_entries = entries[last_user_idx + 1 :] if last_user_idx >= 0 else entries

    running_tasks: dict[str, tuple[str, float]] = {}
    finished_tasks: set[str] = set()
    planner_by_step: dict[int, tuple[str, float]] = {}

    for obj in turn_entries:
        entry_type = str(obj.get("type") or "").upper()
        entry_status = str(obj.get("status") or "").upper()
        content = str(obj.get("content") or "")
        entry_ts = _parse_iso_epoch(obj.get("created_at"))

        if entry_type == "SYSTEM_MESSAGE":
            for m in _BG_TASK_SYS_DONE_RE.finditer(content):
                tid = m.group(1).lower()
                running_tasks.pop(tid, None)
                finished_tasks.add(tid)
            for m in _BG_TASK_SYS_SENDER_DONE_RE.finditer(content):
                tid = m.group(1).lower()
                running_tasks.pop(tid, None)
                finished_tasks.add(tid)
            continue

        if entry_type == "GENERIC":
            done_matched = False
            for m in _BG_TASK_NOT_RUNNING_RE.finditer(content):
                tid = m.group(1).lower()
                running_tasks.pop(tid, None)
                finished_tasks.add(tid)
                done_matched = True
            for m in _BG_TASK_STATUS_DONE_RE.finditer(content):
                tid = m.group(1).lower()
                running_tasks.pop(tid, None)
                finished_tasks.add(tid)
                done_matched = True
            if not done_matched and (entry_ts is None or entry_ts >= min_turn_ts):
                launch_m = _BG_TASK_LAUNCH_RE.search(content)
                if launch_m:
                    tid = launch_m.group(1).lower()
                    desc_m = _BG_TASK_DESC_RE.search(content)
                    desc = _clean_bg_task_description(desc_m.group(1)) if desc_m else ""
                    finished_tasks.discard(tid)
                    running_tasks[tid] = (desc, entry_ts if entry_ts is not None else turn_started_wall_ts)
                else:
                    run_m = _BG_TASK_STATUS_RUNNING_RE.search(content)
                    if run_m:
                        tid = run_m.group(1).lower()
                        if tid not in finished_tasks:
                            running_tasks.setdefault(
                                tid,
                                ("", entry_ts if entry_ts is not None else turn_started_wall_ts),
                            )
            continue

        if entry_type == "PLANNER_RESPONSE" and entry_status == "DONE":
            step_idx = obj.get("step_index")
            clean_content = content.strip()
            if (
                isinstance(step_idx, int)
                and clean_content
                and entry_ts is not None
                and entry_ts >= min_turn_ts
            ):
                planner_by_step[step_idx] = (clean_content, entry_ts)

    tasks_dir = sysgen_dir / "tasks"

    # Merge task IDs observed in tool_result events during this turn if not yet finished
    for raw_tid in known_bg_task_ids:
        tid = raw_tid.strip().lower()
        if not tid or tid in finished_tasks or tid in running_tasks:
            continue
        log_path = tasks_dir / f"{tid}.log"
        if log_path.is_file():
            running_tasks[tid] = ("", turn_started_wall_ts)

    # Fallback scan for recently updated task logs created during this turn when launch scrolled off tail
    if tasks_dir.is_dir():
        with contextlib.suppress(OSError):
            for child in tasks_dir.iterdir():
                if not child.is_file():
                    continue
                fm = _BG_TASK_FILE_RE.match(child.name)
                if not fm:
                    continue
                tid = fm.group(1).lower()
                if tid in finished_tasks or tid in running_tasks:
                    continue
                try:
                    mtime = child.stat().st_mtime
                except OSError:
                    continue
                if mtime >= min_turn_ts and (now_ts - mtime) <= _LIVE_TASK_LOG_FALLBACK_MAX_AGE_SECONDS:
                    running_tasks[tid] = ("", mtime)

    active_bg_tasks: list[_LiveBgTaskSnapshot] = []
    for tid, (desc, started_wall) in running_tasks.items():
        log_path = tasks_dir / f"{tid}.log"
        log_mtime = 0.0
        log_lines: list[str] = []
        if log_path.is_file():
            try:
                log_mtime = log_path.stat().st_mtime
                if include_task_logs:
                    raw_log_tail = _read_file_tail_text(
                        log_path,
                        max_bytes=_LIVE_TASK_LOG_TAIL_BYTES,
                        drop_first_partial=True,
                    )
                    log_lines = _sanitize_task_log_lines(raw_log_tail, max_lines=2, max_chars=110)
            except OSError:
                pass
        active_bg_tasks.append(
            _LiveBgTaskSnapshot(
                task_id=tid,
                description=desc,
                log_mtime=log_mtime,
                log_lines=log_lines,
                started_at_wall=started_wall,
            )
        )

    active_bg_tasks.sort(
        key=lambda item: (-(item.log_mtime or item.started_at_wall), item.task_id),
    )
    planner_responses = [
        (step_idx, text, created_wall)
        for step_idx, (text, created_wall) in sorted(planner_by_step.items())
    ]
    return _LiveTurnArtifacts(
        active_bg_tasks=active_bg_tasks,
        planner_responses=planner_responses,
    )


def _resolve_turn_duration(wall_elapsed: float, reported_duration: float) -> float:
    """Resolve single-turn duration while ignoring cumulative multi-day conversation ages from `agy`."""
    wall = max(0.0, float(wall_elapsed))
    rep = max(0.0, float(reported_duration))
    # In real turns (wall >= 0.5s), agy `--conversation` may report cumulative conversation lifetime
    # (e.g. 129,349s) instead of this turn's duration. Prefer measured wall-clock when wildly inflated.
    if wall >= 0.5 and rep > wall + 10.0:
        return wall
    return max(wall, rep)


def _append_goal_phase(
    history: list[dict[str, Any]] | None,
    entry: dict[str, Any],
    *,
    keep: int = 20,
) -> list[dict[str, Any]]:
    """Append one completed `/goal` phase (dedup by `iter`, keep the newest `keep` entries)."""
    kept = [
        h
        for h in (history or [])
        if isinstance(h, dict) and h.get("iter") != entry.get("iter")
    ]
    kept.append(entry)
    return kept[-keep:]


def _goal_alert_text(goal: GoalTask) -> str:
    """Concise 1-line push text summarizing a terminal or paused Goal status."""
    if goal.status == "completed":
        return f"🎉 目标 {goal.goal_id} 已完成（第 {goal.iteration_count} 轮）。"
    if goal.status == "paused":
        reason = (goal.last_note or "需要人工介入").strip()[:80]
        return f"⚠️ 目标 {goal.goal_id} 已暂停（{reason}）。"
    return f"🛑 目标 {goal.goal_id} 已结束（第 {goal.iteration_count} 轮）。"


def _is_invalid_reply_anchor_error(exc: Exception) -> bool:
    """Return True when Feishu explicitly indicates the reply/thread anchor message is gone or invalid."""
    code = getattr(exc, "code", None)
    if isinstance(code, int) and code in _INVALID_REPLY_ANCHOR_CODES:
        return True
    msg = str(exc).lower()
    return any(
        token in msg
        for token in (
            "withdrawn",
            "message has been deleted",
            "message deleted",
            "message not found",
            "invalid message_id",
            "invalid parent_id",
            "invalid root_id",
        )
    )


def _extract_card_fallback_text(card: dict[str, Any]) -> str:
    """Extract clean plain-text content from a Schema 2.0 card for plain-text fallback delivery."""
    parts: list[str] = []
    header = card.get("header")
    if isinstance(header, dict):
        title_obj = header.get("title")
        if isinstance(title_obj, dict):
            title = str(title_obj.get("content") or "").strip()
            if title:
                parts.append(title)
    body = card.get("body")
    elements = body.get("elements") if isinstance(body, dict) else []
    if isinstance(elements, list):
        for el in elements:
            if not isinstance(el, dict):
                continue
            if el.get("tag") == "markdown":
                raw = _CARD_AT_TAG_RE.sub("", str(el.get("content") or "")).strip()
                if raw:
                    parts.append(raw)
    return "\n\n".join(parts).strip() or "（任务已完成）"


def _split_plain_text_chunks(
    text: str,
    *,
    max_bytes: int = _MAX_PLAIN_TEXT_FALLBACK_BYTES,
) -> list[str]:
    """Split plain text into UTF-8 byte-bounded chunks, preferring paragraph/line boundaries."""
    clean = (text or "").strip() or "（已完成，无文本输出）"
    if len(clean.encode("utf-8")) <= max_bytes:
        return [clean]

    # Reserve headroom for `[99/99]\n` multi-chunk header prefix.
    chunk_budget = max(256, max_bytes - 24)
    raw_chunks: list[str] = []
    pos = 0
    n = len(clean)
    while pos < n:
        remaining = clean[pos:]
        if len(remaining.encode("utf-8")) <= chunk_budget:
            piece = remaining.strip()
            if piece:
                raw_chunks.append(piece)
            break

        # Binary search largest character span fitting in `chunk_budget` bytes.
        lo, hi = 1, len(remaining)
        best = 1
        while lo <= hi:
            mid = (lo + hi) // 2
            if len(remaining[:mid].encode("utf-8")) <= chunk_budget:
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1

        split_at = best
        window = remaining[:best]
        for sep in ("\n\n", "\n", " "):
            idx = window.rfind(sep)
            if idx >= max(1, best // 3):
                split_at = idx + len(sep)
                break

        piece = remaining[:split_at].strip()
        if piece:
            raw_chunks.append(piece)
        pos += split_at
        while pos < n and clean[pos] in ("\n", " ", "\t"):
            pos += 1

    if not raw_chunks:
        return [clean[:max(1, min(len(clean), chunk_budget))]]
    if len(raw_chunks) == 1:
        return raw_chunks
    total = len(raw_chunks)
    return [f"[{i}/{total}]\n{chunk}" for i, chunk in enumerate(raw_chunks, start=1)]


def _format_duration_brief(seconds: float) -> str:
    if seconds < 60.0:
        return f"{seconds:.1f}s"
    total = int(seconds)
    mins, secs = divmod(total, 60)
    if mins < 60:
        return f"{mins}m {secs:02d}s"
    hours, rem_mins = divmod(mins, 60)
    return f"{hours}h {rem_mins:02d}m {secs:02d}s"


_GOAL_DIRECTIVE_GUARD_RE = re.compile(r"<!--\s*GOAL_", re.IGNORECASE)
_RICH_MARKDOWN_STRUCTURE_RE = re.compile(r"(?m)^\s*(?:#{1,6}\s|```|\|.+\|)")
_MARKDOWN_LIST_LINE_RE = re.compile(r"(?m)^\s*(?:[-*+]\s|\d+\.\s)")
_ASYNC_TASK_ID_RE = re.compile(r"\btask-\d+\b", re.IGNORECASE)
_INTERIM_EN_PREFIX_RE = re.compile(
    r"^(?:waiting\b|still\s+waiting\b|running\b|checking\b|starting\b|executing\b|"
    r"launching\b|building\b|testing\b|verifying\b|fetching\b|loading\b|reading\b|"
    r"inspecting\b|analyzing\b|retrying\b|continuing\b|updating\b|downloading\b|"
    r"uploading\b|preparing\b|processing\b|compiling\b|deploying\b|monitoring\b|"
    r"polling\b|holding\b|standing\s+by\b|let\s+me\b|"
    r"i(?:'m|\s+am|\s*'ll|\s+will)\s+(?:now\s+)?(?:wait|run|check|start|build|test|"
    r"verify|fetch|read|inspect|update|continue|proceed))",
    re.IGNORECASE,
)
_INTERIM_ZH_PREFIX_RE = re.compile(
    r"^(?:正在|开始执行|等待|稍等|稍候|接下来|下面|继续|现在开始|准备|我先|先帮|先查|先看|让我|当前正在)"
)
_INTERIM_PROGRESS_CUE_RE = re.compile(
    r"(?:正在等待|正在执行|正在检查|正在排查|正在生成|正在验证|正在测试|正在编译|正在打包|"
    r"正在同步|正在回读|正在运行|正在对|正在处理|正在扫描|正在读取|正在上传|正在下载|"
    r"正在拉取|正在收尾|正在推送|正在核验|正在启动|正在分析|正在部署|正在纯|正在补跑|"
    r"进行中|即将完成|约\s*\d+\s*(?:[-~–—]\s*\d+\s*)?分钟后|跑完后立刻|"
    r"完成后立刻|完成后通知|跑完后|稍后返回|稍后汇报|马上返回|马上汇报|马上出|"
    r"等待其收尾|等待完成|接下来写入|接下来同步|接下来检查|接下来继续|接下来将|下一步|"
    r"waiting\s+for\b|running\s+the\b)",
    re.IGNORECASE,
)
_INTERIM_STEP_DONE_PREFIX_RE = re.compile(
    r"^(?:已完成|已将|已核验|已确认|已提交|已发现|已读取|已同步|已写入|已发送|"
    r"已锁定|已启动|已定位|已捕获|已更新|done\b|completed\b|finished\b|fixed\b|step\s+\d)",
    re.IGNORECASE,
)
_LEADING_WAITING_LINE_RE = re.compile(
    r"^(?:waiting\s+for\s+.+(?:\btask-\d+\b|to\s+(?:finish|complete)\.?)"
    r"|still\s+waiting\s+for\s+.+"
    r"|正在等待.+?(?:完成|结束|返回)[。！.!…]*)\s*$",
    re.IGNORECASE,
)


def _normalize_compact_ws(text: str) -> str:
    return "".join(text.split())


def _is_interim_status_segment(segment: str, *, later_segment: str = "") -> bool:
    """Return True if a non-final assistant segment is a short interim wait/progress note.

    Preserves substantive multi-paragraph or structured Markdown reports (headings, tables,
    code fences, multi-item lists) and any segment containing `<!-- GOAL_... -->` directives.
    """
    clean = (segment or "").strip()
    if not clean:
        return True
    if _GOAL_DIRECTIVE_GUARD_RE.search(clean):
        return False
    if _RICH_MARKDOWN_STRUCTURE_RE.search(clean):
        return False
    if len(_MARKDOWN_LIST_LINE_RE.findall(clean)) >= 2:
        return False
    non_empty_lines = [ln for ln in clean.splitlines() if ln.strip()]
    if len(non_empty_lines) > 3 or len(clean) > 360:
        return False

    if _ASYNC_TASK_ID_RE.search(clean):
        return True
    if _INTERIM_EN_PREFIX_RE.search(clean):
        return True
    if _INTERIM_ZH_PREFIX_RE.search(clean):
        return True
    if _INTERIM_PROGRESS_CUE_RE.search(clean):
        return True
    later_clean = (later_segment or "").strip()
    return (
        len(non_empty_lines) == 1
        and len(clean) <= 240
        and len(later_clean) >= max(200, len(clean) * 2)
        and bool(_INTERIM_STEP_DONE_PREFIX_RE.search(clean))
    )


def _strip_leading_waiting_lines(text: str) -> str:
    """Strip unambiguous leading `Waiting for ...` lines when followed by real reply content."""
    clean = (text or "").strip()
    if not clean:
        return ""
    lines = clean.splitlines()
    idx = 0
    while idx < len(lines):
        stripped = lines[idx].strip()
        if not stripped:
            idx += 1
            continue
        if _GOAL_DIRECTIVE_GUARD_RE.search(stripped):
            break
        if _LEADING_WAITING_LINE_RE.match(stripped):
            idx += 1
            continue
        break
    if idx == 0:
        return clean
    remainder = "\n".join(lines[idx:]).strip()
    return remainder if remainder else clean


def _strip_known_interim_prefixes(
    raw_result: str,
    earlier_segments: list[str],
    final_segment: str,
) -> str:
    """Strip leading streamed interim segments that `agy` concatenated into `result.response`."""
    remaining = (raw_result or "").strip()
    if not remaining or not earlier_segments:
        return remaining
    for seg in earlier_segments:
        if not _is_interim_status_segment(seg, later_segment=final_segment):
            break
        seg_clean = seg.strip()
        if not seg_clean or not remaining.startswith(seg_clean):
            break
        candidate = remaining[len(seg_clean) :].lstrip()
        if not candidate:
            break
        remaining = candidate
    return remaining


class TurnProgressTracker:
    """Tracks real-time `agy` CLI-style step timeline and status line for a Feishu streaming card."""

    def __init__(self, *, started_at: float | None = None) -> None:
        self.started_at = started_at if started_at is not None else time.monotonic()
        self.status_line: str = "正在思考与规划..."
        self.chunks: list[str] = []
        self._segments: list[list[str]] = []
        self._segment_step_idxs: list[int | None] = []
        self._segment_closed: bool = False
        self._active_text_step_idx: int | None = None
        self._last_text_delta_mono: float = 0.0
        self._last_synced_transcript_step_idx: int | None = None
        self._live_bg_tasks: list[_LiveBgTaskSnapshot] = []
        self._known_bg_task_ids: set[str] = set()
        self.steps: dict[int, _ToolStepProgress] = {}
        self._synthetic_idx = -1
        self.dirty: bool = False

    def mark_segment_boundary(self) -> None:
        """Close the active assistant text segment so subsequent deltas start a new segment."""
        if self._segments and any(s.strip() for s in self._segments[-1]):
            self._segment_closed = True

    @property
    def segments(self) -> list[str]:
        """All non-empty assistant text segments emitted during this turn, in order."""
        return [text for text in ("".join(seg).strip() for seg in self._segments) if text]

    @property
    def final_segment_text(self) -> str:
        """Latest assistant text segment emitted after the last tool/wakeup boundary."""
        segs = self.segments
        return segs[-1] if segs else ""

    def render_display_text(self) -> str:
        """Render assistant text with stale non-final waiting/progress notes filtered out."""
        segs = self.segments
        if not segs:
            return ""
        if len(segs) == 1:
            return segs[0]
        final_seg = segs[-1]
        kept: list[str] = []
        for idx, seg in enumerate(segs[:-1]):
            next_seg = segs[idx + 1]
            later = final_seg if len(final_seg) >= len(next_seg) else next_seg
            if _is_interim_status_segment(seg, later_segment=later):
                continue
            kept.append(seg)
        kept.append(final_seg)
        return "\n\n".join(kept)

    def resolve_final_text(self, result_response: str) -> str:
        """Resolve the final reply body from streamed segments and `agy`'s `result.response`."""
        raw_result = (result_response or "").strip()
        segs = self.segments
        if not segs:
            return _strip_leading_waiting_lines(raw_result)
        if len(segs) == 1:
            return _strip_leading_waiting_lines(raw_result) if raw_result else segs[0]

        filtered = self.render_display_text()
        if not raw_result:
            return filtered

        # `agy --output-format stream-json` concatenates every `PLANNER_RESPONSE` step
        # emitted during a headless turn into `result.response` joined by `\n`.
        # When `raw_result` matches our streamed segments, use the filtered display text
        # so earlier `Waiting for ...` / progress notes are omitted while substantive
        # intermediate reports remain intact.
        final_seg = segs[-1]
        norm_raw = _normalize_compact_ws(raw_result)
        norm_all = _normalize_compact_ws("".join(segs))
        norm_final = _normalize_compact_ws(final_seg)
        if (
            (norm_final and norm_raw.endswith(norm_final))
            or (norm_all and norm_raw == norm_all)
        ):
            return _strip_leading_waiting_lines(filtered)
        stripped = _strip_known_interim_prefixes(raw_result, segs[:-1], final_seg)
        return _strip_leading_waiting_lines(stripped)

    def _split_tool_summary(self, raw_tool_name: str, summary_text: str) -> tuple[str, str]:
        name = raw_tool_name.strip()
        text = summary_text.strip()
        if name and text.startswith(f"{name}:"):
            detail = text[len(name) + 1 :].strip()
            return name, detail
        if not name and ":" in text:
            head, rest = text.split(":", 1)
            return head.strip(), rest.strip()
        return name or text or "tool", ("" if text == name else text)

    def _format_step_display_label(self, tool_name: str) -> str:
        low = tool_name.lower()
        if low in _TOOL_LABELS:
            return _TOOL_LABELS[low]
        if low.startswith("mcp_") or "feishu" in low:
            return f"🔌 {tool_name}"
        return f"⚙️ {tool_name}"

    def on_event(self, event: AgyStreamEvent, *, now: float | None = None) -> bool:
        """Ingest one `AgyStreamEvent` and return True if visible progress state changed."""
        ts = now if now is not None else time.monotonic()
        raw_step = (
            event.raw.get("step_update")
            if isinstance(event.raw, dict) and isinstance(event.raw.get("step_update"), dict)
            else {}
        )
        raw_step_idx = raw_step.get("step_index")
        step_idx = raw_step_idx if isinstance(raw_step_idx, int) else None

        if event.event_type == "text_delta" and event.text:
            if "thinking" in (event.step_type or "").lower():
                self.mark_segment_boundary()
                self.status_line = "正在深度思考..."
            else:
                if (
                    step_idx is not None
                    and self._last_synced_transcript_step_idx is not None
                    and step_idx <= self._last_synced_transcript_step_idx
                ):
                    self._last_text_delta_mono = ts
                    return False
                step_changed = (
                    step_idx is not None
                    and self._active_text_step_idx is not None
                    and step_idx != self._active_text_step_idx
                )
                if not self._segments or self._segment_closed or step_changed:
                    self._segments.append([])
                    self._segment_step_idxs.append(step_idx)
                    self._segment_closed = False
                elif step_idx is not None and self._segment_step_idxs[-1] is None:
                    self._segment_step_idxs[-1] = step_idx
                if step_idx is not None:
                    self._active_text_step_idx = step_idx
                self._last_text_delta_mono = ts
                self.chunks.append(event.text)
                self._segments[-1].append(event.text)
                if (event.state or "").upper() == "DONE":
                    self._segment_closed = True
                self.status_line = "正在生成回复..."
            self.dirty = True
            return True

        if event.event_type in ("tool_call", "tool_result"):
            self.mark_segment_boundary()
            tool_info = raw_step.get("tool_info") if isinstance(raw_step.get("tool_info"), dict) else {}
            raw_tool_name = str(
                raw_step.get("tool_name")
                or tool_info.get("name")
                or ""
            ).strip()
            tool_name, detail = self._split_tool_summary(raw_tool_name, event.text)

            for raw_out in (tool_info.get("output"), raw_step.get("output"), event.text):
                if not isinstance(raw_out, str) or not raw_out:
                    continue
                launch_m = _BG_TASK_LAUNCH_RE.search(raw_out)
                if launch_m:
                    self._known_bg_task_ids.add(launch_m.group(1).lower())
                else:
                    run_m = _BG_TASK_STATUS_RUNNING_RE.search(raw_out)
                    if run_m:
                        self._known_bg_task_ids.add(run_m.group(1).lower())

            is_done = event.event_type == "tool_result" or (event.state or "").upper() in (
                "DONE",
                "ERROR",
                "FAILED",
                "CANCELLED",
            )
            has_error = bool(tool_info.get("error")) or (event.state or "").upper() in (
                "ERROR",
                "FAILED",
            )
            new_state: Literal["ACTIVE", "DONE", "ERROR"] = (
                "ERROR" if has_error else ("DONE" if is_done else "ACTIVE")
            )
            dur_val = raw_step.get("duration_seconds")
            duration = float(dur_val) if isinstance(dur_val, (int, float)) else None

            if step_idx is None:
                # Match most recent active step with the same tool_name if possible
                if is_done:
                    for existing in reversed(list(self.steps.values())):
                        if existing.state == "ACTIVE" and existing.tool_name == tool_name:
                            step_idx = existing.step_index
                            break
                if step_idx is None:
                    step_idx = self._synthetic_idx
                    self._synthetic_idx -= 1

            existing_step = self.steps.get(step_idx)
            if existing_step is None:
                self.steps[step_idx] = _ToolStepProgress(
                    step_index=step_idx,
                    tool_name=tool_name,
                    detail=detail,
                    state=new_state,
                    started_at=ts,
                    duration_seconds=duration,
                )
            else:
                if detail:
                    existing_step.detail = detail
                existing_step.state = new_state
                if duration is not None:
                    existing_step.duration_seconds = duration
                elif is_done and existing_step.duration_seconds is None:
                    existing_step.duration_seconds = max(0.0, ts - existing_step.started_at)

            self._refresh_status_line()
            self.dirty = True
            return True

        if event.event_type == "status":
            low_type = (event.step_type or "").lower()
            if (
                low_type in ("user_input", "system_message", "usage_update")
                or "thinking" in low_type
                or (low_type == "agent_response" and (event.state or "").upper() == "DONE")
            ):
                self.mark_segment_boundary()
            if low_type in ("user_input", "system_message"):
                return False
            # Never let a passive `agent_response (DONE)` overwrite an active tool's status line
            if any(s.state == "ACTIVE" for s in self.steps.values()):
                return False
            clean_text = event.text.strip()
            if clean_text:
                self.status_line = clean_text
                self.dirty = True
                return True
            return False

        return False

    def _refresh_status_line(self) -> None:
        active = [s for s in self.steps.values() if s.state == "ACTIVE"]
        if active:
            cur = active[-1]
            label = self._format_step_display_label(cur.tool_name)
            if cur.detail:
                short = cur.detail if len(cur.detail) <= 50 else cur.detail[:47] + "..."
                self.status_line = f"{label}：{short}"
            else:
                self.status_line = f"{label}..."
            return
        if self._segments and not self._segment_closed:
            self.status_line = "正在生成回复..."
        else:
            self.status_line = "工具执行完成，继续推理..."

    @property
    def completed_count(self) -> int:
        return sum(1 for s in self.steps.values() if s.state != "ACTIVE")

    @property
    def active_count(self) -> int:
        return sum(1 for s in self.steps.values() if s.state == "ACTIVE")

    @property
    def effective_active_count(self) -> int:
        return self.active_count + len(self._live_bg_tasks)

    @property
    def total_tool_calls(self) -> int:
        return len(self.steps)

    @property
    def live_bg_tasks(self) -> list[_LiveBgTaskSnapshot]:
        return list(self._live_bg_tasks)

    @property
    def known_bg_task_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._known_bg_task_ids))

    def format_display_status_line(self, *, now_wall: float | None = None) -> str:
        if self.active_count > 0 or not self._live_bg_tasks:
            return self.status_line
        wall = now_wall if now_wall is not None else time.time()
        primary = self._live_bg_tasks[0]
        fresh = _format_bg_freshness(primary.log_mtime, now_wall=wall)
        if len(self._live_bg_tasks) == 1:
            return f"🔧 后台任务运行中（{primary.task_id} · {fresh}）"
        return f"🔧 {len(self._live_bg_tasks)} 个后台任务运行中（{primary.task_id} · {fresh}）"

    @property
    def display_status_line(self) -> str:
        return self.format_display_status_line()

    def sync_live_artifacts(
        self,
        artifacts: _LiveTurnArtifacts,
        *,
        now: float | None = None,
        now_wall: float | None = None,
        stream_idle_seconds: float = _LIVE_DESYNC_STREAM_IDLE_SECONDS,
        step_min_age_seconds: float = _LIVE_DESYNC_STEP_MIN_AGE_SECONDS,
    ) -> bool:
        """Merge live background task snapshots and recover missed `PLANNER_RESPONSE` segments."""
        ts = now if now is not None else time.monotonic()
        wall = now_wall if now_wall is not None else time.time()
        changed = False

        old_sig = [
            (item.task_id, item.description, tuple(item.log_lines), int(item.log_mtime))
            for item in self._live_bg_tasks
        ]
        new_sig = [
            (item.task_id, item.description, tuple(item.log_lines), int(item.log_mtime))
            for item in artifacts.active_bg_tasks
        ]
        if old_sig != new_sig:
            self._live_bg_tasks = list(artifacts.active_bg_tasks)
            changed = True

        stream_idle = (
            self._last_text_delta_mono == 0.0
            or (ts - self._last_text_delta_mono) >= stream_idle_seconds
        )
        if stream_idle and artifacts.planner_responses:
            known_idxs = [
                idx
                for idx in (self._active_text_step_idx, self._last_synced_transcript_step_idx)
                if idx is not None
            ]
            floor_idx: int | None = max(known_idxs) if known_idxs else None

            for step_idx, content, created_wall in artifacts.planner_responses:
                if floor_idx is not None and step_idx <= floor_idx:
                    continue
                if step_min_age_seconds > 0.0 and (wall - created_wall) < step_min_age_seconds:
                    continue
                norm_content = _normalize_compact_ws(content)
                if not norm_content:
                    continue

                # ACP `agent_message_chunk` events do not carry a transcript `step_index`, so
                # streamed segments stay unindexed (`None`). Match and bind any unindexed segment
                # whose normalized text already equals `content` so multi-step ACP turns never
                # duplicate their final reply when mid-turn + final transcript syncs both run.
                matched_unindexed: int | None = None
                for seg_i, seg_parts in enumerate(self._segments):
                    if seg_i < len(self._segment_step_idxs) and self._segment_step_idxs[seg_i] is not None:
                        continue
                    if _normalize_compact_ws("".join(seg_parts)) == norm_content:
                        matched_unindexed = seg_i
                        break
                if matched_unindexed is not None:
                    if matched_unindexed < len(self._segment_step_idxs):
                        self._segment_step_idxs[matched_unindexed] = step_idx
                    self._last_synced_transcript_step_idx = step_idx
                    floor_idx = step_idx
                    continue

                if (
                    self._segments
                    and self._segments[-1]
                    and (
                        len(self._segment_step_idxs) < len(self._segments)
                        or self._segment_step_idxs[-1] is None
                    )
                ):
                    norm_last = _normalize_compact_ws("".join(self._segments[-1]))
                    if norm_last and norm_content.startswith(norm_last) and len(norm_content) > len(norm_last):
                        self._segments[-1] = [content]
                        if len(self._segment_step_idxs) < len(self._segments):
                            self._segment_step_idxs.append(step_idx)
                        else:
                            self._segment_step_idxs[-1] = step_idx
                        self._segment_closed = True
                        self.chunks.append(content)
                        self._active_text_step_idx = step_idx
                        self._last_synced_transcript_step_idx = step_idx
                        floor_idx = step_idx
                        changed = True
                        continue

                self.mark_segment_boundary()
                self._segments.append([content])
                self._segment_step_idxs.append(step_idx)
                self._segment_closed = True
                self.chunks.append(content)
                self._active_text_step_idx = step_idx
                self._last_synced_transcript_step_idx = step_idx
                floor_idx = step_idx
                changed = True

        if changed:
            self.dirty = True
        return changed

    def render_progress_lines(
        self,
        *,
        now: float | None = None,
        now_wall: float | None = None,
    ) -> list[str]:
        if not self.steps and not self._live_bg_tasks:
            return []
        ts = now if now is not None else time.monotonic()
        ordered = list(self.steps.values())
        hidden = 0
        if len(ordered) > _MAX_VISIBLE_PROGRESS_STEPS:
            # Always keep active steps plus the most recent completed ones
            active = [s for s in ordered if s.state == "ACTIVE"]
            done = [s for s in ordered if s.state != "ACTIVE"]
            keep_done = max(0, _MAX_VISIBLE_PROGRESS_STEPS - len(active))
            hidden = max(0, len(done) - keep_done)
            visible = done[-keep_done:] + active if keep_done > 0 else active[-_MAX_VISIBLE_PROGRESS_STEPS:]
        else:
            visible = ordered

        lines: list[str] = []
        if hidden > 0:
            lines.append(f"- _… 已省略前面 {hidden} 个已完成步骤_")

        for step in visible:
            label = self._format_step_display_label(step.tool_name)
            detail_part = f"：`{step.detail.replace('`', chr(39))}`" if step.detail else ""
            if step.state == "ACTIVE":
                el = max(0, int(ts - step.started_at))
                el_str = f" *（执行中 {el}s）*" if el > 0 else " *（执行中…）*"
                lines.append(f"- 🔄 **{label}**{detail_part}{el_str}")
            elif step.state == "ERROR":
                dur_str = f" *（{step.duration_seconds:.1f}s · 失败）*" if step.duration_seconds is not None else " *（失败）*"
                lines.append(f"- ❌ {label}{detail_part}{dur_str}")
            else:
                dur_str = f" *（{step.duration_seconds:.1f}s）*" if step.duration_seconds is not None else ""
                lines.append(f"- ✅ {label}{detail_part}{dur_str}")

        if self._live_bg_tasks:
            wall = now_wall if now_wall is not None else time.time()
            for bg in self._live_bg_tasks[:_MAX_LIVE_BG_TASKS_DISPLAY]:
                fresh = _format_bg_freshness(bg.log_mtime, now_wall=wall)
                desc_part = f"：`{bg.description}`" if bg.description else ""
                lines.append(f"- 🔄 **🔧 后台任务** `{bg.task_id}`{desc_part} *（{fresh}）*")
                for tail_line in bg.log_lines:
                    lines.append(f"  - `{tail_line}`")
            extra_bg = len(self._live_bg_tasks) - _MAX_LIVE_BG_TASKS_DISPLAY
            if extra_bg > 0:
                lines.append(f"- _… 另有 {extra_bg} 个后台任务运行中_")
        return lines


def _build_default_prompt(
    *,
    user_text: str,
    workspace_name: str,
    workspace_path: Path,
    doc_alias: str,
    doc_target: str | None,
    turn_token: str,
    attachments: list[AttachmentRef],
    configured_docs: list[dict[str, str]],
    is_group: bool = False,
    agy_account: str | None = None,
    group_context: str = "",
    speaker_name: str = "",
    permissions: EffectivePermissions | None = None,
    file_access: EffectiveFileAccess | None = None,
    is_p2p_admin: bool = False,
) -> str:
    """Clean fallback turn prompt used when no external PromptBuilder is injected."""
    lines: list[str] = [
        "You are operating through Feishu Agent as an independent first-line Antigravity assistant.",
        "Solve user requests directly yourself by default; only inspect or message other local conversations/tmux panes when the user explicitly requests it.",
        f"- Default working directory: {workspace_name} ({workspace_path})",
        f"- Default Feishu doc alias: {doc_alias or '(none)'}",
    ]
    if doc_target:
        lines.append(f"- Default Feishu doc target: {doc_target}")
    if configured_docs and (
        permissions is None
        or permissions.can_access_feishu_docs
        or permissions.can_write_feishu_docs
    ):
        doc_pairs = ", ".join(
            f"{d.get('alias', '')} ({d.get('description') or d.get('target', '')})"
            for d in configured_docs
        )
        lines.append(f"- Configured Feishu docs: {doc_pairs}")
    lines.append(f"- Turn token (pass to MCP tools): {turn_token}")
    lines.append(f"- Chat context: {'group' if is_group else 'direct message'}")
    if speaker_name:
        lines.append(f"- Current speaker: {speaker_name}")
    if permissions is not None:
        lines.append(f"- Member role: {permissions.role}")
    if file_access is not None and (file_access.enforced_by_group or file_access.restrict_to_allowed_dirs):
        dirs_str = ", ".join(file_access.allowed_dirs) if file_access.allowed_dirs else str(workspace_path)
        lines.extend(
            [
                "<file_access_policy>",
                f"- Effective File Scope: {file_access.scope}",
                f"- Allowed Directories: {dirs_str}",
                f"- Capabilities: read_files={file_access.can_read_files}, write_files={file_access.can_write_files}, run_commands={file_access.can_run_commands}",
                "</file_access_policy>",
            ]
        )
    if attachments:
        lines.append("- Attached local files:")
        for att in attachments:
            lines.append(f"  - [{att.kind}] {att.file_name}: {att.local_path}")
    lines.extend(
        [
            "",
            "Rules:",
            "- Use the `feishu-docs` MCP server tools for permitted Feishu operations.",
            *(
                [
                    "- P2P Admin Group Control Plane: use `list_managed_groups`, `get_group_policy`, `update_group_policy`, and `update_group_member_role` (with `turn_token`) to inspect or update per-group file access scopes and member roles."
                ]
                if (is_p2p_admin and not is_group and (permissions is None or permissions.can_admin_commands))
                else []
            ),
            "- For overwriting or deleting existing document blocks, call `propose_replace_block` or "
            "`propose_delete_blocks` with the provided `turn_token`; never claim an edit was applied when "
            "`status == 'pending_approval'`.",
        ]
    )
    clean_ctx = (group_context or "").strip()
    if clean_ctx:
        lines.extend(
            [
                "",
                "<group_chat_context>",
                clean_ctx,
                "</group_chat_context>",
            ]
        )
    lines.extend(
        [
            "",
            "<user_request>",
            user_text.strip() or "(See attached files above.)",
            "</user_request>",
        ]
    )
    return "\n".join(lines)


@dataclass(slots=True)
class _DeferredNotify:
    chat_id: str
    ping_summary: str
    requester_open_id: str | None
    is_group: bool
    reply_to_message_id: str | None
    reply_in_thread: bool
    timeline_key: str | None


@dataclass
class _ActiveSwarmSession:
    """Live persistent ACP `/swarm` session supporting non-interruptible coordinator follow-ups."""

    session_key: str
    feishu_chat_id: str
    conversation_id: str
    binary: str
    account_name: str
    account_label: str
    workspace_name: str
    workspace_path: Path
    doc_alias: str
    reply_in_thread: bool
    requester_open_id: str
    client: AgyAcpClient
    started_at: float
    deadline_monotonic: float | None = None
    current_handle: AcpPromptHandle | None = None
    current_watcher_task: asyncio.Task[None] | None = None
    handoff_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    cancel_requested: bool = False
    released: bool = False
    done_event: asyncio.Event = field(default_factory=asyncio.Event)
    turn_tokens: set[str] = field(default_factory=set)
    generation: int = 0


def _build_swarm_followup_prompt(
    user_text: str,
    *,
    turn_token: str,
    attachments: list[AttachmentRef],
) -> str:
    """Build a concise mid-Swarm follow-up prompt for a live ACP Swarm coordinator."""
    body = user_text.strip() or "(用户发送了附件，请结合下方文件处理)"
    parts = [body]
    if attachments:
        att_lines = [
            f"- [{att.kind}] {att.file_name}: {att.local_path}"
            for att in attachments
        ]
        parts.append("Attached local files:\n" + "\n".join(att_lines))
    parts.append(f"(Feishu turn_token for MCP tools if needed: `{turn_token}`)")
    return "\n\n".join(parts)


@dataclass(slots=True)
class _SwarmLaunchRequest:
    """Deferred native Swarm launch enqueued by MCP `start_feishu_swarm` during an active turn."""

    session_key: str
    msg: IncomingMessage
    swarm_prompt: str
    source_turn_token: str = ""


@dataclass(slots=True)
class _QueuedWorkItem:
    payload: IncomingMessage | str | _SwarmLaunchRequest
    done_future: asyncio.Future[None]
    is_command: bool = False
    priority: bool = False
    queued_at: str = field(default_factory=iso_utc)
    arrival_seq: int | None = None
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    source: Literal["feishu", "web"] = "feishu"


class _SessionWorkQueue:
    """Inspectable per-session deque supporting priority steer, batch merging, and clearing."""

    def __init__(self) -> None:
        self._items: deque[_QueuedWorkItem] = deque()
        self._notify = asyncio.Event()
        self._closed = False
        self.receipt_lock = asyncio.Lock()
        self.receipt_card_msg_id: str | None = None

    def put_back(self, item: _QueuedWorkItem) -> None:
        self._items.append(item)
        self._notify.set()

    def put_front(self, item: _QueuedWorkItem) -> None:
        """Insert a priority steer item right after any already-queued priority items."""
        if not self._items:
            self._items.append(item)
        else:
            items_list = list(self._items)
            insert_idx = 0
            while insert_idx < len(items_list) and items_list[insert_idx].priority:
                insert_idx += 1
            items_list.insert(insert_idx, item)
            self._items = deque(items_list)
        self._notify.set()

    def has_pending_items(self) -> bool:
        return bool(self._items)

    def has_pending_swarm_launch(self) -> bool:
        return any(isinstance(item.payload, _SwarmLaunchRequest) for item in self._items)

    def has_pending_user_messages(self) -> bool:
        return any(
            isinstance(item.payload, IncomingMessage) and not item.is_command
            for item in self._items
        )

    def user_message_count(self) -> int:
        return sum(
            1
            for item in self._items
            if isinstance(item.payload, IncomingMessage) and not item.is_command
        )

    def list_user_messages(self) -> list[IncomingMessage]:
        return [
            item.payload
            for item in self._items
            if isinstance(item.payload, IncomingMessage) and not item.is_command
        ]

    def snapshot_user_messages(self) -> list[dict[str, Any]]:
        """Return serializable snapshots of queued plain user messages for the local bridge API."""
        snapshots: list[dict[str, Any]] = []
        for item in self._items:
            if isinstance(item.payload, IncomingMessage) and not item.is_command:
                queued_iso = (
                    item.queued_at
                    if isinstance(item.queued_at, str) and item.queued_at
                    else iso_utc()
                )
                snapshots.append(
                    {
                        "id": item.id,
                        "text": item.payload.text,
                        "queued_at": queued_iso,
                        "source": item.source,
                        "removable": True,
                    }
                )
        return snapshots

    def remove_user_message(self, item_id: str) -> _QueuedWorkItem | None:
        """Remove a single queued plain user message by `item.id`, returning it if found."""
        clean_id = (item_id or "").strip()
        if not clean_id:
            return None
        removed: _QueuedWorkItem | None = None
        kept: deque[_QueuedWorkItem] = deque()
        for item in self._items:
            if (
                removed is None
                and isinstance(item.payload, IncomingMessage)
                and not item.is_command
                and item.id == clean_id
            ):
                removed = item
            else:
                kept.append(item)
        if removed is None:
            return None
        self._items = kept
        if not self._items and not self._closed:
            self._notify.clear()
        return removed

    def promote_user_messages(self) -> list[IncomingMessage]:
        """Move all queued plain user messages to the front as priority steer items."""
        promoted_items: list[_QueuedWorkItem] = []
        others: list[_QueuedWorkItem] = []
        for item in self._items:
            if isinstance(item.payload, IncomingMessage) and not item.is_command:
                item.priority = True
                promoted_items.append(item)
            else:
                others.append(item)
        if not promoted_items:
            return []
        self._items = deque(promoted_items + others)
        self._notify.set()
        return [
            item.payload
            for item in promoted_items
            if isinstance(item.payload, IncomingMessage)
        ]

    def clear_user_messages(self) -> list[_QueuedWorkItem]:
        """Remove all queued plain user messages, preserving slash commands and goal checks."""
        removed: list[_QueuedWorkItem] = []
        kept: deque[_QueuedWorkItem] = deque()
        for item in self._items:
            if isinstance(item.payload, IncomingMessage) and not item.is_command:
                removed.append(item)
            else:
                kept.append(item)
        self._items = kept
        if not self._items and not self._closed:
            self._notify.clear()
        return removed

    async def pop_next_batch(self, *, merge_user_messages: bool) -> list[_QueuedWorkItem] | None:
        while not self._items and not self._closed:
            await self._notify.wait()
        if not self._items and self._closed:
            return None
        first = self._items.popleft()
        batch: list[_QueuedWorkItem] = [first]
        if (
            merge_user_messages
            and isinstance(first.payload, IncomingMessage)
            and not first.is_command
        ):
            while self._items:
                nxt = self._items[0]
                if (
                    isinstance(nxt.payload, IncomingMessage)
                    and not nxt.is_command
                    and nxt.priority == first.priority
                    and nxt.payload.sender_open_id == first.payload.sender_open_id
                ):
                    batch.append(self._items.popleft())
                else:
                    break
        if not self._items and not self._closed:
            self._notify.clear()
        return batch

    def close(self) -> None:
        self._closed = True
        self._notify.set()

    def drain_cancel(self) -> None:
        while self._items:
            item = self._items.popleft()
            if not item.done_future.done():
                item.done_future.cancel()


def _strip_leading_command(text: str) -> str:
    """Remove leading slash command token while preserving subsequent newlines/formatting."""
    stripped = text.strip()
    parts = stripped.split(None, 1)
    return parts[1].strip() if len(parts) > 1 else ""


def _merge_queued_messages(messages: list[IncomingMessage]) -> IncomingMessage:
    """Merge consecutive queued user messages into a single combined follow-up message."""
    if len(messages) == 1:
        return messages[0]
    latest = messages[-1]
    merged_parts: list[str] = []
    merged_attachments: list[AttachmentRef] = []
    for idx, m in enumerate(messages, start=1):
        txt = m.text.strip()
        if txt:
            merged_parts.append(f"[{idx}] {txt}")
        elif m.attachments or m.msg_type in ("image", "file", "audio", "media"):
            merged_parts.append(f"[{idx}] (附件/媒体消息)")
        if m.attachments:
            merged_attachments.extend(m.attachments)
    header = f"（以下为连续发送的 {len(messages)} 条补充消息，请一并处理）\n\n"
    merged_text = header + "\n\n".join(merged_parts) if merged_parts else ""
    return latest.model_copy(
        update={
            "text": merged_text,
            "attachments": merged_attachments,
        }
    )


def _reply_quote_for_prompt(
    msg: IncomingMessage,
    source_messages: list[IncomingMessage] | None = None,
) -> str:
    """Return a clean human-readable prompt snippet for interleaved reply quote headers."""
    if source_messages and len(source_messages) >= 2:
        first_clean = ""
        for item in source_messages:
            candidate = " ".join((item.text or "").split())
            if candidate:
                first_clean = candidate
                break
        if not first_clean:
            first_clean = "(附件/媒体消息)"
        if len(first_clean) > 28:
            first_clean = first_clean[:27].rstrip() + "…"
        return f"{first_clean} 等 {len(source_messages)} 条消息"
    return " ".join((msg.text or "").split()) or "(附件/媒体消息)"


@dataclass(slots=True)
class _PromptSlimState:
    """Tracks full-prompt freshness for a session's active `agy` conversation."""

    conversation_id: str
    fingerprint: str
    turns_since_full: int = 0
    last_full_prompt_at: float = 0.0
    last_full_byte_offset: int | None = None


@dataclass(slots=True)
class _PromptBuildMeta:
    """Metadata captured before a turn so prompt-slimming state updates cleanly after success."""

    used_compact: bool = False
    reason: str = "full"
    fingerprint: str = ""
    pre_full_prompt_at: float = 0.0
    pre_full_byte_offset: int | None = None
    trackable: bool = False


class BridgeOrchestrator:
    """Central runtime orchestrator between Feishu events, SQLite state, agy turns, and doc approvals."""

    def __init__(
        self,
        settings: Settings,
        client: FeishuClientProtocol,
        docs_service: DocsServiceProtocol,
        agy_runner: AgyRunnerProtocol,
        store: StateStore,
        media_manager: Any | None = None,
        prompt_builder: Any | None = None,
        conversations_service: LocalConversationsService | None = None,
        runtime_info: AgyRuntimeInfoService | None = None,
        swarm_inspector: SwarmInspectorService | None = None,
        acp_pool: AgyAcpPool | None = None,
    ) -> None:
        self.settings = settings
        self.client = client
        self.docs_service = docs_service
        self.agy_runner = agy_runner
        self.store = store
        self.media_manager = media_manager
        self.prompt_builder = prompt_builder
        self.conversations_service = (
            conversations_service
            if conversations_service is not None
            else LocalConversationsService(settings, agy_runner=agy_runner)
        )
        self.runtime_info = (
            runtime_info
            if runtime_info is not None
            else AgyRuntimeInfoService(settings)
        )
        self.swarm_inspector = (
            swarm_inspector
            if swarm_inspector is not None
            else SwarmInspectorService(settings)
        )
        self.command_handler = SlashCommandHandler(
            settings,
            store,
            conversations_service=self.conversations_service,
            runtime_info=self.runtime_info,
            swarm_inspector=self.swarm_inspector,
            client=self.client,
        )

        self._loop: asyncio.AbstractEventLoop | None = None
        self._semaphore: asyncio.Semaphore | None = None
        self._stopping = False

        self._chat_queues: dict[str, _SessionWorkQueue] = {}
        self._chat_workers: dict[str, asyncio.Task[None]] = {}
        self._active_cancels: dict[str, asyncio.Event] = {}
        self._running_chats: set[str] = set()
        self._busy_sessions: set[str] = set()
        self._steer_interrupts: set[str] = set()
        self._timeline_seq: dict[str, int] = {}
        self._deferred_notify_sessions: dict[str, _DeferredNotify] = {}
        self._chat_types: dict[str, str] = {}
        self._last_group_chat_id: str = ""
        self._bg_tasks: set[asyncio.Task[Any]] = set()
        self._acp_pool: AgyAcpPool = (
            acp_pool if acp_pool is not None else AgyAcpPool(settings)
        )
        self._active_swarm_sessions: dict[str, _ActiveSwarmSession] = {}
        self._swarm_handoff_turns: set[str] = set()
        self._live_swarm_flushers: dict[str, Callable[[], Awaitable[None]]] = {}
        self._swarm_board_watchers: dict[str, asyncio.Task[None]] = {}
        self._swarm_board_poll_interval_seconds: float = _SWARM_BOARD_POLL_INTERVAL_SECONDS
        self._swarm_board_heartbeat_seconds: float = _SWARM_BOARD_HEARTBEAT_SECONDS
        self._swarm_board_watch_ttl_seconds: float = _SWARM_BOARD_WATCH_TTL_SECONDS
        self._max_active_swarm_board_watchers: int = _MAX_ACTIVE_SWARM_BOARD_WATCHERS
        self._pending_goal_ids: set[str] = set()
        self._goal_card_cache: dict[str, dict[str, Any]] = {}
        self._goal_scheduler_task: asyncio.Task[None] | None = None
        self._goal_poll_interval_seconds: float = 5.0
        self._bot_open_id: str = ""
        self._bot_name: str = ""
        self._bot_info_loaded: bool = False
        self._bot_info_lock = asyncio.Lock()
        self._user_name_miss_ts: dict[str, float] = {}
        self._running_turn_owners: dict[str, str] = {}
        self._prompt_slim_states: dict[str, _PromptSlimState] = {}
        self._dispatched_group_msg_ids: deque[str] = deque(maxlen=1000)
        self._dispatched_group_msg_set: set[str] = set()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    async def start(self) -> None:
        """Bind orchestrator to the current asyncio event loop and start persistent goal scheduler."""
        self._loop = asyncio.get_running_loop()
        self._stopping = False
        self._semaphore = asyncio.Semaphore(self.settings.app.max_concurrency)
        if self._goal_scheduler_task is None or self._goal_scheduler_task.done():
            self._goal_scheduler_task = asyncio.create_task(
                self._goal_scheduler_loop(),
                name="goal-scheduler",
            )

    async def stop(self) -> None:
        """Gracefully cancel in-flight turns, goal scheduler, and shut down all per-chat workers."""
        self._stopping = True

        if self._goal_scheduler_task is not None and not self._goal_scheduler_task.done():
            self._goal_scheduler_task.cancel()
            await asyncio.gather(self._goal_scheduler_task, return_exceptions=True)
        self._goal_scheduler_task = None

        # Signal any active agy subprocess turns to terminate promptly
        for cancel_evt in list(self._active_cancels.values()):
            cancel_evt.set()

        # Cancel all live ACP Swarm sessions and their watchers
        active_swarms = list(self._active_swarm_sessions.values())
        self._active_swarm_sessions.clear()
        for active in active_swarms:
            active.cancel_requested = True
            active.done_event.set()
            if active.current_handle is not None:
                active.current_handle.future.add_done_callback(
                    lambda f: f.exception() if not f.cancelled() else None
                )
            if active.current_watcher_task is not None and not active.current_watcher_task.done():
                active.current_watcher_task.cancel()
            for tok in list(active.turn_tokens):
                with contextlib.suppress(Exception):
                    self.store.delete_active_turn(tok)
            active.turn_tokens.clear()

        # Signal shutdown to all chat workers
        for queue in list(self._chat_queues.values()):
            queue.close()

        # Cancel all standalone Swarm board auto-refresh watchers
        watcher_tasks = list(self._swarm_board_watchers.values())
        self._swarm_board_watchers.clear()
        for wtask in watcher_tasks:
            if not wtask.done():
                wtask.cancel()

        tasks_to_wait: list[asyncio.Task[Any]] = [
            *list(self._chat_workers.values()),
            *list(self._bg_tasks),
            *watcher_tasks,
        ]
        if tasks_to_wait:
            done, pending = await asyncio.wait(tasks_to_wait, timeout=5.0)
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
            for task in done:
                if not task.cancelled():
                    exc = task.exception()
                    if exc is not None:
                        logger.debug("Task exited during stop with error: %s", exc)

        with contextlib.suppress(Exception):
            await self._acp_pool.stop_all()

        self._chat_workers.clear()
        self._chat_queues.clear()
        self._active_cancels.clear()
        self._active_swarm_sessions.clear()
        self._running_chats.clear()
        self._busy_sessions.clear()
        self._steer_interrupts.clear()
        self._live_swarm_flushers.clear()
        self._swarm_board_watchers.clear()
        self._timeline_seq.clear()
        self._deferred_notify_sessions.clear()
        self._chat_types.clear()
        self._bg_tasks.clear()
        self._pending_goal_ids.clear()
        self._running_turn_owners.clear()
        self._prompt_slim_states.clear()
        self._dispatched_group_msg_ids.clear()
        self._dispatched_group_msg_set.clear()

    def _ensure_loop_initialized(self) -> asyncio.AbstractEventLoop:
        loop = asyncio.get_running_loop()
        if self._loop is None:
            self._loop = loop
        if self._semaphore is None:
            self._semaphore = asyncio.Semaphore(self.settings.app.max_concurrency)
        return loop

    # ------------------------------------------------------------------
    # Thread-safe Sync Entrypoints (called from lark.ws.Client thread)
    # ------------------------------------------------------------------
    def submit_message_threadsafe(self, msg: IncomingMessage) -> None:
        """Schedule an incoming Feishu message onto the orchestrator loop and return immediately."""
        loop = self._loop
        if loop is None or loop.is_closed():
            logger.error(
                "Cannot submit message %s: orchestrator event loop is not running",
                msg.message_id,
            )
            return
        loop.call_soon_threadsafe(self._spawn_message_task, msg)

    def _spawn_message_task(self, msg: IncomingMessage) -> None:
        if self._stopping:
            return
        task = asyncio.create_task(self.handle_message(msg), name=f"msg-{msg.message_id}")
        self._bg_tasks.add(task)
        task.add_done_callback(self._on_bg_task_done)

    def _on_bg_task_done(self, task: asyncio.Task[Any]) -> None:
        self._bg_tasks.discard(task)
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            logger.exception("Unhandled exception in background message task", exc_info=exc)

    # ------------------------------------------------------------------
    # Bot Identity, Group Policy, Sender Display Name & Member RBAC
    # ------------------------------------------------------------------
    async def _ensure_bot_info(self) -> tuple[str, str]:
        """Lazily fetch and cache `(bot_open_id, bot_name)` via `client.get_bot_info()`."""
        if self._bot_info_loaded:
            return self._bot_open_id, self._bot_name
        async with self._bot_info_lock:
            if self._bot_info_loaded:
                return self._bot_open_id, self._bot_name
            get_bot_fn = getattr(self.client, "get_bot_info", None)
            if callable(get_bot_fn):
                try:
                    info = await asyncio.to_thread(get_bot_fn)
                    if isinstance(info, dict):
                        self._bot_open_id = str(info.get("open_id") or "").strip()
                        self._bot_name = str(info.get("app_name") or "").strip()
                except Exception as exc:
                    logger.warning("Failed to fetch bot info (continuing): %s", exc)
            self._bot_info_loaded = True
            return self._bot_open_id, self._bot_name

    def _resolve_group_policy(
        self,
        chat_id: str,
    ) -> tuple[GroupPolicyConfig | None, dict[str, Any]]:
        clean_id = (chat_id or "").strip()
        if not clean_id:
            return None, {}
        rt_override = self.store.get_group_policy_override(clean_id)
        policy = self.settings.get_group_policy(clean_id, runtime_override=rt_override)
        return policy, rt_override

    def _resolve_member_permissions(
        self,
        open_id: str,
        *,
        chat_id: str = "",
        chat_type: str = "p2p",
    ) -> EffectivePermissions | None:
        base_chat_id = (chat_id or "").split("::thread::", 1)[0].strip()
        rt_override = (
            self.store.get_group_policy_override(base_chat_id)
            if chat_type == "group" and base_chat_id
            else None
        )
        return self.settings.resolve_member_permissions(
            open_id,
            chat_id=base_chat_id,
            chat_type=chat_type,
            runtime_group_override=rt_override,
        )

    def _resolve_msg_execution_permissions(
        self,
        msg: IncomingMessage,
        permissions: EffectivePermissions | None = None,
    ) -> EffectivePermissions | None:
        """Resolve effective RBAC permissions for executing a turn/swarm/steer (fail-closed)."""
        if permissions is not None:
            return permissions
        if (
            msg.event_id.startswith(("local_", "mcp_swarm_"))
            and not (msg.sender_open_id or "").strip()
            and not self.settings.feishu.allowed_open_ids
        ):
            return build_effective_permissions("admin")
        return self._resolve_member_permissions(
            msg.sender_open_id,
            chat_id=msg.chat_id,
            chat_type=msg.chat_type,
        )

    def _resolve_group_session_scope(
        self, chat_id: str
    ) -> Literal["chat", "thread", "hybrid"]:
        policy, _ = self._resolve_group_policy(chat_id)
        if policy is not None and policy.session_scope in ("chat", "thread", "hybrid"):
            return policy.session_scope
        return self.settings.feishu.group_session_scope

    def _resolve_turn_workspace_and_file_access(
        self,
        *,
        chat_id: str,
        chat_type: str,
        session_workspace_name: str,
        permissions: EffectivePermissions | None,
    ) -> tuple[str, Path, EffectiveFileAccess]:
        """Resolve effective `(workspace_name, workspace_path, EffectiveFileAccess)` for any turn."""
        base_chat_id = (chat_id or "").split("::thread::", 1)[0].strip()
        effective_ws_name = session_workspace_name
        rt_override: dict[str, Any] | None = None
        if chat_type == "group" and base_chat_id:
            policy, rt_override = self._resolve_group_policy(base_chat_id)
            if (
                policy is not None
                and policy.workspace
                and policy.workspace in self.settings.workspaces.items
                and (
                    policy.file_scope in ("none", "workspace_ro", "workspace_rw")
                    or not effective_ws_name
                    or (isinstance(rt_override, dict) and bool(rt_override.get("workspace")))
                )
            ):
                effective_ws_name = policy.workspace

        workspace_path = self.settings.resolve_workspace_path(effective_ws_name)
        file_access = self.settings.resolve_group_effective_file_access(
            chat_id=base_chat_id,
            chat_type=chat_type,
            permissions=permissions,
            workspace_path=workspace_path,
            runtime_group_override=rt_override,
        )
        if (
            (file_access.enforced_by_group or file_access.restrict_to_allowed_dirs)
            and file_access.primary_workspace
        ):
            workspace_path = Path(file_access.primary_workspace).expanduser().resolve()
        return effective_ws_name, workspace_path, file_access

    def _can_use_unrestricted_acp_swarm(
        self,
        *,
        chat_id: str,
        chat_type: str,
        session_workspace_name: str,
        permissions: EffectivePermissions | None,
    ) -> bool:
        """Return True ONLY when ACP Swarm is enabled, requester is admin, and no file scope restricts the turn."""
        if not self.settings.agy.swarm_use_acp:
            return False
        if permissions is None or not permissions.is_admin:
            return False
        try:
            _, _, file_access = self._resolve_turn_workspace_and_file_access(
                chat_id=chat_id,
                chat_type=chat_type,
                session_workspace_name=session_workspace_name,
                permissions=permissions,
            )
        except AuthorizationError:
            return False
        return not (file_access.enforced_by_group or file_access.restrict_to_allowed_dirs)

    def _can_use_acp_for_turn(
        self,
        *,
        session_key: str,
        permissions: EffectivePermissions | None,
        file_access: EffectiveFileAccess,
        allow_slash_commands: bool = False,
        is_swarm_launch: bool = False,
        conversation_id: str | None = None,
    ) -> bool:
        """Return True ONLY when this turn is eligible for the persistent unrestricted `agy acp` pool."""
        agy_cfg = self.settings.agy
        if not agy_cfg.use_acp_for_turns:
            return False
        if allow_slash_commands or is_swarm_launch:
            return False
        # `agy acp` has no `--settings` or `--effort` CLI flags: require unrestricted local host config
        # and empty effort so CLI permission/effort semantics never diverge from `AgyRunner`.
        if (
            agy_cfg.sandbox
            or not agy_cfg.allow_all_local_files
            or not agy_cfg.dangerously_skip_permissions
        ):
            return False
        if (agy_cfg.effort or "").strip():
            return False
        if file_access.enforced_by_group or file_access.restrict_to_allowed_dirs:
            return False
        is_unrestricted_admin = (
            permissions is not None
            and permissions.is_admin
            and permissions.can_use_local_files
            and permissions.can_run_commands
            and permissions.can_access_feishu_docs
            and permissions.can_write_feishu_docs
            and permissions.can_use_local_conversations
            and permissions.can_manage_goals
            and permissions.can_use_swarm
        )
        if not is_unrestricted_admin:
            return False
        if session_key in self._active_swarm_sessions:
            return False
        if conversation_id:
            for active_sw in self._active_swarm_sessions.values():
                if active_sw.conversation_id == conversation_id:
                    return False
        return True

    def _resolve_acp_turn_model(
        self,
        *,
        explicit_model: str | None,
        account_name: str,
    ) -> str | None:
        """Resolve the exact target model name/ID for an ACP turn.

        Explicitly reading the CLI default from `settings.json` when no override is set prevents
        `agy acp` from silently downgrading e.g. `Gemini 4 Neon (XHigh)` -> `gemini-4-neon-high`
        and prevents prior `session/set_model` mutations from leaking across turns.
        """
        chosen = (explicit_model or "").strip() or (self.settings.agy.model or "").strip()
        if chosen:
            return chosen
        cli_default = self.runtime_info.read_cli_default_model(account_name=account_name)
        return (cli_default or "").strip() or None

    async def _invalidate_warm_acp_session(
        self,
        binary: str | None,
        conversation_id: str | None,
    ) -> None:
        """Best-effort close of a warm idle ACP session without stopping the persistent process."""
        clean_cid = (conversation_id or "").strip()
        if not clean_cid:
            return
        close_fn = getattr(self._acp_pool, "close_session_keep_alive", None)
        if callable(close_fn):
            with contextlib.suppress(Exception):
                await close_fn(binary, clean_cid)

    async def _sync_acp_and_prompt_state_after_command(
        self,
        session_key: str,
        prev_session: ChatSession,
        command_text: str,
    ) -> None:
        """Invalidate stale warm ACP / prompt-slim caches after `/new`, `/conv attach`, or `/resume`."""
        post_session = self.store.get_session(session_key)
        prev_cid = (prev_session.agy_conversation_id or "").strip() or None
        post_cid = (
            (post_session.agy_conversation_id or "").strip() or None
            if post_session is not None
            else None
        )
        tokens = (command_text or "").strip().split()
        cmd_head = tokens[0].lower() if tokens else ""
        sub_cmd = tokens[1].lower() if len(tokens) > 1 else ""
        is_attach_or_reset = cmd_head in ("/resume", "/new", "/reset") or (
            cmd_head in ("/conv", "/convs") and sub_cmd in ("attach", "resume")
        )
        if post_cid == prev_cid and not is_attach_or_reset:
            return
        self._prompt_slim_states.pop(session_key, None)
        effective_acct = self._resolve_session_account(post_session or prev_session)
        for cid in {c for c in (prev_cid, post_cid) if c}:
            await self._invalidate_warm_acp_session(effective_acct.binary, cid)

    async def _build_slimmed_turn_prompt(
        self,
        *,
        session_key: str,
        target_conversation_id: str | None,
        persist_conversation_id: bool,
        account_name: str,
        user_text: str,
        chat_id: str,
        requester_open_id: str,
        workspace_name: str,
        workspace_path: Path,
        doc_alias: str,
        doc_target: str | None,
        turn_token: str,
        attachments: list[AttachmentRef],
        configured_docs: list[dict[str, str]],
        is_group: bool,
        agy_account: str | None,
        group_context: str = "",
        speaker_name: str = "",
        permissions: EffectivePermissions | None = None,
        file_access: EffectiveFileAccess | None = None,
        is_p2p_admin: bool = False,
    ) -> tuple[str, _PromptBuildMeta]:
        """Build a full or compact continuation turn prompt with context & compaction tracking."""
        if self.prompt_builder is None:
            prompt = _build_default_prompt(
                user_text=user_text,
                workspace_name=workspace_name,
                workspace_path=workspace_path,
                doc_alias=doc_alias,
                doc_target=doc_target,
                turn_token=turn_token,
                attachments=attachments,
                configured_docs=configured_docs,
                is_group=is_group,
                agy_account=agy_account,
                group_context=group_context,
                speaker_name=speaker_name,
                permissions=permissions,
                file_access=file_access,
                is_p2p_admin=is_p2p_admin,
            )
            return prompt, _PromptBuildMeta(trackable=False)

        pb_kwargs: dict[str, Any] = {
            "user_text": user_text,
            "chat_id": chat_id,
            "requester_open_id": requester_open_id,
            "workspace_name": workspace_name,
            "workspace_path": workspace_path,
            "doc_alias": doc_alias,
            "doc_target": doc_target,
            "turn_token": turn_token,
            "attachments": attachments,
            "configured_docs": configured_docs,
            "is_group": is_group,
            "agy_account": agy_account,
        }
        try:
            pb_params = inspect.signature(self.prompt_builder.build_turn_prompt).parameters
            accepts_var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in pb_params.values()
            )
        except (TypeError, ValueError):
            pb_params = {}
            accepts_var_kw = False
        if accepts_var_kw or "group_context" in pb_params:
            pb_kwargs["group_context"] = group_context
        if accepts_var_kw or "speaker_name" in pb_params:
            pb_kwargs["speaker_name"] = speaker_name
        if accepts_var_kw or "permissions" in pb_params:
            pb_kwargs["permissions"] = permissions
        if accepts_var_kw or "file_access" in pb_params:
            pb_kwargs["file_access"] = file_access
        if accepts_var_kw or "is_p2p_admin" in pb_params:
            pb_kwargs["is_p2p_admin"] = is_p2p_admin

        pb_supports_compact = accepts_var_kw or "compact" in pb_params
        prompt_fp = compute_prompt_context_fingerprint(
            chat_id=chat_id,
            is_group=is_group,
            workspace_name=workspace_name,
            workspace_path=workspace_path,
            doc_alias=doc_alias,
            doc_target=doc_target,
            agy_account=agy_account,
            configured_docs=configured_docs,
            permissions=permissions,
            file_access=file_access,
            is_p2p_admin=is_p2p_admin,
            settings=self.settings,
        )
        prior_state = (
            self._prompt_slim_states.get(session_key) if persist_conversation_id else None
        )
        candidate_roots = self._candidate_agy_app_data_roots(account_name)
        use_compact, reason = await asyncio.to_thread(
            should_use_compact_prompt,
            enabled=bool(self.settings.agy.compact_continuation_prompt and pb_supports_compact),
            conversation_id=target_conversation_id,
            current_fingerprint=prompt_fp,
            last_full_fingerprint=prior_state.fingerprint if prior_state is not None else None,
            last_full_conversation_id=(
                prior_state.conversation_id if prior_state is not None else None
            ),
            turns_since_full=prior_state.turns_since_full if prior_state is not None else 0,
            full_refresh_interval=self.settings.agy.full_prompt_refresh_turns,
            app_data_dirs=candidate_roots,
            last_full_prompt_at=(
                prior_state.last_full_prompt_at if prior_state is not None else None
            ),
            last_full_byte_offset=(
                prior_state.last_full_byte_offset if prior_state is not None else None
            ),
        )

        pre_full_prompt_at = 0.0
        pre_full_byte_offset: int | None = None
        if not use_compact and persist_conversation_id and pb_supports_compact:
            pre_full_prompt_at = time.time()
            if target_conversation_id and candidate_roots:
                pre_full_byte_offset = await asyncio.to_thread(
                    get_transcript_file_size,
                    target_conversation_id,
                    candidate_roots,
                )

        if pb_supports_compact:
            pb_kwargs["compact"] = use_compact
        prompt = self.prompt_builder.build_turn_prompt(**pb_kwargs)
        return prompt, _PromptBuildMeta(
            used_compact=use_compact,
            reason=reason,
            fingerprint=prompt_fp,
            pre_full_prompt_at=pre_full_prompt_at,
            pre_full_byte_offset=pre_full_byte_offset,
            trackable=bool(persist_conversation_id and pb_supports_compact),
        )

    def _record_prompt_slim_success(
        self,
        *,
        session_key: str,
        conversation_id: str | None,
        meta: _PromptBuildMeta,
    ) -> None:
        """Record full/compact prompt state after a turn succeeds with a valid `conversation_id`."""
        clean_cid = (conversation_id or "").strip()
        if not meta.trackable or not clean_cid:
            return
        if not meta.used_compact:
            self._prompt_slim_states[session_key] = _PromptSlimState(
                conversation_id=clean_cid,
                fingerprint=meta.fingerprint,
                turns_since_full=0,
                last_full_prompt_at=meta.pre_full_prompt_at,
                last_full_byte_offset=meta.pre_full_byte_offset,
            )
            return
        existing = self._prompt_slim_states.get(session_key)
        if existing is not None and existing.conversation_id == clean_cid:
            existing.turns_since_full += 1

    async def _execute_turn_with_acp_fallback(
        self,
        *,
        session_key: str,
        prompt: str,
        workspace_path: Path,
        conversation_id: str | None,
        effective_model: str | None,
        effective_account: EffectiveAccountInfo,
        permissions: EffectivePermissions | None,
        file_access: EffectiveFileAccess,
        on_event: StreamEventCallback,
        cancel_event: asyncio.Event,
        allow_slash_commands: bool = False,
        is_swarm_launch: bool = False,
        allow_acp: bool = True,
    ) -> tuple[AgyTurnResult, bool]:
        """Run a turn via persistent `AgyAcpPool` when eligible, falling back cleanly to `AgyRunner`."""
        use_acp = allow_acp and self._can_use_acp_for_turn(
            session_key=session_key,
            permissions=permissions,
            file_access=file_access,
            allow_slash_commands=allow_slash_commands,
            is_swarm_launch=is_swarm_launch,
            conversation_id=conversation_id,
        )

        if use_acp:
            acp_emitted_activity = False

            async def _acp_event_wrapper(event: AgyStreamEvent) -> None:
                nonlocal acp_emitted_activity
                if event.event_type in ("text_delta", "tool_call", "tool_result"):
                    acp_emitted_activity = True
                maybe = on_event(event)
                if inspect.isawaitable(maybe):
                    await maybe

            acp_model = self._resolve_acp_turn_model(
                explicit_model=effective_model,
                account_name=effective_account.name,
            )
            acp_mode = (self.settings.agy.mode or "").strip() or None
            try:
                client = await self._acp_pool.get_client(effective_account.binary)
                result = await client.run_turn(
                    prompt=prompt,
                    workspace_path=workspace_path,
                    conversation_id=conversation_id,
                    mode=acp_mode,
                    model=acp_model,
                    on_event=_acp_event_wrapper,
                    cancel_event=cancel_event,
                    timeout_seconds=self.settings.agy.timeout_seconds,
                    strict_model=True,
                )
                return result, True
            except (AgyCancelledError, AgyTimeoutError):
                raise
            except Exception as exc:
                if acp_emitted_activity or cancel_event.is_set() or self._stopping:
                    if isinstance(exc, AgyExecutionError):
                        raise
                    raise AgyExecutionError(f"ACP turn failed: {exc}") from exc
                logger.warning(
                    "ACP turn failed before emitting output in %s (%s); falling back to AgyRunner.",
                    session_key,
                    exc,
                )
                await self._invalidate_warm_acp_session(effective_account.binary, conversation_id)

        # Standard scoped `AgyRunner` (`agy -p`) execution path.
        # Evict any warm ACP cache for this conversation so ACP never serves stale in-memory state
        # after an out-of-band `agy -p` turn writes new turns to disk.
        await self._invalidate_warm_acp_session(effective_account.binary, conversation_id)

        turn_kwargs: dict[str, Any] = {
            "prompt": prompt,
            "workspace_path": workspace_path,
            "conversation_id": conversation_id,
            "model": effective_model,
            "on_event": on_event,
            "cancel_event": cancel_event,
        }
        if self._runner_accepts_binary():
            turn_kwargs["binary"] = effective_account.binary
        if allow_slash_commands and self._runner_accepts_param("allow_slash_commands"):
            turn_kwargs["allow_slash_commands"] = True
        if self._runner_accepts_param("permissions"):
            turn_kwargs["permissions"] = permissions
        if self._runner_accepts_param("file_access"):
            turn_kwargs["file_access"] = file_access
        result = await self.agy_runner.run_turn(**turn_kwargs)
        if result.conversation_id and result.conversation_id != conversation_id:
            await self._invalidate_warm_acp_session(effective_account.binary, result.conversation_id)
        return result, False

    def _cache_mention_names(self, mentions: list[dict[str, Any]]) -> None:
        """Passively cache human teammates' display names from incoming message mentions."""
        if not mentions:
            return
        for mention in mentions:
            name = str(mention.get("name") or "").strip()
            oid = str(mention.get("open_id") or "").strip()
            if not oid and isinstance(mention.get("id"), dict):
                oid = str(mention["id"].get("open_id") or "").strip()
            if not oid or not name:
                continue
            if self._bot_open_id and oid == self._bot_open_id:
                continue
            if self._bot_name and name.lower() == self._bot_name.lower() and not self._bot_open_id:
                continue
            with contextlib.suppress(Exception):
                self.store.set_cached_user_name(oid, name)

    async def _resolve_sender_display_name(
        self,
        open_id: str,
        *,
        chat_id: str = "",
        chat_type: str = "group",
        runtime_group_override: dict[str, Any] | None = None,
    ) -> str:
        clean_oid = (open_id or "").strip()
        if not clean_oid:
            return ""
        base_chat_id = (chat_id or "").split("::thread::", 1)[0].strip()
        rt = (
            runtime_group_override
            if runtime_group_override is not None
            else (self.store.get_group_policy_override(base_chat_id) if chat_type == "group" and base_chat_id else None)
        )
        perms = self.settings.resolve_member_permissions(
            clean_oid,
            chat_id=base_chat_id,
            chat_type=chat_type,
            runtime_group_override=rt,
        )
        if perms is not None and perms.display_name.strip():
            return perms.display_name.strip()

        policy = (
            self.settings.get_group_policy(base_chat_id, runtime_override=rt)
            if chat_type == "group" and base_chat_id
            else None
        )
        if policy is not None:
            mcfg = policy.members.get(clean_oid)
            if mcfg is not None and mcfg.display_name.strip():
                return mcfg.display_name.strip()

        global_m = self.settings.feishu.members.get(clean_oid)
        if global_m is not None and global_m.display_name.strip():
            return global_m.display_name.strip()

        cached = self.store.get_cached_user_name(clean_oid)
        if cached:
            return cached

        now_mono = time.monotonic()
        last_miss = self._user_name_miss_ts.get(clean_oid)
        if last_miss is not None and (now_mono - last_miss) < 600.0:
            return ""

        get_name_fn = getattr(self.client, "get_user_display_name", None)
        if callable(get_name_fn):
            try:
                fetched = await asyncio.to_thread(get_name_fn, clean_oid)
                cleaned_fetched = str(fetched or "").strip()
                if cleaned_fetched:
                    self.store.set_cached_user_name(clean_oid, cleaned_fetched)
                    return cleaned_fetched
            except Exception as exc:
                logger.debug("get_user_display_name failed for %s: %s", clean_oid, exc)
        self._user_name_miss_ts[clean_oid] = now_mono
        return ""

    @staticmethod
    def _format_stored_group_content(msg: IncomingMessage) -> str:
        """Normalize group message text (with @mentions rendered as names) + attachment summary."""
        rendered = render_mentions_as_names(msg.text, msg.mentions) if msg.mentions else msg.text.strip()
        extra_bits: list[str] = []
        if msg.attachments:
            for att in msg.attachments:
                extra_bits.append(f"[{att.kind}: {att.file_name}]")
        elif msg.msg_type and msg.msg_type not in ("text", "post"):
            fname = str(msg.raw_content.get("file_name") or "").strip()
            if msg.msg_type == "image":
                extra_bits.append("[图片]")
            elif msg.msg_type == "file":
                extra_bits.append(f"[文件: {fname}]" if fname else "[文件]")
            elif msg.msg_type == "audio":
                extra_bits.append("[语音]")
            elif msg.msg_type == "media":
                extra_bits.append(f"[视频/媒体: {fname}]" if fname else "[视频/媒体]")
            else:
                extra_bits.append(f"[{msg.msg_type}]")
        if rendered and extra_bits:
            return f"{rendered} {' '.join(extra_bits)}".strip()
        if rendered:
            return rendered
        return " ".join(extra_bits).strip()

    def _resolve_card_target_chat(
        self,
        event: CardActionEvent,
        action_raw: str,
    ) -> tuple[str, Literal["p2p", "group"]]:
        """Determine `(base_chat_id, chat_type)` for a card action callback."""
        av = event.action_value
        session_key = str(av.get("session_key") or "").strip()
        target_group_raw = str(av.get("target_chat_id") or "").strip()
        raw_chat = (
            target_group_raw
            or str(av.get("chat_id") or "").strip()
            or str(av.get("feishu_chat_id") or "").strip()
            or (session_key.split("::thread::", 1)[0].strip() if session_key else "")
            or (event.chat_id or "").strip()
        )
        if not raw_chat and action_raw in ("goal_now", "goal_pause", "goal_resume", "goal_stop"):
            goal_id = str(av.get("goal_id") or "").strip()
            if goal_id:
                g = self.store.get_goal_task(goal_id)
                if g is not None:
                    raw_chat = g.feishu_chat_id
                    session_key = g.session_key
        if not raw_chat and action_raw in ("approve", "cancel"):
            aid = str(av.get("approval_id") or "").strip()
            if aid:
                apr = self.store.get_pending_approval(aid)
                if apr is not None:
                    raw_chat = apr.chat_id.split("::thread::", 1)[0]
                    session_key = apr.chat_id
        if not raw_chat and action_raw in ("approve_batch", "cancel_batch"):
            raw_ids = av.get("approval_ids")
            if isinstance(raw_ids, list) and raw_ids:
                apr = self.store.get_pending_approval(str(raw_ids[0]).strip())
                if apr is not None:
                    raw_chat = apr.chat_id.split("::thread::", 1)[0]
                    session_key = apr.chat_id

        if action_raw == "group_list":
            p2p_chat = (
                str(av.get("feishu_chat_id") or "").strip()
                or (session_key.split("::thread::", 1)[0].strip() if session_key else "")
                or (event.chat_id or "").strip()
            )
            return p2p_chat, ("p2p" if av.get("from_p2p") else "group")

        if (
            action_raw
            in (
                "group_open",
                "group_toggle",
                "group_session_scope",
                "group_default_role",
                "group_file_scope",
                "group_workspace",
                "role_list",
                "role_open_member",
                "role_set_preset",
                "role_toggle_cap",
            )
            or "::thread::" in session_key
            or bool(av.get("reply_in_thread"))
        ):
            return raw_chat, "group"

        if av.get("from_p2p"):
            return raw_chat, "p2p"

        if raw_chat:
            cached_type = self._chat_types.get(raw_chat) or self.store.get_runtime_setting(f"chat_type:{raw_chat}")
            if cached_type == "group":
                return raw_chat, "group"
            if raw_chat in self.settings.feishu.groups or self.store.get_group_policy_override(raw_chat):
                return raw_chat, "group"
        return raw_chat, "p2p"

    def _handle_group_rbac_card_action(
        self,
        event: CardActionEvent,
        action_raw: str,
        operator_perms: EffectivePermissions | None,
    ) -> dict[str, Any]:
        """Handle interactive `/group` and `/role` Card 2.0 callbacks in both groups & P2P (strictly admin-only)."""
        clean_operator = (event.operator_open_id or "").strip()
        if not clean_operator:
            self.store.append_audit_log(
                actor_open_id="unknown",
                chat_id=event.chat_id or "",
                action=f"card_{action_raw}",
                target="*",
                status="denied",
                detail={"reason": "empty_operator_open_id"},
            )
            return {"toast": {"type": "error", "content": "仅管理员可管理群与成员权限。"}}

        av = event.action_value
        menu_ctx = self._extract_menu_ctx(event)
        menu_ctx.setdefault("requester_open_id", clean_operator)

        if action_raw == "group_list":
            is_global_adm = self.settings.is_global_admin(clean_operator)
            can_list = bool(
                is_global_adm
                or (operator_perms is not None and operator_perms.can_admin_commands)
                or self.command_handler.list_managed_groups_sync(actor_open_id=clean_operator)
            )
            if not can_list:
                self.store.append_audit_log(
                    actor_open_id=clean_operator,
                    chat_id=event.chat_id or "",
                    action="card_group_list",
                    target="*",
                    status="denied",
                    detail={"reason": "not_admin"},
                )
                return {"toast": {"type": "error", "content": "仅管理员可管理群与成员权限。"}}
            card = self.command_handler.build_managed_groups_card_sync(
                actor_open_id=clean_operator,
                menu_ctx=menu_ctx,
            )
            return {
                "toast": {"type": "info", "content": "已返回跨群管理列表"},
                "card": {"type": "raw", "data": self._wrap_with_menu_back(card, event)},
            }

        target_chat_id = (
            str(av.get("target_chat_id") or "").strip()
            or str(av.get("chat_id") or "").strip()
            or str(av.get("feishu_chat_id") or "").strip()
            or str(av.get("session_key") or "").split("::thread::", 1)[0].strip()
            or (event.chat_id or "").strip()
        )
        if not target_chat_id:
            return {"toast": {"type": "warning", "content": "无效的群组参数。"}}

        # Re-verify admin privilege explicitly against target group (strictly fail-closed)
        group_perms = self._resolve_member_permissions(
            event.operator_open_id,
            chat_id=target_chat_id,
            chat_type="group",
        )
        if group_perms is None or not group_perms.can_admin_commands:
            self.store.append_audit_log(
                actor_open_id=event.operator_open_id or "unknown",
                chat_id=target_chat_id,
                action=f"card_{action_raw}",
                target=target_chat_id,
                status="denied",
                detail={"reason": "not_admin"},
            )
            return {"toast": {"type": "error", "content": "仅管理员可修改群与成员权限。"}}

        menu_ctx.setdefault("feishu_chat_id", target_chat_id)

        if action_raw == "group_open":
            card = self.command_handler.build_group_policy_card_sync(
                target_chat_id,
                menu_ctx=menu_ctx,
            )
            return {
                "toast": {"type": "info", "content": "已打开群组策略配置"},
                "card": {"type": "raw", "data": self._wrap_with_menu_back(card, event)},
            }

        if action_raw == "group_file_scope":
            scope_val = str(av.get("file_scope") or "").strip()
            ok, note = self.command_handler.apply_group_file_scope(
                target_chat_id,
                scope_val,
                actor_open_id=event.operator_open_id,
            )
            if not ok:
                return {"toast": {"type": "error", "content": note}}
            card = self.command_handler.build_group_policy_card_sync(
                target_chat_id,
                status_note=f"✅ {note}",
                menu_ctx=menu_ctx,
            )
            return {
                "toast": {"type": "success", "content": note},
                "card": {"type": "raw", "data": self._wrap_with_menu_back(card, event)},
            }

        if action_raw == "group_workspace":
            ws_val = str(av.get("workspace") or "").strip()
            ok, note = self.command_handler.apply_group_workspace(
                target_chat_id,
                ws_val,
                actor_open_id=event.operator_open_id,
            )
            if not ok:
                return {"toast": {"type": "error", "content": note}}
            card = self.command_handler.build_group_policy_card_sync(
                target_chat_id,
                status_note=f"✅ {note}",
                menu_ctx=menu_ctx,
            )
            return {
                "toast": {"type": "success", "content": note},
                "card": {"type": "raw", "data": self._wrap_with_menu_back(card, event)},
            }

        if action_raw == "group_session_scope":
            scope_val = str(av.get("scope") or "").strip()
            ok, note = self.command_handler.apply_group_session_scope(
                target_chat_id,
                scope_val,
                actor_open_id=event.operator_open_id,
            )
            if not ok:
                return {"toast": {"type": "error", "content": note}}
            card = self.command_handler.build_group_policy_card_sync(
                target_chat_id,
                status_note=f"✅ {note}",
                menu_ctx=menu_ctx,
            )
            return {
                "toast": {"type": "success", "content": note},
                "card": {"type": "raw", "data": self._wrap_with_menu_back(card, event)},
            }

        if action_raw == "group_toggle":
            field_name = str(av.get("field") or "").strip()
            ok, note = self.command_handler.apply_group_toggle(
                target_chat_id,
                field_name,
                actor_open_id=event.operator_open_id,
            )
            if not ok:
                return {"toast": {"type": "error", "content": note}}
            card = self.command_handler.build_group_policy_card_sync(
                target_chat_id,
                status_note=f"✅ {note}",
                menu_ctx=menu_ctx,
            )
            return {
                "toast": {"type": "success", "content": note},
                "card": {"type": "raw", "data": self._wrap_with_menu_back(card, event)},
            }

        if action_raw == "group_default_role":
            role_val = str(av.get("role") or "").strip()
            ok, note = self.command_handler.apply_group_default_role(
                target_chat_id,
                role_val,
                actor_open_id=event.operator_open_id,
            )
            if not ok:
                return {"toast": {"type": "error", "content": note}}
            card = self.command_handler.build_group_policy_card_sync(
                target_chat_id,
                status_note=f"✅ {note}",
                menu_ctx=menu_ctx,
            )
            return {
                "toast": {"type": "success", "content": note},
                "card": {"type": "raw", "data": self._wrap_with_menu_back(card, event)},
            }

        if action_raw == "role_list":
            card = self.command_handler.build_group_members_card_sync(
                target_chat_id,
                menu_ctx=menu_ctx,
            )
            return {
                "toast": {"type": "info", "content": "已加载群成员权限列表"},
                "card": {"type": "raw", "data": self._wrap_with_menu_back(card, event)},
            }

        target_oid = str(av.get("target_open_id") or "").strip()
        target_name = str(av.get("target_name") or "").strip()

        if action_raw == "role_open_member":
            if not target_oid:
                return {"toast": {"type": "warning", "content": "无效的成员参数。"}}
            card = self.command_handler.build_member_role_card_sync(
                target_chat_id,
                target_oid,
                display_name=target_name,
                menu_ctx=menu_ctx,
            )
            return {
                "toast": {"type": "info", "content": f"已打开成员 {target_name or target_oid[:8]} 权限面板"},
                "card": {"type": "raw", "data": self._wrap_with_menu_back(card, event)},
            }

        if action_raw == "role_set_preset":
            preset = str(av.get("preset") or "").strip()
            ok, note = self.command_handler.apply_member_preset(
                target_chat_id,
                target_oid,
                preset,
                actor_open_id=event.operator_open_id,
                display_name=target_name,
            )
            if not ok:
                return {"toast": {"type": "error", "content": note}}
            card = self.command_handler.build_member_role_card_sync(
                target_chat_id,
                target_oid,
                display_name=target_name,
                status_note=f"✅ {note}",
                menu_ctx=menu_ctx,
            )
            return {
                "toast": {"type": "success", "content": note},
                "card": {"type": "raw", "data": self._wrap_with_menu_back(card, event)},
            }

        if action_raw == "role_toggle_cap":
            cap = str(av.get("capability") or "").strip()
            ok, note = self.command_handler.apply_member_capability_toggle(
                target_chat_id,
                target_oid,
                cap,
                actor_open_id=event.operator_open_id,
                display_name=target_name,
            )
            if not ok:
                return {"toast": {"type": "error", "content": note}}
            card = self.command_handler.build_member_role_card_sync(
                target_chat_id,
                target_oid,
                display_name=target_name,
                status_note=f"✅ {note}",
                menu_ctx=menu_ctx,
            )
            return {
                "toast": {"type": "success", "content": note},
                "card": {"type": "raw", "data": self._wrap_with_menu_back(card, event)},
            }

        return {"toast": {"type": "warning", "content": f"未知的权限操作：{action_raw}"}}

    def handle_card_action_sync(self, event: CardActionEvent) -> dict[str, Any]:
        """Synchronously handle a Feishu card button click within the 3-second callback budget."""
        action_raw = str(event.action_value.get("action") or "").strip().lower()
        target_chat_id, target_chat_type = self._resolve_card_target_chat(event, action_raw)
        operator_perms = self._resolve_member_permissions(
            event.operator_open_id,
            chat_id=target_chat_id,
            chat_type=target_chat_type,
        )

        # Interactive `/group` and `/role` RBAC configuration panels (strictly admin-only!)
        if action_raw in (
            "group_list",
            "group_open",
            "group_toggle",
            "group_session_scope",
            "group_default_role",
            "group_file_scope",
            "group_workspace",
            "role_list",
            "role_open_member",
            "role_set_preset",
            "role_toggle_cap",
        ):
            return self._handle_group_rbac_card_action(event, action_raw, operator_perms)

        if operator_perms is None or not operator_perms.can_chat:
            logger.warning(
                "Unauthorized card action blocked: open_id=%s action=%s",
                event.operator_open_id,
                action_raw,
            )
            return {"toast": {"type": "error", "content": "您没有执行此审批操作的权限。"}}

        # Persistent `/goal` interactive card buttons (`goal_now`, `goal_pause`, `goal_resume`, `goal_stop`)
        if action_raw in ("goal_now", "goal_pause", "goal_resume", "goal_stop"):
            if not operator_perms.can_manage_goals:
                return {"toast": {"type": "error", "content": "您没有管理目标监督任务的权限。"}}
            return self._handle_goal_card_action(event, action_raw)

        # Swarm board interactive card buttons (`swarm_refresh`, `swarm_open_board`, `swarm_graph`)
        if action_raw in ("swarm_refresh", "swarm_open_board", "swarm_graph"):
            if not (operator_perms.can_use_swarm or operator_perms.can_admin_commands):
                return {"toast": {"type": "error", "content": "您没有查看或操作 Swarm 看板的权限。"}}
            return self._handle_swarm_card_action(event, action_raw)

        # Queued message instant steer button (`⚡ 立刻插话`, Alt+M equivalent)
        if action_raw == "queue_steer":
            return self._handle_queue_steer_card_action(event)

        # Quick account hot-switch button on `/account` and `/usage all` cards
        if action_raw == "switch_account":
            if not operator_perms.can_admin_commands:
                return {"toast": {"type": "error", "content": "仅管理员可以切换账号。"}}
            return self._handle_switch_account_card_action(event)

        # Model dropdown selector on `/model` card
        if action_raw == "switch_model":
            if not operator_perms.can_admin_commands:
                return {"toast": {"type": "error", "content": "仅管理员可以切换模型。"}}
            return self._handle_switch_model_card_action(event)

        # Interactive `/` command palette buttons (`menu_exec`, `menu_back`)
        if action_raw == "menu_back":
            return self._handle_menu_back_card_action(event)
        if action_raw == "menu_exec":
            return self._handle_menu_exec_card_action(event, operator_perms=operator_perms)

        # Batch approval card button (`approve_batch` / `cancel_batch`)
        if action_raw in ("approve_batch", "cancel_batch"):
            if not operator_perms.can_admin_commands:
                return {"toast": {"type": "error", "content": "仅管理员可以审批高风险文档/云盘修改。"}}
            raw_ids = event.action_value.get("approval_ids")
            approval_ids = (
                [str(x).strip() for x in raw_ids if str(x).strip()]
                if isinstance(raw_ids, list)
                else []
            )
            if not approval_ids:
                return {"toast": {"type": "warning", "content": "无效的批量审批参数。"}}

            # Pre-validate at least one pending item belongs to this operator (or non-admin requester when operator is admin)
            matching: list[PendingApproval] = []
            for aid in approval_ids:
                apr = self.store.get_pending_approval(aid)
                if apr is None:
                    continue
                if apr.requester_open_id != event.operator_open_id:
                    req_perms = self._resolve_member_permissions(
                        apr.requester_open_id,
                        chat_id=apr.chat_id,
                        chat_type=target_chat_type,
                    )
                    if req_perms is not None and req_perms.can_admin_commands:
                        return {
                            "toast": {
                                "type": "error",
                                "content": "仅原请求发起人可以确认或取消此批量审批。",
                            }
                        }
                matching.append(apr)
            if not matching:
                return {"toast": {"type": "warning", "content": "未找到对应的待审批记录。"}}

            batch_action: Literal["approve", "cancel"] = (
                "approve" if action_raw == "approve_batch" else "cancel"
            )
            batch_card_id = event.open_message_id or (matching[0].card_message_id or "")
            loop = self._loop
            if loop is not None and loop.is_running():
                fut = asyncio.run_coroutine_threadsafe(
                    self.resolve_batch_approvals(
                        approval_ids,
                        event.operator_open_id,
                        batch_action,
                        batch_card_message_id=batch_card_id or None,
                    ),
                    loop,
                )
                # Keep reference via done callback so exceptions are logged
                fut.add_done_callback(
                    lambda f: logger.exception("Batch approval task failed", exc_info=f.exception())
                    if not f.cancelled() and f.exception() is not None
                    else None
                )
                return {
                    "toast": {
                        "type": "info",
                        "content": (
                            f"正在后台批量{'执行' if batch_action == 'approve' else '取消'} "
                            f"{len(matching)} 项操作，完成后卡片会自动更新。"
                        ),
                    },
                    "card": {
                        "type": "raw",
                        "data": build_batch_approval_resolved_card(matching, in_progress=True),
                    },
                }

            resolved_batch = asyncio.run(
                self.resolve_batch_approvals(
                    approval_ids,
                    event.operator_open_id,
                    batch_action,
                    batch_card_message_id=batch_card_id or None,
                )
            )
            return {
                "toast": {"type": "success", "content": f"已完成 {len(resolved_batch)} 项批量审批。"},
                "card": {
                    "type": "raw",
                    "data": build_batch_approval_resolved_card(resolved_batch),
                },
            }

        approval_id = str(event.action_value.get("approval_id") or "").strip()
        if action_raw not in ("approve", "cancel") or not approval_id:
            return {"toast": {"type": "warning", "content": "无效的审批操作参数。"}}

        if action_raw == "approve" and not operator_perms.can_admin_commands:
            self.store.append_audit_log(
                actor_open_id=event.operator_open_id or "unknown",
                chat_id=target_chat_id,
                action="card_approval_approve",
                target=approval_id,
                status="forbidden",
                detail={"reason": "non_admin_cannot_approve"},
            )
            return {"toast": {"type": "error", "content": "仅管理员可以确认执行高风险文档/云盘修改。"}}

        action: Literal["approve", "cancel"] = "approve" if action_raw == "approve" else "cancel"
        coro = self.resolve_approval(approval_id, event.operator_open_id, action)

        try:
            loop = self._loop
            if loop is not None and loop.is_running():
                fut = asyncio.run_coroutine_threadsafe(coro, loop)
                resolved = fut.result(timeout=_CARD_CALLBACK_TIMEOUT_SECONDS)
            else:
                resolved = asyncio.run(coro)
        except concurrent.futures.TimeoutError:
            return {
                "toast": {
                    "type": "info",
                    "content": "正在后台执行文档修改，完成后卡片会自动更新。",
                }
            }
        except ApprovalForbiddenError as exc:
            return {"toast": {"type": "error", "content": str(exc)}}
        except (ApprovalExpiredError, ApprovalStateError) as exc:
            response: dict[str, Any] = {"toast": {"type": "warning", "content": str(exc)}}
            latest = self.store.get_pending_approval(approval_id)
            if latest is not None and latest.status != "pending":
                response["card"] = {"type": "raw", "data": build_approval_resolved_card(latest)}
            return response
        except ApprovalNotFoundError as exc:
            return {"toast": {"type": "error", "content": str(exc)}}
        except FeishuAgentError as exc:
            return {"toast": {"type": "error", "content": str(exc)}}
        except Exception:
            logger.exception("Unexpected error during card action callback for %s", approval_id)
            return {"toast": {"type": "error", "content": "审批处理异常，请稍后重试或查看日志。"}}

        toast_map = {
            "executed": ("success", "高风险修改已确认并执行完成。"),
            "cancelled": ("info", "已取消本次修改。"),
            "failed": ("error", resolved.result_message or "执行失败，请查看卡片详情。"),
        }
        toast_type, toast_content = toast_map.get(resolved.status, ("info", f"当前状态：{resolved.status}"))
        return {
            "toast": {"type": toast_type, "content": toast_content},
            "card": {"type": "raw", "data": build_approval_resolved_card(resolved)},
        }

    # ------------------------------------------------------------------
    # Message Entry, Authorization, Queueing
    # ------------------------------------------------------------------
    async def handle_message(self, msg: IncomingMessage) -> None:
        """Process one incoming Feishu message end-to-end (dedup, context capture, auth, FIFO, commands, agy turn)."""
        loop = self._ensure_loop_initialized()

        # 1. Event deduplication
        if not self.store.record_event_if_new(msg.event_id, msg.message_id):
            logger.debug(
                "Duplicate event ignored: event_id=%s message_id=%s",
                msg.event_id,
                msg.message_id,
            )
            return

        # 1.5. Ignore bot/app self-echo messages (especially relevant with im:message.group_msg)
        if msg.sender_type != "user":
            logger.debug(
                "Ignoring non-user message: sender_type=%s message_id=%s",
                msg.sender_type,
                msg.message_id,
            )
            return

        # 2. Group bot identity, silent full-context capture & exact @bot mention gate
        group_policy: GroupPolicyConfig | None = None
        rt_group_override: dict[str, Any] = {}
        bot_open_id = self._bot_open_id
        bot_name = self._bot_name
        mentioned_bot = False

        if msg.chat_type == "group":
            bot_open_id, bot_name = await self._ensure_bot_info()
            self._cache_mention_names(msg.mentions)
            group_policy, rt_group_override = self._resolve_group_policy(msg.chat_id)
            chat_allowed = self.settings.is_chat_allowed(
                msg.chat_id,
                msg.chat_type,
                runtime_group_override=rt_group_override,
            )
            context_enabled = (
                (group_policy.enabled and group_policy.context_enabled)
                if group_policy is not None
                else chat_allowed
            )

            # Silently store every user message in allowed groups BEFORE mention/auth drop!
            if chat_allowed and context_enabled:
                stored_content = self._format_stored_group_content(msg)
                sender_name = await self._resolve_sender_display_name(
                    msg.sender_open_id,
                    chat_id=msg.chat_id,
                    chat_type="group",
                    runtime_group_override=rt_group_override,
                )
                self.store.record_group_message(
                    message_id=msg.message_id,
                    chat_id=msg.chat_id,
                    thread_id=msg.thread_id or "",
                    root_id=msg.root_id or "",
                    parent_id=msg.parent_id or "",
                    sender_open_id=msg.sender_open_id,
                    sender_name=sender_name,
                    sender_type=msg.sender_type,
                    msg_type=msg.msg_type,
                    content=stored_content,
                    created_at_ms=msg.created_at_ms,
                )

            require_mention = (
                group_policy.require_mention
                if (group_policy is not None and group_policy.require_mention is not None)
                else self.settings.feishu.require_group_mention
            )
            mentioned_bot = is_bot_mentioned(
                msg.mentions,
                bot_open_id=bot_open_id,
                bot_name=bot_name,
            )
            if require_mention and not mentioned_bot:
                logger.debug(
                    "Silently cached group message without bot mention (0 agy cost): chat_id=%s message_id=%s",
                    msg.chat_id,
                    msg.message_id,
                )
                return

            if not chat_allowed:
                logger.warning(
                    "Message ignored from disallowed chat: chat_id=%s chat_type=%s sender=%s",
                    msg.chat_id,
                    msg.chat_type,
                    msg.sender_open_id,
                )
                return
        else:
            if not self.settings.is_chat_allowed(msg.chat_id, msg.chat_type):
                logger.warning(
                    "Message ignored from disallowed chat: chat_id=%s chat_type=%s sender=%s",
                    msg.chat_id,
                    msg.chat_type,
                    msg.sender_open_id,
                )
                return

        # 3. Per-member RBAC authorization check
        perms = self.settings.resolve_member_permissions(
            msg.sender_open_id,
            chat_id=msg.chat_id,
            chat_type=msg.chat_type,
            runtime_group_override=rt_group_override if msg.chat_type == "group" else None,
        )
        if perms is None or not perms.can_chat:
            logger.warning(
                "Unauthorized sender blocked: open_id=%s chat_id=%s chat_type=%s — "
                "add this open_id to feishu.allowed_open_ids or configure feishu.groups/members.",
                msg.sender_open_id,
                msg.chat_id,
                msg.chat_type,
            )
            self.store.append_audit_log(
                actor_open_id=msg.sender_open_id or "unknown",
                chat_id=msg.chat_id,
                action="message_auth",
                target=msg.message_id,
                status="denied",
                detail={"reason": "sender_not_allowed", "chat_type": msg.chat_type},
            )
            if msg.chat_type == "p2p":
                await asyncio.to_thread(
                    self.client.send_text_message,
                    msg.chat_id,
                    (
                        "抱歉，您暂未获得该机器人的使用权限。\n"
                        f"请联系管理员将您的 open_id (`{msg.sender_open_id}`) 添加到 `feishu.allowed_open_ids` 白名单。"
                    ),
                    reply_to_message_id=msg.message_id,
                )
            elif msg.chat_type == "group" and group_policy is not None and mentioned_bot:
                await asyncio.to_thread(
                    self.client.send_text_message,
                    msg.chat_id,
                    "抱歉，您暂未获得本群触发机器人的权限，请联系群管理员通过 `/role` 或 `/group` 授权。",
                    reply_to_message_id=msg.message_id,
                    reply_in_thread=self._should_reply_in_thread(msg),
                )
            return

        if msg.chat_type == "group":
            cleaned_text = (
                strip_bot_mentions(
                    msg.text,
                    msg.mentions,
                    bot_open_id=bot_open_id,
                    bot_name=bot_name,
                )
                if msg.mentions
                else msg.text.strip()
            )
        else:
            cleaned_text = (
                strip_bot_mentions(msg.text, msg.mentions) if msg.mentions else msg.text.strip()
            )

        normalized_msg = msg.model_copy(update={"text": cleaned_text})
        self._remember_chat_type(normalized_msg.chat_id, normalized_msg.chat_type)

        # Ignore empty plain text (e.g. only "@bot" with no instruction and no media)
        if not cleaned_text and normalized_msg.msg_type == "text" and not normalized_msg.attachments:
            return

        session_key = self._session_key(normalized_msg)
        if normalized_msg.chat_type == "group":
            self._mark_group_message_dispatched(normalized_msg.message_id)
        in_thread = self._should_reply_in_thread(normalized_msg)
        tkey = self._timeline_key(normalized_msg.chat_id, session_key, in_thread)
        msg_arrival_seq = self._bump_timeline(tkey)

        # 4. Out-of-band commands bypass per-session FIFO so users can inspect status/context/usage/models, open `/` menu, steer, manage queue, configure `/group`/`/role`, or cancel while a turn is running
        parsed_cmd = self.command_handler.parse_command(normalized_msg.text)
        if parsed_cmd is not None and self.command_handler.canonical_command(parsed_cmd[0]) == "/now":
            await self._handle_steer_command(
                normalized_msg,
                session_key,
                loop,
                arrival_seq=msg_arrival_seq,
                permissions=perms,
            )
            return

        is_oob = self._is_oob_command(normalized_msg.text)
        if is_oob:
            await self._execute_oob_command(
                normalized_msg,
                session_key,
                in_thread=in_thread,
                tkey=tkey,
                permissions=perms,
            )
            return

        # 4.5. Direct mid-Swarm coordinator follow-up (strictly unrestricted admin-only because ACP pool runs unrestricted)
        is_cmd = self.command_handler.is_command(normalized_msg.text)
        if session_key in self._active_swarm_sessions and not is_cmd:
            active_sw = self._active_swarm_sessions.get(session_key)
            if active_sw is not None and self._can_use_unrestricted_acp_swarm(
                chat_id=normalized_msg.chat_id,
                chat_type=normalized_msg.chat_type,
                session_workspace_name=active_sw.workspace_name,
                permissions=perms,
            ):
                routed = await self._handle_swarm_followup(
                    session_key,
                    normalized_msg,
                    arrival_seq=msg_arrival_seq,
                    permissions=perms,
                )
                if routed:
                    return

        # 5. Enqueue into per-session FIFO worker and await completion
        done_future: asyncio.Future[None] = loop.create_future()
        queue = self._get_or_start_chat_queue(session_key)
        should_show_receipt = (
            not is_cmd
            and (
                session_key in self._running_chats
                or session_key in self._busy_sessions
                or queue.has_pending_items()
            )
        )
        queue.put_back(
            _QueuedWorkItem(
                payload=normalized_msg,
                done_future=done_future,
                is_command=is_cmd,
                priority=False,
                queued_at=iso_utc(),
                arrival_seq=msg_arrival_seq,
                source="feishu",
            )
        )
        if should_show_receipt:
            await self._upsert_queued_receipt_card(session_key, normalized_msg, queue)
        await done_future

    def _is_oob_command(self, text: str) -> bool:
        """Return True if `text` is an out-of-band slash command that bypasses per-session FIFO."""
        parsed_cmd = self.command_handler.parse_command(text)
        if parsed_cmd is None:
            return False
        raw_oob_cmd, oob_args = parsed_cmd
        oob_cmd = self.command_handler.canonical_command(raw_oob_cmd)
        return (
            oob_cmd
            in (
                "/menu",
                "/help",
                "/status",
                "/usage",
                "/context",
                "/queue",
                "/account",
                "/topic",
                "/fork",
                "/rename",
                "/role",
                "/group",
            )
            or (oob_cmd == "/cancel" and not oob_args)
            or (
                oob_cmd == "/model"
                and (not oob_args or oob_args[0].lower() in ("list", "ls", "refresh", "reload"))
            )
            or (
                oob_cmd == "/goal"
                and (
                    not oob_args
                    or oob_args[0].lower()
                    in (
                        "list",
                        "ls",
                        "status",
                        "stop",
                        "cancel",
                        "off",
                        "delete",
                        "pause",
                        "resume",
                        "now",
                        "run",
                        "check",
                        "interval",
                    )
                )
            )
            or (
                oob_cmd == "/swarm"
                and self.command_handler.is_swarm_inspect_subcommand(raw_oob_cmd, oob_args)
            )
            or oob_cmd == "/remind"
        )

    async def _execute_oob_command(
        self,
        normalized_msg: IncomingMessage,
        session_key: str,
        *,
        in_thread: bool,
        tkey: str,
        permissions: EffectivePermissions | None = None,
    ) -> None:
        """Execute an out-of-band slash command immediately without blocking on the FIFO queue."""
        session = self._ensure_session(session_key)
        resolved_perms = (
            permissions
            if permissions is not None
            else self._resolve_member_permissions(
                normalized_msg.sender_open_id,
                chat_id=normalized_msg.chat_id,
                chat_type=normalized_msg.chat_type,
            )
        )
        resp = await self.command_handler.execute(
            chat_id=session_key,
            sender_open_id=normalized_msg.sender_open_id,
            text=normalized_msg.text,
            session=session,
            active_running=self._is_session_running(session_key),
            feishu_chat_id=normalized_msg.chat_id,
            reply_to_message_id=normalized_msg.message_id if in_thread else None,
            reply_in_thread=in_thread,
            resolve_approval=self.resolve_approval,
            resolve_all_approvals=self.resolve_all_pending_approvals,
            cancel_turn=self.request_cancel_turn,
            list_queue=self.list_queued_messages,
            clear_queue=self.clear_queued_messages,
            permissions=resolved_perms,
            mentions=normalized_msg.mentions,
            chat_type=normalized_msg.chat_type,
            bot_open_id=self._bot_open_id,
            bot_name=self._bot_name,
            running_turn_owner=self._running_turn_owners.get(session_key),
        )
        if resp is None:
            return
        await self._sync_acp_and_prompt_state_after_command(
            session_key,
            session,
            normalized_msg.text,
        )
        if resp.topic_create or resp.topic_create_title:
            await self._handle_topic_create(
                normalized_msg,
                session,
                session_key=session_key,
                title=resp.topic_create_title,
                initial_prompt=resp.topic_create_prompt,
                mode=resp.topic_create_mode,
            )
            return
        if resp.topic_rename_title:
            await self._handle_topic_rename(
                normalized_msg,
                session,
                session_key=session_key,
                new_title=resp.topic_rename_title,
            )
            return
        if resp.swarm_graph_id:
            await self._send_swarm_graph_image(
                resp.swarm_graph_id,
                chat_id=normalized_msg.chat_id,
                reply_to_message_id=normalized_msg.message_id or None,
                reply_in_thread=in_thread,
                timeline_key=tkey,
                report_error_card=True,
            )
            return
        await self._send_command_response(normalized_msg, resp)
        if resp.trigger_goal_id:
            self._schedule_goal_check_now(resp.trigger_goal_id)

    @staticmethod
    def _timeline_key(chat_id: str, session_key: str, reply_in_thread: bool) -> str:
        """Identify the visible chronological Feishu stream (per-thread or per-chat)."""
        return session_key if reply_in_thread else chat_id

    def _bump_timeline(self, tkey: str) -> int:
        seq = self._timeline_seq.get(tkey, 0) + 1
        self._timeline_seq[tkey] = seq
        return seq

    def _has_queued_followup(self, session_key: str) -> bool:
        queue = self._chat_queues.get(session_key)
        return bool(queue is not None and queue.has_pending_items())

    def _has_queued_user_followup(self, session_key: str) -> bool:
        queue = self._chat_queues.get(session_key)
        return bool(queue is not None and queue.has_pending_user_messages())

    def _remember_chat_type(self, chat_id: str, chat_type: str) -> None:
        if not chat_id or not chat_type:
            return
        if chat_type == "group" and self._last_group_chat_id != chat_id:
            self._last_group_chat_id = chat_id
            with contextlib.suppress(Exception):
                self.store.set_runtime_setting("last_group_chat_id", chat_id)
        if self._chat_types.get(chat_id) == chat_type:
            return
        self._chat_types[chat_id] = chat_type
        with contextlib.suppress(Exception):
            self.store.set_runtime_setting(f"chat_type:{chat_id}", chat_type)

    def _resolve_default_topic_chat_id(self) -> str:
        """Resolve the default Feishu topic group chat_id for P2P `/topic` commands."""
        configured = (self.settings.feishu.default_topic_chat_id or "").strip()
        if configured:
            return configured
        if self._last_group_chat_id:
            return self._last_group_chat_id
        persisted = (self.store.get_runtime_setting("last_group_chat_id") or "").strip()
        if persisted:
            self._last_group_chat_id = persisted
            return persisted
        return ""

    def _resolve_topic_runtime_meta(
        self, session: ChatSession
    ) -> tuple[EffectiveAccountInfo | None, str, str]:
        """Best-effort effective account, account label, and model label for topic/fork actions."""
        eff_acct: EffectiveAccountInfo | None = None
        account_label = ""
        model_label = ""
        try:
            eff_acct = self._resolve_session_account(session)
            account_label = eff_acct.markdown_label
            eff_model = self.runtime_info.resolve_effective_model(
                session,
                account_name=eff_acct.name,
            )
            model_label = eff_model.label
        except Exception:
            if session.account_override:
                account_label = f"`{session.account_override}`"
            if session.model_override:
                model_label = f"`{session.model_override}`"
        return eff_acct, account_label, model_label

    def _resolve_topic_card_labels(self, session: ChatSession) -> tuple[str, str]:
        """Best-effort account and model labels for a bot-owned topic root card."""
        _, account_label, model_label = self._resolve_topic_runtime_meta(session)
        return account_label, model_label

    def _candidate_agy_app_data_roots(self, account_name: str = "") -> list[Path]:
        """Return deduplicated existing Antigravity app-data roots for an account."""
        candidate_roots: list[Path] = []
        if account_name and re.fullmatch(r"agy\d+", account_name):
            candidate_roots.append(
                Path.home() / f".{account_name}-home" / ".gemini" / "antigravity-cli"
            )
        for raw_dir in self.settings.conversations.app_data_dirs:
            cleaned = (raw_dir or "").strip()
            if cleaned:
                candidate_roots.append(Path(cleaned).expanduser())
        seen: set[Path] = set()
        unique: list[Path] = []
        for root in candidate_roots:
            try:
                resolved = root.resolve()
            except OSError:
                continue
            if resolved not in seen and resolved.is_dir():
                seen.add(resolved)
                unique.append(resolved)
        return unique

    def _resolve_source_topic_title(
        self,
        source_session: ChatSession,
        *,
        account_name: str = "",
    ) -> str:
        """Resolve a concise human-readable title for the parent session being forked."""
        explicit_title = " ".join((source_session.topic_title or "").split()).strip()
        if explicit_title:
            return explicit_title

        cid = (source_session.agy_conversation_id or "").strip()
        if not cid or not re.fullmatch(r"[0-9a-fA-F-]{32,64}", cid):
            return ""

        for resolved in self._candidate_agy_app_data_roots(account_name):

            # 1) Prefer non-boilerplate metadata title (e.g. interactive `agy` sessions)
            meta_path = resolved / "cache" / "conversation_metadata.json"
            if meta_path.is_file():
                with contextlib.suppress(OSError, json.JSONDecodeError):
                    payload = json.loads(meta_path.read_text(encoding="utf-8", errors="replace"))
                    convs = payload.get("conversations") if isinstance(payload, dict) else None
                    entry = convs.get(cid) if isinstance(convs, dict) else None
                    raw_meta_title = (
                        str(entry.get("title") or "").strip() if isinstance(entry, dict) else ""
                    )
                    if (
                        raw_meta_title
                        and raw_meta_title != "(untitled)"
                        and not raw_meta_title.startswith("You are operating as a headless")
                    ):
                        return " ".join(raw_meta_title.split()).strip()

            # 2) Fall back to first user request line in transcript_full.jsonl / transcript.jsonl
            logs_dir = resolved / "brain" / cid / ".system_generated" / "logs"
            for fname in ("transcript_full.jsonl", "transcript.jsonl"):
                tpath = logs_dir / fname
                if not tpath.is_file():
                    continue
                try:
                    with tpath.open("r", encoding="utf-8", errors="replace") as fh:
                        for _ in range(10):
                            line = fh.readline()
                            if not line:
                                break
                            try:
                                obj = json.loads(line)
                            except json.JSONDecodeError:
                                continue
                            if obj.get("type") != "USER_INPUT" or not obj.get("content"):
                                continue
                            raw_txt = str(obj["content"])
                            if "<<<BEGIN_USER_REQUEST>>>" in raw_txt:
                                inner = raw_txt.split("<<<BEGIN_USER_REQUEST>>>", 1)[1]
                                inner = inner.split("<<<END_USER_REQUEST>>>", 1)[0].strip()
                            else:
                                inner = clean_user_input(raw_txt)
                            if inner.startswith("You are operating as a headless"):
                                continue
                            first_line = next(
                                (
                                    ln.strip()
                                    for ln in inner.splitlines()
                                    if ln.strip() and ln.strip() != "[图片]"
                                ),
                                "",
                            )
                            if first_line:
                                clean_line = " ".join(first_line.split()).strip()
                                return (
                                    clean_line[:35].rstrip() + "…"
                                    if len(clean_line) > 36
                                    else clean_line
                                )
                except OSError:
                    continue
        return ""

    @staticmethod
    def _build_auto_fork_title(
        source_title: str,
        source_conv_id: str,
        *,
        is_p2p: bool = False,
    ) -> str:
        """Generate a clean default title when `/fork` is invoked without an explicit title."""
        suffix = " · Fork"
        base = " ".join((source_title or "").split()).strip()
        if base.endswith(suffix):
            base = base[: -len(suffix)].strip()
        if base:
            max_base = 80 - len(suffix)
            if len(base) > max_base:
                base = base[: max_base - 1].rstrip() + "…"
            return f"{base}{suffix}"
        if is_p2p:
            return f"私聊对话{suffix}"
        short_id = (source_conv_id or "")[:6]
        return f"分支对话 ({short_id})" if short_id else "分支对话"

    async def _handle_topic_create(
        self,
        msg: IncomingMessage,
        source_session: ChatSession,
        *,
        session_key: str,
        title: str | None,
        initial_prompt: str | None = None,
        mode: Literal["auto", "fork", "new"] = "auto",
    ) -> None:
        """Create a bot-owned root-card topic (fresh or natively forked via ACP `session/fork`)."""
        target_chat_id = (
            msg.chat_id if msg.chat_type == "group" else self._resolve_default_topic_chat_id()
        )
        if not target_chat_id:
            await self._send_command_response(
                msg,
                CommandResponse(
                    card=build_error_card(
                        "未找到目标话题群",
                        (
                            "在私聊中使用 `/topic` 或 `/fork` 需要指定默认话题群。\n\n"
                            "请任选一种方式：\n"
                            "- 在 `config.yaml` 的 `feishu.default_topic_chat_id` 中填入话题群的 `chat_id`；\n"
                            "- 或先在目标话题群发一条消息，系统会自动记住该群；\n"
                            "- 或直接在目标话题群的任意已有话题内发送 `/topic <标题>` 或 `/fork`。"
                        ),
                    )
                ),
            )
            return

        # Determine whether to fork current conversation or start fresh:
        # - mode="new"  -> always fresh
        # - mode="fork" -> always fork (explicit `/fork` or `/topic --fork`)
        # - mode="auto" -> P2P defaults to fresh; inside an existing group topic/sub-topic defaults to fork;
        #                  main chat in `chat` mode defaults to fork; main chat in `hybrid` mode or top-level
        #                  message in `thread` mode defaults to fresh.
        source_scope = (
            self._resolve_group_session_scope(msg.chat_id)
            if msg.chat_type == "group"
            else "thread"
        )
        if source_scope == "hybrid":
            in_group_thread = msg.chat_type == "group" and bool((msg.thread_id or "").strip())
        else:
            in_group_thread = msg.chat_type == "group" and bool(msg.root_id or msg.thread_id)
        if mode == "new":
            wants_fork = False
            explicit_fork = False
        elif mode == "fork":
            wants_fork = True
            explicit_fork = True
        else:
            wants_fork = in_group_thread or (
                msg.chat_type == "group" and source_scope == "chat"
            )
            explicit_fork = False

        source_conv_id = (source_session.agy_conversation_id or "").strip() or None
        do_fork = False
        auto_fallback_note = ""

        if wants_fork:
            if not source_conv_id:
                if explicit_fork:
                    await self._send_command_response(
                        msg,
                        CommandResponse(
                            card=build_info_card(
                                "ℹ️ 当前暂无可分支的历史对话",
                                (
                                    "当前会话还没有产生 AI 对话记录（暂无历史上下文），暂时无法 Fork。\n\n"
                                    "请先发一条消息建立上下文后再执行 `/fork`，或使用 `/topic <标题>` 创建纯新话题。"
                                ),
                                template="blue",
                            )
                        ),
                    )
                    return
                auto_fallback_note = "原话题尚无历史对话记录，已自动为你创建**纯新空白话题**。"
            elif self._is_session_running(session_key):
                await self._send_command_response(
                    msg,
                    CommandResponse(
                        card=build_info_card(
                            "⏳ 当前对话正在执行中",
                            (
                                "为避免分支克隆出未完成回合的半截状态，请等本轮任务完成后再发送 `/fork` 或 `/topic` 分支当前对话。\n\n"
                                "> 如果只是想开一个不带当前上下文的纯新话题，可直接发送 `/topic --new <标题>`。"
                            ),
                            template="orange",
                        )
                    ),
                )
                return
            else:
                do_fork = True

        eff_acct, account_label, model_label = await asyncio.to_thread(
            self._resolve_topic_runtime_meta, source_session
        )
        account_name = eff_acct.name if eff_acct is not None else ""
        account_binary = eff_acct.binary if eff_acct is not None else self.settings.agy.binary

        source_display_title = ""
        if do_fork and source_conv_id:
            source_display_title = await asyncio.to_thread(
                self._resolve_source_topic_title,
                source_session,
                account_name=account_name,
            )

        clean_title = " ".join((title or "").split()).strip()
        if not clean_title:
            if do_fork and source_conv_id:
                clean_title = self._build_auto_fork_title(
                    source_display_title,
                    source_conv_id,
                    is_p2p=(msg.chat_type == "p2p"),
                )
            else:
                await self._send_command_response(
                    msg,
                    CommandResponse(
                        card=build_error_card(
                            "话题标题不能为空",
                            "请提供有效标题，例如：`/topic Unitree 12.1 调试`",
                        )
                    ),
                )
                return
        if len(clean_title) > 80:
            clean_title = clean_title[:79].rstrip() + "…"

        forked_conv_id: str | None = None
        if do_fork and source_conv_id:
            try:
                ws_path = self.settings.resolve_workspace_path(source_session.workspace_name)
                forked_conv_id = await self._acp_pool.fork_conversation(
                    conversation_id=source_conv_id,
                    cwd=ws_path,
                    binary=account_binary,
                )
            except Exception as exc:
                logger.exception(
                    "Failed to fork conversation %s via ACP binary %s",
                    source_conv_id,
                    account_binary,
                )
                self.store.append_audit_log(
                    actor_open_id=msg.sender_open_id,
                    chat_id=session_key,
                    action="topic_fork",
                    target=source_conv_id,
                    status="error",
                    detail={
                        "title": clean_title,
                        "binary": account_binary,
                        "error": str(exc)[:300],
                    },
                )
                await self._send_command_response(
                    msg,
                    CommandResponse(
                        card=build_error_card(
                            "创建分支话题失败",
                            (
                                f"原生克隆对话 `{source_conv_id[:8]}` 时出错：{exc}\n\n"
                                f"如果不需要继承当前上下文，可直接发送 `/topic --new {clean_title}` 创建纯新话题。"
                            ),
                        )
                    ),
                )
                return

        root_card = build_topic_root_card(
            clean_title,
            workspace_name=source_session.workspace_name,
            account_label=account_label,
            model_label=model_label,
            conversation_id=forked_conv_id,
            mention_open_id=msg.sender_open_id,
            forked_from_title=source_display_title or None if do_fork else None,
            forked_from_conversation_id=source_conv_id if do_fork else None,
        )
        try:
            root_msg_id = await asyncio.to_thread(
                self.client.send_card_message,
                target_chat_id,
                root_card,
                reply_to_message_id=None,
                reply_in_thread=False,
            )
        except Exception as exc:
            logger.exception("Failed to create bot-owned topic in %s", target_chat_id)
            await self._send_command_response(
                msg,
                CommandResponse(
                    card=build_error_card(
                        "创建新话题失败",
                        f"无法向话题群 `{target_chat_id}` 发送根卡片：{exc}",
                    )
                ),
            )
            return

        target_scope = self._resolve_group_session_scope(target_chat_id)
        use_thread_scope = target_scope in ("thread", "hybrid")
        new_session_key = (
            f"{target_chat_id}::thread::{root_msg_id}" if use_thread_scope else target_chat_id
        )
        now_iso = iso_utc()
        self.store.upsert_session(
            ChatSession(
                chat_id=new_session_key,
                workspace_name=source_session.workspace_name,
                doc_alias=source_session.doc_alias,
                agy_conversation_id=forked_conv_id,
                model_override=source_session.model_override,
                account_override=source_session.account_override,
                auto_approve_mode=source_session.auto_approve_mode,
                topic_title=clean_title,
                topic_root_message_id=root_msg_id,
                topic_created_at=now_iso,
                updated_at=now_iso,
            )
        )
        self.store.append_audit_log(
            actor_open_id=msg.sender_open_id,
            chat_id=new_session_key,
            action="topic_fork" if do_fork else "topic_create",
            target=root_msg_id,
            status="ok",
            detail={
                "title": clean_title,
                "mode": mode,
                "forked": do_fork,
                "source_session_key": session_key,
                "source_conversation_id": source_conv_id if do_fork else None,
                "forked_conversation_id": forked_conv_id,
                "target_chat_id": target_chat_id,
                "has_initial_prompt": bool(initial_prompt),
            },
        )

        # Immediately open the thread & @mention requester so Feishu pops it into the left `#` sidebar
        if initial_prompt:
            loop = self._ensure_loop_initialized()
            new_queue = self._get_or_start_chat_queue(new_session_key)
            done_future: asyncio.Future[None] = loop.create_future()
            done_future.add_done_callback(
                lambda f: f.exception() if not f.cancelled() else None
            )
            synthetic_msg = IncomingMessage(
                event_id=f"topic_{msg.event_id}_{root_msg_id}",
                message_id=root_msg_id,
                chat_id=target_chat_id,
                chat_type="group",
                sender_open_id=msg.sender_open_id,
                sender_type="user",
                msg_type="text",
                text=initial_prompt,
                root_id=root_msg_id,
                parent_id=root_msg_id,
                thread_id=root_msg_id if use_thread_scope else None,
            )
            new_tkey = self._timeline_key(target_chat_id, new_session_key, use_thread_scope)
            new_seq = self._bump_timeline(new_tkey)
            new_queue.put_back(
                _QueuedWorkItem(
                    payload=synthetic_msg,
                    done_future=done_future,
                    is_command=self.command_handler.is_command(initial_prompt),
                    priority=False,
                    queued_at=iso_utc(),
                    arrival_seq=new_seq,
                )
            )
        else:
            at_prefix = (
                f'<at user_id="{msg.sender_open_id.strip()}">你</at> '
                if is_valid_open_id(msg.sender_open_id)
                else ""
            )
            if do_fork and forked_conv_id:
                src_label = (
                    f"「{source_display_title}」"
                    if source_display_title
                    else f"`{(source_conv_id or '')[:8]}`"
                )
                welcome_text = (
                    f"{at_prefix}已从{src_label}分支出新话题「{clean_title}」"
                    f"（已继承完整上下文 `{forked_conv_id[:8]}`，与原话题互不干扰），请直接在此继续对话（随时可发 /rename 改名）。"
                )
            else:
                welcome_text = (
                    f"{at_prefix}新话题「{clean_title}」已就绪（全新空白对话），"
                    "请直接在此发消息开始对话（随时可发 /rename 改名）。"
                )
            with contextlib.suppress(Exception):
                await asyncio.to_thread(
                    self.client.send_text_message,
                    target_chat_id,
                    welcome_text,
                    reply_to_message_id=root_msg_id,
                    reply_in_thread=True,
                )

        if do_fork and source_conv_id and forked_conv_id:
            source_desc = (
                f"**{source_display_title}** (`{source_conv_id[:8]}`)"
                if source_display_title
                else f"`{source_conv_id[:8]}`"
            )
            tip_lines = [
                f"已从 {source_desc} 原生分支出独立新话题：**{clean_title}**。",
                f"- **新分支对话 ID**：`{forked_conv_id[:8]}`（完整记忆已克隆，原话题继续独立演进互不干扰）",
                (
                    "- **执行状态**：已在新分支内自动开始执行你的首条任务，请点击左侧新出现的 `#` 话题查看进展。"
                    if initial_prompt
                    else "- **快速跳转**：已在新分支内 `@你` 置顶，请点击左侧新出现的 `#` 话题继续对话。"
                ),
                "- **提示**：原话题的后台 `/goal` 与定时提醒仍留在原话题；新话题 14 天内可随时 `/rename <新标题>` 原地改名。",
            ]
            confirm_title = f"🌿 已分支创建话题：{clean_title}"
        else:
            tip_lines = []
            if auto_fallback_note:
                tip_lines.append(auto_fallback_note)
            tip_lines.extend(
                [
                    f"已在话题群创建**全新空白对话**话题：**{clean_title}**。",
                    (
                        "已自动在新话题内开始执行你的首条任务，请点击左侧新出现的 `#` 话题查看进展。"
                        if initial_prompt
                        else "已在新话题内 `@你` 置顶，请点击左侧新出现的 `#` 话题开始对话。"
                    ),
                    "后续 14 天内随时发送 `/rename <新标题>` 可直接原地刷新侧边栏名称。",
                ]
            )
            if msg.chat_type == "group" and not in_group_thread:
                tip_lines.append(
                    "\n> 💡 小提示：在「Gemini助手」私聊发 `/topic` 开纯新话题，或在已有话题内发 `/topic` / `/fork` 自动分支，群里零残留。"
                )
            confirm_title = f"✅ 已创建话题：{clean_title}"

        await self._send_command_response(
            msg,
            CommandResponse(
                card=build_info_card(
                    confirm_title,
                    "\n".join(tip_lines),
                    template="green",
                )
            ),
        )

    async def _handle_topic_rename(
        self,
        msg: IncomingMessage,
        session: ChatSession,
        *,
        session_key: str,
        new_title: str,
    ) -> None:
        """Rename a topic in-place (if bot-owned root card) or seamlessly migrate an old user topic."""
        # P2P chat has no Feishu topic sidebar entry: persist label & guide user to `/topic`
        if msg.chat_type == "p2p":
            self.store.upsert_session(session.model_copy(update={"topic_title": new_title}))
            self.store.append_audit_log(
                actor_open_id=msg.sender_open_id,
                chat_id=session_key,
                action="topic_rename_p2p",
                target=session_key,
                status="ok",
                detail={"new_title": new_title},
            )
            await self._send_command_response(
                msg,
                CommandResponse(
                    card=build_info_card(
                        "✏️ 已更新私聊会话名称",
                        (
                            f"已将当前私聊会话备注为：**{new_title}**（可在 `/status` 中查看）。\n\n"
                            f"> 私聊本身没有话题侧边栏名称；如需在话题群创建带清晰标题的 `#` 话题，请发送 `/topic {new_title}`。"
                        ),
                        template="blue",
                    )
                ),
            )
            return

        account_label, model_label = await asyncio.to_thread(
            self._resolve_topic_card_labels, session
        )
        migration_reason = (
            "原话题首条消息由你发出，飞书接口限制机器人无法直接编辑用户消息，"
            "已为你创建机器人托管的新话题并完整迁移当前上下文。"
        )

        # Case 1: Bot-owned root card -> PATCH in-place!
        if session.topic_root_message_id:
            updated_card = build_topic_root_card(
                new_title,
                workspace_name=session.workspace_name,
                account_label=account_label,
                model_label=model_label,
                conversation_id=session.agy_conversation_id,
                mention_open_id=msg.sender_open_id,
                rename_note=f"已重命名为「{new_title}」",
            )
            try:
                await asyncio.to_thread(
                    self.client.update_card_message,
                    session.topic_root_message_id,
                    updated_card,
                )
                self.store.upsert_session(session.model_copy(update={"topic_title": new_title}))
                self.store.append_audit_log(
                    actor_open_id=msg.sender_open_id,
                    chat_id=session_key,
                    action="topic_rename_inplace",
                    target=session.topic_root_message_id,
                    status="ok",
                    detail={"new_title": new_title},
                )
                await self._send_command_response(
                    msg,
                    CommandResponse(
                        card=build_info_card(
                            "✅ 已原地重命名话题",
                            (
                                f"话题标题与飞书左侧 `#` 列表名称已更新为：**{new_title}**。\n\n"
                                "当前对话上下文与历史记录全部保留在原话题内。"
                            ),
                            template="green",
                        )
                    ),
                )
                return
            except Exception as exc:
                logger.warning(
                    "In-place PATCH rename failed for root card %s (falling back to migration): %s",
                    session.topic_root_message_id,
                    exc,
                )
                migration_reason = (
                    "原根卡片已超过飞书 14 天可编辑期或无法原地更新，已自动为你无缝迁名到新话题。"
                )

        # Case 2: Seamless migration rename for user-created old topics (or >14-day expired cards)
        if self._is_session_running(session_key):
            await self._send_command_response(
                msg,
                CommandResponse(
                    card=build_info_card(
                        "⏳ 当前话题有任务正在执行",
                        (
                            "将老话题无缝迁名到新话题需要迁移当前会话绑定，"
                            "请等本轮任务完成后再发送 `/rename`，或先发 `/cancel` 中断当前回合。"
                        ),
                        template="orange",
                    )
                ),
            )
            return

        target_chat_id = msg.chat_id
        pending_goals = self.store.list_goal_tasks(
            session_key=session_key,
            statuses=("active", "paused"),
            limit=200,
        )
        new_root_card = build_topic_root_card(
            new_title,
            workspace_name=session.workspace_name,
            account_label=account_label,
            model_label=model_label,
            conversation_id=session.agy_conversation_id,
            mention_open_id=msg.sender_open_id,
            migrated=True,
            migrated_goals_count=len(pending_goals),
        )
        try:
            new_root_msg_id = await asyncio.to_thread(
                self.client.send_card_message,
                target_chat_id,
                new_root_card,
                reply_to_message_id=None,
                reply_in_thread=False,
            )
        except Exception as exc:
            logger.exception("Failed to create migrated topic card in %s", target_chat_id)
            await self._send_command_response(
                msg,
                CommandResponse(
                    card=build_error_card(
                        "话题迁名失败",
                        f"创建新话题根卡片时出错：{exc}",
                    )
                ),
            )
            return

        target_scope = self._resolve_group_session_scope(target_chat_id)
        use_thread_scope = target_scope == "thread" or (
            target_scope == "hybrid" and "::thread::" in session_key
        )
        new_session_key = (
            f"{target_chat_id}::thread::{new_root_msg_id}" if use_thread_scope else target_chat_id
        )
        now_iso = iso_utc()
        self.store.upsert_session(
            ChatSession(
                chat_id=new_session_key,
                workspace_name=session.workspace_name,
                doc_alias=session.doc_alias,
                agy_conversation_id=session.agy_conversation_id,
                model_override=session.model_override,
                account_override=session.account_override,
                auto_approve_mode=session.auto_approve_mode,
                topic_title=new_title,
                topic_root_message_id=new_root_msg_id,
                topic_created_at=now_iso,
                updated_at=now_iso,
            )
        )
        migrated_goals = 0
        if new_session_key != session_key:
            migrated_goals = self.store.rebind_session_goals(
                session_key,
                new_session_key=new_session_key,
                new_feishu_chat_id=target_chat_id,
                new_reply_to_message_id=new_root_msg_id,
                new_reply_in_thread=use_thread_scope,
            )

        self.store.append_audit_log(
            actor_open_id=msg.sender_open_id,
            chat_id=new_session_key,
            action="topic_rename_migrate",
            target=new_root_msg_id,
            status="ok",
            detail={
                "old_session_key": session_key,
                "new_title": new_title,
                "conversation_id": session.agy_conversation_id,
                "migrated_goals": migrated_goals,
            },
        )

        # Pop the new topic into the user's left `#` sidebar with an in-thread @mention
        at_prefix = (
            f'<at user_id="{msg.sender_open_id.strip()}">你</at> '
            if is_valid_open_id(msg.sender_open_id)
            else ""
        )
        conv_note = (
            f"（已继承对话记忆 `{session.agy_conversation_id[:8]}`）"
            if session.agy_conversation_id
            else ""
        )
        with contextlib.suppress(Exception):
            await asyncio.to_thread(
                self.client.send_text_message,
                target_chat_id,
                f"{at_prefix}已从旧话题无缝迁入「{new_title}」{conv_note}，请直接在此继续对话！",
                reply_to_message_id=new_root_msg_id,
                reply_in_thread=True,
            )

        summary_lines = [
            migration_reason,
            "",
            f"- **新话题名称**：**{new_title}**（之后 14 天内可随时原地 `/rename`）",
            f"- **已继承工作区**：`{session.workspace_name}`",
            (
                f"- **已继承 AI 记忆**：`{session.agy_conversation_id[:8]}`（完整上下文不断档）"
                if session.agy_conversation_id
                else "- **AI 上下文**：新对话（尚未产生历史轮次）"
            ),
        ]
        if migrated_goals > 0:
            summary_lines.append(f"- **已同步后台目标/闹钟**：`{migrated_goals}` 项")
        summary_lines.append(
            "\n请点进左侧新出现的 `#` 话题继续聊；本旧话题右键/长按 **「取消关注」** 即可隐藏。"
        )
        await self._send_command_response(
            msg,
            CommandResponse(
                card=build_info_card(
                    f"✅ 已无缝迁名：{new_title}",
                    "\n".join(summary_lines),
                    template="green",
                )
            ),
        )

    def _is_group_chat_for_goal(
        self,
        feishu_chat_id: str,
        session_key: str,
        in_thread: bool,
    ) -> bool:
        if "::thread::" in session_key or in_thread:
            return True
        clean_cid = (feishu_chat_id or "").strip()
        if not clean_cid:
            return False
        cached = self._chat_types.get(clean_cid)
        if cached is not None:
            return cached == "group"
        persisted = self.store.get_runtime_setting(f"chat_type:{clean_cid}")
        if persisted is not None:
            self._chat_types[clean_cid] = persisted
            return persisted == "group"
        return bool(
            clean_cid in self.settings.feishu.groups
            or self.store.get_group_policy_override(clean_cid)
            or self.store.count_group_messages(clean_cid) > 0
        )

    def _session_key(self, msg: IncomingMessage) -> str:
        """Compute session isolation key across `thread`, `hybrid`, and `chat` group modes."""
        if msg.chat_type == "group":
            scope = self._resolve_group_session_scope(msg.chat_id)
            if scope == "thread":
                anchor = (msg.root_id or msg.message_id or msg.thread_id or "").strip()
                if anchor:
                    return f"{msg.chat_id}::thread::{anchor}"
            elif scope == "hybrid":
                if (msg.thread_id or "").strip():
                    anchor = (msg.root_id or msg.thread_id or msg.message_id or "").strip()
                    if anchor:
                        return f"{msg.chat_id}::thread::{anchor}"
                return msg.chat_id
        return msg.chat_id

    def _should_reply_in_thread(self, msg: IncomingMessage) -> bool:
        """Determine whether replies should stay inside a Feishu thread (`thread` or `hybrid` sub-topic)."""
        if msg.chat_type != "group" or not msg.message_id:
            return False
        scope = self._resolve_group_session_scope(msg.chat_id)
        if scope == "thread":
            return True
        if scope == "hybrid":
            return bool((msg.thread_id or "").strip())
        return False

    def _is_session_running(self, session_key: str) -> bool:
        return (
            session_key in self._running_chats
            or session_key in self._active_swarm_sessions
        )

    def request_cancel_turn(self, chat_id: str) -> bool:
        """Signal the active agy turn or live ACP Swarm in `chat_id` (if any) to cancel immediately."""
        cancel_evt = self._active_cancels.get(chat_id)
        if cancel_evt is not None:
            cancel_evt.set()
            return True
        active_swarm = self._active_swarm_sessions.get(chat_id)
        if active_swarm is not None and not active_swarm.cancel_requested:
            active_swarm.cancel_requested = True
            loop = self._loop
            if loop is not None and loop.is_running():
                def _schedule_cancel() -> None:
                    task = loop.create_task(
                        self._cancel_acp_swarm_session(active_swarm),
                        name=f"acp-swarm-cancel-{active_swarm.conversation_id[:8]}",
                    )
                    self._bg_tasks.add(task)
                    task.add_done_callback(self._on_bg_task_done)

                running_same_loop = False
                with contextlib.suppress(RuntimeError):
                    running_same_loop = asyncio.get_running_loop() is loop
                if running_same_loop:
                    _schedule_cancel()
                else:
                    loop.call_soon_threadsafe(_schedule_cancel)
            return True
        return False

    def list_queued_messages(self, session_key: str) -> list[str]:
        """Return text previews of currently queued plain user messages in `session_key`."""
        queue = self._chat_queues.get(session_key)
        if queue is None:
            return []
        return [m.text for m in queue.list_user_messages()]

    async def clear_queued_messages(self, session_key: str) -> int:
        """Cancel all queued plain user messages in `session_key` and clean up receipt card."""
        queue = self._chat_queues.get(session_key)
        if queue is None:
            return 0
        removed = queue.clear_user_messages()
        for item in removed:
            if not item.done_future.done():
                item.done_future.set_result(None)
        if removed:
            await self._dismiss_queued_receipt_card(queue, status="cleared", count=len(removed))
        if not queue.has_pending_user_messages():
            await self._flush_deferred_notify(session_key)
        return len(removed)

    async def steer_queued_messages(
        self,
        session_key: str,
        actor_open_id: str,
    ) -> tuple[str, int, str]:
        """Promote queued user messages to priority front and interrupt the running turn."""
        queue = self._chat_queues.get(session_key)
        if queue is None:
            return ("empty", 0, "排队消息已自动开始执行或队列为空。")
        pending = queue.list_user_messages()
        if not pending:
            return ("empty", 0, "排队消息已自动开始执行或队列为空。")
        if actor_open_id and any(
            m.sender_open_id and m.sender_open_id != actor_open_id for m in pending
        ):
            return ("forbidden", 0, "仅原消息发起人可以触发立刻插话。")

        running_owner = self._running_turn_owners.get(session_key)
        if actor_open_id and running_owner and running_owner != actor_open_id:
            base_chat = session_key.split("::thread::", 1)[0]
            chat_t = "group" if "::thread::" in session_key or self._chat_types.get(base_chat) == "group" else "p2p"
            actor_perms = self._resolve_member_permissions(
                actor_open_id,
                chat_id=base_chat,
                chat_type=chat_t,
            )
            if actor_perms is None or not actor_perms.can_admin_commands:
                return ("forbidden", 0, "仅管理员或当前运行中任务的发起人可以打断并插话。")

        promoted = queue.promote_user_messages()
        if not promoted:
            return ("empty", 0, "排队消息已自动开始执行或队列为空。")

        was_running = session_key in self._active_cancels
        if was_running:
            self._steer_interrupts.add(session_key)
            self.request_cancel_turn(session_key)

        self.store.append_audit_log(
            actor_open_id=actor_open_id or "unknown",
            chat_id=session_key,
            action="queue_steer",
            target=session_key,
            status="steering" if was_running else "promoted",
            detail={"count": len(promoted), "interrupted_running": was_running},
        )
        if was_running:
            return (
                "steering",
                len(promoted),
                f"⚡ 正在打断当前回合，保留上下文并立刻执行 {len(promoted)} 条插话消息…",
            )
        return (
            "promoted",
            len(promoted),
            f"⚡ 已将 {len(promoted)} 条排队消息置顶优先执行。",
        )

    # ------------------------------------------------------------------
    # Local Loopback Bridge API (Agent Monitor -> Feishu Orchestrator)
    # ------------------------------------------------------------------
    def _default_local_sender_open_id(self) -> str:
        for oid in self.settings.feishu.allowed_open_ids:
            cleaned = (oid or "").strip()
            if cleaned:
                return cleaned
        return ""

    def _parse_local_chat_target(
        self,
        chat_id: str,
    ) -> tuple[str, str, str | None, Literal["p2p", "group"], bool]:
        """Resolve `(session_key, feishu_chat_id, anchor_message_id, chat_type, reply_in_thread)`."""
        clean_key = (chat_id or "").strip()
        if "::thread::" in clean_key:
            base_chat, anchor = clean_key.split("::thread::", 1)
            feishu_chat_id = base_chat.strip()
            clean_anchor = anchor.strip()
            if clean_anchor:
                return clean_key, feishu_chat_id, clean_anchor, "group", True
            clean_key = feishu_chat_id

        feishu_chat_id = clean_key
        cached_type = self._chat_types.get(feishu_chat_id)
        if cached_type in ("p2p", "group"):
            chat_type: Literal["p2p", "group"] = cached_type  # type: ignore[assignment]
        else:
            persisted = (
                self.store.get_runtime_setting(f"chat_type:{feishu_chat_id}") or ""
            ).strip()
            if persisted in ("p2p", "group"):
                self._chat_types[feishu_chat_id] = persisted
                chat_type = persisted  # type: ignore[assignment]
            elif (
                feishu_chat_id in self.settings.feishu.groups
                or bool(self.store.get_group_policy_override(feishu_chat_id))
            ):
                chat_type = "group"
            else:
                chat_type = "p2p"
        return clean_key, feishu_chat_id, None, chat_type, False

    async def _post_web_prompt_card(
        self,
        *,
        feishu_chat_id: str,
        text: str,
        anchor_message_id: str | None,
        reply_in_thread: bool,
        source_label: str | None = None,
    ) -> tuple[str | None, bool]:
        """Post prompt-echo card (default `[💻 来自 Agent Monitor]`) to Feishu BEFORE enqueueing/running the turn.

        Returns `(sent_message_id, keep_thread_anchor)`:
        - Preserves `keep_thread_anchor=True` on transient echo failures so the AI turn's
          own cards still land inside the topic thread.
        - Only drops `keep_thread_anchor=False` (and falls back to a top-level chat send)
          when Feishu explicitly reports the thread anchor was withdrawn/deleted/invalid.
        """
        card = build_web_prompt_card(text, source_label=source_label)
        if reply_in_thread and anchor_message_id:
            try:
                sent_id = await asyncio.to_thread(
                    self.client.send_card_message,
                    feishu_chat_id,
                    card,
                    reply_to_message_id=anchor_message_id,
                    reply_in_thread=True,
                )
                return sent_id, True
            except Exception as exc:
                if not _is_invalid_reply_anchor_error(exc):
                    logger.warning(
                        "Transient failure echoing web prompt card in thread %s/%s "
                        "(preserving thread anchor for AI reply): %s",
                        feishu_chat_id,
                        anchor_message_id,
                        exc,
                    )
                    return None, True
                logger.warning(
                    "Thread anchor %s/%s rejected as invalid/deleted (falling back to chat send): %s",
                    feishu_chat_id,
                    anchor_message_id,
                    exc,
                )
        try:
            sent_id = await asyncio.to_thread(
                self.client.send_card_message,
                feishu_chat_id,
                card,
                reply_to_message_id=None,
                reply_in_thread=False,
            )
            return sent_id, False
        except Exception as exc:
            logger.warning("Failed to send web prompt card to chat %s: %s", feishu_chat_id, exc)
            return None, False

    async def submit_local_message(
        self,
        chat_id: str,
        text: str,
        *,
        mode: Literal["queue", "steer"] = "queue",
        source_label: str | None = None,
        sender_open_id: str | None = None,
    ) -> dict[str, Any]:
        """Submit a prompt from local Agent Monitor or cross-session MCP through Feishu card echo + unified session queue.

        Returns immediately after posting the prompt-echo card and dispatching/enqueuing
        the turn, without awaiting completion of the LLM turn.
        """
        if self._stopping:
            raise RuntimeError("Orchestrator is stopping")

        clean_chat_id = (chat_id or "").strip()
        clean_text = (text or "").strip()
        clean_mode = (mode or "queue").strip().lower()
        clean_source_label = (
            sanitize_web_prompt_source_label(source_label)
            if (source_label or "").strip()
            else None
        )
        if not clean_chat_id:
            raise ValueError("chat_id must not be empty")
        if not clean_text:
            raise ValueError("text must not be empty")
        if clean_mode not in ("queue", "steer"):
            raise ValueError(f"Invalid mode '{mode}': expected 'queue' or 'steer'")

        loop = self._ensure_loop_initialized()
        session_key, feishu_chat_id, root_id, chat_type, wants_thread = (
            self._parse_local_chat_target(clean_chat_id)
        )
        if not feishu_chat_id:
            raise ValueError("chat_id must contain a valid Feishu chat ID")
        if wants_thread:
            self._remember_chat_type(feishu_chat_id, "group")

        raw_sender = (sender_open_id or "").strip()
        if is_valid_open_id(raw_sender) and (
            not self.settings.feishu.allowed_open_ids
            or self.settings.is_sender_allowed(raw_sender)
        ):
            resolved_sender_open_id = raw_sender
        else:
            resolved_sender_open_id = self._default_local_sender_open_id()

        # 1. Echo the user prompt into Feishu FIRST so chronological order is strictly:
        #    [prompt-echo card] -> [🤖 Thinking/Streaming] -> [✅ Antigravity 回复]
        _prompt_card_id, replied_in_thread = await self._post_web_prompt_card(
            feishu_chat_id=feishu_chat_id,
            text=clean_text,
            anchor_message_id=root_id,
            reply_in_thread=wants_thread,
            source_label=clean_source_label,
        )

        # Keep `root_id` so `_session_key(msg)` always resolves to `session_key` even if thread
        # anchor reply fell back to a top-level chat send; clear `message_id` on fallback so
        # subsequent thinking/result cards don't retry a broken anchor.
        effective_message_id = root_id if (wants_thread and replied_in_thread and root_id) else ""
        msg = IncomingMessage(
            event_id=f"local_{uuid.uuid4().hex[:16]}",
            message_id=effective_message_id,
            chat_id=feishu_chat_id,
            chat_type=chat_type,
            sender_open_id=resolved_sender_open_id,
            sender_type="user",
            msg_type="text",
            text=clean_text,
            root_id=root_id,
            parent_id=root_id,
            thread_id=root_id if (wants_thread and root_id) else None,
        )

        in_thread = self._should_reply_in_thread(msg)
        tkey = self._timeline_key(feishu_chat_id, session_key, in_thread)
        msg_arrival_seq = self._bump_timeline(tkey)

        existing_queue = self._chat_queues.get(session_key)

        # 2. Handle explicit `/now` or `/steer` typed directly in Agent Monitor
        parsed_cmd = self.command_handler.parse_command(clean_text)
        if parsed_cmd is not None and self.command_handler.canonical_command(parsed_cmd[0]) == "/now":
            steer_text = _strip_leading_command(clean_text)
            if not steer_text:
                if existing_queue is not None and existing_queue.has_pending_user_messages():
                    steer_res = await self.steer_local_queue(session_key)
                    return {
                        "ok": True,
                        "chat_id": session_key,
                        "delivery": "feishu_bridge",
                        "queued": False,
                        "queue_length": int(steer_res["queue_length"]),
                        "steered": bool(steer_res["steered"]),
                        "item_id": None,
                    }
                task = asyncio.create_task(
                    self._handle_steer_command(
                        msg,
                        session_key,
                        loop,
                        arrival_seq=msg_arrival_seq,
                    ),
                    name=f"local-steer-empty-{msg.event_id}",
                )
                self._bg_tasks.add(task)
                task.add_done_callback(self._on_bg_task_done)
                return {
                    "ok": True,
                    "chat_id": session_key,
                    "delivery": "feishu_bridge",
                    "queued": False,
                    "queue_length": 0,
                    "steered": False,
                    "item_id": None,
                }
            msg = msg.model_copy(update={"text": steer_text})
            clean_text = steer_text
            clean_mode = "steer"
            parsed_cmd = self.command_handler.parse_command(clean_text)

        # 3. Out-of-band slash commands run immediately on a background task (non-blocking)
        if self._is_oob_command(clean_text):
            task = asyncio.create_task(
                self._execute_oob_command(
                    msg,
                    session_key,
                    in_thread=in_thread,
                    tkey=tkey,
                ),
                name=f"local-oob-{msg.event_id}",
            )
            self._bg_tasks.add(task)
            task.add_done_callback(self._on_bg_task_done)
            self.store.append_audit_log(
                actor_open_id=resolved_sender_open_id or "local_bridge",
                chat_id=session_key,
                action="local_bridge_send",
                target=session_key,
                status="oob_command",
                detail={
                    "mode": clean_mode,
                    **({"source_label": clean_source_label} if clean_source_label else {}),
                    "preview": clean_text[:120],
                },
            )
            return {
                "ok": True,
                "chat_id": session_key,
                "delivery": "feishu_bridge",
                "queued": False,
                "queue_length": existing_queue.user_message_count() if existing_queue else 0,
                "steered": False,
                "item_id": None,
            }

        is_cmd = self.command_handler.is_command(clean_text)

        # 4. Active ACP Swarm session: route follow-up directly to coordinator without killing workers
        if session_key in self._active_swarm_sessions and not is_cmd:
            routed = await self._handle_swarm_followup(
                session_key,
                msg,
                arrival_seq=msg_arrival_seq,
            )
            if routed:
                self.store.append_audit_log(
                    actor_open_id=resolved_sender_open_id or "local_bridge",
                    chat_id=session_key,
                    action="local_bridge_send",
                    target=session_key,
                    status="swarm_followup",
                    detail={
                        "mode": clean_mode,
                        **({"source_label": clean_source_label} if clean_source_label else {}),
                        "preview": clean_text[:120],
                    },
                )
                return {
                    "ok": True,
                    "chat_id": session_key,
                    "delivery": "feishu_bridge",
                    "queued": False,
                    "queue_length": existing_queue.user_message_count() if existing_queue else 0,
                    "steered": clean_mode == "steer",
                    "item_id": None,
                }

        # 5. Enqueue into unified per-session FIFO queue (non-blocking)
        queue = self._get_or_start_chat_queue(session_key)
        was_running = (
            session_key in self._active_cancels or session_key in self._running_chats
        )
        was_busy = (
            was_running
            or session_key in self._busy_sessions
            or queue.has_pending_items()
        )
        done_future: asyncio.Future[None] = loop.create_future()
        done_future.add_done_callback(
            lambda f: f.exception() if not f.cancelled() else None
        )
        item = _QueuedWorkItem(
            payload=msg,
            done_future=done_future,
            is_command=is_cmd,
            priority=(clean_mode == "steer" and not is_cmd),
            queued_at=iso_utc(),
            arrival_seq=msg_arrival_seq,
            source="web",
        )

        steered = False
        queued = False
        returned_item_id: str | None = None

        if clean_mode == "steer" and not is_cmd:
            queue.put_front(item)
            if was_running:
                self._steer_interrupts.add(session_key)
                self.request_cancel_turn(session_key)
                steered = True
                queued = False
                returned_item_id = item.id
            elif was_busy:
                steered = True
                queued = True
                returned_item_id = item.id
            else:
                # Idle session: yield once so the worker immediately claims the turn
                await asyncio.sleep(0)
                steered = False
                queued = False
                returned_item_id = None
        else:
            queue.put_back(item)
            if was_busy:
                queued = not is_cmd
                returned_item_id = item.id if not is_cmd else None
                if not is_cmd:
                    await self._upsert_queued_receipt_card(session_key, msg, queue)
            else:
                # Idle session: yield once so the worker pops the item and marks `_busy_sessions`
                await asyncio.sleep(0)
                queued = False
                returned_item_id = None

        queue_length = queue.user_message_count()
        self.store.append_audit_log(
            actor_open_id=resolved_sender_open_id or "local_bridge",
            chat_id=session_key,
            action="local_bridge_send",
            target=session_key,
            status="steered" if steered else ("queued" if queued else "started"),
            detail={
                "mode": clean_mode,
                "is_command": is_cmd,
                "item_id": returned_item_id,
                "queue_length": queue_length,
                **({"source_label": clean_source_label} if clean_source_label else {}),
                "preview": clean_text[:120],
            },
        )
        return {
            "ok": True,
            "chat_id": session_key,
            "delivery": "feishu_bridge",
            "queued": queued,
            "queue_length": queue_length,
            "steered": steered,
            "item_id": returned_item_id,
        }

    async def request_feishu_swarm(
        self,
        *,
        session_key: str,
        task_prompt: str,
        requester_open_id: str | None = None,
        reply_to_message_id: str | None = None,
        reply_in_thread: bool = False,
        source_turn_token: str = "",
    ) -> dict[str, Any]:
        """Queue a native Feishu `/swarm <task>` launch from an AI turn via MCP `start_feishu_swarm`.

        Runs right after the current turn exits on the same per-session FIFO worker, so `agy -p`
        never collides with `agy acp` on the same `conversation_id`, and Feishu renders the full
        live Swarm board card (`🐝 Swarm 正在启动...`) without requiring the user to type `/swarm`.
        """
        if self._stopping:
            raise RuntimeError("Orchestrator is stopping")

        raw_session_key = (session_key or "").strip()
        clean_task = (task_prompt or "").strip()
        if not raw_session_key:
            raise ValueError("session_key must not be empty")
        if not clean_task:
            raise ValueError("task_prompt must not be empty")

        # Normalize optional redundant leading `/swarm ` prefix while keeping multiline bodies intact
        stripped_prefix = re.sub(r"^/swarms?(?:\s+|$)", "", clean_task, count=1, flags=re.IGNORECASE).strip()
        clean_body = stripped_prefix or clean_task
        swarm_prompt = f"/swarm {clean_body}"

        loop = self._ensure_loop_initialized()
        parsed_key, feishu_chat_id, root_id, chat_type, wants_thread = (
            self._parse_local_chat_target(raw_session_key)
        )
        if not feishu_chat_id:
            raise ValueError("session_key must contain a valid Feishu chat ID")
        if wants_thread or reply_in_thread:
            self._remember_chat_type(feishu_chat_id, "group")

        raw_sender = (requester_open_id or "").strip()
        resolved_sender_open_id = (
            raw_sender if raw_sender else self._default_local_sender_open_id()
        )

        effective_in_thread = bool(reply_in_thread or wants_thread)
        effective_root = root_id or ((reply_to_message_id or "").strip() if effective_in_thread else "")
        effective_msg_id = (reply_to_message_id or "").strip() or effective_root
        if effective_in_thread:
            chat_type = "group"

        requester_perms = (
            build_effective_permissions("admin")
            if not resolved_sender_open_id and not self.settings.feishu.allowed_open_ids
            else self._resolve_member_permissions(
                resolved_sender_open_id,
                chat_id=feishu_chat_id,
                chat_type=chat_type,
            )
        )
        if requester_perms is None or not requester_perms.can_use_swarm:
            raise ValueError("Requester is not authorized to launch a Feishu Swarm.")

        target_session = self._ensure_session(parsed_key)
        can_acp_swarm = self._can_use_unrestricted_acp_swarm(
            chat_id=feishu_chat_id,
            chat_type=chat_type,
            session_workspace_name=target_session.workspace_name,
            permissions=requester_perms,
        )
        effective_swarm_mode = "acp_swarm" if can_acp_swarm else "print_swarm"

        # If this chat/thread is ALREADY running a live ACP Swarm, tell an unrestricted admin coordinator to use
        # the native `swarm` tool directly instead of launching a nested Swarm; block non-admins or scope-restricted groups.
        active_swarm = self._active_swarm_sessions.get(parsed_key)
        if active_swarm is not None and not active_swarm.done_event.is_set():
            if not can_acp_swarm:
                raise ValueError(
                    "An active unrestricted ACP Swarm session cannot be steered by non-admins or under a group file-access restriction."
                )
            return {
                "ok": True,
                "status": "already_in_active_swarm",
                "session_key": parsed_key,
                "conversation_id": active_swarm.conversation_id,
                "mode": "acp_swarm",
                "reply_in_thread": active_swarm.reply_in_thread,
                "message": (
                    "This Feishu chat/thread is already running an active ACP Swarm session with "
                    "live board card updates. Use the native `swarm` tool directly in this turn "
                    "instead of calling `start_feishu_swarm`."
                ),
            }

        queue = self._get_or_start_chat_queue(parsed_key)
        if queue.has_pending_swarm_launch():
            if source_turn_token:
                self._swarm_handoff_turns.add(source_turn_token)
            return {
                "ok": True,
                "status": "already_queued",
                "session_key": parsed_key,
                "mode": effective_swarm_mode,
                "reply_in_thread": effective_in_thread,
                "message": (
                    "A Feishu Swarm launch is already queued for this chat/thread and will start "
                    "immediately after this turn completes. Finish this turn briefly now."
                ),
            }

        synthetic_msg = IncomingMessage(
            event_id=f"mcp_swarm_{uuid.uuid4().hex[:16]}",
            message_id=effective_msg_id,
            chat_id=feishu_chat_id,
            chat_type=chat_type,
            sender_open_id=resolved_sender_open_id,
            sender_type="user",
            msg_type="text",
            text=swarm_prompt,
            root_id=effective_root,
            parent_id=effective_root,
            thread_id=effective_root if (effective_in_thread and effective_root) else None,
        )

        tkey = self._timeline_key(feishu_chat_id, parsed_key, effective_in_thread)
        launch_seq = self._bump_timeline(tkey)
        done_future: asyncio.Future[None] = loop.create_future()
        done_future.add_done_callback(
            lambda f: f.exception() if not f.cancelled() else None
        )
        req = _SwarmLaunchRequest(
            session_key=parsed_key,
            msg=synthetic_msg,
            swarm_prompt=swarm_prompt,
            source_turn_token=(source_turn_token or "").strip(),
        )
        item = _QueuedWorkItem(
            payload=req,
            done_future=done_future,
            is_command=True,
            priority=True,
            queued_at=iso_utc(),
            arrival_seq=launch_seq,
            source="feishu",
        )

        if req.source_turn_token:
            self._swarm_handoff_turns.add(req.source_turn_token)

        was_busy = (
            parsed_key in self._running_chats
            or parsed_key in self._busy_sessions
            or parsed_key in self._active_cancels
        )
        queue.put_front(item)
        if not was_busy:
            await asyncio.sleep(0)

        mode = effective_swarm_mode
        self.store.append_audit_log(
            actor_open_id=resolved_sender_open_id or "mcp_swarm",
            chat_id=parsed_key,
            action="request_feishu_swarm",
            target=parsed_key,
            status="scheduled",
            detail={
                "mode": mode,
                "reply_in_thread": effective_in_thread,
                "preview": swarm_prompt[:140],
            },
        )
        return {
            "ok": True,
            "status": "scheduled_swarm_launch",
            "session_key": parsed_key,
            "mode": mode,
            "reply_in_thread": effective_in_thread,
            "task_preview": clean_body[:140],
            "note": (
                "Native Feishu Swarm launch is queued and will start immediately once this turn "
                "finishes (rendering the live '🐝 Swarm 正在启动...' interactive board card and "
                "auto collaboration graph in this chat/thread). Stop calling other tools now, "
                "briefly acknowledge in 1-2 sentences, and end this turn immediately."
            ),
        }

    async def steer_local_queue(self, chat_id: str) -> dict[str, Any]:
        """Promote queued user messages in `chat_id` and interrupt the active turn (local bridge)."""
        session_key = (chat_id or "").strip()
        status, count, detail = await self.steer_queued_messages(session_key, "")
        steered = status in ("steering", "promoted")
        queue = self._chat_queues.get(session_key)
        if steered and queue is not None and queue.receipt_card_msg_id:
            with contextlib.suppress(Exception):
                await asyncio.to_thread(
                    self.client.update_card_message,
                    queue.receipt_card_msg_id,
                    build_queued_resolved_card("steering", count=count, detail=detail),
                )
        return {
            "ok": True,
            "action": "steer",
            "steered": steered,
            "cleared": 0,
            "removed": False,
            "queue_length": queue.user_message_count() if queue is not None else 0,
        }

    async def clear_local_queue(self, chat_id: str) -> dict[str, Any]:
        """Clear all queued user messages in `chat_id` (local bridge)."""
        session_key = (chat_id or "").strip()
        cleared = await self.clear_queued_messages(session_key)
        queue = self._chat_queues.get(session_key)
        return {
            "ok": True,
            "action": "clear",
            "steered": False,
            "cleared": cleared,
            "removed": False,
            "queue_length": queue.user_message_count() if queue is not None else 0,
        }

    async def remove_local_queue_item(self, chat_id: str, item_id: str) -> dict[str, Any]:
        """Remove a specific queued user message by `item_id` from `chat_id` (local bridge)."""
        session_key = (chat_id or "").strip()
        clean_item_id = (item_id or "").strip()
        queue = self._chat_queues.get(session_key)
        if queue is None or not clean_item_id:
            return {
                "ok": False,
                "action": "remove",
                "steered": False,
                "cleared": 0,
                "removed": False,
                "queue_length": 0,
            }
        removed_item = queue.remove_user_message(clean_item_id)
        if removed_item is None:
            return {
                "ok": False,
                "action": "remove",
                "steered": False,
                "cleared": 0,
                "removed": False,
                "queue_length": queue.user_message_count(),
            }
        if not removed_item.done_future.done():
            removed_item.done_future.set_result(None)
        if queue.has_pending_user_messages():
            await self._refresh_or_dismiss_queued_receipt(
                session_key,
                queue,
                started_count=0,
            )
        else:
            await self._dismiss_queued_receipt_card(queue, status="cleared", count=1)
            await self._flush_deferred_notify(session_key)
        return {
            "ok": True,
            "action": "remove",
            "steered": False,
            "cleared": 0,
            "removed": True,
            "queue_length": queue.user_message_count(),
        }

    def get_local_sessions_state(self) -> dict[str, Any]:
        """Return non-blocking live orchestrator state for Agent Monitor polling."""
        running_chat_ids = sorted(
            self._running_chats | self._busy_sessions | set(self._active_swarm_sessions)
        )
        swarm_chat_ids = sorted(self._active_swarm_sessions.keys())
        queues: dict[str, list[dict[str, Any]]] = {}
        for session_key, queue in list(self._chat_queues.items()):
            items = queue.snapshot_user_messages()
            if items:
                queues[session_key] = items
        return {
            "ok": True,
            "running_chat_ids": running_chat_ids,
            "swarm_chat_ids": swarm_chat_ids,
            "queues": queues,
        }

    def _resolve_session_account(self, session: ChatSession) -> EffectiveAccountInfo:
        global_override = self.store.get_runtime_setting(DEFAULT_ACCOUNT_SETTING_KEY)
        return self.runtime_info.resolve_effective_account(
            session,
            global_default_override=global_override,
        )

    def _runner_accepts_param(self, param_name: str) -> bool:
        try:
            sig = inspect.signature(self.agy_runner.run_turn)
        except (TypeError, ValueError):
            return False
        return param_name in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )

    def _runner_accepts_binary(self) -> bool:
        return self._runner_accepts_param("binary")

    async def _send_swarm_graph_image(
        self,
        swarm_id: str,
        *,
        chat_id: str,
        reply_to_message_id: str | None = None,
        reply_in_thread: bool = False,
        timeline_key: str | None = None,
        report_error_card: bool = False,
    ) -> bool:
        """Render a high-DPI Swarm collaboration graph PNG and send it to Feishu chat/thread."""
        upload_fn = getattr(self.client, "upload_im_image", None)
        send_img_fn = getattr(self.client, "send_image_message", None)
        if not callable(upload_fn) or not callable(send_img_fn):
            if report_error_card:
                await asyncio.to_thread(
                    self.client.send_card_message,
                    chat_id,
                    build_error_card("无法发送协作图", "当前飞书客户端未实现图片上传/发送接口。"),
                    reply_to_message_id=reply_to_message_id,
                    reply_in_thread=reply_in_thread,
                )
            return False

        try:
            snap = await asyncio.to_thread(self.swarm_inspector.inspect_swarm, swarm_id, max_posts=20)
            if snap is None:
                if report_error_card:
                    await asyncio.to_thread(
                        self.client.send_card_message,
                        chat_id,
                        build_info_card("🐝 未找到 Swarm", f"未找到 `{swarm_id}` 的 Swarm 状态文件。"),
                        reply_to_message_id=reply_to_message_id,
                        reply_in_thread=reply_in_thread,
                    )
                return False
            png_bytes = await asyncio.to_thread(render_swarm_graph_png, snap)
            image_key = await asyncio.to_thread(upload_fn, png_bytes)
            await asyncio.to_thread(
                send_img_fn,
                chat_id,
                image_key,
                reply_to_message_id=reply_to_message_id or None,
                reply_in_thread=reply_in_thread,
            )
            if timeline_key:
                self._bump_timeline(timeline_key)
            return True
        except Exception as exc:
            logger.warning("Failed to render/send Swarm graph for %s: %s", swarm_id, exc)
            if report_error_card:
                with contextlib.suppress(Exception):
                    await asyncio.to_thread(
                        self.client.send_card_message,
                        chat_id,
                        build_error_card("生成 Swarm 协作图失败", str(exc)),
                        reply_to_message_id=reply_to_message_id,
                        reply_in_thread=reply_in_thread,
                    )
            return False

    def _cancel_swarm_board_watcher(self, card_msg_id: str | None) -> None:
        key = (card_msg_id or "").strip()
        if not key:
            return
        task = self._swarm_board_watchers.pop(key, None)
        if task is not None and not task.done():
            task.cancel()

    def _cancel_swarm_board_watcher_threadsafe(self, card_msg_id: str | None) -> None:
        key = (card_msg_id or "").strip()
        if not key:
            return
        task = self._swarm_board_watchers.pop(key, None)
        if task is None or task.done():
            return
        loop = self._loop
        if loop is not None and loop.is_running():
            running_same_loop = False
            with contextlib.suppress(RuntimeError):
                running_same_loop = asyncio.get_running_loop() is loop
            if running_same_loop:
                task.cancel()
            else:
                loop.call_soon_threadsafe(task.cancel)
        else:
            task.cancel()

    def _start_swarm_board_watcher(
        self,
        card_msg_id: str | None,
        swarm_id: str,
        *,
        initial_snapshot: Any | None = None,
        chat_id: str,
        reply_to_message_id: str = "",
        reply_in_thread: bool = False,
        menu_event: CardActionEvent | None = None,
    ) -> None:
        """Start a bounded background watcher that auto-refreshes a standalone Swarm board card."""
        key = (card_msg_id or "").strip()
        if not key or not swarm_id or self._stopping:
            return
        if initial_snapshot is not None and getattr(initial_snapshot, "status", None) == "completed":
            return
        loop = self._loop
        if loop is None or not loop.is_running():
            return

        def _spawn() -> None:
            if self._stopping:
                return
            existing = self._swarm_board_watchers.pop(key, None)
            if existing is not None and not existing.done():
                existing.cancel()
            for old_key, old_task in list(self._swarm_board_watchers.items()):
                if old_task.done():
                    self._swarm_board_watchers.pop(old_key, None)
            cap = max(1, self._max_active_swarm_board_watchers)
            while len(self._swarm_board_watchers) >= cap:
                oldest_key = next(iter(self._swarm_board_watchers))
                oldest_task = self._swarm_board_watchers.pop(oldest_key)
                if not oldest_task.done():
                    oldest_task.cancel()

            task = loop.create_task(
                self._watch_swarm_board_card(
                    card_msg_id=key,
                    swarm_id=swarm_id,
                    chat_id=chat_id,
                    reply_to_message_id=reply_to_message_id,
                    reply_in_thread=reply_in_thread,
                    menu_event=menu_event,
                ),
                name=f"swarm-board-watch-{key[:12]}",
            )
            self._swarm_board_watchers[key] = task

            def _cleanup(done_task: asyncio.Task[None], k: str = key) -> None:
                if self._swarm_board_watchers.get(k) is done_task:
                    self._swarm_board_watchers.pop(k, None)

            task.add_done_callback(_cleanup)

        running_same_loop = False
        with contextlib.suppress(RuntimeError):
            running_same_loop = asyncio.get_running_loop() is loop
        if running_same_loop:
            _spawn()
        else:
            loop.call_soon_threadsafe(_spawn)

    async def _watch_swarm_board_card(
        self,
        *,
        card_msg_id: str,
        swarm_id: str,
        chat_id: str,
        reply_to_message_id: str,
        reply_in_thread: bool,
        menu_event: CardActionEvent | None = None,
    ) -> None:
        started_at = time.monotonic()
        last_patch_ts = started_at
        last_fp = await asyncio.to_thread(self.swarm_inspector.get_swarm_fingerprint, swarm_id)
        consecutive_errors = 0
        cur_task = asyncio.current_task()
        try:
            while not self._stopping and self._swarm_board_watchers.get(card_msg_id) is cur_task:
                elapsed = time.monotonic() - started_at
                if elapsed >= self._swarm_board_watch_ttl_seconds:
                    snap = await asyncio.to_thread(
                        self.swarm_inspector.inspect_swarm,
                        swarm_id,
                        max_posts=20,
                    )
                    if (
                        snap is not None
                        and not self._stopping
                        and self._swarm_board_watchers.get(card_msg_id) is cur_task
                    ):
                        card = build_swarm_board_card(
                            snap,
                            chat_id=chat_id,
                            reply_to_message_id=reply_to_message_id,
                            reply_in_thread=reply_in_thread,
                            auto_refreshing=False,
                        )
                        if menu_event is not None:
                            card = self._wrap_with_menu_back(card, menu_event)
                        with contextlib.suppress(Exception):
                            await asyncio.to_thread(
                                self.client.update_card_message,
                                card_msg_id,
                                card,
                            )
                    return

                sleep_for = min(
                    self._swarm_board_poll_interval_seconds,
                    max(0.01, self._swarm_board_watch_ttl_seconds - elapsed),
                )
                await asyncio.sleep(sleep_for)
                if self._stopping or self._swarm_board_watchers.get(card_msg_id) is not cur_task:
                    return

                cur_fp = await asyncio.to_thread(
                    self.swarm_inspector.get_swarm_fingerprint,
                    swarm_id,
                )
                if cur_fp is None:
                    return
                now_mono = time.monotonic()
                fp_changed = cur_fp != last_fp
                heartbeat_due = (
                    self._swarm_board_heartbeat_seconds > 0
                    and (now_mono - last_patch_ts) >= self._swarm_board_heartbeat_seconds
                )
                if not fp_changed and not heartbeat_due:
                    continue
                last_fp = cur_fp

                snap = await asyncio.to_thread(
                    self.swarm_inspector.inspect_swarm,
                    swarm_id,
                    max_posts=20,
                )
                if snap is None:
                    return
                if self._stopping or self._swarm_board_watchers.get(card_msg_id) is not cur_task:
                    return

                is_terminal = snap.status == "completed"
                card = build_swarm_board_card(
                    snap,
                    chat_id=chat_id,
                    reply_to_message_id=reply_to_message_id,
                    reply_in_thread=reply_in_thread,
                    auto_refreshing=not is_terminal,
                )
                if menu_event is not None:
                    card = self._wrap_with_menu_back(card, menu_event)
                try:
                    await asyncio.to_thread(
                        self.client.update_card_message,
                        card_msg_id,
                        card,
                    )
                    last_patch_ts = time.monotonic()
                    consecutive_errors = 0
                except Exception as exc:
                    consecutive_errors += 1
                    logger.warning(
                        "Swarm board auto-refresh failed (%d/3) for %s: %s",
                        consecutive_errors,
                        card_msg_id,
                        exc,
                    )
                    if consecutive_errors >= 3:
                        return
                if is_terminal:
                    return
        except asyncio.CancelledError:
            return

    def _handle_swarm_card_action(
        self,
        event: CardActionEvent,
        action_raw: str,
    ) -> dict[str, Any]:
        """Handle interactive `swarm_refresh` / `swarm_open_board` / `swarm_graph` card buttons."""
        av = event.action_value
        swarm_id = str(av.get("swarm_id") or "").strip()
        chat_id = str(av.get("chat_id") or event.chat_id or "").strip()
        reply_to = str(av.get("reply_to_message_id") or "").strip()
        in_thread = bool(av.get("reply_in_thread", False))
        is_live_streaming = bool(av.get("live_streaming", False))
        if not swarm_id:
            return {"toast": {"type": "warning", "content": "无效的 Swarm 操作参数。"}}

        norm_id = swarm_id.lower()
        live_flusher = self._live_swarm_flushers.get(norm_id)

        if action_raw == "swarm_refresh":
            loop = self._loop
            if is_live_streaming and live_flusher is not None and loop is not None and loop.is_running():
                running_same_loop = False
                with contextlib.suppress(RuntimeError):
                    running_same_loop = asyncio.get_running_loop() is loop
                if running_same_loop:
                    loop.create_task(live_flusher())
                else:
                    fut = asyncio.run_coroutine_threadsafe(live_flusher(), loop)
                    try:
                        fut.result(timeout=1.5)
                    except concurrent.futures.TimeoutError:
                        logger.debug("Live swarm refresh flush still in progress for %s", swarm_id[:8])
                    except Exception as exc:
                        logger.warning("Live swarm refresh flush failed for %s: %s", swarm_id[:8], exc)
                snap = self.swarm_inspector.inspect_swarm(swarm_id, max_posts=20)
                if snap is not None:
                    return {
                        "toast": {
                            "type": "success",
                            "content": f"已刷新：{len(snap.members)} 成员 · {snap.working_count} 运行中 · {snap.total_posts} 留言",
                        }
                    }
                return {
                    "toast": {
                        "type": "info",
                        "content": "Swarm 正在初始化成员，已刷新当前进度…",
                    }
                }

            snap = self.swarm_inspector.inspect_swarm(swarm_id, max_posts=20)
            if snap is None:
                return {"toast": {"type": "warning", "content": f"未找到 Swarm `{swarm_id[:8]}`。"}}
            refreshed = build_swarm_board_card(
                snap,
                chat_id=chat_id,
                reply_to_message_id=reply_to,
                reply_in_thread=in_thread,
            )
            return {
                "toast": {
                    "type": "success",
                    "content": f"已刷新：{len(snap.members)} 成员 · {snap.working_count} 运行中 · {snap.total_posts} 留言",
                },
                "card": {"type": "raw", "data": refreshed},
            }

        snap = self.swarm_inspector.inspect_swarm(swarm_id, max_posts=20)
        if snap is None:
            if live_flusher is not None:
                return {
                    "toast": {
                        "type": "info",
                        "content": "Swarm 正在初始化中，待成员创建后即可生成协作图…",
                    }
                }
            return {"toast": {"type": "warning", "content": f"未找到 Swarm `{swarm_id[:8]}`。"}}

        if not chat_id:
            return {"toast": {"type": "warning", "content": "无法识别目标会话 chat_id，请直接发送 /swarm 命令。"}}

        if action_raw == "swarm_open_board":
            loop = self._loop
            can_watch = (
                snap.status != "completed"
                and loop is not None
                and loop.is_running()
                and not self._stopping
            )
            board_card = build_swarm_board_card(
                snap,
                chat_id=chat_id,
                reply_to_message_id=reply_to,
                reply_in_thread=in_thread,
                auto_refreshing=can_watch,
            )
            if loop is not None and loop.is_running():
                async def _send_and_watch_board() -> None:
                    sent_id = await asyncio.to_thread(
                        self.client.send_card_message,
                        chat_id,
                        board_card,
                        reply_to_message_id=reply_to or None,
                        reply_in_thread=in_thread and bool(reply_to),
                    )
                    if can_watch and sent_id:
                        self._start_swarm_board_watcher(
                            sent_id,
                            snap.swarm_id,
                            initial_snapshot=snap,
                            chat_id=chat_id,
                            reply_to_message_id=reply_to,
                            reply_in_thread=in_thread,
                        )

                fut = asyncio.run_coroutine_threadsafe(_send_and_watch_board(), loop)
                fut.add_done_callback(
                    lambda f: logger.warning("Failed to send Swarm board card: %s", f.exception())
                    if not f.cancelled() and f.exception() is not None
                    else None
                )
            else:
                self.client.send_card_message(
                    chat_id,
                    board_card,
                    reply_to_message_id=reply_to or None,
                    reply_in_thread=in_thread and bool(reply_to),
                )
            return {"toast": {"type": "success", "content": f"已发送 Swarm {snap.short_id} 看板"}}

        # action_raw == "swarm_graph"
        loop = self._loop
        if loop is not None and loop.is_running():
            fut = asyncio.run_coroutine_threadsafe(
                self._send_swarm_graph_image(
                    snap.swarm_id,
                    chat_id=chat_id,
                    reply_to_message_id=reply_to or None,
                    reply_in_thread=in_thread and bool(reply_to),
                    report_error_card=True,
                ),
                loop,
            )
            fut.add_done_callback(
                lambda f: logger.warning("Failed to send Swarm graph: %s", f.exception())
                if not f.cancelled() and f.exception() is not None
                else None
            )
            return {"toast": {"type": "info", "content": "📊 正在生成并发送分布式协作图…"}}

        ok = asyncio.run(
            self._send_swarm_graph_image(
                snap.swarm_id,
                chat_id=chat_id,
                reply_to_message_id=reply_to or None,
                reply_in_thread=in_thread and bool(reply_to),
                report_error_card=True,
            )
        )
        return {
            "toast": {
                "type": "success" if ok else "error",
                "content": "已发送分布式协作图" if ok else "生成分布式协作图失败",
            }
        }

    @staticmethod
    def _extract_menu_ctx(event: CardActionEvent) -> dict[str, Any]:
        av = event.action_value
        ctx: dict[str, Any] = {}
        for k in ("session_key", "feishu_chat_id", "reply_to_message_id", "requester_open_id"):
            val = str(av.get(k) or "").strip()
            if val:
                ctx[k] = val
        if av.get("reply_in_thread"):
            ctx["reply_in_thread"] = True
        if av.get("from_menu"):
            ctx["from_menu"] = True
        if av.get("from_p2p"):
            ctx["from_p2p"] = True
        return ctx

    def _wrap_with_menu_back(self, card: dict[str, Any], event: CardActionEvent) -> dict[str, Any]:
        av = event.action_value
        session_key = str(av.get("session_key") or "").strip()
        if not session_key or not av.get("from_menu"):
            return card
        feishu_chat_id = str(av.get("feishu_chat_id") or "").strip() or session_key.split("::thread::", 1)[0]
        reply_to = str(av.get("reply_to_message_id") or "").strip() or None
        reply_in_thread = bool(av.get("reply_in_thread"))
        requester = str(av.get("requester_open_id") or "").strip() or event.operator_open_id
        return append_back_to_menu_button(
            card,
            session_key=session_key,
            feishu_chat_id=feishu_chat_id,
            reply_to_message_id=reply_to,
            reply_in_thread=reply_in_thread,
            requester_open_id=requester,
            from_p2p=bool(av.get("from_p2p")),
        )

    def _handle_switch_account_card_action(self, event: CardActionEvent) -> dict[str, Any]:
        """Synchronously handle 1-tap `switch_account` button clicks on `/account` & `/usage all` cards."""
        session_key = str(event.action_value.get("session_key") or "").strip()
        target_account = str(event.action_value.get("account") or "").strip()
        expected_requester = str(event.action_value.get("requester_open_id") or "").strip()
        source_card = str(event.action_value.get("source_card") or "accounts").strip().lower()
        scope = str(event.action_value.get("scope") or "session").strip().lower()

        if not session_key or not target_account:
            return {"toast": {"type": "warning", "content": "无效的账号切换参数。"}}
        if expected_requester and expected_requester != event.operator_open_id:
            return {"toast": {"type": "error", "content": "仅原消息发起人可以切换该会话账号。"}}

        try:
            chosen = self.runtime_info.resolve_account_choice(target_account)
        except FeishuAgentError as exc:
            return {"toast": {"type": "error", "content": str(exc)}}

        session = self._ensure_session(session_key)
        if scope == "global":
            self.store.set_runtime_setting(DEFAULT_ACCOUNT_SETTING_KEY, chosen.name)
            updated = session
            # If this session had an explicit override matching the new global default, clear it to keep inheritance clean
            if session.account_override and session.account_override.lower() == chosen.name.lower():
                updated = session.model_copy(update={"account_override": None})
                self.store.upsert_session(updated)
            self.store.append_audit_log(
                actor_open_id=event.operator_open_id,
                chat_id=session_key,
                action="card_account_switch",
                target=chosen.name,
                status="ok",
                detail={"scope": "global", "binary": chosen.binary, "label": chosen.label},
            )
            if updated.account_override and updated.account_override.lower() != chosen.name.lower():
                toast_msg = (
                    f"全局默认已设为 {chosen.compact_label}"
                    f"（本对话仍单独指定 {updated.account_override}，可点上方按钮切换）"
                )
            else:
                toast_msg = f"全局默认账号已热切换为 {chosen.compact_label}（免重启生效）"
        else:
            updated = session.model_copy(update={"account_override": chosen.name})
            self.store.upsert_session(updated)
            self.store.append_audit_log(
                actor_open_id=event.operator_open_id,
                chat_id=session_key,
                action="card_account_switch",
                target=chosen.name,
                status="ok",
                detail={"scope": "session", "binary": chosen.binary, "label": chosen.label},
            )
            toast_msg = f"已切换当前对话账号为 {chosen.compact_label}（免重启生效）"

        if source_card == "usage_all":
            return {"toast": {"type": "success", "content": toast_msg}}

        global_override = self.store.get_runtime_setting(DEFAULT_ACCOUNT_SETTING_KEY)
        accounts = self.runtime_info.list_accounts()
        effective_acct = self.runtime_info.resolve_effective_account(
            updated,
            global_default_override=global_override,
        )
        menu_ctx = self._extract_menu_ctx(event) if event.action_value.get("from_menu") else None
        refreshed_card = build_accounts_card(
            effective_account=effective_acct,
            accounts=accounts,
            config_default_binary=self.settings.agy.binary,
            global_default_override=global_override,
            session_key=session_key,
            requester_open_id=event.operator_open_id,
            menu_ctx=menu_ctx,
        )
        refreshed_card = self._wrap_with_menu_back(refreshed_card, event)
        return {
            "toast": {"type": "success", "content": toast_msg},
            "card": {"type": "raw", "data": refreshed_card},
        }

    def _handle_switch_model_card_action(self, event: CardActionEvent) -> dict[str, Any]:
        """Synchronously handle model dropdown selection on `/model` card."""
        session_key = str(event.action_value.get("session_key") or "").strip()
        expected_requester = str(event.action_value.get("requester_open_id") or "").strip()
        selected = (event.option or "").strip()

        if not session_key or not selected:
            return {"toast": {"type": "warning", "content": "无效的模型切换参数。"}}
        if expected_requester and expected_requester != event.operator_open_id:
            return {"toast": {"type": "error", "content": "仅原消息发起人可以切换该会话模型。"}}

        session = self._ensure_session(session_key)
        effective_acct = self._resolve_session_account(session)
        cached_models = self.runtime_info.get_cached_models(binary=effective_acct.binary)

        if selected == "__default__":
            updated = session.model_copy(update={"model_override": None})
            self.store.upsert_session(updated)
            self.store.append_audit_log(
                actor_open_id=event.operator_open_id,
                chat_id=session_key,
                action="card_model_switch",
                target="default",
                status="ok",
                detail={"scope": "session_reset"},
            )
            toast_msg = "已恢复当前对话为默认模型"
        else:
            try:
                canonical_id, display_name = self.runtime_info.resolve_model_choice(
                    selected,
                    models=cached_models,
                )
            except FeishuAgentError as exc:
                return {"toast": {"type": "error", "content": str(exc)}}
            updated = session.model_copy(update={"model_override": canonical_id})
            self.store.upsert_session(updated)
            self.store.append_audit_log(
                actor_open_id=event.operator_open_id,
                chat_id=session_key,
                action="card_model_switch",
                target=canonical_id,
                status="ok",
                detail={"display_name": display_name or ""},
            )
            toast_msg = f"当前对话模型已切换为 {display_name or canonical_id}"

        global_override = self.store.get_runtime_setting(DEFAULT_ACCOUNT_SETTING_KEY)
        snapshot = self.runtime_info.inspect_context(
            updated,
            models=cached_models,
            global_account_override=global_override,
        )
        cli_default = self.runtime_info.read_cli_default_model(account_name=effective_acct.name)
        menu_ctx = self._extract_menu_ctx(event) if event.action_value.get("from_menu") else None
        refreshed_card = build_models_card(
            effective_model=snapshot.effective_model,
            config_model=self.settings.agy.model,
            cli_default_model=cli_default,
            models=cached_models,
            session_key=session_key,
            requester_open_id=event.operator_open_id,
            menu_ctx=menu_ctx,
        )
        refreshed_card = self._wrap_with_menu_back(refreshed_card, event)
        return {
            "toast": {"type": "success", "content": toast_msg},
            "card": {"type": "raw", "data": refreshed_card},
        }

    def _handle_menu_back_card_action(self, event: CardActionEvent) -> dict[str, Any]:
        """Return an open sub-card back to the `/` interactive command palette."""
        av = event.action_value
        session_key = str(av.get("session_key") or "").strip()
        expected_requester = str(av.get("requester_open_id") or "").strip()
        if not session_key:
            return {"toast": {"type": "warning", "content": "无效的会话参数。"}}
        if expected_requester and expected_requester != event.operator_open_id:
            return {"toast": {"type": "error", "content": "仅原消息发起人可以操作此面板。"}}

        self._cancel_swarm_board_watcher_threadsafe(event.open_message_id)

        session = self._ensure_session(session_key)
        feishu_chat_id = str(av.get("feishu_chat_id") or "").strip() or session_key.split("::thread::", 1)[0]
        reply_to = str(av.get("reply_to_message_id") or "").strip() or None
        reply_in_thread = bool(av.get("reply_in_thread"))
        is_grp = (
            False
            if av.get("from_p2p")
            else (
                "::thread::" in session_key
                or reply_in_thread
                or self._chat_types.get(feishu_chat_id) == "group"
                or feishu_chat_id in self.settings.feishu.groups
                or bool(self.store.get_group_policy_override(feishu_chat_id))
            )
        )
        op_perms = self._resolve_member_permissions(
            event.operator_open_id,
            chat_id=feishu_chat_id,
            chat_type="group" if is_grp else "p2p",
        )
        menu_card = self.command_handler.build_menu_card_sync(
            chat_id=session_key,
            sender_open_id=event.operator_open_id,
            session=session,
            active_running=self._is_session_running(session_key),
            feishu_chat_id=feishu_chat_id,
            reply_to_message_id=reply_to,
            reply_in_thread=reply_in_thread,
            queue_count=len(self.list_queued_messages(session_key)),
            is_group=is_grp,
            can_admin=bool(op_perms is not None and op_perms.can_admin_commands),
        )
        return {
            "toast": {"type": "info", "content": "已返回快捷指令面板"},
            "card": {"type": "raw", "data": menu_card},
        }

    async def _deliver_async_menu_card(
        self,
        *,
        event: CardActionEvent,
        build_fn: Any,
    ) -> None:
        """Compute a potentially slow menu sub-card in a worker thread and patch/send it."""
        try:
            card = await asyncio.to_thread(build_fn)
            card = self._wrap_with_menu_back(card, event)
        except Exception as exc:
            logger.exception("Async menu card builder failed")
            card = self._wrap_with_menu_back(
                build_error_card("执行快捷命令失败", str(exc)),
                event,
            )

        msg_id = (event.open_message_id or "").strip()
        if msg_id:
            try:
                await asyncio.to_thread(self.client.update_card_message, msg_id, card)
                return
            except Exception as exc:
                logger.warning("Failed to patch async menu card %s (falling back to send): %s", msg_id, exc)

        av = event.action_value
        session_key = str(av.get("session_key") or "").strip()
        feishu_chat_id = str(av.get("feishu_chat_id") or "").strip() or session_key.split("::thread::", 1)[0]
        reply_to = str(av.get("reply_to_message_id") or "").strip() or None
        reply_in_thread = bool(av.get("reply_in_thread"))
        if feishu_chat_id:
            await asyncio.to_thread(
                self.client.send_card_message,
                feishu_chat_id,
                card,
                reply_to_message_id=reply_to if reply_in_thread else None,
                reply_in_thread=reply_in_thread,
            )

    def _schedule_async_menu_card(
        self,
        *,
        event: CardActionEvent,
        loading_title: str,
        loading_body: str,
        toast_text: str,
        build_fn: Any,
    ) -> dict[str, Any]:
        loop = self._loop
        if loop is not None and loop.is_running():
            fut = asyncio.run_coroutine_threadsafe(
                self._deliver_async_menu_card(event=event, build_fn=build_fn),
                loop,
            )
            fut.add_done_callback(
                lambda f: logger.exception("Async menu task failed", exc_info=f.exception())
                if not f.cancelled() and f.exception() is not None
                else None
            )
            loading_card = self._wrap_with_menu_back(
                build_info_card(loading_title, loading_body, template="wathet"),
                event,
            )
            return {
                "toast": {"type": "info", "content": toast_text},
                "card": {"type": "raw", "data": loading_card},
            }

        # Fallback when invoked synchronously without a running event loop (e.g. unit tests)
        try:
            card = self._wrap_with_menu_back(build_fn(), event)
        except Exception as exc:
            card = self._wrap_with_menu_back(build_error_card("执行快捷命令失败", str(exc)), event)
        return {
            "toast": {"type": "info", "content": toast_text},
            "card": {"type": "raw", "data": card},
        }

    def _handle_menu_exec_card_action(
        self,
        event: CardActionEvent,
        *,
        operator_perms: EffectivePermissions | None = None,
    ) -> dict[str, Any]:
        """Handle clicks on any button inside the `/` interactive command palette."""
        av = event.action_value
        session_key = str(av.get("session_key") or "").strip()
        expected_requester = str(av.get("requester_open_id") or "").strip()
        menu_cmd = str(av.get("menu_cmd") or "").strip().lower()

        if not session_key or not menu_cmd:
            return {"toast": {"type": "warning", "content": "无效的快捷命令参数。"}}
        if expected_requester and expected_requester != event.operator_open_id:
            return {"toast": {"type": "error", "content": "仅原消息发起人可以操作此面板。"}}

        feishu_chat_id = str(av.get("feishu_chat_id") or "").strip() or session_key.split("::thread::", 1)[0]
        if operator_perms is not None:
            if menu_cmd in ("account", "model", "usage_all", "compact", "new", "group", "role") and not operator_perms.can_admin_commands:
                return {"toast": {"type": "error", "content": "仅管理员可执行此操作。"}}
            if menu_cmd == "goals" and not operator_perms.can_manage_goals:
                return {"toast": {"type": "error", "content": "您没有查看/管理目标监督任务的权限。"}}
            if menu_cmd == "swarm" and not operator_perms.can_use_swarm:
                return {"toast": {"type": "error", "content": "您没有使用 Swarm 的权限。"}}
            if menu_cmd == "convs" and not operator_perms.can_use_local_conversations:
                return {"toast": {"type": "error", "content": "您没有查看本机跨会话对话的权限。"}}
            if menu_cmd == "cancel":
                running_owner = self._running_turn_owners.get(session_key)
                if running_owner and running_owner != event.operator_open_id and not operator_perms.can_admin_commands:
                    return {"toast": {"type": "error", "content": "仅管理员或当前任务发起人可以中断任务。"}}

        self._cancel_swarm_board_watcher_threadsafe(event.open_message_id)

        session = self._ensure_session(session_key)
        global_override = self.store.get_runtime_setting(DEFAULT_ACCOUNT_SETTING_KEY)
        active_running = self._is_session_running(session_key)
        menu_ctx = self._extract_menu_ctx(event)

        if menu_cmd == "group":
            is_p2p_menu = bool(av.get("from_p2p")) or not (
                "::thread::" in session_key
                or bool(av.get("reply_in_thread"))
                or self._chat_types.get(feishu_chat_id) == "group"
                or feishu_chat_id in self.settings.feishu.groups
                or bool(self.store.get_group_policy_override(feishu_chat_id))
            )
            if is_p2p_menu:
                menu_ctx["from_p2p"] = True
                card = self.command_handler.build_managed_groups_card_sync(
                    actor_open_id=event.operator_open_id,
                    menu_ctx=menu_ctx,
                )
                return {
                    "toast": {"type": "info", "content": "已打开跨群权限与文件范围管理"},
                    "card": {"type": "raw", "data": self._wrap_with_menu_back(card, event)},
                }
            card = self.command_handler.build_group_policy_card_sync(
                feishu_chat_id,
                menu_ctx=menu_ctx,
            )
            return {
                "toast": {"type": "info", "content": "已打开群组策略配置"},
                "card": {"type": "raw", "data": self._wrap_with_menu_back(card, event)},
            }

        if menu_cmd == "role":
            card = self.command_handler.build_group_members_card_sync(
                feishu_chat_id,
                menu_ctx=menu_ctx,
            )
            return {
                "toast": {"type": "info", "content": "已打开群成员权限管理"},
                "card": {"type": "raw", "data": self._wrap_with_menu_back(card, event)},
            }

        if menu_cmd == "status":
            pending = self.store.list_pending_approvals(session_key)
            session_goals = self.store.list_goal_tasks(
                session_key=session_key,
                statuses=("active", "paused"),
                limit=1,
            )
            snapshot = self.runtime_info.inspect_context(
                session,
                pending_count=len(pending),
                active_running=active_running,
                global_account_override=global_override,
            )
            card = build_status_card(
                session,
                settings=self.settings,
                pending_count=len(pending),
                active_running=active_running,
                context_snapshot=snapshot,
                effective_model=snapshot.effective_model,
                effective_account=snapshot.effective_account,
                active_goal=session_goals[0] if session_goals else None,
            )
            return {
                "toast": {"type": "info", "content": "已刷新当前对话状态"},
                "card": {"type": "raw", "data": self._wrap_with_menu_back(card, event)},
            }

        if menu_cmd == "context":
            pending = self.store.list_pending_approvals(session_key)
            snapshot = self.runtime_info.inspect_context(
                session,
                pending_count=len(pending),
                active_running=active_running,
                global_account_override=global_override,
            )
            card = build_context_card(snapshot, external_target=False)
            return {
                "toast": {"type": "info", "content": "已查看上下文详情"},
                "card": {"type": "raw", "data": self._wrap_with_menu_back(card, event)},
            }

        if menu_cmd == "queue":
            messages = self.list_queued_messages(session_key)
            card = build_queue_list_card(
                messages,
                session_key=session_key,
                requester_open_id=event.operator_open_id,
                merge_enabled=self.settings.feishu.queue_merge_messages,
                active_running=active_running,
            )
            return {
                "toast": {"type": "info", "content": f"待执行队列：{len(messages)} 条"},
                "card": {"type": "raw", "data": self._wrap_with_menu_back(card, event)},
            }

        if menu_cmd == "account":
            accounts = self.runtime_info.list_accounts()
            effective_acct = self.runtime_info.resolve_effective_account(
                session,
                global_default_override=global_override,
            )
            card = build_accounts_card(
                effective_account=effective_acct,
                accounts=accounts,
                config_default_binary=self.settings.agy.binary,
                global_default_override=global_override,
                session_key=session_key,
                requester_open_id=event.operator_open_id,
                menu_ctx=menu_ctx,
            )
            return {
                "toast": {"type": "info", "content": f"当前账号：{effective_acct.compact_label}"},
                "card": {"type": "raw", "data": self._wrap_with_menu_back(card, event)},
            }

        if menu_cmd == "model":
            effective_acct = self.runtime_info.resolve_effective_account(
                session,
                global_default_override=global_override,
            )
            cached_models = self.runtime_info.get_cached_models(binary=effective_acct.binary)
            if cached_models:
                snapshot = self.runtime_info.inspect_context(
                    session,
                    models=cached_models,
                    global_account_override=global_override,
                )
                cli_default = self.runtime_info.read_cli_default_model(account_name=effective_acct.name)
                card = build_models_card(
                    effective_model=snapshot.effective_model,
                    config_model=self.settings.agy.model,
                    cli_default_model=cli_default,
                    models=cached_models,
                    session_key=session_key,
                    requester_open_id=event.operator_open_id,
                    menu_ctx=menu_ctx,
                )
                return {
                    "toast": {"type": "info", "content": "已打开模型选择面板"},
                    "card": {"type": "raw", "data": self._wrap_with_menu_back(card, event)},
                }

            def _fetch_models_card() -> dict[str, Any]:
                models = []
                fetch_error: str | None = None
                try:
                    models = self.runtime_info.list_models_for_account(binary=effective_acct.binary)
                except FeishuAgentError as exc:
                    fetch_error = str(exc)
                snap = self.runtime_info.inspect_context(
                    session,
                    models=models,
                    global_account_override=global_override,
                )
                cli_def = self.runtime_info.read_cli_default_model(account_name=effective_acct.name)
                return build_models_card(
                    effective_model=snap.effective_model,
                    config_model=self.settings.agy.model,
                    cli_default_model=cli_def,
                    models=models,
                    fetch_error=fetch_error,
                    session_key=session_key,
                    requester_open_id=event.operator_open_id,
                    menu_ctx=menu_ctx,
                )

            return self._schedule_async_menu_card(
                event=event,
                loading_title="🧠 正在获取可用模型列表...",
                loading_body="正在向 `agy` 查询当前账号可用模型，完成后本卡片将自动更新。",
                toast_text="正在拉取模型列表…",
                build_fn=_fetch_models_card,
            )

        if menu_cmd == "usage_all":
            effective_acct = self.runtime_info.resolve_effective_account(
                session,
                global_default_override=global_override,
            )

            def _fetch_all_usage_card() -> dict[str, Any]:
                entries = self.runtime_info.get_all_usage()
                return build_all_usage_card(
                    entries,
                    effective_account=effective_acct,
                    session_key=session_key,
                    requester_open_id=event.operator_open_id,
                    menu_ctx=menu_ctx,
                )

            return self._schedule_async_menu_card(
                event=event,
                loading_title="📈 正在并发查询全部账号配额...",
                loading_body="正在查询本机所有 `agy` 账号的剩余配额，完成后本卡片将自动刷新。",
                toast_text="正在查询全部账号配额…",
                build_fn=_fetch_all_usage_card,
            )

        if menu_cmd == "goals":
            active_or_paused = self.store.list_goal_tasks(statuses=("active", "paused"), limit=20)
            goals = active_or_paused or self.store.list_goal_tasks(limit=10)
            card = build_goal_list_card(goals, current_session_key=session_key)
            return {
                "toast": {"type": "info", "content": f"已查看目标与定时任务（{len(goals)} 项）"},
                "card": {"type": "raw", "data": self._wrap_with_menu_back(card, event)},
            }

        if menu_cmd == "convs":
            def _fetch_convs_card() -> dict[str, Any]:
                resp = self.command_handler._handle_conv_list(session=session, query="")
                return resp.card or build_info_card("💬 本机 Antigravity 对话", "暂无本机对话。")

            return self._schedule_async_menu_card(
                event=event,
                loading_title="💬 正在读取本机 Antigravity 对话...",
                loading_body="正在扫描本机活跃对话列表，完成后本卡片将自动更新。",
                toast_text="正在读取本机对话列表…",
                build_fn=_fetch_convs_card,
            )

        if menu_cmd == "new":
            old_conv_id = (session.agy_conversation_id or "").strip() or None
            self.store.clear_session_conversation(session_key)
            self._prompt_slim_states.pop(session_key, None)
            effective_acct = self.runtime_info.resolve_effective_account(
                session,
                global_default_override=global_override,
            )
            if old_conv_id and self._loop is not None and self._loop.is_running():
                def _schedule_invalidate(
                    b: str = effective_acct.binary,
                    cid: str = old_conv_id,
                ) -> None:
                    task = self._loop.create_task(  # type: ignore[union-attr]
                        self._invalidate_warm_acp_session(b, cid),
                        name=f"acp-evict-{cid[:8]}",
                    )
                    self._bg_tasks.add(task)
                    task.add_done_callback(self._on_bg_task_done)

                self._loop.call_soon_threadsafe(_schedule_invalidate)
            card = build_info_card(
                "🆕 已开启新对话",
                (
                    "已清空当前对话的 Antigravity 上下文。\n\n"
                    f"- 当前账号：{effective_acct.markdown_label}（{effective_acct.source}）\n"
                    f"- 当前工作区：`{session.workspace_name}`\n"
                    f"- 默认文档：`{session.doc_alias or '(未设置)'}`"
                ),
                template="green",
            )
            return {
                "toast": {"type": "success", "content": "已清空当前对话上下文"},
                "card": {"type": "raw", "data": self._wrap_with_menu_back(card, event)},
            }

        if menu_cmd == "cancel":
            if self.request_cancel_turn(session_key):
                card = build_info_card(
                    "🛑 正在中断当前任务",
                    "已向正在运行的 Antigravity 任务发送取消信号，请稍候。",
                    template="orange",
                )
                return {
                    "toast": {"type": "warning", "content": "已发送中断信号"},
                    "card": {"type": "raw", "data": self._wrap_with_menu_back(card, event)},
                }
            card = build_info_card(
                "ℹ️ 当前无运行中任务",
                "本话题/会话当前没有正在执行的任务。",
                template="grey",
            )
            return {
                "toast": {"type": "info", "content": "当前没有运行中的任务"},
                "card": {"type": "raw", "data": self._wrap_with_menu_back(card, event)},
            }

        if menu_cmd == "compact":
            if not session.agy_conversation_id:
                card = build_info_card(
                    "🗜️ 暂无可压缩的上下文",
                    "当前对话尚未绑定会话 ID（还没开始聊过），无需执行上下文压缩。",
                )
                return {
                    "toast": {"type": "info", "content": "当前对话暂无可压缩的上下文"},
                    "card": {"type": "raw", "data": self._wrap_with_menu_back(card, event)},
                }
            if self._is_session_running(session_key) or session_key in self._busy_sessions:
                return {
                    "toast": {
                        "type": "warning",
                        "content": "当前对话正在执行任务，请等待完成或先点击中断后再压缩。",
                    }
                }
            feishu_chat_id = str(av.get("feishu_chat_id") or "").strip() or session_key.split("::thread::", 1)[0]
            reply_to = str(av.get("reply_to_message_id") or "").strip() or (
                session_key.split("::thread::", 1)[1] if "::thread::" in session_key else ""
            )
            thread_anchor = (
                session_key.split("::thread::", 1)[1] if "::thread::" in session_key else None
            )
            is_group_session = bool(
                "::thread::" in session_key
                or av.get("reply_in_thread")
                or self._chat_types.get(feishu_chat_id) == "group"
                or feishu_chat_id in self.settings.feishu.groups
                or bool(self.store.get_group_policy_override(feishu_chat_id))
            )
            synthetic_msg = IncomingMessage(
                event_id=f"menu_compact_{int(time.time() * 1000)}",
                message_id=reply_to or event.open_message_id or "menu_compact",
                chat_id=feishu_chat_id,
                chat_type="group" if is_group_session else "p2p",
                sender_open_id=event.operator_open_id,
                msg_type="text",
                text="/compact",
                root_id=thread_anchor,
                thread_id=thread_anchor,
            )
            loop = self._loop
            if loop is not None and loop.is_running():
                conv_id = session.agy_conversation_id

                def _enqueue_compact() -> None:
                    queue = self._get_or_start_chat_queue(session_key)
                    fut: asyncio.Future[None] = loop.create_future()
                    queue.put_back(
                        _QueuedWorkItem(
                            payload=synthetic_msg,
                            done_future=fut,
                            is_command=True,
                            priority=False,
                            queued_at=iso_utc(),
                        )
                    )

                loop.call_soon_threadsafe(_enqueue_compact)
                card = build_info_card(
                    "🗜️ 已启动上下文压缩",
                    f"正在对当前对话 (`{conv_id[:12]}…`) 执行 `/compact`，进度与结果将发送到当前话题。",
                    template="blue",
                )
                return {
                    "toast": {"type": "success", "content": "已启动上下文压缩"},
                    "card": {"type": "raw", "data": self._wrap_with_menu_back(card, event)},
                }
            return {"toast": {"type": "warning", "content": "后台循环未就绪，请直接发送 /compact。"}}

        if menu_cmd == "swarm":
            feishu_chat_id = str(av.get("feishu_chat_id") or "").strip() or session_key.split("::thread::", 1)[0]
            reply_to = str(av.get("reply_to_message_id") or "").strip()
            in_thread = bool(av.get("reply_in_thread", False))
            own_snap = (
                self.swarm_inspector.inspect_swarm(session.agy_conversation_id)
                if session.agy_conversation_id
                else None
            )
            if own_snap is not None:
                can_watch = (
                    own_snap.status != "completed"
                    and bool(event.open_message_id)
                    and self._loop is not None
                    and self._loop.is_running()
                    and not self._stopping
                )
                card = build_swarm_board_card(
                    own_snap,
                    chat_id=feishu_chat_id,
                    reply_to_message_id=reply_to,
                    reply_in_thread=in_thread,
                    auto_refreshing=can_watch,
                )
                if can_watch:
                    self._start_swarm_board_watcher(
                        event.open_message_id,
                        own_snap.swarm_id,
                        initial_snapshot=own_snap,
                        chat_id=feishu_chat_id,
                        reply_to_message_id=reply_to,
                        reply_in_thread=in_thread,
                        menu_event=event,
                    )
                return {
                    "toast": {"type": "info", "content": f"已打开当前 Swarm {own_snap.short_id}"},
                    "card": {"type": "raw", "data": self._wrap_with_menu_back(card, event)},
                }
            swarms = self.swarm_inspector.list_swarms(limit=12)
            card = build_swarm_list_card(
                swarms,
                current_conversation_id=session.agy_conversation_id,
            )
            return {
                "toast": {"type": "info", "content": f"已加载 Swarm 列表（共 {len(swarms)} 个）"},
                "card": {"type": "raw", "data": self._wrap_with_menu_back(card, event)},
            }

        if menu_cmd == "help":
            return {
                "toast": {"type": "info", "content": "已打开命令帮助"},
                "card": {"type": "raw", "data": self._wrap_with_menu_back(build_help_card(), event)},
            }

        return {"toast": {"type": "warning", "content": f"暂不支持的快捷操作：{menu_cmd}"}}

    def _handle_queue_steer_card_action(self, event: CardActionEvent) -> dict[str, Any]:
        """Synchronously handle the `⚡ 立刻插话` button click on queued receipt / `/queue` cards."""
        session_key = str(event.action_value.get("session_key") or "").strip()
        expected_requester = str(event.action_value.get("requester_open_id") or "").strip()
        if not session_key:
            return {"toast": {"type": "warning", "content": "无效的排队插话参数。"}}
        if expected_requester and expected_requester != event.operator_open_id:
            return {"toast": {"type": "error", "content": "仅原消息发起人可以触发立刻插话。"}}

        coro = self.steer_queued_messages(session_key, event.operator_open_id)
        try:
            loop = self._loop
            if loop is not None and loop.is_running():
                fut = asyncio.run_coroutine_threadsafe(coro, loop)
                status, count, detail = fut.result(timeout=_CARD_CALLBACK_TIMEOUT_SECONDS)
            else:
                status, count, detail = asyncio.run(coro)
        except Exception:
            logger.exception("Failed to handle queue_steer card action for %s", session_key)
            return {"toast": {"type": "error", "content": "立刻插话失败，请稍后重试或发送 `/now`。"}}

        if status == "forbidden":
            return {"toast": {"type": "error", "content": detail}}
        if status == "empty":
            return {
                "toast": {"type": "info", "content": detail},
                "card": {"type": "raw", "data": build_queued_resolved_card("empty")},
            }
        return {
            "toast": {"type": "success", "content": detail},
            "card": {
                "type": "raw",
                "data": build_queued_resolved_card("steering", count=count, detail=detail),
            },
        }

    async def _handle_steer_command(
        self,
        normalized_msg: IncomingMessage,
        session_key: str,
        loop: asyncio.AbstractEventLoop,
        *,
        arrival_seq: int | None = None,
        permissions: EffectivePermissions | None = None,
    ) -> None:
        """Handle out-of-band `/now [instruction]` and `/steer [instruction]` commands."""
        steer_text = _strip_leading_command(normalized_msg.text)
        in_thread = self._should_reply_in_thread(normalized_msg)
        tkey = self._timeline_key(normalized_msg.chat_id, session_key, in_thread)

        steer_perms = self._resolve_msg_execution_permissions(normalized_msg, permissions)
        is_admin_steer = steer_perms is not None and (
            steer_perms.is_admin or steer_perms.can_admin_commands
        )

        # Prevent non-admins from interrupting or steering another user's running turn or active ACP Swarm
        running_owner = self._running_turn_owners.get(session_key)
        if (
            (running_owner and running_owner != normalized_msg.sender_open_id and not is_admin_steer)
            or (session_key in self._active_swarm_sessions and not is_admin_steer)
        ):
            await asyncio.to_thread(
                self.client.send_card_message,
                normalized_msg.chat_id,
                build_error_card("无权打断当前任务", "仅管理员或当前任务发起人可以打断并立刻插话。"),
                reply_to_message_id=normalized_msg.message_id or None,
                reply_in_thread=in_thread,
            )
            self._bump_timeline(tkey)
            return

        # Bare `/now` or `/steer` promotes already-queued messages (text equivalent of `⚡ 立刻插话`)
        if not steer_text and not normalized_msg.attachments:
            status, count, detail = await self.steer_queued_messages(
                session_key,
                normalized_msg.sender_open_id,
            )
            if status == "empty":
                await asyncio.to_thread(
                    self.client.send_card_message,
                    normalized_msg.chat_id,
                    build_info_card(
                        "📥 待执行队列为空",
                        "当前没有排队中的消息。\n\n发送 `/now <新指令>`（或 `/steer <新指令>`）可直接打断当前回合、保留上下文并立刻插话执行。",
                    ),
                    reply_to_message_id=normalized_msg.message_id or None,
                    reply_in_thread=in_thread,
                )
                self._bump_timeline(tkey)
                return
            if status == "forbidden":
                await asyncio.to_thread(
                    self.client.send_card_message,
                    normalized_msg.chat_id,
                    build_error_card("无权操作", detail),
                    reply_to_message_id=normalized_msg.message_id or None,
                    reply_in_thread=in_thread,
                )
                self._bump_timeline(tkey)
                return
            queue = self._chat_queues.get(session_key)
            if queue is not None and queue.receipt_card_msg_id:
                try:
                    await asyncio.to_thread(
                        self.client.update_card_message,
                        queue.receipt_card_msg_id,
                        build_queued_resolved_card("steering", count=count, detail=detail),
                    )
                except Exception as exc:
                    logger.warning("Failed to update receipt card on /now: %s", exc)
            else:
                await asyncio.to_thread(
                    self.client.send_card_message,
                    normalized_msg.chat_id,
                    build_queued_resolved_card("steering", count=count, detail=detail),
                    reply_to_message_id=normalized_msg.message_id or None,
                    reply_in_thread=in_thread,
                )
                self._bump_timeline(tkey)
            return

        # `/now <instruction>` during a live ACP Swarm: wake coordinator directly without killing workers (unrestricted admin-only)
        active_sw_steer = self._active_swarm_sessions.get(session_key)
        if (
            active_sw_steer is not None
            and is_admin_steer
            and (steer_text or normalized_msg.attachments)
            and self._can_use_unrestricted_acp_swarm(
                chat_id=normalized_msg.chat_id,
                chat_type=normalized_msg.chat_type,
                session_workspace_name=active_sw_steer.workspace_name,
                permissions=steer_perms,
            )
        ):
            followup_msg = normalized_msg.model_copy(update={"text": steer_text})
            routed = await self._handle_swarm_followup(
                session_key,
                followup_msg,
                arrival_seq=arrival_seq,
                permissions=steer_perms,
            )
            if routed:
                return

        # `/now <instruction>`: priority-enqueue at front & interrupt any running turn
        steer_msg = normalized_msg.model_copy(update={"text": steer_text})
        done_future: asyncio.Future[None] = loop.create_future()
        queue = self._get_or_start_chat_queue(session_key)
        was_running = session_key in self._active_cancels
        queue.put_front(
            _QueuedWorkItem(
                payload=steer_msg,
                done_future=done_future,
                is_command=False,
                priority=True,
                queued_at=iso_utc(),
                arrival_seq=arrival_seq,
            )
        )
        if was_running:
            self._steer_interrupts.add(session_key)
            self.request_cancel_turn(session_key)
            self.store.append_audit_log(
                actor_open_id=normalized_msg.sender_open_id or "unknown",
                chat_id=session_key,
                action="slash_now_steer",
                target=session_key,
                status="steering",
                detail={"preview": steer_text[:120]},
            )
        await done_future

    async def _upsert_queued_receipt_card(
        self,
        session_key: str,
        msg: IncomingMessage,
        queue: _SessionWorkQueue,
    ) -> None:
        """Send or update the single queued receipt card for pending user messages in `session_key`."""
        async with queue.receipt_lock:
            pending = queue.list_user_messages()
            if not pending:
                return
            card = build_queued_card(
                [m.text for m in pending],
                session_key=session_key,
                requester_open_id=pending[0].sender_open_id or msg.sender_open_id,
                merge_enabled=self.settings.feishu.queue_merge_messages,
            )
            if queue.receipt_card_msg_id:
                try:
                    await asyncio.to_thread(
                        self.client.update_card_message,
                        queue.receipt_card_msg_id,
                        card,
                    )
                    return
                except Exception as exc:
                    logger.warning(
                        "Failed to update queued receipt card %s (sending a new one): %s",
                        queue.receipt_card_msg_id,
                        exc,
                    )
                    queue.receipt_card_msg_id = None
            try:
                sent_id = await asyncio.to_thread(
                    self.client.send_card_message,
                    msg.chat_id,
                    card,
                    reply_to_message_id=msg.message_id or None,
                    reply_in_thread=self._should_reply_in_thread(msg),
                )
                queue.receipt_card_msg_id = sent_id
            except Exception as exc:
                logger.warning("Failed to send queued receipt card in %s: %s", session_key, exc)

    async def _dismiss_queued_receipt_card(
        self,
        queue: _SessionWorkQueue,
        *,
        status: str,
        count: int = 0,
        timeline_key: str | None = None,
    ) -> None:
        """Recall (or collapse) the session's queued receipt card once its messages leave the queue."""
        async with queue.receipt_lock:
            card_id = queue.receipt_card_msg_id
            if not card_id:
                return
            queue.receipt_card_msg_id = None
            recalled = False
            if self.settings.feishu.recall_progress_card:
                delete_fn = getattr(self.client, "delete_message", None)
                if callable(delete_fn):
                    try:
                        await asyncio.to_thread(delete_fn, card_id)
                        recalled = True
                    except Exception as exc:
                        logger.warning(
                            "Failed to recall queued receipt card %s (collapsing instead): %s",
                            card_id,
                            exc,
                        )
            if not recalled:
                try:
                    await asyncio.to_thread(
                        self.client.update_card_message,
                        card_id,
                        build_queued_resolved_card(status, count=count),
                    )
                    if timeline_key:
                        self._bump_timeline(timeline_key)
                except Exception as exc:
                    logger.warning("Failed to update queued receipt card %s: %s", card_id, exc)

    async def _refresh_or_dismiss_queued_receipt(
        self,
        session_key: str,
        queue: _SessionWorkQueue,
        *,
        started_count: int,
        timeline_key: str | None = None,
    ) -> None:
        """Refresh the receipt card if queued messages remain, else dismiss it."""
        remaining = queue.list_user_messages()
        if not remaining:
            await self._dismiss_queued_receipt_card(
                queue,
                status="started",
                count=started_count,
                timeline_key=timeline_key,
            )
            return
        async with queue.receipt_lock:
            if not queue.receipt_card_msg_id:
                return
            still_remaining = queue.list_user_messages()
            if not still_remaining:
                return
            card = build_queued_card(
                [m.text for m in still_remaining],
                session_key=session_key,
                requester_open_id=still_remaining[0].sender_open_id,
                merge_enabled=self.settings.feishu.queue_merge_messages,
            )
            try:
                await asyncio.to_thread(
                    self.client.update_card_message,
                    queue.receipt_card_msg_id,
                    card,
                )
            except Exception as exc:
                logger.warning("Failed to refresh queued receipt card %s: %s", queue.receipt_card_msg_id, exc)

    def _persist_conversation_id(
        self,
        session_key: str,
        session: ChatSession,
        conversation_id: str | None,
    ) -> None:
        """Persist `agy_conversation_id` as soon as known so mid-turn steers keep full context."""
        if not conversation_id or conversation_id == session.agy_conversation_id:
            return
        latest_session = self.store.get_session(session_key) or session
        if latest_session.agy_conversation_id == conversation_id:
            return
        self.store.upsert_session(
            latest_session.model_copy(update={"agy_conversation_id": conversation_id})
        )

    async def _cleanup_steered_progress_card(
        self,
        *,
        card_msg_id: str | None,
        workspace_name: str,
        doc_alias: str,
        elapsed_seconds: float = 0.0,
        tool_calls_count: int = 0,
    ) -> None:
        """Cleanly recall or collapse an interrupted turn's progress card on `⚡ 立刻插话`."""
        if not card_msg_id:
            return
        recalled = False
        if self.settings.feishu.recall_progress_card:
            delete_fn = getattr(self.client, "delete_message", None)
            if callable(delete_fn):
                try:
                    await asyncio.to_thread(delete_fn, card_msg_id)
                    recalled = True
                except Exception as exc:
                    logger.warning(
                        "Failed to recall steered progress card %s (collapsing instead): %s",
                        card_msg_id,
                        exc,
                    )
        if not recalled:
            collapsed = build_progress_collapsed_card(
                workspace_name,
                doc_alias,
                duration_seconds=elapsed_seconds,
                tool_calls_count=tool_calls_count,
                status_note="⚡ 已响应立刻插话，转入新指令执行",
            )
            try:
                await asyncio.to_thread(self.client.update_card_message, card_msg_id, collapsed)
            except Exception as exc:
                logger.warning("Failed to collapse steered progress card %s: %s", card_msg_id, exc)

    def _get_or_start_chat_queue(self, chat_id: str) -> _SessionWorkQueue:
        queue = self._chat_queues.get(chat_id)
        if queue is None:
            queue = _SessionWorkQueue()
            self._chat_queues[chat_id] = queue
        worker = self._chat_workers.get(chat_id)
        if worker is None or worker.done():
            self._chat_workers[chat_id] = asyncio.create_task(
                self._chat_worker_loop(chat_id, queue),
                name=f"chat-worker-{chat_id}",
            )
        return queue

    async def _chat_worker_loop(
        self,
        chat_id: str,
        queue: _SessionWorkQueue,
    ) -> None:
        try:
            while True:
                batch = await queue.pop_next_batch(
                    merge_user_messages=self.settings.feishu.queue_merge_messages,
                )
                if batch is None:
                    break
                if self._stopping:
                    for item in batch:
                        if not item.done_future.done():
                            item.done_future.cancel()
                    continue
                self._busy_sessions.add(chat_id)
                try:
                    first_payload = batch[0].payload
                    if isinstance(first_payload, str):
                        await self._execute_goal_check(first_payload)
                    elif isinstance(first_payload, _SwarmLaunchRequest):
                        await self._execute_swarm_launch_request(
                            first_payload,
                            prompt_arrival_seq=batch[-1].arrival_seq,
                        )
                    else:
                        msg_list = [
                            item.payload
                            for item in batch
                            if isinstance(item.payload, IncomingMessage)
                        ]
                        latest_msg = msg_list[-1]
                        batch_tkey = self._timeline_key(
                            latest_msg.chat_id,
                            chat_id,
                            self._should_reply_in_thread(latest_msg),
                        )
                        if not batch[0].is_command and queue.receipt_card_msg_id:
                            await self._refresh_or_dismiss_queued_receipt(
                                chat_id,
                                queue,
                                started_count=len(msg_list),
                                timeline_key=batch_tkey,
                            )
                        merged_msg = _merge_queued_messages(msg_list)
                        await self._process_chat_message(
                            merged_msg,
                            source_messages=msg_list if len(msg_list) > 1 else None,
                            prompt_arrival_seq=batch[-1].arrival_seq,
                        )
                except asyncio.CancelledError:
                    for item in batch:
                        if not item.done_future.done():
                            item.done_future.cancel()
                    raise
                except Exception as exc:
                    p0 = batch[0].payload
                    ref = (
                        p0
                        if isinstance(p0, str)
                        else (p0.msg.message_id if isinstance(p0, _SwarmLaunchRequest) else p0.message_id)
                    )
                    logger.exception("Error processing work item %s in chat %s", ref, chat_id)
                    for item in batch:
                        if not item.done_future.done():
                            item.done_future.set_exception(exc)
                else:
                    for item in batch:
                        if not item.done_future.done():
                            item.done_future.set_result(None)
                finally:
                    self._busy_sessions.discard(chat_id)
        except asyncio.CancelledError:
            queue.drain_cancel()
            raise

    # ------------------------------------------------------------------
    # Session & Message Processing
    # ------------------------------------------------------------------
    def _ensure_session(self, chat_id: str) -> ChatSession:
        existing = self.store.get_session(chat_id)
        if existing is not None:
            updates: dict[str, Any] = {}
            # Guard against config edits removing an old workspace or doc alias
            if self.settings.workspaces.items and existing.workspace_name not in self.settings.workspaces.items:
                updates["workspace_name"] = self.settings.workspaces.default
                updates["agy_conversation_id"] = None
            if existing.doc_alias and existing.doc_alias not in self.settings.docs.items:
                updates["doc_alias"] = self.settings.get_default_doc_alias()
            if not updates:
                return existing
            return self.store.upsert_session(existing.model_copy(update=updates))

        default_ws = self.settings.workspaces.default
        base_chat_id = chat_id.split("::thread::", 1)[0].strip()
        group_policy, _ = self._resolve_group_policy(base_chat_id)
        if (
            group_policy is not None
            and group_policy.workspace
            and group_policy.workspace in self.settings.workspaces.items
        ):
            default_ws = group_policy.workspace
        default_doc = self.settings.get_default_doc_alias()
        created = ChatSession(
            chat_id=chat_id,
            workspace_name=default_ws,
            doc_alias=default_doc,
            agy_conversation_id=None,
            model_override=None,
            updated_at=iso_utc(),
        )
        return self.store.upsert_session(created)

    async def _send_command_response(self, msg: IncomingMessage, resp: Any) -> str | None:
        in_thread = self._should_reply_in_thread(msg)
        tkey = self._timeline_key(msg.chat_id, self._session_key(msg), in_thread)
        sent_msg_id: str | None = None
        if resp.card is not None:
            sent_msg_id = await asyncio.to_thread(
                self.client.send_card_message,
                msg.chat_id,
                resp.card,
                reply_to_message_id=msg.message_id or None,
                reply_in_thread=in_thread,
            )
            self._bump_timeline(tkey)
            swarm_board_id = getattr(resp, "swarm_board_id", None)
            if sent_msg_id and swarm_board_id:
                snap = await asyncio.to_thread(
                    self.swarm_inspector.inspect_swarm,
                    swarm_board_id,
                    max_posts=1,
                )
                if snap is not None and snap.status != "completed":
                    self._start_swarm_board_watcher(
                        sent_msg_id,
                        snap.swarm_id,
                        initial_snapshot=snap,
                        chat_id=msg.chat_id,
                        reply_to_message_id=msg.message_id if in_thread else "",
                        reply_in_thread=in_thread,
                    )
        elif resp.text is not None:
            sent_msg_id = await asyncio.to_thread(
                self.client.send_text_message,
                msg.chat_id,
                resp.text,
                reply_to_message_id=msg.message_id or None,
                reply_in_thread=in_thread,
            )
            self._bump_timeline(tkey)
        for goal_id in getattr(resp, "updated_goal_ids", None) or []:
            await self._refresh_persistent_goal_card(goal_id)
        return sent_msg_id

    def _remember_goal_card(self, card_msg_id: str | None, card: dict[str, Any]) -> None:
        """Cache a rendered Goal card (bounded LRU-style FIFO) so we can strip buttons later without losing full text."""
        clean_id = (card_msg_id or "").strip()
        if not clean_id:
            return
        self._goal_card_cache.pop(clean_id, None)
        self._goal_card_cache[clean_id] = card
        while len(self._goal_card_cache) > _MAX_GOAL_CARD_CACHE_SIZE:
            oldest_key = next(iter(self._goal_card_cache))
            self._goal_card_cache.pop(oldest_key, None)

    async def _retire_previous_goal_card(
        self,
        prev_card_id: str | None,
        *,
        goal_id: str,
        next_iter: int | None = None,
        note: str | None = None,
    ) -> bool:
        """Best-effort strip interactive buttons from a prior `/goal` card while preserving 100% of its report."""
        clean_prev = (prev_card_id or "").strip()
        if not clean_prev:
            return False
        cached_card = self._goal_card_cache.pop(clean_prev, None)
        if cached_card is None:
            # Post-restart cache miss: leave the historical card untouched rather than risking truncating it.
            logger.debug(
                "Skipping button retirement for uncached prior goal card %s (%s) to preserve full history",
                clean_prev,
                goal_id,
            )
            return False
        retire_note = note or (
            f"后续第 {next_iter} 轮巡检已发送至下方" if next_iter is not None else "目标状态已更新至下方"
        )
        retired = strip_goal_card_buttons(cached_card, note=retire_note)
        try:
            await asyncio.to_thread(self.client.update_card_message, clean_prev, retired)
            return True
        except Exception as exc:
            logger.warning(
                "Failed to retire buttons on prior goal card %s for %s: %s",
                clean_prev,
                goal_id,
                exc,
            )
            return False

    async def _refresh_persistent_goal_card(self, goal_id: str, note: str = "") -> bool:
        """Best-effort in-place refresh of a `/goal` task's latest Goal card to its current state."""
        goal = self.store.get_goal_task(goal_id)
        if goal is None or goal.task_kind != "goal" or not goal.card_message_id:
            return False
        body = goal.last_summary or note or goal.last_note or "目标状态已更新。"
        refreshed_card = build_goal_checkin_card(goal, body)
        try:
            await asyncio.to_thread(
                self.client.update_card_message,
                goal.card_message_id,
                refreshed_card,
            )
            self._remember_goal_card(goal.card_message_id, refreshed_card)
            return True
        except Exception as exc:
            logger.warning(
                "Failed to refresh persistent goal card %s for %s: %s",
                goal.card_message_id,
                goal_id,
                exc,
            )
            return False

    def _snapshot_session_goal_ids(self, session_key: str) -> set[str]:
        """Return IDs of active/paused `/goal` tasks currently bound to `session_key`."""
        try:
            return {
                g.goal_id
                for g in self.store.list_goal_tasks(
                    session_key=session_key,
                    statuses=("active", "paused"),
                    limit=200,
                )
                if g.task_kind == "goal"
            }
        except Exception:
            logger.exception("Failed to snapshot goal tasks for %s", session_key)
            return set()

    async def _sync_goal_cards_after_turn(
        self,
        session_key: str,
        pre_turn_goal_ids: set[str],
    ) -> None:
        """Post/own the startup Goal card for goals started via MCP `start_feishu_goal` this turn."""
        # 1. Goals replaced during this turn: strip buttons on their old cards so stale buttons disappear.
        for old_id in pre_turn_goal_ids:
            old = self.store.get_goal_task(old_id)
            if old is not None and old.status == "cancelled" and old.card_message_id:
                await self._refresh_persistent_goal_card(old_id, note="目标已被新目标替换，停止监督。")

        new_goals = [
            g
            for g in self.store.list_goal_tasks(
                session_key=session_key,
                statuses=("active",),
                limit=200,
            )
            if g.task_kind == "goal"
            and g.goal_id not in pre_turn_goal_ids
            and not g.card_message_id
        ]
        due_cutoff = iso_utc(utc_now() + timedelta(seconds=3))
        for new_goal in new_goals:
            if new_goal.next_run_at <= due_cutoff:
                # First check due now -> Check #1 creates and owns the initial Goal card.
                await self._execute_goal_check(new_goal.goal_id)
                continue
            in_thread = new_goal.reply_in_thread and bool(new_goal.reply_to_message_id)
            startup_card = build_goal_checkin_card(
                new_goal,
                new_goal.last_summary
                or "已开启持续监督，将按计划定时巡检并在对话底部推送最新进展卡片。",
            )
            try:
                goal_card_id = await asyncio.to_thread(
                    self.client.send_card_message,
                    new_goal.feishu_chat_id,
                    startup_card,
                    reply_to_message_id=new_goal.reply_to_message_id if in_thread else None,
                    reply_in_thread=in_thread,
                )
            except Exception:
                logger.exception("Failed to send startup goal card for %s", new_goal.goal_id)
                continue
            if goal_card_id:
                self.store.update_goal_task(new_goal.goal_id, card_message_id=goal_card_id)
                self._remember_goal_card(goal_card_id, startup_card)

    def _mark_group_message_dispatched(self, message_id: str) -> None:
        clean_id = (message_id or "").strip()
        if not clean_id or clean_id in self._dispatched_group_msg_set:
            return
        if len(self._dispatched_group_msg_ids) == self._dispatched_group_msg_ids.maxlen:
            evicted = self._dispatched_group_msg_ids.popleft()
            self._dispatched_group_msg_set.discard(evicted)
        self._dispatched_group_msg_ids.append(clean_id)
        self._dispatched_group_msg_set.add(clean_id)

    async def _process_chat_message(
        self,
        msg: IncomingMessage,
        *,
        source_messages: list[IncomingMessage] | None = None,
        prompt_arrival_seq: int | None = None,
    ) -> None:
        session_key = self._session_key(msg)
        session = self._ensure_session(session_key)
        perms = self._resolve_msg_execution_permissions(msg)
        if perms is None or not perms.can_chat:
            return

        # Slash commands
        if self.command_handler.is_command(msg.text):
            in_thread = self._should_reply_in_thread(msg)
            resp = await self.command_handler.execute(
                chat_id=session_key,
                sender_open_id=msg.sender_open_id,
                text=msg.text,
                session=session,
                active_running=self._is_session_running(session_key),
                feishu_chat_id=msg.chat_id,
                reply_to_message_id=msg.message_id if in_thread else None,
                reply_in_thread=in_thread,
                resolve_approval=self.resolve_approval,
                resolve_all_approvals=self.resolve_all_pending_approvals,
                cancel_turn=self.request_cancel_turn,
                list_queue=self.list_queued_messages,
                clear_queue=self.clear_queued_messages,
                permissions=perms,
                mentions=msg.mentions,
                chat_type=msg.chat_type,
                bot_open_id=self._bot_open_id,
                bot_name=self._bot_name,
                running_turn_owner=self._running_turn_owners.get(session_key),
            )
            if resp is not None:
                await self._sync_acp_and_prompt_state_after_command(
                    session_key,
                    session,
                    msg.text,
                )
                if resp.topic_create or resp.topic_create_title:
                    await self._handle_topic_create(
                        msg,
                        session,
                        session_key=session_key,
                        title=resp.topic_create_title,
                        initial_prompt=resp.topic_create_prompt,
                        mode=resp.topic_create_mode,
                    )
                    return
                if resp.topic_rename_title:
                    await self._handle_topic_rename(
                        msg,
                        session,
                        session_key=session_key,
                        new_title=resp.topic_rename_title,
                    )
                    return
                if resp.send_to_conversation_id and resp.send_prompt:
                    self.store.append_audit_log(
                        actor_open_id=msg.sender_open_id,
                        chat_id=session_key,
                        action="slash_conv_send",
                        target=resp.send_to_conversation_id,
                        status="started",
                        detail={
                            "title": resp.send_to_conversation_title or "",
                            "message_preview": resp.send_prompt[:120],
                        },
                    )
                    forwarded_msg = msg.model_copy(update={"text": resp.send_prompt})
                    semaphore = self._semaphore or asyncio.Semaphore(
                        self.settings.app.max_concurrency
                    )
                    async with semaphore:
                        await self._run_ai_turn(
                            forwarded_msg,
                            session,
                            override_conversation_id=resp.send_to_conversation_id,
                            persist_conversation_id=False,
                            permissions=perms,
                        )
                    return
                if resp.swarm_graph_id:
                    tkey = self._timeline_key(msg.chat_id, session_key, in_thread)
                    await self._send_swarm_graph_image(
                        resp.swarm_graph_id,
                        chat_id=msg.chat_id,
                        reply_to_message_id=msg.message_id,
                        reply_in_thread=in_thread,
                        timeline_key=tkey,
                        report_error_card=True,
                    )
                    return
                if resp.swarm_prompt:
                    self.store.append_audit_log(
                        actor_open_id=msg.sender_open_id,
                        chat_id=session_key,
                        action="slash_swarm_start",
                        target=session.agy_conversation_id or "new",
                        status="started",
                        detail={"preview": resp.swarm_prompt[:140]},
                    )
                    # Only route unrestricted admins into the shared --dangerously-skip-permissions ACP pool;
                    # non-admin members and group-file-scope-restricted turns MUST run via AgyRunner.
                    if self._can_use_unrestricted_acp_swarm(
                        chat_id=msg.chat_id,
                        chat_type=msg.chat_type,
                        session_workspace_name=session.workspace_name,
                        permissions=perms,
                    ):
                        if session_key in self._active_swarm_sessions:
                            routed = await self._handle_swarm_followup(
                                session_key,
                                msg.model_copy(update={"text": resp.swarm_prompt}),
                                arrival_seq=prompt_arrival_seq,
                                permissions=perms,
                            )
                            if routed:
                                return
                        await self._start_acp_swarm_session(
                            msg,
                            session,
                            swarm_prompt=resp.swarm_prompt,
                            source_messages=source_messages,
                            prompt_arrival_seq=prompt_arrival_seq,
                            permissions=perms,
                        )
                        return
                    semaphore = self._semaphore or asyncio.Semaphore(
                        self.settings.app.max_concurrency
                    )
                    async with semaphore:
                        await self._run_ai_turn(
                            msg,
                            session,
                            source_messages=source_messages,
                            prompt_arrival_seq=prompt_arrival_seq,
                            raw_prompt=resp.swarm_prompt,
                            allow_slash_commands=True,
                            is_swarm_launch=True,
                            permissions=perms,
                        )
                    return
                if resp.compact_conversation_id:
                    semaphore = self._semaphore or asyncio.Semaphore(
                        self.settings.app.max_concurrency
                    )
                    async with semaphore:
                        await self._run_compact_turn(
                            msg,
                            session,
                            conversation_id=resp.compact_conversation_id,
                            instructions=resp.compact_instructions,
                        )
                    return
                if resp.trigger_goal_id:
                    if resp.card is not None or resp.text is not None:
                        await self._send_command_response(msg, resp)
                    await self._execute_goal_check(resp.trigger_goal_id)
                    return
                await self._send_command_response(msg, resp)
            return

        # Normal AI turn guarded by global concurrency semaphore
        pre_turn_goal_ids = self._snapshot_session_goal_ids(session_key)
        semaphore = self._semaphore or asyncio.Semaphore(self.settings.app.max_concurrency)
        async with semaphore:
            await self._run_ai_turn(
                msg,
                session,
                source_messages=source_messages,
                prompt_arrival_seq=prompt_arrival_seq,
                permissions=perms,
            )
        if not self._stopping:
            try:
                await self._sync_goal_cards_after_turn(session_key, pre_turn_goal_ids)
            except Exception:
                logger.exception("Failed to sync persistent goal cards after turn in %s", session_key)

    # ------------------------------------------------------------------
    # Completion Notification Delivery (new_card / ping / patch_only)
    # ------------------------------------------------------------------
    def _should_notify_completion(
        self,
        *,
        elapsed_seconds: float,
        force_notify: bool = False,
        allow_notify: bool = True,
    ) -> bool:
        if not allow_notify:
            return False
        if self.settings.feishu.completion_notify_mode == "patch_only":
            return False
        return force_notify or elapsed_seconds >= self.settings.feishu.notify_min_seconds

    def _mention_open_id_for_card(
        self,
        *,
        is_group: bool,
        requester_open_id: str | None,
        will_notify: bool,
        will_send_new_card: bool | None = None,
    ) -> str | None:
        send_new = (
            will_send_new_card
            if will_send_new_card is not None
            else (self.settings.feishu.completion_notify_mode == "new_card")
        )
        if (
            will_notify
            and is_group
            and self.settings.feishu.notify_mention_in_group
            and send_new
            and is_valid_open_id(requester_open_id)
        ):
            return requester_open_id
        return None

    async def _send_completion_ping(
        self,
        *,
        chat_id: str,
        ping_summary: str,
        requester_open_id: str | None,
        is_group: bool,
        reply_to_message_id: str | None,
        reply_in_thread: bool,
        timeline_key: str | None = None,
    ) -> bool:
        """Send a concise 1-line completion ping text (with `@mention` in group chats)."""
        clean_ping = ping_summary.strip() or "✅ 任务已完成"
        if (
            is_group
            and self.settings.feishu.notify_mention_in_group
            and is_valid_open_id(requester_open_id)
        ):
            assert requester_open_id is not None
            clean_ping = f'<at user_id="{requester_open_id.strip()}">你</at> {clean_ping}'
        clean_reply_to = (reply_to_message_id or "").strip() or None
        try:
            await asyncio.to_thread(
                self.client.send_text_message,
                chat_id,
                clean_ping,
                reply_to_message_id=clean_reply_to,
                reply_in_thread=reply_in_thread,
            )
            if timeline_key:
                self._bump_timeline(timeline_key)
            return True
        except Exception as exc:
            logger.warning("Failed to send completion ping in %s: %s", chat_id, exc)
            return False

    async def _flush_deferred_notify(self, session_key: str) -> bool:
        """Send and clear any deferred completion ping stranded in `session_key`."""
        deferred = self._deferred_notify_sessions.pop(session_key, None)
        if deferred is None:
            return False
        if self.settings.feishu.completion_notify_mode == "patch_only":
            return False
        return await self._send_completion_ping(
            chat_id=deferred.chat_id,
            ping_summary=deferred.ping_summary,
            requester_open_id=deferred.requester_open_id,
            is_group=deferred.is_group,
            reply_to_message_id=deferred.reply_to_message_id,
            reply_in_thread=deferred.reply_in_thread,
            timeline_key=deferred.timeline_key,
        )

    async def _send_plain_text_fallback(
        self,
        *,
        chat_id: str,
        card: dict[str, Any],
        fallback_text: str | None,
        progress_card_msg_id: str | None,
        reply_to_message_id: str | None,
        reply_in_thread: bool,
        workspace_name: str,
        doc_alias: str,
        elapsed_seconds: float,
        tool_calls_count: int,
        requester_open_id: str | None,
        is_group: bool,
        should_notify: bool,
        mention_on_ping: bool,
        timeline_key: str | None,
        skip_thread_anchor: bool = False,
    ) -> str | None:
        """Last-resort chunked plain-text delivery so completed replies can never vanish on card errors."""
        raw_body = (fallback_text or "").strip()
        if raw_body:
            title = str(card.get("header", {}).get("title", {}).get("content") or "").strip()
            body = f"{title}\n\n{raw_body}" if title and not raw_body.startswith(title) else raw_body
        else:
            body = _extract_card_fallback_text(card)

        if (
            should_notify
            and mention_on_ping
            and is_group
            and self.settings.feishu.notify_mention_in_group
            and is_valid_open_id(requester_open_id)
        ):
            assert requester_open_id is not None
            body = f'<at user_id="{requester_open_id.strip()}">你</at> {body}'

        chunks = _split_plain_text_chunks(body)
        target_reply_to = None if skip_thread_anchor else ((reply_to_message_id or "").strip() or None)
        target_in_thread = False if skip_thread_anchor else bool(reply_in_thread and target_reply_to)
        last_sent_id: str | None = None

        for idx, chunk in enumerate(chunks, start=1):
            try:
                sent_id = await asyncio.to_thread(
                    self.client.send_text_message,
                    chat_id,
                    chunk,
                    reply_to_message_id=target_reply_to,
                    reply_in_thread=target_in_thread,
                )
            except Exception as exc:
                if target_reply_to:
                    logger.warning(
                        "Plain-text fallback chunk %d/%d failed with reply anchor %s in %s "
                        "(retrying at chat top-level): %s",
                        idx,
                        len(chunks),
                        target_reply_to,
                        chat_id,
                        exc,
                    )
                    target_reply_to = None
                    target_in_thread = False
                    sent_id = await asyncio.to_thread(
                        self.client.send_text_message,
                        chat_id,
                        chunk,
                        reply_to_message_id=None,
                        reply_in_thread=False,
                    )
                else:
                    raise
            last_sent_id = sent_id
            if timeline_key:
                self._bump_timeline(timeline_key)

        if progress_card_msg_id and last_sent_id:
            collapsed = build_progress_collapsed_card(
                workspace_name,
                doc_alias,
                duration_seconds=elapsed_seconds,
                tool_calls_count=tool_calls_count,
                status_note="卡片发送异常，已降级为纯文本发送至下方",
            )
            with contextlib.suppress(Exception):
                await asyncio.to_thread(
                    self.client.update_card_message,
                    progress_card_msg_id,
                    collapsed,
                )

        logger.warning(
            "Delivered reply via plain-text fallback in chat=%s chunks=%d in_thread=%s last_msg_id=%s",
            chat_id,
            len(chunks),
            target_in_thread,
            last_sent_id,
        )
        return last_sent_id

    async def _send_card_with_anchor_retry(
        self,
        *,
        chat_id: str,
        card: dict[str, Any],
        reply_to_message_id: str | None,
        reply_in_thread: bool,
    ) -> tuple[str | None, Exception | None, bool]:
        """Try `send_card_message`; retry top-level only if the reply anchor itself was rejected."""
        clean_reply_to = (reply_to_message_id or "").strip() or None
        try:
            sent_id = await asyncio.to_thread(
                self.client.send_card_message,
                chat_id,
                card,
                reply_to_message_id=clean_reply_to,
                reply_in_thread=reply_in_thread,
            )
            return sent_id, None, False
        except Exception as exc:
            anchor_invalid = bool(clean_reply_to and _is_invalid_reply_anchor_error(exc))
            if anchor_invalid:
                logger.warning(
                    "Reply anchor %s invalid in %s (retrying card at top-level): %s",
                    clean_reply_to,
                    chat_id,
                    exc,
                )
                try:
                    sent_id = await asyncio.to_thread(
                        self.client.send_card_message,
                        chat_id,
                        card,
                        reply_to_message_id=None,
                        reply_in_thread=False,
                    )
                    return sent_id, None, True
                except Exception as retry_exc:
                    return None, retry_exc, True
            return None, exc, False

    async def _cleanup_temporary_progress_card(
        self,
        *,
        progress_card_msg_id: str,
        workspace_name: str,
        doc_alias: str,
        elapsed_seconds: float,
        tool_calls_count: int,
    ) -> None:
        """Recall temporary progress card if enabled, otherwise collapse gracefully."""
        recalled = False
        if self.settings.feishu.recall_progress_card:
            delete_fn = getattr(self.client, "delete_message", None)
            if callable(delete_fn):
                try:
                    await asyncio.to_thread(delete_fn, progress_card_msg_id)
                    recalled = True
                except Exception as exc:
                    logger.warning(
                        "Failed to recall progress card %s (collapsing instead): %s",
                        progress_card_msg_id,
                        exc,
                    )
        if not recalled:
            collapsed = build_progress_collapsed_card(
                workspace_name,
                doc_alias,
                duration_seconds=elapsed_seconds,
                tool_calls_count=tool_calls_count,
            )
            try:
                await asyncio.to_thread(
                    self.client.update_card_message,
                    progress_card_msg_id,
                    collapsed,
                )
            except Exception as exc:
                logger.warning("Failed to collapse progress card %s: %s", progress_card_msg_id, exc)

    async def _deliver_final_card_with_meta(
        self,
        *,
        chat_id: str,
        card: dict[str, Any],
        progress_card_msg_id: str | None,
        reply_to_message_id: str | None,
        reply_in_thread: bool,
        elapsed_seconds: float,
        workspace_name: str,
        doc_alias: str,
        requester_open_id: str | None,
        is_group: bool,
        ping_summary: str,
        tool_calls_count: int = 0,
        force_notify: bool = False,
        allow_notify: bool = True,
        preserve_position: bool = False,
        alert_on_preserve: bool = False,
        timeline_key: str | None = None,
        fallback_text: str | None = None,
        mention_on_ping: bool = True,
    ) -> tuple[str | None, bool]:
        """Deliver a final card with resilient multi-tier fallback; returns `(message_id, is_card)`."""
        clean_reply_to = (reply_to_message_id or "").strip() or None
        mode = self.settings.feishu.completion_notify_mode
        should_notify = self._should_notify_completion(
            elapsed_seconds=elapsed_seconds,
            force_notify=force_notify,
            allow_notify=allow_notify,
        )
        effective_ping_requester = requester_open_id if mention_on_ping else None

        # 1. No progress card exists yet -> send fresh card, anchor-retry if needed, else plain-text fallback
        if progress_card_msg_id is None:
            sent_id, send_exc, anchor_invalid = await self._send_card_with_anchor_retry(
                chat_id=chat_id,
                card=card,
                reply_to_message_id=clean_reply_to,
                reply_in_thread=reply_in_thread,
            )
            if sent_id is not None:
                if timeline_key:
                    self._bump_timeline(timeline_key)
                logger.info(
                    "Delivered final card (direct) in chat=%s msg_id=%s in_thread=%s elapsed=%.1fs",
                    chat_id,
                    sent_id,
                    reply_in_thread and not anchor_invalid,
                    elapsed_seconds,
                )
                return sent_id, True

            logger.warning(
                "Direct card send failed in %s (falling back to plain text): %s",
                chat_id,
                send_exc,
            )
            fb_id = await self._send_plain_text_fallback(
                chat_id=chat_id,
                card=card,
                fallback_text=fallback_text,
                progress_card_msg_id=None,
                reply_to_message_id=clean_reply_to,
                reply_in_thread=reply_in_thread,
                workspace_name=workspace_name,
                doc_alias=doc_alias,
                elapsed_seconds=elapsed_seconds,
                tool_calls_count=tool_calls_count,
                requester_open_id=requester_open_id,
                is_group=is_group,
                should_notify=should_notify,
                mention_on_ping=mention_on_ping,
                timeline_key=timeline_key,
                skip_thread_anchor=anchor_invalid,
            )
            return fb_id, False

        # 2. In-place patch path (quiet fast reply, patch_only, or queue anti-misorder preserve_position)
        if not should_notify or (preserve_position and mode == "new_card"):
            try:
                await asyncio.to_thread(self.client.update_card_message, progress_card_msg_id, card)
                logger.info(
                    "Delivered final card (in-place patch) in chat=%s msg_id=%s preserve=%s elapsed=%.1fs",
                    chat_id,
                    progress_card_msg_id,
                    preserve_position,
                    elapsed_seconds,
                )
                if should_notify and preserve_position and mode == "new_card" and alert_on_preserve:
                    await self._send_completion_ping(
                        chat_id=chat_id,
                        ping_summary=ping_summary,
                        requester_open_id=effective_ping_requester,
                        is_group=is_group,
                        reply_to_message_id=clean_reply_to,
                        reply_in_thread=reply_in_thread,
                        timeline_key=timeline_key,
                    )
                return progress_card_msg_id, True
            except Exception as patch_exc:
                logger.warning(
                    "In-place card update failed for %s in %s (falling back to new card / plain text): %s",
                    progress_card_msg_id,
                    chat_id,
                    patch_exc,
                )
                sent_id, send_exc, anchor_invalid = await self._send_card_with_anchor_retry(
                    chat_id=chat_id,
                    card=card,
                    reply_to_message_id=clean_reply_to,
                    reply_in_thread=reply_in_thread,
                )
                if sent_id is not None:
                    if timeline_key:
                        self._bump_timeline(timeline_key)
                    if should_notify and preserve_position and mode == "new_card" and alert_on_preserve:
                        await self._send_completion_ping(
                            chat_id=chat_id,
                            ping_summary=ping_summary,
                            requester_open_id=effective_ping_requester,
                            is_group=is_group,
                            reply_to_message_id=None if anchor_invalid else clean_reply_to,
                            reply_in_thread=False if anchor_invalid else reply_in_thread,
                            timeline_key=timeline_key,
                        )
                    logger.info(
                        "Delivered final card (new-card fallback after patch failure) in chat=%s msg_id=%s",
                        chat_id,
                        sent_id,
                    )
                    return sent_id, True
                logger.warning(
                    "New-card fallback after patch failure also failed in %s (%s); falling back to plain text",
                    chat_id,
                    send_exc,
                )
                fb_id = await self._send_plain_text_fallback(
                    chat_id=chat_id,
                    card=card,
                    fallback_text=fallback_text,
                    progress_card_msg_id=progress_card_msg_id,
                    reply_to_message_id=clean_reply_to,
                    reply_in_thread=reply_in_thread,
                    workspace_name=workspace_name,
                    doc_alias=doc_alias,
                    elapsed_seconds=elapsed_seconds,
                    tool_calls_count=tool_calls_count,
                    requester_open_id=requester_open_id,
                    is_group=is_group,
                    should_notify=should_notify,
                    mention_on_ping=mention_on_ping,
                    timeline_key=timeline_key,
                    skip_thread_anchor=anchor_invalid,
                )
                return fb_id, False

        # 3. `new_card` mode: send fresh card + recall/collapse progress card, with patch -> plain-text fallback
        if mode == "new_card":
            new_msg_id, send_exc, anchor_invalid = await self._send_card_with_anchor_retry(
                chat_id=chat_id,
                card=card,
                reply_to_message_id=clean_reply_to,
                reply_in_thread=reply_in_thread,
            )
            if new_msg_id is not None:
                if timeline_key:
                    self._bump_timeline(timeline_key)
                logger.info(
                    "Delivered final card (new_card) in chat=%s msg_id=%s in_thread=%s elapsed=%.1fs",
                    chat_id,
                    new_msg_id,
                    reply_in_thread and not anchor_invalid,
                    elapsed_seconds,
                )
                await self._cleanup_temporary_progress_card(
                    progress_card_msg_id=progress_card_msg_id,
                    workspace_name=workspace_name,
                    doc_alias=doc_alias,
                    elapsed_seconds=elapsed_seconds,
                    tool_calls_count=tool_calls_count,
                )
                return new_msg_id, True

            logger.warning(
                "Failed to send new completion card in %s (falling back to in-place patch): %s",
                chat_id,
                send_exc,
            )
            try:
                await asyncio.to_thread(self.client.update_card_message, progress_card_msg_id, card)
                await self._send_completion_ping(
                    chat_id=chat_id,
                    ping_summary=ping_summary,
                    requester_open_id=effective_ping_requester,
                    is_group=is_group,
                    reply_to_message_id=clean_reply_to,
                    reply_in_thread=reply_in_thread,
                    timeline_key=timeline_key,
                )
                logger.info(
                    "Delivered final card (in-place patch fallback) in chat=%s msg_id=%s",
                    chat_id,
                    progress_card_msg_id,
                )
                return progress_card_msg_id, True
            except Exception as patch_exc:
                logger.warning(
                    "Both send_card_message and update_card_message failed in %s (%s); "
                    "falling back to plain text",
                    chat_id,
                    patch_exc,
                )
                fb_id = await self._send_plain_text_fallback(
                    chat_id=chat_id,
                    card=card,
                    fallback_text=fallback_text,
                    progress_card_msg_id=progress_card_msg_id,
                    reply_to_message_id=clean_reply_to,
                    reply_in_thread=reply_in_thread,
                    workspace_name=workspace_name,
                    doc_alias=doc_alias,
                    elapsed_seconds=elapsed_seconds,
                    tool_calls_count=tool_calls_count,
                    requester_open_id=requester_open_id,
                    is_group=is_group,
                    should_notify=should_notify,
                    mention_on_ping=mention_on_ping,
                    timeline_key=timeline_key,
                    skip_thread_anchor=anchor_invalid,
                )
                return fb_id, False

        # 4. `ping` mode: patch card in-place + 1-line completion ping, with new-card -> plain-text fallback
        try:
            await asyncio.to_thread(self.client.update_card_message, progress_card_msg_id, card)
            logger.info(
                "Delivered final card (ping) in chat=%s msg_id=%s elapsed=%.1fs",
                chat_id,
                progress_card_msg_id,
                elapsed_seconds,
            )
            await self._send_completion_ping(
                chat_id=chat_id,
                ping_summary=ping_summary,
                requester_open_id=effective_ping_requester,
                is_group=is_group,
                reply_to_message_id=clean_reply_to,
                reply_in_thread=reply_in_thread,
                timeline_key=timeline_key,
            )
            return progress_card_msg_id, True
        except Exception as patch_exc:
            logger.warning(
                "Ping-mode card update failed for %s in %s (falling back to new card / plain text): %s",
                progress_card_msg_id,
                chat_id,
                patch_exc,
            )
            sent_id, send_exc, anchor_invalid = await self._send_card_with_anchor_retry(
                chat_id=chat_id,
                card=card,
                reply_to_message_id=clean_reply_to,
                reply_in_thread=reply_in_thread,
            )
            if sent_id is not None:
                if timeline_key:
                    self._bump_timeline(timeline_key)
                await self._send_completion_ping(
                    chat_id=chat_id,
                    ping_summary=ping_summary,
                    requester_open_id=effective_ping_requester,
                    is_group=is_group,
                    reply_to_message_id=None if anchor_invalid else clean_reply_to,
                    reply_in_thread=False if anchor_invalid else reply_in_thread,
                    timeline_key=timeline_key,
                )
                logger.info(
                    "Delivered final card (ping new-card fallback) in chat=%s msg_id=%s",
                    chat_id,
                    sent_id,
                )
                return sent_id, True
            logger.warning(
                "Ping-mode new-card fallback also failed in %s (%s); falling back to plain text",
                chat_id,
                send_exc,
            )
            fb_id = await self._send_plain_text_fallback(
                chat_id=chat_id,
                card=card,
                fallback_text=fallback_text,
                progress_card_msg_id=progress_card_msg_id,
                reply_to_message_id=clean_reply_to,
                reply_in_thread=reply_in_thread,
                workspace_name=workspace_name,
                doc_alias=doc_alias,
                elapsed_seconds=elapsed_seconds,
                tool_calls_count=tool_calls_count,
                requester_open_id=requester_open_id,
                is_group=is_group,
                should_notify=should_notify,
                mention_on_ping=mention_on_ping,
                timeline_key=timeline_key,
                skip_thread_anchor=anchor_invalid,
            )
            return fb_id, False

    async def _deliver_final_card(
        self,
        *,
        chat_id: str,
        card: dict[str, Any],
        progress_card_msg_id: str | None,
        reply_to_message_id: str | None,
        reply_in_thread: bool,
        elapsed_seconds: float,
        workspace_name: str,
        doc_alias: str,
        requester_open_id: str | None,
        is_group: bool,
        ping_summary: str,
        tool_calls_count: int = 0,
        force_notify: bool = False,
        allow_notify: bool = True,
        preserve_position: bool = False,
        alert_on_preserve: bool = False,
        timeline_key: str | None = None,
        fallback_text: str | None = None,
        mention_on_ping: bool = True,
    ) -> str | None:
        """Deliver a final card while triggering Feishu popup/unread notifications per policy."""
        msg_id, _is_card = await self._deliver_final_card_with_meta(
            chat_id=chat_id,
            card=card,
            progress_card_msg_id=progress_card_msg_id,
            reply_to_message_id=reply_to_message_id,
            reply_in_thread=reply_in_thread,
            elapsed_seconds=elapsed_seconds,
            workspace_name=workspace_name,
            doc_alias=doc_alias,
            requester_open_id=requester_open_id,
            is_group=is_group,
            ping_summary=ping_summary,
            tool_calls_count=tool_calls_count,
            force_notify=force_notify,
            allow_notify=allow_notify,
            preserve_position=preserve_position,
            alert_on_preserve=alert_on_preserve,
            timeline_key=timeline_key,
            fallback_text=fallback_text,
            mention_on_ping=mention_on_ping,
        )
        return msg_id

    def _plan_turn_delivery(
        self,
        *,
        session_key: str,
        tkey: str,
        msg: IncomingMessage,
        source_messages: list[IncomingMessage] | None,
        card_msg_id: str | None,
        prompt_arrival_seq: int | None,
        interleaved_before_card: bool,
        elapsed_seconds: float,
        force_notify: bool = False,
        ping_summary: str = "✅ 任务已完成",
        immediate_alert_on_preserve: bool = False,
    ) -> tuple[bool, bool, str | None, str | None]:
        """Compute `(preserve_position, effective_force_notify, mention_open_id, quote_prompt)`.

        - Preserves `Q1 -> A1 -> Q2 -> A2` in-place when follow-ups are already queued, deferring
          the popup notification to the final turn in the queued chain.
        - Automatically adds a compact prompt quote whenever other visible messages interleaved
          between the user's question and the delivered card.
        """
        preserve_pos = (
            card_msg_id is not None
            and self.settings.feishu.preserve_reply_order_on_queue
            and self.settings.feishu.completion_notify_mode == "new_card"
            and self._has_queued_user_followup(session_key)
        )
        carried_notify = (not preserve_pos) and (session_key in self._deferred_notify_sessions)
        if not preserve_pos:
            self._deferred_notify_sessions.pop(session_key, None)

        effective_force = force_notify or carried_notify
        would_notify = self._should_notify_completion(
            elapsed_seconds=elapsed_seconds,
            force_notify=effective_force,
        )
        if preserve_pos and would_notify:
            if immediate_alert_on_preserve:
                self._deferred_notify_sessions.pop(session_key, None)
            else:
                self._deferred_notify_sessions[session_key] = _DeferredNotify(
                    chat_id=msg.chat_id,
                    ping_summary=ping_summary,
                    requester_open_id=msg.sender_open_id,
                    is_group=(msg.chat_type == "group"),
                    reply_to_message_id=msg.message_id,
                    reply_in_thread=self._should_reply_in_thread(msg),
                    timeline_key=tkey,
                )

        will_send_new_card = (
            card_msg_id is None
            or (
                would_notify
                and not preserve_pos
                and self.settings.feishu.completion_notify_mode == "new_card"
            )
        )
        current_seq = self._timeline_seq.get(tkey, 0)
        is_interleaved = self.settings.feishu.quote_prompt_on_interleave and (
            (will_send_new_card and prompt_arrival_seq is not None and current_seq > prompt_arrival_seq)
            or (not will_send_new_card and interleaved_before_card)
        )
        quote_prompt = _reply_quote_for_prompt(msg, source_messages) if is_interleaved else None
        mention_id = self._mention_open_id_for_card(
            is_group=(msg.chat_type == "group"),
            requester_open_id=msg.sender_open_id,
            will_notify=(would_notify and not preserve_pos),
            will_send_new_card=will_send_new_card,
        )
        return preserve_pos, effective_force, mention_id, quote_prompt

    # ------------------------------------------------------------------
    # Persistent ACP `/swarm` Live Coordinator Sessions
    # ------------------------------------------------------------------
    async def _release_active_swarm(self, active: _ActiveSwarmSession) -> None:
        """Delete all turn tokens for `active` and release its ACP session (idempotent)."""
        if self._active_swarm_sessions.get(active.session_key) is active:
            self._active_swarm_sessions.pop(active.session_key, None)
        active.done_event.set()
        for tok in list(active.turn_tokens):
            with contextlib.suppress(Exception):
                self.store.delete_active_turn(tok)
        active.turn_tokens.clear()
        if active.released:
            return
        active.released = True
        try:
            await self._acp_pool.release_session(active.binary, active.conversation_id)
        except Exception as exc:
            logger.warning(
                "Failed to release ACP Swarm session %s (%s): %s",
                active.conversation_id[:8],
                active.binary,
                exc,
            )

    async def _cancel_acp_swarm_session(self, active: _ActiveSwarmSession) -> None:
        """Cancel a live ACP Swarm session via `session/cancel` and ensure prompt cleanup."""
        try:
            await active.client.cancel_session(active.conversation_id)
        except Exception as exc:
            logger.warning(
                "ACP cancel_session failed for %s: %s",
                active.conversation_id[:8],
                exc,
            )
        try:
            await asyncio.wait_for(active.done_event.wait(), timeout=3.0)
        except TimeoutError:
            watcher = active.current_watcher_task
            if watcher is not None and not watcher.done():
                watcher.cancel()
                await asyncio.gather(watcher, return_exceptions=True)
            await self._release_active_swarm(active)

    async def _download_turn_attachments(
        self,
        messages: list[IncomingMessage],
        turn_token: str,
    ) -> list[AttachmentRef]:
        attachments: list[AttachmentRef] = []
        for src_msg in messages:
            attachments.extend(src_msg.attachments)
            if self.media_manager is not None:
                try:
                    downloaded = await asyncio.to_thread(
                        self.media_manager.download_incoming_attachments,
                        src_msg,
                        turn_token,
                    )
                    if downloaded:
                        attachments.extend(downloaded)
                except Exception as exc:
                    logger.warning(
                        "Failed to download incoming attachments for %s: %s",
                        src_msg.message_id,
                        exc,
                    )
        return attachments

    async def _execute_swarm_launch_request(
        self,
        req: _SwarmLaunchRequest,
        *,
        prompt_arrival_seq: int | None = None,
    ) -> None:
        """Execute a queued conversational `start_feishu_swarm` request on the session worker."""
        if req.source_turn_token:
            self._swarm_handoff_turns.discard(req.source_turn_token)
        session_key = req.session_key
        session = self._ensure_session(session_key)
        perms = self._resolve_msg_execution_permissions(req.msg)
        if perms is None or not perms.can_use_swarm:
            logger.warning(
                "Refusing MCP swarm launch in %s for %s: revoked or lacks can_use_swarm.",
                session_key,
                req.msg.sender_open_id or "unknown",
            )
            self.store.append_audit_log(
                actor_open_id=req.msg.sender_open_id or "unknown",
                chat_id=session_key,
                action="mcp_swarm_start",
                target=session.agy_conversation_id or "new",
                status="denied",
                detail={"reason": "revoked_or_no_swarm_permission"},
            )
            return
        self.store.append_audit_log(
            actor_open_id=req.msg.sender_open_id,
            chat_id=session_key,
            action="mcp_swarm_start",
            target=session.agy_conversation_id or "new",
            status="started",
            detail={"preview": req.swarm_prompt[:140]},
        )
        if self._can_use_unrestricted_acp_swarm(
            chat_id=req.msg.chat_id,
            chat_type=req.msg.chat_type,
            session_workspace_name=session.workspace_name,
            permissions=perms,
        ):
            if session_key in self._active_swarm_sessions:
                routed = await self._handle_swarm_followup(
                    session_key,
                    req.msg,
                    arrival_seq=prompt_arrival_seq,
                    permissions=perms,
                )
                if routed:
                    return
            await self._start_acp_swarm_session(
                req.msg,
                session,
                swarm_prompt=req.swarm_prompt,
                prompt_arrival_seq=prompt_arrival_seq,
                permissions=perms,
            )
            return
        semaphore = self._semaphore or asyncio.Semaphore(self.settings.app.max_concurrency)
        async with semaphore:
            await self._run_ai_turn(
                req.msg,
                session,
                prompt_arrival_seq=prompt_arrival_seq,
                raw_prompt=req.swarm_prompt,
                allow_slash_commands=True,
                is_swarm_launch=True,
                permissions=perms,
            )

    async def _start_acp_swarm_session(
        self,
        msg: IncomingMessage,
        session: ChatSession,
        *,
        swarm_prompt: str,
        source_messages: list[IncomingMessage] | None = None,
        prompt_arrival_seq: int | None = None,
        permissions: EffectivePermissions | None = None,
    ) -> None:
        """Launch `/swarm <task>` on a persistent `agy acp` session and release the FIFO worker."""
        session_key = session.chat_id
        in_thread = self._should_reply_in_thread(msg)
        tkey = self._timeline_key(msg.chat_id, session_key, in_thread)
        effective_perms = self._resolve_msg_execution_permissions(msg, permissions)
        if effective_perms is None or not effective_perms.is_admin:
            logger.warning(
                "Refusing ACP Swarm session in %s for %s: requires admin permissions.",
                session_key,
                msg.sender_open_id or "unknown",
            )
            self.store.append_audit_log(
                actor_open_id=msg.sender_open_id or "unknown",
                chat_id=session_key,
                action="acp_swarm_start",
                target=session_key,
                status="denied",
                detail={"reason": "requires_admin"},
            )
            return

        try:
            effective_ws_name, workspace_path, file_access = (
                self._resolve_turn_workspace_and_file_access(
                    chat_id=msg.chat_id,
                    chat_type=msg.chat_type,
                    session_workspace_name=session.workspace_name,
                    permissions=effective_perms,
                )
            )
        except AuthorizationError as exc:
            await asyncio.to_thread(
                self.client.send_card_message,
                msg.chat_id,
                build_error_card("工作区配置无效", str(exc)),
                reply_to_message_id=msg.message_id,
                reply_in_thread=in_thread,
            )
            return

        if file_access.enforced_by_group or file_access.restrict_to_allowed_dirs:
            logger.warning(
                "Refusing unrestricted ACP Swarm session in %s for %s: restricted by file_scope=%s.",
                session_key,
                msg.sender_open_id or "unknown",
                file_access.scope,
            )
            self.store.append_audit_log(
                actor_open_id=msg.sender_open_id or "unknown",
                chat_id=session_key,
                action="acp_swarm_start",
                target=session_key,
                status="denied",
                detail={
                    "reason": "group_file_scope_restricted",
                    "file_scope": file_access.scope,
                },
            )
            return

        swarm_timeout = self.settings.agy.swarm_timeout_seconds
        swarm_ttl = (
            max(swarm_timeout + 120, 600)
            if swarm_timeout > 0
            else _UNLIMITED_TURN_TTL_SECONDS
        )
        if msg.chat_type == "group":
            self._mark_group_message_dispatched(msg.message_id)
            for src in source_messages or []:
                self._mark_group_message_dispatched(src.message_id)
        turn = self.store.create_active_turn(
            chat_id=session_key,
            requester_open_id=msg.sender_open_id,
            workspace_name=effective_ws_name,
            doc_alias=session.doc_alias,
            reply_to_message_id=msg.message_id if in_thread else None,
            reply_in_thread=in_thread,
            role=effective_perms.role,
            permissions=effective_perms,
            chat_type=msg.chat_type,
            file_scope="",
            allowed_paths=file_access.allowed_dirs,
            ttl_seconds=swarm_ttl,
        )

        effective_account = self._resolve_session_account(session)
        account_label = effective_account.compact_label

        card_msg_id: str | None = None
        opened_cid: str | None = None
        active: _ActiveSwarmSession | None = None
        try:
            attachments = await self._download_turn_attachments(
                source_messages if source_messages else [msg],
                turn.turn_token,
            )
            thinking_card = build_thinking_card(
                session.workspace_name,
                session.doc_alias,
                msg.text,
                account=account_label,
                is_swarm=True,
            )
            try:
                card_msg_id = await asyncio.to_thread(
                    self.client.send_card_message,
                    msg.chat_id,
                    thinking_card,
                    reply_to_message_id=msg.message_id or None,
                    reply_in_thread=in_thread,
                )
            except Exception as exc:
                logger.warning("Failed to send Swarm thinking card in %s: %s", session_key, exc)

            prompt = swarm_prompt
            if attachments:
                att_lines = [
                    f"- [{att.kind}] {att.file_name}: {att.local_path}"
                    for att in attachments
                ]
                prompt = f"{prompt}\n\nAttached local files:\n" + "\n".join(att_lines)

            client = await self._acp_pool.get_client(effective_account.binary)
            effective_mode = self.settings.agy.mode or None
            effective_model = self._resolve_acp_turn_model(
                explicit_model=session.model_override,
                account_name=effective_account.name,
            )
            open_kwargs: dict[str, Any] = {
                "cwd": workspace_path,
                "conversation_id": session.agy_conversation_id,
                "mode": effective_mode,
                "model": effective_model,
            }
            if isinstance(client, AgyAcpClient):
                open_kwargs["pin"] = True
            opened_cid = await client.open_session(**open_kwargs)
            self._persist_conversation_id(session_key, session, opened_cid)

            now_mono = time.monotonic()
            active = _ActiveSwarmSession(
                session_key=session_key,
                feishu_chat_id=msg.chat_id,
                conversation_id=opened_cid,
                binary=effective_account.binary,
                account_name=effective_account.name,
                account_label=account_label,
                workspace_name=session.workspace_name,
                workspace_path=workspace_path,
                doc_alias=session.doc_alias,
                reply_in_thread=in_thread,
                requester_open_id=msg.sender_open_id,
                client=client,
                started_at=now_mono,
                deadline_monotonic=(
                    now_mono + float(swarm_timeout) if swarm_timeout > 0 else None
                ),
            )
            active.turn_tokens.add(turn.turn_token)
            self._active_swarm_sessions[session_key] = active

            async with active.handoff_lock:
                await self._dispatch_acp_swarm_prompt_locked(
                    active=active,
                    msg=msg,
                    prompt=prompt,
                    card_msg_id=card_msg_id,
                    turn_token=turn.turn_token,
                    is_initial_launch=True,
                )
        except Exception as exc:
            logger.exception("Failed to launch ACP Swarm session in %s", session_key)
            if active is not None:
                await self._release_active_swarm(active)
            else:
                with contextlib.suppress(Exception):
                    self.store.delete_active_turn(turn.turn_token)
                if opened_cid:
                    with contextlib.suppress(Exception):
                        await self._acp_pool.release_session(effective_account.binary, opened_cid)
            is_group_chat = msg.chat_type == "group"
            err_ping = format_card_summary("❌ 启动 Swarm 失败", str(exc))
            will_notify = self._should_notify_completion(elapsed_seconds=0.0, force_notify=True)
            will_send_new = card_msg_id is None or (
                will_notify and self.settings.feishu.completion_notify_mode == "new_card"
            )
            err_card = build_error_card(
                "Antigravity 执行失败",
                str(exc),
                mention_open_id=self._mention_open_id_for_card(
                    is_group=is_group_chat,
                    requester_open_id=msg.sender_open_id,
                    will_notify=will_notify,
                    will_send_new_card=will_send_new,
                ),
            )
            with contextlib.suppress(Exception):
                await self._deliver_final_card(
                    chat_id=msg.chat_id,
                    card=err_card,
                    progress_card_msg_id=card_msg_id,
                    reply_to_message_id=msg.message_id,
                    reply_in_thread=in_thread,
                    elapsed_seconds=0.0,
                    workspace_name=session.workspace_name,
                    doc_alias=session.doc_alias,
                    requester_open_id=msg.sender_open_id,
                    is_group=is_group_chat,
                    ping_summary=err_ping,
                    force_notify=True,
                    timeline_key=tkey,
                )

    async def _handle_swarm_followup(
        self,
        session_key: str,
        msg: IncomingMessage,
        *,
        arrival_seq: int | None = None,
        permissions: EffectivePermissions | None = None,
    ) -> bool:
        """Route a mid-Swarm message directly to the live ACP coordinator without cancelling workers."""
        active = self._active_swarm_sessions.get(session_key)
        if active is None:
            return False

        in_thread = active.reply_in_thread
        tkey = self._timeline_key(msg.chat_id, session_key, in_thread)

        async with active.handoff_lock:
            if (
                self._active_swarm_sessions.get(session_key) is not active
                or active.cancel_requested
                or active.done_event.is_set()
                or self._stopping
            ):
                return False

            remaining_ttl = (
                max(int(active.deadline_monotonic - time.monotonic()) + 120, 600)
                if active.deadline_monotonic is not None
                else _UNLIMITED_TURN_TTL_SECONDS
            )
            effective_perms = self._resolve_msg_execution_permissions(msg, permissions)
            if effective_perms is None or not (
                effective_perms.is_admin or effective_perms.can_admin_commands
            ):
                logger.warning(
                    "Refusing ACP Swarm follow-up in %s for %s: requires admin permissions.",
                    session_key,
                    msg.sender_open_id or "unknown",
                )
                self.store.append_audit_log(
                    actor_open_id=msg.sender_open_id or "unknown",
                    chat_id=session_key,
                    action="acp_swarm_followup",
                    target=session_key,
                    status="denied",
                    detail={"reason": "requires_admin"},
                )
                return False
            try:
                _, _, followup_file_access = self._resolve_turn_workspace_and_file_access(
                    chat_id=msg.chat_id,
                    chat_type=msg.chat_type,
                    session_workspace_name=active.workspace_name,
                    permissions=effective_perms,
                )
            except AuthorizationError:
                return False
            if followup_file_access.enforced_by_group or followup_file_access.restrict_to_allowed_dirs:
                logger.warning(
                    "Refusing ACP Swarm follow-up in %s for %s: restricted by file_scope=%s.",
                    session_key,
                    msg.sender_open_id or "unknown",
                    followup_file_access.scope,
                )
                self.store.append_audit_log(
                    actor_open_id=msg.sender_open_id or "unknown",
                    chat_id=session_key,
                    action="acp_swarm_followup",
                    target=session_key,
                    status="denied",
                    detail={
                        "reason": "group_file_scope_restricted",
                        "file_scope": followup_file_access.scope,
                    },
                )
                return False
            turn = self.store.create_active_turn(
                chat_id=session_key,
                requester_open_id=msg.sender_open_id,
                workspace_name=active.workspace_name,
                doc_alias=active.doc_alias,
                reply_to_message_id=msg.message_id if in_thread else None,
                reply_in_thread=in_thread,
                role=effective_perms.role,
                permissions=effective_perms,
                chat_type=msg.chat_type,
                file_scope="",
                allowed_paths=followup_file_access.allowed_dirs,
                ttl_seconds=remaining_ttl,
            )
            active.turn_tokens.add(turn.turn_token)

            attachments = await self._download_turn_attachments([msg], turn.turn_token)
            followup_prompt = _build_swarm_followup_prompt(
                msg.text,
                turn_token=turn.turn_token,
                attachments=attachments,
            )

            card_msg_id: str | None = None
            thinking_card = build_thinking_card(
                active.workspace_name,
                active.doc_alias,
                msg.text,
                account=active.account_label,
                is_swarm=False,
            )
            try:
                card_msg_id = await asyncio.to_thread(
                    self.client.send_card_message,
                    msg.chat_id,
                    thinking_card,
                    reply_to_message_id=msg.message_id or None,
                    reply_in_thread=in_thread,
                )
            except Exception as exc:
                logger.warning("Failed to send Swarm follow-up card in %s: %s", session_key, exc)

            try:
                await self._dispatch_acp_swarm_prompt_locked(
                    active=active,
                    msg=msg,
                    prompt=followup_prompt,
                    card_msg_id=card_msg_id,
                    turn_token=turn.turn_token,
                    is_initial_launch=False,
                )
            except Exception as exc:
                logger.error("Failed to send mid-Swarm follow-up in %s: %s", session_key, exc)
                is_group_chat = msg.chat_type == "group"
                err_ping = format_card_summary("❌ Swarm 对话发送失败", str(exc))
                will_notify = self._should_notify_completion(elapsed_seconds=0.0, force_notify=True)
                will_send_new = card_msg_id is None or (
                    will_notify and self.settings.feishu.completion_notify_mode == "new_card"
                )
                err_card = build_error_card(
                    "Antigravity 执行失败",
                    str(exc),
                    mention_open_id=self._mention_open_id_for_card(
                        is_group=is_group_chat,
                        requester_open_id=msg.sender_open_id,
                        will_notify=will_notify,
                        will_send_new_card=will_send_new,
                    ),
                )
                with contextlib.suppress(Exception):
                    await self._deliver_final_card(
                        chat_id=msg.chat_id,
                        card=err_card,
                        progress_card_msg_id=card_msg_id,
                        reply_to_message_id=msg.message_id,
                        reply_in_thread=in_thread,
                        elapsed_seconds=0.0,
                        workspace_name=active.workspace_name,
                        doc_alias=active.doc_alias,
                        requester_open_id=msg.sender_open_id,
                        is_group=is_group_chat,
                        ping_summary=err_ping,
                        force_notify=True,
                        timeline_key=tkey,
                    )
                await self._release_active_swarm(active)
            return True

    async def _dispatch_acp_swarm_prompt_locked(
        self,
        *,
        active: _ActiveSwarmSession,
        msg: IncomingMessage,
        prompt: str,
        card_msg_id: str | None,
        turn_token: str,
        is_initial_launch: bool,
    ) -> None:
        """Send an ACP `session/prompt` (handing off any prior handle) and spawn its background watcher."""
        loop = self._ensure_loop_initialized()
        in_thread = active.reply_in_thread
        tkey = self._timeline_key(msg.chat_id, active.session_key, in_thread)
        min_interval = self.settings.feishu.card_update_interval_seconds
        conv_key = active.conversation_id.lower()

        tracker = TurnProgressTracker()
        flush_lock = asyncio.Lock()
        cur_card_msg_id: str | None = card_msg_id
        turn_finished = False
        card_finalized = False
        ever_finalized_mid_reply = False
        resumed_live_tracker = False
        has_text_in_segment = False
        saw_usage_boundary_with_text = False
        last_flush_ts = 0.0
        handle_ref: list[AcpPromptHandle | None] = [None]

        def _is_handed_off() -> bool:
            h = handle_ref[0]
            return bool(h is not None and h.handed_off)

        async def _flush_streaming_card() -> None:
            nonlocal last_flush_ts
            if cur_card_msg_id is None or turn_finished or card_finalized or _is_handed_off():
                return
            async with flush_lock:
                if cur_card_msg_id is None or turn_finished or card_finalized or _is_handed_off():
                    return
                now_ts = time.monotonic()
                tracker.dirty = False
                last_flush_ts = now_ts
                live_swarm_md: str | None = None
                live_swarm_id: str | None = None
                live_snap_for_card: Any | None = None
                try:
                    live_snap = await asyncio.to_thread(
                        self.swarm_inspector.inspect_swarm,
                        active.conversation_id,
                        max_posts=20,
                    )
                    if live_snap is not None and (
                        live_snap.members or live_snap.posts or is_initial_launch
                    ):
                        live_swarm_md = render_live_swarm_section(live_snap)
                        live_swarm_id = live_snap.swarm_id
                        live_snap_for_card = live_snap
                except Exception as exc:
                    logger.debug(
                        "Live ACP Swarm inspection skipped for %s: %s",
                        active.conversation_id,
                        exc,
                    )
                if live_swarm_id is None and is_initial_launch:
                    live_swarm_id = active.conversation_id
                    live_swarm_md = (
                        "🐝 **Swarm 正在初始化中…**\n"
                        "> 协调者正在规划任务并创建并发成员，下方看板与留言动态将自动刷新。"
                    )
                streaming_elapsed = (
                    max(0.0, now_ts - active.started_at)
                    if resumed_live_tracker
                    else max(0.0, now_ts - tracker.started_at)
                )
                streaming_card = build_streaming_card(
                    active.workspace_name,
                    active.doc_alias,
                    tracker.render_display_text(),
                    status_line=tracker.status_line,
                    progress_lines=tracker.render_progress_lines(now=now_ts),
                    swarm_section=live_swarm_md,
                    swarm_snapshot=live_snap_for_card,
                    swarm_id=live_swarm_id,
                    swarm_chat_id=msg.chat_id,
                    swarm_reply_to=msg.message_id if in_thread else "",
                    swarm_in_thread=in_thread,
                    elapsed_seconds=streaming_elapsed,
                    completed_steps=tracker.completed_count,
                    active_steps=tracker.active_count,
                    account=active.account_label,
                    include_snapshot_reply=not resumed_live_tracker,
                )
                try:
                    await asyncio.to_thread(
                        self.client.update_card_message,
                        cur_card_msg_id,
                        streaming_card,
                    )
                except Exception as exc:
                    logger.warning(
                        "ACP Swarm streaming card update failed for %s: %s",
                        cur_card_msg_id,
                        exc,
                    )

        async def _finalize_mid_swarm_reply(snap: Any) -> None:
            nonlocal cur_card_msg_id, card_finalized, ever_finalized_mid_reply
            nonlocal resumed_live_tracker, has_text_in_segment, tracker, last_flush_ts
            async with flush_lock:
                if card_finalized or turn_finished or _is_handed_off():
                    return
                reply_text = tracker.render_display_text()
                reply_summary_src = tracker.final_segment_text or reply_text
                if not reply_text:
                    return
                reply_elapsed = max(0.0, time.monotonic() - tracker.started_at)
                reply_tools = tracker.total_tool_calls
                reply_card_id = cur_card_msg_id
                card_finalized = True
                ever_finalized_mid_reply = True
                resumed_live_tracker = False
                cur_card_msg_id = None
                has_text_in_segment = False
                tracker = TurnProgressTracker()
                last_flush_ts = 0.0

            latest_session = self._ensure_session(active.session_key)
            resolved_model_info = self.runtime_info.resolve_effective_model(
                latest_session,
                account_name=active.account_name,
            )
            working_workers = (
                sum(
                    1
                    for m in snap.members
                    if m.state == "working"
                    and m.role != "coordinator"
                    and m.name != "coordinator"
                )
                if snap is not None
                else 0
            )
            is_group_chat = msg.chat_type == "group"
            worker_status_label = (
                f"后台仍有 {working_workers} 位成员协同中，{_format_duration_brief(reply_elapsed)}"
                if working_workers > 0
                else f"后台协同中，{_format_duration_brief(reply_elapsed)}"
            )
            reply_ping = format_card_summary(
                f"🐝 Swarm 协调者阶段回复（{worker_status_label}）",
                reply_summary_src,
                max_chars=240,
            )
            will_notify = self._should_notify_completion(
                elapsed_seconds=reply_elapsed,
                force_notify=True,
            )
            will_send_new = reply_card_id is None or (
                will_notify and self.settings.feishu.completion_notify_mode == "new_card"
            )
            mention_id = self._mention_open_id_for_card(
                is_group=is_group_chat,
                requester_open_id=msg.sender_open_id,
                will_notify=will_notify,
                will_send_new_card=will_send_new,
            )
            reply_card = build_result_card(
                active.workspace_name,
                active.doc_alias,
                reply_text,
                duration_seconds=reply_elapsed,
                conversation_id=active.conversation_id,
                model=resolved_model_info.compact_name or None,
                account=active.account_label,
                tool_calls_count=reply_tools,
                mention_open_id=mention_id,
                swarm_id=snap.swarm_id if snap is not None else active.conversation_id,
                swarm_snapshot=snap,
                swarm_chat_id=msg.chat_id,
                swarm_reply_to=msg.message_id if in_thread else "",
                swarm_in_thread=in_thread,
                swarm_status="in_progress",
                summary_text=reply_summary_src,
            )
            await self._deliver_final_card(
                chat_id=msg.chat_id,
                card=reply_card,
                progress_card_msg_id=reply_card_id,
                reply_to_message_id=msg.message_id,
                reply_in_thread=in_thread,
                elapsed_seconds=reply_elapsed,
                workspace_name=active.workspace_name,
                doc_alias=active.doc_alias,
                requester_open_id=msg.sender_open_id,
                is_group=is_group_chat,
                ping_summary=reply_ping,
                tool_calls_count=reply_tools,
                force_notify=True,
                timeline_key=tkey,
                fallback_text=reply_text,
            )
            await self._dispatch_unnotified_approvals(
                active.session_key,
                feishu_chat_id=msg.chat_id,
                reply_to_message_id=msg.message_id if in_thread else None,
                reply_in_thread=in_thread,
            )

            # Immediately re-open a live Swarm progress tracker card underneath so the user
            # continuously sees active worker status & board updates until final completion.
            if turn_finished or _is_handed_off():
                return
            latest_snap = snap
            try:
                refreshed = await asyncio.to_thread(
                    self.swarm_inspector.inspect_swarm,
                    active.conversation_id,
                    max_posts=20,
                )
                if refreshed is not None:
                    latest_snap = refreshed
            except Exception:
                pass
            still_working = bool(
                latest_snap is not None
                and any(
                    m.state == "working"
                    and m.role != "coordinator"
                    and m.name != "coordinator"
                    for m in latest_snap.members
                )
            )
            if not still_working or turn_finished or _is_handed_off():
                return

            now_ts = time.monotonic()
            live_swarm_md = render_live_swarm_section(latest_snap)
            live_tracker_card = build_streaming_card(
                active.workspace_name,
                active.doc_alias,
                "",
                status_line="Swarm 后台成员协同执行中...",
                swarm_section=live_swarm_md,
                swarm_snapshot=latest_snap,
                swarm_id=latest_snap.swarm_id,
                swarm_chat_id=msg.chat_id,
                swarm_reply_to=msg.message_id if in_thread else "",
                swarm_in_thread=in_thread,
                elapsed_seconds=max(0.0, now_ts - active.started_at),
                account=active.account_label,
                include_snapshot_reply=False,
            )
            live_card_id: str | None = None
            try:
                live_card_id = await asyncio.to_thread(
                    self.client.send_card_message,
                    msg.chat_id,
                    live_tracker_card,
                    reply_to_message_id=msg.message_id if in_thread else None,
                    reply_in_thread=in_thread,
                )
            except Exception as exc:
                logger.warning(
                    "Failed to open resumed live Swarm tracker card in %s: %s",
                    active.session_key,
                    exc,
                )
                return

            should_collapse_orphan = False
            async with flush_lock:
                if (
                    card_finalized
                    and cur_card_msg_id is None
                    and not turn_finished
                    and not _is_handed_off()
                ):
                    cur_card_msg_id = live_card_id
                    card_finalized = False
                    resumed_live_tracker = True
                    tracker.status_line = "Swarm 后台成员协同执行中..."
                    last_flush_ts = time.monotonic()
                else:
                    should_collapse_orphan = True

            if should_collapse_orphan and live_card_id:
                with contextlib.suppress(Exception):
                    await asyncio.to_thread(
                        self.client.update_card_message,
                        live_card_id,
                        build_progress_collapsed_card(
                            active.workspace_name,
                            active.doc_alias,
                            status_note="Swarm 状态已更新至下方最新回复",
                        ),
                    )

        async def _on_stream_event(event: AgyStreamEvent) -> None:
            nonlocal cur_card_msg_id, card_finalized, has_text_in_segment
            nonlocal saw_usage_boundary_with_text, tracker, last_flush_ts
            if turn_finished or _is_handed_off():
                return

            if event.event_type == "status" and event.step_type == "usage_update":
                if not has_text_in_segment:
                    return
                if not is_initial_launch and not card_finalized:
                    try:
                        snap = await asyncio.to_thread(
                            self.swarm_inspector.inspect_swarm,
                            active.conversation_id,
                            max_posts=20,
                        )
                    except Exception:
                        snap = None
                    if snap is not None:
                        coord = next(
                            (
                                m
                                for m in snap.members
                                if m.role == "coordinator" or m.name == "coordinator"
                            ),
                            None,
                        )
                        workers_active = any(
                            m.state == "working"
                            and m.role != "coordinator"
                            and m.name != "coordinator"
                            for m in snap.members
                        )
                        if coord is not None and coord.state == "waiting" and workers_active:
                            await _finalize_mid_swarm_reply(snap)
                            return
                if is_initial_launch:
                    saw_usage_boundary_with_text = True
                    has_text_in_segment = False
                return

            if event.event_type == "text_delta" and event.text:
                if card_finalized:
                    # Coordinator woke up after workers completed -> open clean final summary card
                    async with flush_lock:
                        if card_finalized and not turn_finished and not _is_handed_off():
                            card_finalized = False
                            tracker = TurnProgressTracker()
                            last_flush_ts = 0.0
                            has_text_in_segment = False
                            saw_usage_boundary_with_text = False
                            if cur_card_msg_id is None:
                                summary_thinking = build_thinking_card(
                                    active.workspace_name,
                                    active.doc_alias,
                                    "🐝 Swarm 后台成员已完成，正在汇总最终报告...",
                                    account=active.account_label,
                                    is_swarm=True,
                                )
                                try:
                                    cur_card_msg_id = await asyncio.to_thread(
                                        self.client.send_card_message,
                                        msg.chat_id,
                                        summary_thinking,
                                        reply_to_message_id=msg.message_id if in_thread else None,
                                        reply_in_thread=in_thread,
                                    )
                                except Exception as exc:
                                    logger.warning(
                                        "Failed to send Swarm final-summary card in %s: %s",
                                        active.session_key,
                                        exc,
                                    )
                elif saw_usage_boundary_with_text:
                    if tracker.chunks:
                        tracker.chunks.append("\n\n")
                        tracker.mark_segment_boundary()
                    saw_usage_boundary_with_text = False
                has_text_in_segment = True
            elif card_finalized:
                # Ignore silent background tool calls/thoughts after mid-Swarm reply finalized
                return

            changed = tracker.on_event(event)
            if cur_card_msg_id is None or turn_finished or card_finalized or not changed:
                return
            now_ts = time.monotonic()
            if last_flush_ts == 0.0 or (now_ts - last_flush_ts) >= min_interval:
                await _flush_streaming_card()

        async def _progress_ticker_loop() -> None:
            try:
                while not turn_finished and not _is_handed_off():
                    await asyncio.sleep(0.3)
                    if turn_finished or _is_handed_off():
                        break
                    if cur_card_msg_id is None or card_finalized:
                        continue
                    now_ts = time.monotonic()
                    since_flush = (
                        now_ts - last_flush_ts
                        if last_flush_ts > 0.0
                        else (now_ts - tracker.started_at)
                    )
                    if (
                        (tracker.dirty and since_flush >= min_interval)
                        or since_flush >= _PROGRESS_HEARTBEAT_SECONDS
                    ):
                        await _flush_streaming_card()
            except asyncio.CancelledError:
                return

        async def _finalize_handed_off_card() -> None:
            if cur_card_msg_id is None or card_finalized:
                return
            async with flush_lock:
                if cur_card_msg_id is None or card_finalized:
                    return
                interim_text = tracker.render_display_text()
                elapsed = max(0.0, time.monotonic() - tracker.started_at)
                tools = tracker.total_tool_calls
            handoff_note = "💬 后续对话已转入下方最新回复"
            if not interim_text:
                handoff_card = build_progress_collapsed_card(
                    active.workspace_name,
                    active.doc_alias,
                    duration_seconds=elapsed,
                    tool_calls_count=tools,
                    status_note="后续对话已转入下方最新回复",
                )
            else:
                body = f"{interim_text}\n\n---\n*{handoff_note}*"
                latest_session = self._ensure_session(active.session_key)
                resolved_model_info = self.runtime_info.resolve_effective_model(
                    latest_session,
                    account_name=active.account_name,
                )
                handoff_card = build_result_card(
                    active.workspace_name,
                    active.doc_alias,
                    body,
                    duration_seconds=elapsed,
                    conversation_id=active.conversation_id,
                    model=resolved_model_info.compact_name or None,
                    account=active.account_label,
                    tool_calls_count=tools,
                    mention_open_id=None,
                    swarm_id=active.conversation_id,
                    swarm_chat_id=msg.chat_id,
                    swarm_reply_to=msg.message_id if in_thread else "",
                    swarm_in_thread=in_thread,
                    swarm_status="handoff",
                )
            try:
                await asyncio.to_thread(
                    self.client.update_card_message,
                    cur_card_msg_id,
                    handoff_card,
                )
            except Exception as exc:
                logger.warning(
                    "Failed to finalize handed-off Swarm card %s: %s",
                    cur_card_msg_id,
                    exc,
                )

        # Mark prior handle handed off before sending the new prompt
        prev_handle = active.current_handle
        if prev_handle is not None and not prev_handle.future.done():
            prev_handle.handed_off = True

        handle = await active.client.send_prompt(
            active.conversation_id,
            prompt,
            on_event=_on_stream_event,
        )
        handle_ref[0] = handle
        active.current_handle = handle
        active.generation += 1
        self._live_swarm_flushers[conv_key] = _flush_streaming_card

        async def _watch_handle() -> None:
            nonlocal turn_finished
            ticker_task = asyncio.create_task(
                _progress_ticker_loop(),
                name=f"acp-swarm-ticker-{turn_token[:8]}",
            )
            if is_initial_launch and cur_card_msg_id is not None:
                await _flush_streaming_card()

            result_payload: dict[str, Any] | None = None
            wait_error: Exception | None = None
            timed_out = False
            was_cancelled = False
            try:
                if active.deadline_monotonic is not None:
                    remaining = max(0.05, active.deadline_monotonic - time.monotonic())
                    result_payload = await asyncio.wait_for(
                        asyncio.shield(handle.future),
                        timeout=remaining,
                    )
                else:
                    result_payload = await asyncio.shield(handle.future)
            except TimeoutError:
                timed_out = True
                handle.future.add_done_callback(
                    lambda f: f.exception() if not f.cancelled() else None
                )
            except asyncio.CancelledError:
                was_cancelled = True
                handle.future.add_done_callback(
                    lambda f: f.exception() if not f.cancelled() else None
                )
            except Exception as exc:
                wait_error = exc
            finally:
                turn_finished = True
                if self._live_swarm_flushers.get(conv_key) is _flush_streaming_card:
                    self._live_swarm_flushers.pop(conv_key, None)
                ticker_task.cancel()
                await asyncio.gather(ticker_task, return_exceptions=True)

            # Fast path: already handed off to a newer follow-up prompt
            if handle.handed_off and not self._stopping and not active.cancel_requested:
                await _finalize_handed_off_card()
                active.turn_tokens.discard(turn_token)
                with contextlib.suppress(Exception):
                    self.store.delete_active_turn(turn_token)
                return

            # Serialize terminal transition against any concurrent follow-up handoff
            async with active.handoff_lock:
                if handle.handed_off and not self._stopping and not active.cancel_requested:
                    handoff_confirmed = True
                else:
                    handoff_confirmed = False
                    if self._active_swarm_sessions.get(active.session_key) is active:
                        self._active_swarm_sessions.pop(active.session_key, None)
                    active.done_event.set()

            if handoff_confirmed:
                await _finalize_handed_off_card()
                active.turn_tokens.discard(turn_token)
                with contextlib.suppress(Exception):
                    self.store.delete_active_turn(turn_token)
                return

            is_group_chat = msg.chat_type == "group"
            stop_reason = (
                str(result_payload.get("stopReason") or "").strip().lower()
                if isinstance(result_payload, dict)
                else ""
            )

            try:
                if was_cancelled or active.cancel_requested or stop_reason == "cancelled":
                    self._cancel_unnotified_approvals(
                        active.session_key,
                        "Swarm aborted before completion",
                    )
                    if not self._stopping:
                        cancel_card = build_error_card(
                            "任务已取消",
                            "当前 Swarm 协作已被 `/cancel` 中断。",
                        )
                        await self._deliver_final_card(
                            chat_id=msg.chat_id,
                            card=cancel_card,
                            progress_card_msg_id=cur_card_msg_id,
                            reply_to_message_id=msg.message_id,
                            reply_in_thread=in_thread,
                            elapsed_seconds=0.0,
                            workspace_name=active.workspace_name,
                            doc_alias=active.doc_alias,
                            requester_open_id=msg.sender_open_id,
                            is_group=is_group_chat,
                            ping_summary="Swarm 已取消",
                            allow_notify=False,
                        )
                    return

                if timed_out:
                    self._cancel_unnotified_approvals(
                        active.session_key,
                        "Swarm timed out before completion",
                    )
                    with contextlib.suppress(Exception):
                        await active.client.cancel_session(active.conversation_id)
                    timeout_msg = (
                        f"Swarm 协作运行超过最大时限 ({self.settings.agy.swarm_timeout_seconds}s)，已自动中止。"
                    )
                    err_ping = format_card_summary("❌ 执行超时", timeout_msg)
                    will_notify = self._should_notify_completion(
                        elapsed_seconds=0.0,
                        force_notify=True,
                    )
                    will_send_new = cur_card_msg_id is None or (
                        will_notify and self.settings.feishu.completion_notify_mode == "new_card"
                    )
                    err_card = build_error_card(
                        "执行超时",
                        timeout_msg,
                        mention_open_id=self._mention_open_id_for_card(
                            is_group=is_group_chat,
                            requester_open_id=msg.sender_open_id,
                            will_notify=will_notify,
                            will_send_new_card=will_send_new,
                        ),
                    )
                    await self._deliver_final_card(
                        chat_id=msg.chat_id,
                        card=err_card,
                        progress_card_msg_id=cur_card_msg_id,
                        reply_to_message_id=msg.message_id,
                        reply_in_thread=in_thread,
                        elapsed_seconds=0.0,
                        workspace_name=active.workspace_name,
                        doc_alias=active.doc_alias,
                        requester_open_id=msg.sender_open_id,
                        is_group=is_group_chat,
                        ping_summary=err_ping,
                        force_notify=True,
                        timeline_key=tkey,
                    )
                    return

                if wait_error is not None:
                    self._cancel_unnotified_approvals(
                        active.session_key,
                        "Swarm execution failed",
                    )
                    logger.error(
                        "ACP Swarm execution error in session %s: %s",
                        active.session_key,
                        wait_error,
                    )
                    err_ping = format_card_summary("❌ Antigravity 执行失败", str(wait_error))
                    will_notify = self._should_notify_completion(
                        elapsed_seconds=0.0,
                        force_notify=True,
                    )
                    will_send_new = cur_card_msg_id is None or (
                        will_notify and self.settings.feishu.completion_notify_mode == "new_card"
                    )
                    err_card = build_error_card(
                        "Antigravity 执行失败",
                        str(wait_error),
                        mention_open_id=self._mention_open_id_for_card(
                            is_group=is_group_chat,
                            requester_open_id=msg.sender_open_id,
                            will_notify=will_notify,
                            will_send_new_card=will_send_new,
                        ),
                    )
                    await self._deliver_final_card(
                        chat_id=msg.chat_id,
                        card=err_card,
                        progress_card_msg_id=cur_card_msg_id,
                        reply_to_message_id=msg.message_id,
                        reply_in_thread=in_thread,
                        elapsed_seconds=0.0,
                        workspace_name=active.workspace_name,
                        doc_alias=active.doc_alias,
                        requester_open_id=msg.sender_open_id,
                        is_group=is_group_chat,
                        ping_summary=err_ping,
                        force_notify=True,
                        timeline_key=tkey,
                    )
                    return

                # Normal Swarm completion: deliver Final Swarm Summary + @mention + Auto Graph PNG
                final_swarm = None
                try:
                    final_swarm = await asyncio.to_thread(
                        self.swarm_inspector.inspect_swarm,
                        active.conversation_id,
                        max_posts=20,
                    )
                except Exception as exc:
                    logger.debug(
                        "Final ACP Swarm inspection skipped for %s: %s",
                        active.conversation_id,
                        exc,
                    )

                seg_text = tracker.render_display_text()
                if seg_text:
                    final_text = seg_text
                elif not ever_finalized_mid_reply:
                    final_text = (
                        _strip_leading_waiting_lines(handle.response_text.strip())
                        or "✅ Swarm 协作已完成。"
                    )
                else:
                    final_text = "✅ Swarm 所有后台成员已执行完毕。"
                final_summary_src = tracker.final_segment_text or final_text

                total_elapsed = max(0.0, time.monotonic() - active.started_at)
                latest_session = self._ensure_session(active.session_key)
                resolved_model_info = self.runtime_info.resolve_effective_model(
                    latest_session,
                    account_name=active.account_name,
                )
                turn_ping_summary = format_card_summary(
                    f"✅ Swarm 已完成（{_format_duration_brief(total_elapsed)}）",
                    final_summary_src,
                    max_chars=240,
                )
                will_notify = self._should_notify_completion(
                    elapsed_seconds=total_elapsed,
                    force_notify=True,
                )
                will_send_new = cur_card_msg_id is None or (
                    will_notify and self.settings.feishu.completion_notify_mode == "new_card"
                )
                mention_id = self._mention_open_id_for_card(
                    is_group=is_group_chat,
                    requester_open_id=msg.sender_open_id,
                    will_notify=will_notify,
                    will_send_new_card=will_send_new,
                )
                result_card = build_result_card(
                    active.workspace_name,
                    active.doc_alias,
                    final_text,
                    duration_seconds=total_elapsed,
                    conversation_id=active.conversation_id,
                    model=resolved_model_info.compact_name or None,
                    account=active.account_label,
                    tool_calls_count=tracker.total_tool_calls,
                    mention_open_id=mention_id,
                    swarm_id=(
                        final_swarm.swarm_id
                        if final_swarm is not None
                        else active.conversation_id
                    ),
                    swarm_snapshot=final_swarm,
                    swarm_chat_id=msg.chat_id,
                    swarm_reply_to=msg.message_id if in_thread else "",
                    swarm_in_thread=in_thread,
                    summary_text=final_summary_src,
                )
                await self._deliver_final_card(
                    chat_id=msg.chat_id,
                    card=result_card,
                    progress_card_msg_id=cur_card_msg_id,
                    reply_to_message_id=msg.message_id,
                    reply_in_thread=in_thread,
                    elapsed_seconds=total_elapsed,
                    workspace_name=active.workspace_name,
                    doc_alias=active.doc_alias,
                    requester_open_id=msg.sender_open_id,
                    is_group=is_group_chat,
                    ping_summary=turn_ping_summary,
                    tool_calls_count=tracker.total_tool_calls,
                    force_notify=True,
                    timeline_key=tkey,
                    fallback_text=final_text,
                )
                logger.info(
                    "ACP Swarm completed: session=%s conv=%s reply_chars=%d elapsed=%.1fs",
                    active.session_key,
                    active.conversation_id[:12],
                    len(final_text),
                    total_elapsed,
                )

                if (
                    self.settings.feishu.swarm_auto_graph
                    and final_swarm is not None
                    and len(final_swarm.members) >= 2
                ):
                    await self._send_swarm_graph_image(
                        final_swarm.swarm_id,
                        chat_id=msg.chat_id,
                        reply_to_message_id=msg.message_id if in_thread else None,
                        reply_in_thread=in_thread,
                        timeline_key=tkey,
                        report_error_card=False,
                    )

                await self._dispatch_unnotified_approvals(
                    active.session_key,
                    feishu_chat_id=msg.chat_id,
                    reply_to_message_id=msg.message_id if in_thread else None,
                    reply_in_thread=in_thread,
                )
            except Exception:
                logger.exception(
                    "Unhandled error delivering ACP Swarm completion in session %s",
                    active.session_key,
                )
                raise
            finally:
                await self._release_active_swarm(active)

        watcher_task = loop.create_task(
            _watch_handle(),
            name=f"acp-swarm-watch-{active.conversation_id[:8]}-{active.generation}",
        )
        active.current_watcher_task = watcher_task
        self._bg_tasks.add(watcher_task)
        watcher_task.add_done_callback(self._on_bg_task_done)

    @staticmethod
    def _format_group_context_messages(
        messages: list[GroupContextMessage],
        *,
        max_chars: int,
        bot_name: str = "",
    ) -> str:
        """Format unseen group messages chronologically as `[HH:MM] <Sender>: <content>`, trimming oldest first."""
        if not messages or max_chars <= 0:
            return ""
        formatted_lines: list[str] = []
        fallback_bot = (bot_name or "").strip() or "Assistant"
        for item in messages:
            content = " ".join((item.content or "").splitlines()).strip()
            if not content:
                continue
            try:
                ts_str = datetime.fromtimestamp(item.created_at_ms / 1000.0).strftime("%H:%M")
            except (OSError, OverflowError, ValueError):
                ts_str = "--:--"
            if item.sender_type == "app":
                who = (item.sender_name or "").strip() or fallback_bot
            else:
                raw_name = (item.sender_name or "").strip()
                if raw_name:
                    who = raw_name
                elif item.sender_open_id:
                    who = f"成员({item.sender_open_id[-6:]})"
                else:
                    who = "群成员"
            formatted_lines.append(f"[{ts_str}] {who}: {content}")

        if not formatted_lines:
            return ""

        # Keep the newest messages within `max_chars`
        kept_reversed: list[str] = []
        total_len = 0
        for line in reversed(formatted_lines):
            added_len = len(line) + (1 if kept_reversed else 0)
            if total_len + added_len > max_chars:
                if not kept_reversed:
                    kept_reversed.append(line[: max(1, max_chars - 1)].rstrip() + "…")
                break
            kept_reversed.append(line)
            total_len += added_len
        kept_reversed.reverse()
        return "\n".join(kept_reversed)

    async def _prepare_group_context(
        self,
        msg: IncomingMessage,
        session_key: str,
        *,
        source_messages: list[IncomingMessage] | None = None,
    ) -> tuple[str, int, bool]:
        """Backfill cold cache if enabled and collect incremental unseen group context for this turn.

        Returns `(formatted_context, max_seen_ms, context_enabled)`.
        """
        if msg.chat_type != "group":
            return "", 0, False

        group_policy, _ = self._resolve_group_policy(msg.chat_id)
        ctx_enabled = group_policy.context_enabled if group_policy is not None else True
        max_msgs = group_policy.context_max_messages if group_policy is not None else 50
        max_chars = group_policy.context_max_chars if group_policy is not None else 12000
        backfill = group_policy.context_backfill_on_miss if group_policy is not None else True
        if not ctx_enabled or max_msgs <= 0 or max_chars <= 0:
            return "", 0, False

        scope = self._resolve_group_session_scope(msg.chat_id)
        clean_thread_id = (msg.thread_id or "").strip()
        clean_root_id = (msg.root_id or "").strip()
        is_hybrid_main = scope == "hybrid" and not clean_thread_id
        is_hybrid_subtopic = scope == "hybrid" and bool(clean_thread_id)
        cursor_ms, cursor_msg_id = self.store.get_group_context_cursor(session_key)

        async def _store_backfilled_items(
            fetched: Any,
            *,
            strict_thread_id: str | None = None,
            allow_root_id: str = "",
        ) -> None:
            for item in fetched or []:
                if not isinstance(item, dict):
                    continue
                mid = str(item.get("message_id") or "").strip()
                if not mid:
                    continue
                item_tid = str(item.get("thread_id") or "").strip()
                if (
                    strict_thread_id is not None
                    and item_tid != strict_thread_id
                    and not (allow_root_id and mid == allow_root_id)
                ):
                    continue
                m_mentions = item.get("mentions") if isinstance(item.get("mentions"), list) else []
                self._cache_mention_names(m_mentions)
                raw_txt = str(item.get("text") or "")
                rendered_txt = (
                    render_mentions_as_names(raw_txt, m_mentions)
                    if m_mentions
                    else raw_txt.strip()
                )
                s_type = str(item.get("sender_type") or "user").strip().lower()
                s_oid = str(item.get("sender_open_id") or "").strip()
                s_name = str(item.get("sender_name") or "").strip()
                if s_type == "app":
                    s_name = s_name or self._bot_name or "Assistant"
                elif not s_name and s_oid:
                    s_name = await self._resolve_sender_display_name(
                        s_oid,
                        chat_id=msg.chat_id,
                        chat_type="group",
                    )
                self.store.record_group_message(
                    message_id=mid,
                    chat_id=msg.chat_id,
                    thread_id=item_tid,
                    root_id=str(item.get("root_id") or ""),
                    parent_id=str(item.get("parent_id") or ""),
                    sender_open_id=s_oid,
                    sender_name=s_name,
                    sender_type=s_type,
                    msg_type=str(item.get("msg_type") or "text"),
                    content=rendered_txt,
                    created_at_ms=item.get("created_at_ms"),
                )

        # Cold-cache best-effort backfill from Feishu History API (`im/v1/messages`)
        is_synthetic_event = (msg.event_id or "").startswith(
            ("topic_", "local_", "mcp_swarm_", "menu_")
        )
        list_fn = getattr(self.client, "list_chat_messages", None)
        if backfill and callable(list_fn) and not is_synthetic_event:
            need_chat_backfill = self.store.count_group_messages(msg.chat_id) <= 1 or (
                is_hybrid_main
                and cursor_ms == 0
                and not self.store.list_group_messages(
                    msg.chat_id,
                    exclude_message_id=msg.message_id,
                    limit=1,
                    thread_id="",
                )
            )
            if need_chat_backfill:
                try:
                    fetched = await asyncio.to_thread(
                        list_fn,
                        msg.chat_id,
                        container_id_type="chat",
                        page_size=min(50, max_msgs),
                    )
                    await _store_backfilled_items(fetched)
                except Exception as exc:
                    logger.warning(
                        "Best-effort group history backfill failed for %s: %s",
                        msg.chat_id,
                        exc,
                    )
            if (
                is_hybrid_subtopic
                and cursor_ms == 0
                and not self.store.list_group_messages(
                    msg.chat_id,
                    exclude_message_id=msg.message_id,
                    limit=1,
                    thread_id=clean_thread_id,
                )
            ):
                try:
                    fetched_thread = await asyncio.to_thread(
                        list_fn,
                        clean_thread_id,
                        container_id_type="thread",
                        page_size=min(50, max_msgs),
                    )
                    await _store_backfilled_items(
                        fetched_thread,
                        strict_thread_id=clean_thread_id,
                        allow_root_id=clean_root_id,
                    )
                except Exception as exc:
                    logger.warning(
                        "Best-effort sub-topic history backfill failed for %s/%s: %s",
                        msg.chat_id,
                        clean_thread_id,
                        exc,
                    )

        filter_thread: str | None
        if is_hybrid_main:
            filter_thread = ""
        elif is_hybrid_subtopic or (scope == "thread" and clean_thread_id):
            filter_thread = clean_thread_id
        else:
            filter_thread = None

        unseen = self.store.list_group_messages(
            msg.chat_id,
            after_ms=cursor_ms,
            exclude_message_id=msg.message_id,
            limit=max_msgs,
            thread_id=filter_thread,
        )
        # In thread-isolated topic groups, strictly isolate context to the current topic/thread
        # so messages from sibling topics never leak across threads.
        if scope == "thread" and filter_thread is None:
            thread_anchor = (msg.root_id or msg.message_id or "").strip()
            if thread_anchor:
                unseen = [
                    m
                    for m in unseen
                    if m.root_id == thread_anchor or m.message_id == thread_anchor
                ]
            else:
                unseen = []

        current_turn_ids = {msg.message_id}
        for src in source_messages or []:
            if src.message_id:
                current_turn_ids.add(src.message_id)

        excluded_ids = {*current_turn_ids, *self._dispatched_group_msg_set}
        if cursor_msg_id:
            excluded_ids.add(cursor_msg_id)
        filtered = [m for m in unseen if m.message_id not in excluded_ids]

        # On the FIRST turn of a `hybrid` sub-topic (triggered via "回复话题"), include the parent
        # main-chat root message (`msg.root_id`) even though it was recorded with `thread_id=""`
        # (and even if it previously triggered a turn in the main chat).
        if (
            is_hybrid_subtopic
            and cursor_ms == 0
            and clean_root_id
            and clean_root_id not in current_turn_ids
            and all(m.message_id != clean_root_id for m in filtered)
        ):
            root_msg = self.store.get_group_message_by_id(msg.chat_id, clean_root_id)
            if root_msg is not None:
                filtered.insert(0, root_msg)

        formatted = self._format_group_context_messages(
            filtered,
            max_chars=max_chars,
            bot_name=self._bot_name,
        )
        candidate_ms = [m.created_at_ms for m in filtered]
        if msg.created_at_ms:
            candidate_ms.append(msg.created_at_ms)
        if cursor_ms > 0:
            candidate_ms.append(cursor_ms)
        anchor_ms = max(candidate_ms) if candidate_ms else 0
        return formatted, anchor_ms, True

    async def _run_ai_turn(
        self,
        msg: IncomingMessage,
        session: ChatSession,
        *,
        override_conversation_id: str | None = None,
        persist_conversation_id: bool = True,
        source_messages: list[IncomingMessage] | None = None,
        prompt_arrival_seq: int | None = None,
        raw_prompt: str | None = None,
        allow_slash_commands: bool = False,
        is_swarm_launch: bool = False,
        permissions: EffectivePermissions | None = None,
    ) -> None:
        session_key = session.chat_id
        in_thread = self._should_reply_in_thread(msg)
        tkey = self._timeline_key(msg.chat_id, session_key, in_thread)
        effective_perms = self._resolve_msg_execution_permissions(msg, permissions)
        if effective_perms is None or not effective_perms.can_chat:
            logger.warning(
                "Refusing AI turn in %s for %s: member revoked or lacks can_chat.",
                session_key,
                msg.sender_open_id or "unknown",
            )
            self.store.append_audit_log(
                actor_open_id=msg.sender_open_id or "unknown",
                chat_id=session_key,
                action="ai_turn",
                target=session_key,
                status="denied",
                detail={"reason": "revoked_or_no_chat_permission"},
            )
            return
        try:
            effective_ws_name, workspace_path, file_access = (
                self._resolve_turn_workspace_and_file_access(
                    chat_id=msg.chat_id,
                    chat_type=msg.chat_type,
                    session_workspace_name=session.workspace_name,
                    permissions=effective_perms,
                )
            )
        except AuthorizationError as exc:
            await asyncio.to_thread(
                self.client.send_card_message,
                msg.chat_id,
                build_error_card("工作区配置无效", str(exc)),
                reply_to_message_id=msg.message_id,
                reply_in_thread=in_thread,
            )
            return
        if msg.chat_type == "group":
            self._mark_group_message_dispatched(msg.message_id)
            for src in source_messages or []:
                self._mark_group_message_dispatched(src.message_id)
        turn_ttl = (
            max(self.settings.agy.timeout_seconds + 120, 600)
            if self.settings.agy.timeout_seconds > 0
            else _UNLIMITED_TURN_TTL_SECONDS
        )
        persisted_file_scope = (
            file_access.scope
            if (file_access.enforced_by_group or file_access.restrict_to_allowed_dirs)
            else ""
        )
        turn = self.store.create_active_turn(
            chat_id=session_key,
            requester_open_id=msg.sender_open_id,
            workspace_name=effective_ws_name,
            doc_alias=session.doc_alias,
            reply_to_message_id=msg.message_id if in_thread else None,
            reply_in_thread=in_thread,
            role=effective_perms.role,
            permissions=effective_perms,
            chat_type=msg.chat_type,
            file_scope=persisted_file_scope,
            allowed_paths=file_access.allowed_dirs,
            ttl_seconds=turn_ttl,
        )
        cancel_event = asyncio.Event()
        self._active_cancels[session_key] = cancel_event
        self._running_chats.add(session_key)
        self._running_turn_owners[session_key] = msg.sender_open_id

        card_msg_id: str | None = None
        turn_started_at = time.monotonic()
        turn_started_wall_ts = time.time()
        interleaved_before_card = False
        tracker = TurnProgressTracker()
        effective_account_name: str | None = None
        account_label: str | None = None
        target_conversation_id = (
            override_conversation_id
            if override_conversation_id is not None
            else session.agy_conversation_id
        )
        live_conv_id: str | None = target_conversation_id
        try:
            # Download incoming media attachments (for single message or every message in a merged batch)
            attachments: list[AttachmentRef] = []
            att_sources = source_messages if source_messages else [msg]
            for src_msg in att_sources:
                attachments.extend(src_msg.attachments)
                if self.media_manager is not None:
                    try:
                        downloaded = await asyncio.to_thread(
                            self.media_manager.download_incoming_attachments,
                            src_msg,
                            turn.turn_token,
                        )
                        if downloaded:
                            attachments.extend(downloaded)
                    except Exception as exc:
                        logger.warning(
                            "Failed to download incoming attachments for %s: %s",
                            src_msg.message_id,
                            exc,
                        )

            # Resolve active account for this turn (reflecting any hot-switch)
            effective_account = self._resolve_session_account(session)
            effective_account_name = effective_account.name
            account_label = effective_account.compact_label

            # Send initial Thinking card (best-effort so transient card errors never abort the turn)
            card_creation_seq = self._timeline_seq.get(tkey, 0)
            interleaved_before_card = (
                prompt_arrival_seq is not None and card_creation_seq > prompt_arrival_seq
            )
            thinking_card = build_thinking_card(
                session.workspace_name,
                session.doc_alias,
                msg.text,
                account=account_label,
                is_swarm=is_swarm_launch,
            )
            try:
                card_msg_id = await asyncio.to_thread(
                    self.client.send_card_message,
                    msg.chat_id,
                    thinking_card,
                    reply_to_message_id=msg.message_id or None,
                    reply_in_thread=in_thread,
                )
            except Exception as exc:
                logger.warning(
                    "Failed to send thinking card in %s (continuing turn without progress card): %s",
                    session_key,
                    exc,
                )
                card_msg_id = None

            # Build turn prompt (raw `/swarm ...` prompt bypasses wrapper so agy expands native slash commands)
            doc_entry = self.settings.get_doc_entry(session.doc_alias) if session.doc_alias else None
            doc_target = doc_entry.target if doc_entry else None
            configured_docs = self.docs_service.list_configured_docs()

            group_context_text = ""
            group_anchor_ms = 0
            group_ctx_enabled = False
            speaker_name = ""
            if msg.chat_type == "group":
                speaker_name = await self._resolve_sender_display_name(
                    msg.sender_open_id,
                    chat_id=msg.chat_id,
                    chat_type="group",
                )
                if raw_prompt is None:
                    group_context_text, group_anchor_ms, group_ctx_enabled = (
                        await self._prepare_group_context(
                            msg,
                            session_key,
                            source_messages=source_messages,
                        )
                    )

            is_p2p_admin_turn = (msg.chat_type != "group") and bool(
                effective_perms.can_admin_commands
            )
            prompt_meta = _PromptBuildMeta(trackable=False)
            if raw_prompt is not None:
                prompt = raw_prompt
                if attachments:
                    att_lines = [f"- [{att.kind}] {att.file_name}: {att.local_path}" for att in attachments]
                    prompt = f"{prompt}\n\nAttached local files:\n" + "\n".join(att_lines)
            else:
                prompt, prompt_meta = await self._build_slimmed_turn_prompt(
                    session_key=session_key,
                    target_conversation_id=target_conversation_id,
                    persist_conversation_id=persist_conversation_id,
                    account_name=effective_account.name,
                    user_text=msg.text,
                    chat_id=msg.chat_id,
                    requester_open_id=msg.sender_open_id,
                    workspace_name=effective_ws_name,
                    workspace_path=workspace_path,
                    doc_alias=session.doc_alias,
                    doc_target=doc_target,
                    turn_token=turn.turn_token,
                    attachments=attachments,
                    configured_docs=configured_docs,
                    is_group=(msg.chat_type == "group"),
                    agy_account=account_label,
                    group_context=group_context_text,
                    speaker_name=speaker_name,
                    permissions=effective_perms,
                    file_access=file_access,
                    is_p2p_admin=is_p2p_admin_turn,
                )

            # Streaming CLI-style progress tracker + leading/trailing debounced card flusher
            tracker = TurnProgressTracker()
            min_interval = self.settings.feishu.card_update_interval_seconds
            last_flush_ts = 0.0
            last_artifact_probe_ts = 0.0
            flush_lock = asyncio.Lock()
            turn_finished = False
            effective_model = session.model_override or None
            registered_flusher_keys: set[str] = set()

            async def _flush_streaming_card() -> None:
                nonlocal last_flush_ts, last_artifact_probe_ts
                if card_msg_id is None or turn_finished:
                    return
                async with flush_lock:
                    if turn_finished or card_msg_id is None:
                        return
                    now_ts = time.monotonic()
                    tracker.dirty = False
                    last_flush_ts = now_ts
                    if live_conv_id and (
                        last_artifact_probe_ts == 0.0
                        or (now_ts - last_artifact_probe_ts) >= _LIVE_ARTIFACT_POLL_INTERVAL_SECONDS
                    ):
                        last_artifact_probe_ts = now_ts
                        try:
                            candidate_roots = self._candidate_agy_app_data_roots(
                                effective_account.name
                            )
                            if candidate_roots:
                                artifacts = await asyncio.to_thread(
                                    _inspect_live_turn_artifacts,
                                    live_conv_id,
                                    candidate_roots,
                                    turn_started_wall_ts=turn_started_wall_ts,
                                    known_bg_task_ids=tracker.known_bg_task_ids,
                                    include_task_logs=bool(effective_perms.can_run_commands),
                                )
                                tracker.sync_live_artifacts(artifacts, now=time.monotonic())
                        except Exception as exc:
                            logger.debug(
                                "Live turn artifact probe skipped for %s: %s",
                                live_conv_id,
                                exc,
                            )
                    if turn_finished or card_msg_id is None:
                        return
                    live_swarm_md: str | None = None
                    live_swarm_id: str | None = None
                    live_snap_for_card: Any | None = None
                    if live_conv_id:
                        try:
                            live_snap = await asyncio.to_thread(
                                self.swarm_inspector.inspect_swarm,
                                live_conv_id,
                                max_posts=20,
                            )
                            if (
                                live_snap is not None
                                and (live_snap.members or live_snap.posts or is_swarm_launch)
                                and (
                                    is_swarm_launch
                                    or live_snap.status != "completed"
                                    or live_snap.board_updated_ts >= turn_started_wall_ts - 1.0
                                )
                            ):
                                live_swarm_md = render_live_swarm_section(live_snap)
                                live_swarm_id = live_snap.swarm_id
                                live_snap_for_card = live_snap
                                _register_swarm_flusher(live_snap.swarm_id)
                        except Exception as exc:
                            logger.debug("Live swarm inspection skipped for %s: %s", live_conv_id, exc)
                        if live_swarm_id is None and is_swarm_launch:
                            live_swarm_id = live_conv_id
                            live_swarm_md = (
                                "🐝 **Swarm 正在初始化中…**\n"
                                "> 协调者正在规划任务并创建并发成员，下方看板与留言动态将自动刷新。"
                            )
                    if turn_finished or card_msg_id is None:
                        return
                    now_ts = time.monotonic()
                    tracker.dirty = False
                    last_flush_ts = now_ts
                    streaming_card = build_streaming_card(
                        session.workspace_name,
                        session.doc_alias,
                        tracker.render_display_text(),
                        status_line=tracker.display_status_line,
                        progress_lines=tracker.render_progress_lines(now=now_ts),
                        swarm_section=live_swarm_md,
                        swarm_snapshot=live_snap_for_card,
                        swarm_id=live_swarm_id,
                        swarm_chat_id=msg.chat_id,
                        swarm_reply_to=msg.message_id if in_thread else "",
                        swarm_in_thread=in_thread,
                        elapsed_seconds=max(0.0, now_ts - tracker.started_at),
                        completed_steps=tracker.completed_count,
                        active_steps=tracker.effective_active_count,
                        account=account_label,
                    )
                    try:
                        await asyncio.to_thread(
                            self.client.update_card_message,
                            card_msg_id,
                            streaming_card,
                        )
                    except Exception as exc:
                        logger.warning("Streaming card update failed for %s: %s", card_msg_id, exc)

            def _register_swarm_flusher(conv_or_swarm_id: str | None) -> None:
                key = (conv_or_swarm_id or "").strip().lower()
                if key:
                    self._live_swarm_flushers[key] = _flush_streaming_card
                    registered_flusher_keys.add(key)

            if is_swarm_launch:
                _register_swarm_flusher(live_conv_id)

            async def _on_stream_event(event: AgyStreamEvent) -> None:
                nonlocal live_conv_id
                conv_just_bound = False
                if event.conversation_id:
                    if live_conv_id != event.conversation_id:
                        conv_just_bound = True
                    live_conv_id = event.conversation_id
                    if is_swarm_launch:
                        _register_swarm_flusher(live_conv_id)
                    if persist_conversation_id:
                        self._persist_conversation_id(session_key, session, event.conversation_id)
                changed = tracker.on_event(event)
                if card_msg_id is None or turn_finished:
                    return
                if not changed and not (is_swarm_launch and conv_just_bound):
                    return
                now_ts = time.monotonic()
                if (
                    last_flush_ts == 0.0
                    or (is_swarm_launch and conv_just_bound)
                    or (now_ts - last_flush_ts) >= min_interval
                ):
                    await _flush_streaming_card()

            async def _progress_ticker_loop() -> None:
                try:
                    while not turn_finished:
                        await asyncio.sleep(0.3)
                        if turn_finished:
                            break
                        now_ts = time.monotonic()
                        since_flush = now_ts - last_flush_ts if last_flush_ts > 0.0 else (now_ts - tracker.started_at)
                        if (
                            (tracker.dirty and since_flush >= min_interval)
                            or since_flush >= _PROGRESS_HEARTBEAT_SECONDS
                        ):
                            await _flush_streaming_card()
                except asyncio.CancelledError:
                    return

            ticker_task = asyncio.create_task(_progress_ticker_loop(), name=f"ticker-{turn.turn_token}")
            if is_swarm_launch and live_conv_id:
                await _flush_streaming_card()

            # Execute turn via persistent ACP pool when eligible, else scoped AgyRunner
            used_acp = False
            try:
                result, used_acp = await self._execute_turn_with_acp_fallback(
                    session_key=session_key,
                    prompt=prompt,
                    workspace_path=workspace_path,
                    conversation_id=target_conversation_id,
                    effective_model=effective_model,
                    effective_account=effective_account,
                    permissions=effective_perms,
                    file_access=file_access,
                    on_event=_on_stream_event,
                    cancel_event=cancel_event,
                    allow_slash_commands=allow_slash_commands,
                    is_swarm_launch=is_swarm_launch,
                )
            finally:
                turn_finished = True
                for fk in registered_flusher_keys:
                    if self._live_swarm_flushers.get(fk) is _flush_streaming_card:
                        self._live_swarm_flushers.pop(fk, None)
                ticker_task.cancel()
                await asyncio.gather(ticker_task, return_exceptions=True)

            # Persist updated agy conversation_id (skipped for one-off `/conv send`)
            if (
                persist_conversation_id
                and result.conversation_id
                and result.conversation_id != session.agy_conversation_id
            ):
                latest_session = self.store.get_session(session_key) or session
                self.store.upsert_session(
                    latest_session.model_copy(update={"agy_conversation_id": result.conversation_id})
                )

            final_conv_id = result.conversation_id or target_conversation_id or live_conv_id
            self._record_prompt_slim_success(
                session_key=session_key,
                conversation_id=final_conv_id,
                meta=prompt_meta,
            )

            # Recover any final `PLANNER_RESPONSE` missed due to mid-turn ACP stream desync.
            if (
                used_acp
                and final_conv_id
                and (not result.response.strip() or tracker._last_synced_transcript_step_idx is not None)
            ):
                try:
                    candidate_roots = self._candidate_agy_app_data_roots(effective_account.name)
                    if candidate_roots:
                        artifacts = await asyncio.to_thread(
                            _inspect_live_turn_artifacts,
                            final_conv_id,
                            candidate_roots,
                            turn_started_wall_ts=turn_started_wall_ts,
                            known_bg_task_ids=tracker.known_bg_task_ids,
                            include_task_logs=False,
                        )
                        tracker.sync_live_artifacts(
                            artifacts,
                            now=time.monotonic(),
                            stream_idle_seconds=0.0,
                            step_min_age_seconds=0.0,
                        )
                except Exception as exc:
                    logger.debug(
                        "Final ACP transcript sync skipped for %s: %s",
                        final_conv_id,
                        exc,
                    )

            if used_acp and tracker._last_synced_transcript_step_idx is not None:
                final_text = (
                    _strip_leading_waiting_lines(tracker.render_display_text())
                    or tracker.resolve_final_text(result.response)
                )
            else:
                final_text = tracker.resolve_final_text(result.response)
            is_swarm_handoff = turn.turn_token in self._swarm_handoff_turns
            if is_swarm_handoff and not final_text:
                final_text = "🐝 已切换至原生 Swarm 协作模式，正在拉起实时看板…"
            final_swarm = None
            if final_conv_id:
                try:
                    final_swarm = await asyncio.to_thread(
                        self.swarm_inspector.inspect_swarm,
                        final_conv_id,
                        max_posts=20,
                    )
                except Exception as exc:
                    logger.debug("Final swarm inspection skipped for %s: %s", final_conv_id, exc)

            resolved_model_info = self.runtime_info.resolve_effective_model(
                session,
                account_name=effective_account.name,
            )
            turn_elapsed = _resolve_turn_duration(
                time.monotonic() - tracker.started_at,
                result.duration_seconds,
            )
            is_group_chat = msg.chat_type == "group"
            attach_swarm = (
                final_swarm is not None
                and (
                    is_swarm_launch
                    or final_swarm.status != "completed"
                    or final_swarm.board_updated_ts >= turn_started_wall_ts - 1.0
                )
            )
            summary_source = tracker.final_segment_text or final_text
            turn_ping_summary = format_card_summary(
                f"✅ Swarm 已完成（{_format_duration_brief(turn_elapsed)}）"
                if attach_swarm
                else f"✅ 回复已完成（{_format_duration_brief(turn_elapsed)}）",
                summary_source,
                max_chars=240,
            )
            preserve_pos, effective_force, mention_id, quote_prompt = self._plan_turn_delivery(
                session_key=session_key,
                tkey=tkey,
                msg=msg,
                source_messages=source_messages,
                card_msg_id=card_msg_id,
                prompt_arrival_seq=prompt_arrival_seq,
                interleaved_before_card=interleaved_before_card,
                elapsed_seconds=turn_elapsed,
                force_notify=is_swarm_launch and not is_swarm_handoff,
                ping_summary=turn_ping_summary,
            )
            if is_swarm_handoff:
                # Patch the short handoff turn cleanly in-place with no premature ping;
                # the real Swarm card launches right below it on the next queue tick.
                preserve_pos = True
                effective_force = False
                mention_id = None
            result_card = build_result_card(
                session.workspace_name,
                session.doc_alias,
                final_text,
                duration_seconds=turn_elapsed,
                conversation_id=final_conv_id,
                model=resolved_model_info.compact_name or None,
                account=account_label,
                tool_calls_count=tracker.total_tool_calls,
                mention_open_id=mention_id,
                reply_to_prompt=quote_prompt,
                swarm_id=final_swarm.swarm_id if attach_swarm and final_swarm is not None else None,
                swarm_snapshot=final_swarm if attach_swarm else None,
                swarm_chat_id=msg.chat_id,
                swarm_reply_to=msg.message_id if in_thread else "",
                swarm_in_thread=in_thread,
                summary_text=summary_source,
            )
            await self._deliver_final_card(
                chat_id=msg.chat_id,
                card=result_card,
                progress_card_msg_id=card_msg_id,
                reply_to_message_id=msg.message_id,
                reply_in_thread=in_thread,
                elapsed_seconds=turn_elapsed,
                workspace_name=session.workspace_name,
                doc_alias=session.doc_alias,
                requester_open_id=msg.sender_open_id,
                is_group=is_group_chat,
                ping_summary=turn_ping_summary,
                tool_calls_count=tracker.total_tool_calls,
                force_notify=effective_force,
                allow_notify=not is_swarm_handoff,
                preserve_position=preserve_pos,
                timeline_key=tkey,
                fallback_text=final_text,
            )
            logger.info(
                "AI turn completed: session=%s conv=%s transport=%s prompt=%s(%dch) reply_chars=%d tools=%d elapsed=%.1fs",
                session_key,
                (final_conv_id or "")[:12],
                "acp" if used_acp else "runner",
                "compact" if prompt_meta.used_compact else "full",
                len(prompt),
                len(final_text),
                tracker.total_tool_calls,
                turn_elapsed,
            )

            # Advance group context cursor and record bot reply summary into group_messages
            if is_group_chat and group_ctx_enabled:
                base_ms = max(group_anchor_ms, msg.created_at_ms or 0)
                bot_reply_ms = (base_ms + 1) if base_ms > 0 else int(time.time() * 1000)
                bot_msg_id = f"bot_{turn.turn_token}"
                if final_text:
                    self.store.record_group_message(
                        message_id=bot_msg_id,
                        chat_id=msg.chat_id,
                        thread_id=msg.thread_id or "",
                        root_id=msg.root_id or "",
                        parent_id=msg.message_id or "",
                        sender_open_id=self._bot_open_id or "bot",
                        sender_name=self._bot_name or "Antigravity",
                        sender_type="app",
                        msg_type="text",
                        content=final_text[:2000],
                        created_at_ms=bot_reply_ms,
                    )
                self.store.set_group_context_cursor(session_key, bot_reply_ms, bot_msg_id)

            # Auto-send high-DPI distributed collaboration graph PNG when a `/swarm <task>` finishes
            if (
                is_swarm_launch
                and self.settings.feishu.swarm_auto_graph
                and final_swarm is not None
                and len(final_swarm.members) >= 2
            ):
                await self._send_swarm_graph_image(
                    final_swarm.swarm_id,
                    chat_id=msg.chat_id,
                    reply_to_message_id=msg.message_id if in_thread else None,
                    reply_in_thread=in_thread,
                    timeline_key=tkey,
                    report_error_card=False,
                )

            # Dispatch interactive approval cards for any high-risk proposals staged during this turn
            await self._dispatch_unnotified_approvals(
                session_key,
                feishu_chat_id=msg.chat_id,
                reply_to_message_id=msg.message_id if in_thread else None,
                reply_in_thread=in_thread,
            )

        except AgyCancelledError:
            self._cancel_unnotified_approvals(session_key, "Turn aborted before completion")
            steered = session_key in self._steer_interrupts
            self._steer_interrupts.discard(session_key)
            if live_conv_id:
                try:
                    candidate_roots = self._candidate_agy_app_data_roots(
                        effective_account_name or ""
                    )
                    if candidate_roots:
                        artifacts = await asyncio.to_thread(
                            _inspect_live_turn_artifacts,
                            live_conv_id,
                            candidate_roots,
                            turn_started_wall_ts=turn_started_wall_ts,
                            known_bg_task_ids=tracker.known_bg_task_ids,
                            include_task_logs=False,
                        )
                        tracker.sync_live_artifacts(
                            artifacts,
                            now=time.monotonic(),
                            stream_idle_seconds=0.0,
                            step_min_age_seconds=0.0,
                        )
                except Exception as exc:
                    logger.debug(
                        "Cancel-time transcript sync skipped for %s: %s",
                        live_conv_id,
                        exc,
                    )
            streamed_text = tracker.render_display_text()
            cancel_elapsed = max(0.0, time.monotonic() - turn_started_at)
            if steered and not self._stopping:
                if streamed_text:
                    resolved_model_info = self.runtime_info.resolve_effective_model(
                        session,
                        account_name=effective_account_name,
                    )
                    steered_card = build_steered_partial_card(
                        session.workspace_name,
                        session.doc_alias,
                        streamed_text,
                        duration_seconds=cancel_elapsed,
                        conversation_id=live_conv_id,
                        model=resolved_model_info.compact_name or None,
                        account=account_label,
                        tool_calls_count=tracker.total_tool_calls,
                    )
                    await self._deliver_final_card(
                        chat_id=msg.chat_id,
                        card=steered_card,
                        progress_card_msg_id=card_msg_id,
                        reply_to_message_id=msg.message_id,
                        reply_in_thread=in_thread,
                        elapsed_seconds=cancel_elapsed,
                        workspace_name=session.workspace_name,
                        doc_alias=session.doc_alias,
                        requester_open_id=msg.sender_open_id,
                        is_group=(msg.chat_type == "group"),
                        ping_summary="⚡ 已响应立刻插话",
                        tool_calls_count=tracker.total_tool_calls,
                        allow_notify=False,
                        preserve_position=True,
                        timeline_key=tkey,
                        fallback_text=streamed_text,
                    )
                    logger.info(
                        "Steer preserved %d streamed chars in session=%s card=%s",
                        len(streamed_text),
                        session_key,
                        card_msg_id,
                    )
                else:
                    await self._cleanup_steered_progress_card(
                        card_msg_id=card_msg_id,
                        workspace_name=session.workspace_name,
                        doc_alias=session.doc_alias,
                        elapsed_seconds=cancel_elapsed,
                        tool_calls_count=tracker.total_tool_calls,
                    )
            else:
                if self._stopping:
                    cancel_detail = "后台 `feishu-agent` 服务正在重启，本次回合已中断，请稍后重发消息。"
                    cancel_card = build_error_card("服务正在重启", cancel_detail)
                else:
                    cancel_detail = "当前对话回合已被 `/cancel` 中断。"
                    if streamed_text:
                        cancel_detail = (
                            f"{cancel_detail}\n\n**中断前已输出内容：**\n\n{streamed_text}"
                        )
                    cancel_card = build_error_card("任务已取消", cancel_detail)
                await self._deliver_final_card(
                    chat_id=msg.chat_id,
                    card=cancel_card,
                    progress_card_msg_id=card_msg_id,
                    reply_to_message_id=msg.message_id,
                    reply_in_thread=in_thread,
                    elapsed_seconds=0.0,
                    workspace_name=session.workspace_name,
                    doc_alias=session.doc_alias,
                    requester_open_id=msg.sender_open_id,
                    is_group=(msg.chat_type == "group"),
                    ping_summary="任务已取消",
                    allow_notify=False,
                    fallback_text=streamed_text or cancel_detail,
                )
                if not self._stopping and not self._has_queued_user_followup(session_key):
                    await self._flush_deferred_notify(session_key)
        except AgyTimeoutError as exc:
            self._cancel_unnotified_approvals(session_key, "Turn aborted before completion")
            is_group_chat = msg.chat_type == "group"
            err_ping = format_card_summary("❌ 执行超时", str(exc))
            preserve_pos, effective_force, mention_id, quote_prompt = self._plan_turn_delivery(
                session_key=session_key,
                tkey=tkey,
                msg=msg,
                source_messages=source_messages,
                card_msg_id=card_msg_id,
                prompt_arrival_seq=prompt_arrival_seq,
                interleaved_before_card=interleaved_before_card,
                elapsed_seconds=0.0,
                force_notify=True,
                ping_summary=err_ping,
                immediate_alert_on_preserve=True,
            )
            err_card = build_error_card(
                "执行超时",
                str(exc),
                mention_open_id=mention_id,
                reply_to_prompt=quote_prompt,
            )
            await self._deliver_final_card(
                chat_id=msg.chat_id,
                card=err_card,
                progress_card_msg_id=card_msg_id,
                reply_to_message_id=msg.message_id,
                reply_in_thread=in_thread,
                elapsed_seconds=0.0,
                workspace_name=session.workspace_name,
                doc_alias=session.doc_alias,
                requester_open_id=msg.sender_open_id,
                is_group=is_group_chat,
                ping_summary=err_ping,
                force_notify=effective_force,
                preserve_position=preserve_pos,
                alert_on_preserve=True,
                timeline_key=tkey,
            )
        except AgyExecutionError as exc:
            self._cancel_unnotified_approvals(session_key, "Turn aborted before completion")
            logger.error("Agy execution error in session %s: %s", session_key, exc)
            is_group_chat = msg.chat_type == "group"
            err_ping = format_card_summary("❌ Antigravity 执行失败", str(exc))
            preserve_pos, effective_force, mention_id, quote_prompt = self._plan_turn_delivery(
                session_key=session_key,
                tkey=tkey,
                msg=msg,
                source_messages=source_messages,
                card_msg_id=card_msg_id,
                prompt_arrival_seq=prompt_arrival_seq,
                interleaved_before_card=interleaved_before_card,
                elapsed_seconds=0.0,
                force_notify=True,
                ping_summary=err_ping,
                immediate_alert_on_preserve=True,
            )
            err_card = build_error_card(
                "Antigravity 执行失败",
                str(exc),
                mention_open_id=mention_id,
                reply_to_prompt=quote_prompt,
            )
            await self._deliver_final_card(
                chat_id=msg.chat_id,
                card=err_card,
                progress_card_msg_id=card_msg_id,
                reply_to_message_id=msg.message_id,
                reply_in_thread=in_thread,
                elapsed_seconds=0.0,
                workspace_name=session.workspace_name,
                doc_alias=session.doc_alias,
                requester_open_id=msg.sender_open_id,
                is_group=is_group_chat,
                ping_summary=err_ping,
                force_notify=effective_force,
                preserve_position=preserve_pos,
                alert_on_preserve=True,
                timeline_key=tkey,
            )
        except Exception as exc:
            self._cancel_unnotified_approvals(session_key, "Turn aborted before completion")
            logger.exception("Unexpected error during AI turn in session %s", session_key)
            is_group_chat = msg.chat_type == "group"
            err_ping = format_card_summary("❌ 处理消息时发生异常", str(exc))
            preserve_pos, effective_force, mention_id, quote_prompt = self._plan_turn_delivery(
                session_key=session_key,
                tkey=tkey,
                msg=msg,
                source_messages=source_messages,
                card_msg_id=card_msg_id,
                prompt_arrival_seq=prompt_arrival_seq,
                interleaved_before_card=interleaved_before_card,
                elapsed_seconds=0.0,
                force_notify=True,
                ping_summary=err_ping,
                immediate_alert_on_preserve=True,
            )
            err_card = build_error_card(
                "处理消息时发生异常",
                str(exc),
                mention_open_id=mention_id,
                reply_to_prompt=quote_prompt,
            )
            try:
                await self._deliver_final_card(
                    chat_id=msg.chat_id,
                    card=err_card,
                    progress_card_msg_id=card_msg_id,
                    reply_to_message_id=msg.message_id,
                    reply_in_thread=in_thread,
                    elapsed_seconds=0.0,
                    workspace_name=session.workspace_name,
                    doc_alias=session.doc_alias,
                    requester_open_id=msg.sender_open_id,
                    is_group=is_group_chat,
                    ping_summary=err_ping,
                    force_notify=effective_force,
                    preserve_position=preserve_pos,
                    alert_on_preserve=True,
                    timeline_key=tkey,
                )
            except Exception:
                logger.exception("Failed to deliver error card for %s", card_msg_id)
        finally:
            self._swarm_handoff_turns.discard(turn.turn_token)
            self.store.delete_active_turn(turn.turn_token)
            if self._active_cancels.get(session_key) is cancel_event:
                self._active_cancels.pop(session_key, None)
            self._running_chats.discard(session_key)
            if self._running_turn_owners.get(session_key) == msg.sender_open_id:
                self._running_turn_owners.pop(session_key, None)

    async def _run_compact_turn(
        self,
        msg: IncomingMessage,
        session: ChatSession,
        *,
        conversation_id: str,
        instructions: str = "",
    ) -> None:
        """Execute native `agy /compact` on the active session conversation."""
        session_key = session.chat_id
        in_thread = self._should_reply_in_thread(msg)
        try:
            workspace_path = self.settings.resolve_workspace_path(session.workspace_name)
        except AuthorizationError as exc:
            await asyncio.to_thread(
                self.client.send_card_message,
                msg.chat_id,
                build_error_card("工作区配置无效", str(exc)),
                reply_to_message_id=msg.message_id,
                reply_in_thread=in_thread,
            )
            return

        global_acct_override = self.store.get_runtime_setting(DEFAULT_ACCOUNT_SETTING_KEY)
        effective_account = self._resolve_session_account(session)
        before_snap = await asyncio.to_thread(
            self.runtime_info.inspect_context,
            session,
            global_account_override=global_acct_override,
        )
        progress_lines = [
            f"⏳ **正在压缩当前对话的上下文历史...**\n\n- 执行账号：{effective_account.markdown_label}\n- 对话 ID：`{conversation_id}`",
        ]
        if before_snap.last_context_tokens > 0:
            progress_lines.append(
                f"- 压缩前上下文：约 `{before_snap.last_context_tokens:,}` tokens"
            )
        if instructions:
            progress_lines.append(f"- 保留重点：{instructions}")
        progress_card = build_info_card(
            "🗜️ 正在压缩上下文",
            "\n".join(progress_lines) + "\n\n可发送 `/cancel` 中断。",
            template="blue",
        )

        card_msg_id: str | None = None
        try:
            card_msg_id = await asyncio.to_thread(
                self.client.send_card_message,
                msg.chat_id,
                progress_card,
                reply_to_message_id=msg.message_id,
                reply_in_thread=in_thread,
            )
        except Exception as exc:
            logger.warning("Failed to send compact progress card in %s: %s", session_key, exc)

        cancel_event = asyncio.Event()
        self._active_cancels[session_key] = cancel_event
        self._running_chats.add(session_key)
        compact_prompt = f"/compact {instructions}".strip()

        compact_started = time.monotonic()
        try:
            compact_kwargs: dict[str, Any] = {
                "prompt": compact_prompt,
                "workspace_path": workspace_path,
                "conversation_id": conversation_id,
                "model": session.model_override or None,
                "cancel_event": cancel_event,
                "allow_slash_commands": True,
            }
            if self._runner_accepts_binary():
                compact_kwargs["binary"] = effective_account.binary
            compact_perms = self._resolve_msg_execution_permissions(msg)
            if compact_perms is not None:
                try:
                    _, compact_ws, compact_file_access = (
                        self._resolve_turn_workspace_and_file_access(
                            chat_id=msg.chat_id,
                            chat_type=msg.chat_type,
                            session_workspace_name=session.workspace_name,
                            permissions=compact_perms,
                        )
                    )
                    compact_kwargs["workspace_path"] = compact_ws
                    if self._runner_accepts_param("permissions"):
                        compact_kwargs["permissions"] = compact_perms
                    if self._runner_accepts_param("file_access"):
                        compact_kwargs["file_access"] = compact_file_access
                except AuthorizationError:
                    pass
            # Close any warm ACP session for this conversation so ACP reloads compacted history next turn.
            await self._invalidate_warm_acp_session(effective_account.binary, conversation_id)
            result = await self.agy_runner.run_turn(**compact_kwargs)  # type: ignore[call-arg]
            # Force full prompt refresh on the next turn after explicit `/compact`.
            self._prompt_slim_states.pop(session_key, None)
            after_snap = await asyncio.to_thread(
                self.runtime_info.inspect_context,
                session,
                global_account_override=global_acct_override,
            )
            self.store.append_audit_log(
                actor_open_id=msg.sender_open_id,
                chat_id=session_key,
                action="slash_compact",
                target=conversation_id,
                status="ok",
                detail={
                    "instructions": instructions,
                    "account": effective_account.name,
                    "before_tokens": before_snap.last_context_tokens,
                    "after_tokens": after_snap.last_context_tokens,
                    "compaction_count": after_snap.compaction_count,
                    "duration_seconds": result.duration_seconds,
                },
            )
            compact_elapsed = _resolve_turn_duration(
                time.monotonic() - compact_started,
                result.duration_seconds,
            )
            is_group_chat = msg.chat_type == "group"
            carried_notify = self._deferred_notify_sessions.pop(session_key, None) is not None
            will_notify = self._should_notify_completion(
                elapsed_seconds=compact_elapsed,
                force_notify=carried_notify,
            )
            will_send_new_compact = card_msg_id is None or (
                will_notify and self.settings.feishu.completion_notify_mode == "new_card"
            )
            done_card = build_compact_result_card(
                conversation_id=conversation_id,
                before=before_snap,
                after=after_snap,
                duration_seconds=compact_elapsed,
                instructions=instructions,
                account=effective_account.compact_label,
                mention_open_id=self._mention_open_id_for_card(
                    is_group=is_group_chat,
                    requester_open_id=msg.sender_open_id,
                    will_notify=will_notify,
                    will_send_new_card=will_send_new_compact,
                ),
            )
            await self._deliver_final_card(
                chat_id=msg.chat_id,
                card=done_card,
                progress_card_msg_id=card_msg_id,
                reply_to_message_id=msg.message_id,
                reply_in_thread=in_thread,
                elapsed_seconds=compact_elapsed,
                workspace_name=session.workspace_name,
                doc_alias=session.doc_alias,
                requester_open_id=msg.sender_open_id,
                is_group=is_group_chat,
                ping_summary=format_card_summary(
                    f"✅ 上下文压缩完成（{compact_elapsed:.1f}s）",
                    f"累计压缩 {after_snap.compaction_count} 次",
                ),
                force_notify=carried_notify,
            )
        except AgyCancelledError:
            steered = session_key in self._steer_interrupts
            self._steer_interrupts.discard(session_key)
            if steered and not self._stopping:
                await self._cleanup_steered_progress_card(
                    card_msg_id=card_msg_id,
                    workspace_name=session.workspace_name,
                    doc_alias=session.doc_alias,
                    elapsed_seconds=max(0.0, time.monotonic() - compact_started),
                )
            else:
                msg_text = (
                    "后台 `feishu-agent` 服务正在重启，上下文压缩已中断，请稍后重试。"
                    if self._stopping
                    else "上下文压缩已被 `/cancel` 中断。"
                )
                await self._deliver_final_card(
                    chat_id=msg.chat_id,
                    card=build_error_card("压缩已取消", msg_text),
                    progress_card_msg_id=card_msg_id,
                    reply_to_message_id=msg.message_id,
                    reply_in_thread=in_thread,
                    elapsed_seconds=0.0,
                    workspace_name=session.workspace_name,
                    doc_alias=session.doc_alias,
                    requester_open_id=msg.sender_open_id,
                    is_group=(msg.chat_type == "group"),
                    ping_summary="压缩已取消",
                    allow_notify=False,
                )
                if not self._stopping and not self._has_queued_user_followup(session_key):
                    await self._flush_deferred_notify(session_key)
        except (AgyTimeoutError, AgyExecutionError, Exception) as exc:
            logger.error("Compact failed for conversation %s: %s", conversation_id, exc)
            self._deferred_notify_sessions.pop(session_key, None)
            self.store.append_audit_log(
                actor_open_id=msg.sender_open_id,
                chat_id=session_key,
                action="slash_compact",
                target=conversation_id,
                status="failed",
                detail={"error": str(exc)},
            )
            is_group_chat = msg.chat_type == "group"
            will_notify = self._should_notify_completion(elapsed_seconds=0.0, force_notify=True)
            will_send_new_compact_err = card_msg_id is None or (
                will_notify and self.settings.feishu.completion_notify_mode == "new_card"
            )
            await self._deliver_final_card(
                chat_id=msg.chat_id,
                card=build_error_card(
                    "上下文压缩失败",
                    str(exc),
                    mention_open_id=self._mention_open_id_for_card(
                        is_group=is_group_chat,
                        requester_open_id=msg.sender_open_id,
                        will_notify=will_notify,
                        will_send_new_card=will_send_new_compact_err,
                    ),
                ),
                progress_card_msg_id=card_msg_id,
                reply_to_message_id=msg.message_id,
                reply_in_thread=in_thread,
                elapsed_seconds=0.0,
                workspace_name=session.workspace_name,
                doc_alias=session.doc_alias,
                requester_open_id=msg.sender_open_id,
                is_group=is_group_chat,
                ping_summary=format_card_summary("❌ 上下文压缩失败", str(exc)),
                force_notify=True,
            )
        finally:
            if self._active_cancels.get(session_key) is cancel_event:
                self._active_cancels.pop(session_key, None)
            self._running_chats.discard(session_key)

    # ------------------------------------------------------------------
    # Persistent `/goal` Autonomous Supervision Scheduler & Executor
    # ------------------------------------------------------------------
    def _handle_goal_card_action(
        self,
        event: CardActionEvent,
        action_raw: str,
    ) -> dict[str, Any]:
        """Handle interactive `goal_now` / `goal_pause` / `goal_resume` / `goal_stop` card button clicks."""
        goal_id = str(event.action_value.get("goal_id") or "").strip()
        if not goal_id:
            return {"toast": {"type": "warning", "content": "无效的目标操作参数。"}}

        goal = self.store.get_goal_task(goal_id)
        if goal is None:
            return {"toast": {"type": "error", "content": f"未找到目标任务 `{goal_id}`。"}}

        if goal.requester_open_id != event.operator_open_id:
            return {"toast": {"type": "error", "content": "仅目标发起人可以操作该目标任务。"}}

        clicked_msg_id = (event.open_message_id or "").strip()

        def _own_goal_card(updated_goal: GoalTask | None) -> GoalTask | None:
            """Adopt the clicked card as the active Goal card, or refresh the latest one in-place."""
            if updated_goal is None or updated_goal.task_kind != "goal":
                return updated_goal
            if clicked_msg_id and not updated_goal.card_message_id:
                return (
                    self.store.update_goal_task(goal_id, card_message_id=clicked_msg_id)
                    or updated_goal
                )
            if updated_goal.card_message_id and updated_goal.card_message_id != clicked_msg_id:
                loop = self._loop
                if loop is not None and loop.is_running():
                    loop.call_soon_threadsafe(
                        lambda: loop.create_task(self._refresh_persistent_goal_card(goal_id))
                    )
            return updated_goal

        def _should_replace_clicked_card(updated_goal: GoalTask | None) -> bool:
            """Only replace the clicked card when it is the latest active card (never clobber older history cards)."""
            if updated_goal is None:
                return False
            if not clicked_msg_id or not updated_goal.card_message_id:
                return True
            return clicked_msg_id == updated_goal.card_message_id

        if action_raw == "goal_stop":
            updated = _own_goal_card(
                self.store.update_goal_task(
                    goal_id,
                    status="cancelled",
                    last_note="用户点击卡片停止",
                )
            )
            loop = self._loop
            if loop is not None and loop.is_running():
                loop.call_soon_threadsafe(self.request_cancel_turn, goal.session_key)
            else:
                self.request_cancel_turn(goal.session_key)
            resp: dict[str, Any] = {"toast": {"type": "info", "content": f"已停止目标 {goal_id}。"}}
            if updated is not None and _should_replace_clicked_card(updated):
                rebuilt = build_goal_checkin_card(updated, updated.last_summary or "已手动停止目标监督。")
                self._remember_goal_card(updated.card_message_id or clicked_msg_id, rebuilt)
                resp["card"] = {"type": "raw", "data": rebuilt}
            return resp

        if action_raw == "goal_pause":
            if goal.status != "active":
                return {"toast": {"type": "warning", "content": f"目标当前状态为 {goal.status}，无法暂停。"}}
            updated = _own_goal_card(
                self.store.update_goal_task(
                    goal_id,
                    status="paused",
                    last_note="用户点击卡片暂停",
                )
            )
            resp = {"toast": {"type": "info", "content": f"已暂停目标 {goal_id}。"}}
            if updated is not None and _should_replace_clicked_card(updated):
                rebuilt = build_goal_checkin_card(updated, updated.last_summary or "已暂停定时巡检。")
                self._remember_goal_card(updated.card_message_id or clicked_msg_id, rebuilt)
                resp["card"] = {"type": "raw", "data": rebuilt}
            return resp

        if action_raw == "goal_resume":
            if goal.status != "paused":
                return {"toast": {"type": "warning", "content": f"目标当前状态为 {goal.status}，无需恢复。"}}
            updated = _own_goal_card(
                self.store.update_goal_task(
                    goal_id,
                    status="active",
                    consecutive_failures=0,
                    next_run_at=iso_utc(),
                    last_note="",
                )
            )
            self._schedule_goal_check_now(goal_id)
            resp = {"toast": {"type": "success", "content": f"已恢复目标 {goal_id}，正在立即巡检…"}}
            if updated is not None and _should_replace_clicked_card(updated):
                rebuilt = build_goal_checkin_card(updated, updated.last_summary or "已恢复监督，正在巡检…")
                self._remember_goal_card(updated.card_message_id or clicked_msg_id, rebuilt)
                resp["card"] = {"type": "raw", "data": rebuilt}
            return resp

        # goal_now
        if goal.status not in ("active", "paused"):
            return {"toast": {"type": "warning", "content": f"目标已处于终态 ({goal.status})。"}}
        self.store.update_goal_task(
            goal_id,
            status="active",
            consecutive_failures=0,
            next_run_at=iso_utc(),
        )
        self._schedule_goal_check_now(goal_id)
        return {"toast": {"type": "info", "content": f"已触发目标 {goal_id} 立即巡检…"}}

    def _schedule_goal_check_now(self, goal_id: str) -> None:
        """Enqueue a due/manual goal check onto its session FIFO worker without blocking the caller."""
        loop = self._loop
        if loop is None or loop.is_closed():
            return

        def _enqueue() -> None:
            if self._stopping:
                return
            goal = self.store.get_goal_task(goal_id)
            if goal is None or goal.status != "active":
                return
            if (
                goal.goal_id in self._pending_goal_ids
                or self._is_session_running(goal.session_key)
                or goal.session_key in self._busy_sessions
            ):
                return
            self._pending_goal_ids.add(goal.goal_id)
            queue = self._get_or_start_chat_queue(goal.session_key)
            fut: asyncio.Future[None] = loop.create_future()

            def _on_goal_fut_done(f: asyncio.Future[None], gid: str = goal.goal_id) -> None:
                self._pending_goal_ids.discard(gid)
                if not f.cancelled():
                    f.exception()

            fut.add_done_callback(_on_goal_fut_done)
            queue.put_back(
                _QueuedWorkItem(
                    payload=goal.goal_id,
                    done_future=fut,
                    is_command=False,
                    priority=False,
                    queued_at=iso_utc(),
                )
            )

        loop.call_soon_threadsafe(_enqueue)

    async def _goal_scheduler_loop(self) -> None:
        """Background ticker waking due persistent `/goal` tasks from SQLite (survives restarts)."""
        try:
            while not self._stopping:
                try:
                    due_goals = self.store.list_due_goal_tasks()
                    for goal in due_goals:
                        if self._stopping:
                            break
                        if goal.goal_id in self._pending_goal_ids:
                            continue
                        if (
                            self._is_session_running(goal.session_key)
                            or goal.session_key in self._busy_sessions
                        ):
                            continue
                        self._pending_goal_ids.add(goal.goal_id)
                        queue = self._get_or_start_chat_queue(goal.session_key)
                        loop = asyncio.get_running_loop()
                        fut: asyncio.Future[None] = loop.create_future()

                        def _on_sched_fut_done(
                            f: asyncio.Future[None], gid: str = goal.goal_id
                        ) -> None:
                            self._pending_goal_ids.discard(gid)
                            if not f.cancelled():
                                f.exception()

                        fut.add_done_callback(_on_sched_fut_done)
                        queue.put_back(
                            _QueuedWorkItem(
                                payload=goal.goal_id,
                                done_future=fut,
                                is_command=False,
                                priority=False,
                                queued_at=iso_utc(),
                            )
                        )
                except Exception:
                    logger.exception("Goal scheduler loop iteration failed")
                await asyncio.sleep(self._goal_poll_interval_seconds)
        except asyncio.CancelledError:
            return

    async def _execute_goal_check(self, goal_id: str) -> None:
        """Execute one scheduled or initial `/goal` supervision check-in inside its session."""
        goal = self.store.get_goal_task(goal_id)
        if goal is None or goal.status != "active":
            return

        session_key = goal.session_key
        session = self._ensure_session(session_key)
        in_thread = goal.reply_in_thread and bool(goal.reply_to_message_id)
        next_iter = goal.iteration_count + 1
        is_first = goal.iteration_count == 0

        # Direct zero-LLM reminder push (`task_kind == "reminder"`)
        if goal.task_kind == "reminder":
            is_group_rem = self._is_group_chat_for_goal(goal.feishu_chat_id, session_key, in_thread)
            rem_perms = (
                build_effective_permissions("admin")
                if not (goal.requester_open_id or "").strip() and not self.settings.feishu.allowed_open_ids
                else self._resolve_member_permissions(
                    goal.requester_open_id,
                    chat_id=goal.feishu_chat_id,
                    chat_type="group" if is_group_rem else "p2p",
                )
            )
            if rem_perms is None or not rem_perms.can_manage_goals:
                self.store.update_goal_task(
                    goal_id,
                    status="paused",
                    last_note="目标发起人当前已无 Goal 权限或已被封禁，已自动暂停。",
                )
                self.store.append_audit_log(
                    actor_open_id=goal.requester_open_id or "unknown",
                    chat_id=session_key,
                    action="reminder_fired",
                    target=goal_id,
                    status="denied",
                    detail={"reason": "revoked_or_no_goal_permission"},
                )
                return
            now = utc_now()
            now_iso = iso_utc(now)
            is_one_shot = goal.max_iterations > 0 and next_iter >= goal.max_iterations
            next_iso = (
                iso_utc(
                    compute_anchored_next_run_at(
                        goal.next_run_at,
                        goal.interval_seconds,
                        now=now,
                    )
                )
                if not is_one_shot
                else goal.next_run_at
            )
            updated = (
                self.store.update_goal_task(
                    goal_id,
                    status="completed" if is_one_shot else "active",
                    iteration_count=next_iter,
                    last_run_at=now_iso,
                    next_run_at=next_iso,
                    last_summary=goal.goal_prompt[:400],
                )
                or goal
            )
            rem_mention = (
                goal.requester_open_id
                if is_group_rem
                and self.settings.feishu.notify_mention_in_group
                and is_valid_open_id(goal.requester_open_id)
                else None
            )
            await asyncio.to_thread(
                self.client.send_card_message,
                goal.feishu_chat_id,
                build_reminder_fired_card(updated, mention_open_id=rem_mention),
                reply_to_message_id=goal.reply_to_message_id if in_thread else None,
                reply_in_thread=in_thread,
            )
            self.store.append_audit_log(
                actor_open_id=goal.requester_open_id,
                chat_id=session_key,
                action="reminder_fired",
                target=goal_id,
                status=updated.status,
                detail={"iteration": next_iter},
            )
            return

        semaphore = self._semaphore or asyncio.Semaphore(self.settings.app.max_concurrency)
        async with semaphore:
            # Re-verify status after waiting for semaphore
            goal = self.store.get_goal_task(goal_id)
            if goal is None or goal.status != "active":
                return

            is_group_chat = self._is_group_chat_for_goal(goal.feishu_chat_id, session_key, in_thread)
            goal_chat_type = "group" if is_group_chat else "p2p"
            if (
                not (goal.requester_open_id or "").strip()
                and not self.settings.feishu.allowed_open_ids
            ):
                goal_perms: EffectivePermissions | None = build_effective_permissions("admin")
            else:
                goal_perms = self._resolve_member_permissions(
                    goal.requester_open_id,
                    chat_id=goal.feishu_chat_id,
                    chat_type=goal_chat_type,
                )
            if goal_perms is None or not goal_perms.can_manage_goals:
                self.store.update_goal_task(
                    goal_id,
                    status="paused",
                    last_note="目标发起人当前已无 Goal 权限或已被封禁，已自动暂停。",
                )
                self.store.append_audit_log(
                    actor_open_id=goal.requester_open_id or "unknown",
                    chat_id=session_key,
                    action="goal_check",
                    target=goal_id,
                    status="denied",
                    detail={"reason": "revoked_or_no_goal_permission"},
                )
                return

            try:
                effective_goal_ws_name, workspace_path, goal_file_access = (
                    self._resolve_turn_workspace_and_file_access(
                        chat_id=goal.feishu_chat_id,
                        chat_type=goal_chat_type,
                        session_workspace_name=session.workspace_name,
                        permissions=goal_perms,
                    )
                )
            except AuthorizationError as exc:
                self.store.update_goal_task(goal_id, status="paused", last_note=str(exc))
                await asyncio.to_thread(
                    self.client.send_card_message,
                    goal.feishu_chat_id,
                    build_error_card("目标监督工作区无效", str(exc)),
                    reply_to_message_id=goal.reply_to_message_id,
                    reply_in_thread=in_thread,
                )
                return

            goal_turn_ttl = (
                max(self.settings.agy.timeout_seconds + 120, 600)
                if self.settings.agy.timeout_seconds > 0
                else _UNLIMITED_TURN_TTL_SECONDS
            )
            goal_persisted_scope = (
                goal_file_access.scope
                if (goal_file_access.enforced_by_group or goal_file_access.restrict_to_allowed_dirs)
                else ""
            )
            turn = self.store.create_active_turn(
                chat_id=session_key,
                requester_open_id=goal.requester_open_id,
                workspace_name=effective_goal_ws_name,
                doc_alias=session.doc_alias,
                reply_to_message_id=goal.reply_to_message_id if in_thread else None,
                reply_in_thread=in_thread,
                role=goal_perms.role,
                permissions=goal_perms,
                chat_type=goal_chat_type,
                file_scope=goal_persisted_scope,
                allowed_paths=goal_file_access.allowed_dirs,
                ttl_seconds=goal_turn_ttl,
            )
            cancel_event = asyncio.Event()
            self._active_cancels[session_key] = cancel_event
            self._running_chats.add(session_key)
            self._running_turn_owners[session_key] = goal.requester_open_id
            card_msg_id: str | None = None
            # Each `/goal` check-in delivers a fresh visible card at the bottom of the thread/chat
            # and retires interactive buttons on the prior card without overwriting prior reports.
            is_persistent_goal = goal.task_kind == "goal"
            prev_card_id = (goal.card_message_id or "").strip() or None
            goal_reply_to = goal.reply_to_message_id if in_thread else None
            goal_tkey = self._timeline_key(goal.feishu_chat_id, session_key, in_thread)
            tracker = TurnProgressTracker()
            turn_started_at = time.monotonic()
            goal_turn_started_wall_ts = time.time()
            live_goal_conv_id: str | None = session.agy_conversation_id
            effective_account_name: str | None = None
            account_label: str | None = None

            try:
                effective_account = self._resolve_session_account(session)
                effective_account_name = effective_account.name
                account_label = effective_account.compact_label
                if is_persistent_goal:
                    running_card = build_goal_running_card(
                        goal,
                        next_iter=next_iter,
                        account=account_label,
                        workspace=session.workspace_name,
                    )
                    try:
                        card_msg_id = await asyncio.to_thread(
                            self.client.send_card_message,
                            goal.feishu_chat_id,
                            running_card,
                            reply_to_message_id=goal_reply_to,
                            reply_in_thread=in_thread,
                        )
                        if card_msg_id:
                            self._bump_timeline(goal_tkey)
                    except Exception as exc:
                        logger.warning(
                            "Failed to send goal running card for %s (continuing check #%d): %s",
                            goal_id,
                            next_iter,
                            exc,
                        )
                        card_msg_id = None
                else:
                    thinking_card = build_thinking_card(
                        session.workspace_name,
                        session.doc_alias,
                        f"⏰ 定时任务执行 ({goal.goal_id}): {goal.goal_prompt}",
                        account=account_label,
                    )
                    try:
                        card_msg_id = await asyncio.to_thread(
                            self.client.send_card_message,
                            goal.feishu_chat_id,
                            thinking_card,
                            reply_to_message_id=goal_reply_to,
                            reply_in_thread=in_thread,
                        )
                        if card_msg_id:
                            self._bump_timeline(goal_tkey)
                    except Exception as exc:
                        logger.warning(
                            "Failed to send alarm thinking card for %s (continuing check #%d): %s",
                            goal_id,
                            next_iter,
                            exc,
                        )
                        card_msg_id = None

                goal_user_text = (
                    build_alarm_turn_user_text(goal, iteration_num=next_iter)
                    if goal.task_kind == "agent_alarm"
                    else build_goal_turn_user_text(
                        goal,
                        iteration_num=next_iter,
                        is_first=is_first,
                    )
                )
                doc_entry = self.settings.get_doc_entry(session.doc_alias) if session.doc_alias else None
                doc_target = doc_entry.target if doc_entry else None
                configured_docs = self.docs_service.list_configured_docs()

                is_p2p_admin_goal = (not is_group_chat) and bool(goal_perms.can_admin_commands)
                prompt, goal_prompt_meta = await self._build_slimmed_turn_prompt(
                    session_key=session_key,
                    target_conversation_id=session.agy_conversation_id,
                    persist_conversation_id=True,
                    account_name=effective_account.name,
                    user_text=goal_user_text,
                    chat_id=goal.feishu_chat_id,
                    requester_open_id=goal.requester_open_id,
                    workspace_name=effective_goal_ws_name,
                    workspace_path=workspace_path,
                    doc_alias=session.doc_alias,
                    doc_target=doc_target,
                    turn_token=turn.turn_token,
                    attachments=[],
                    configured_docs=configured_docs,
                    is_group=is_group_chat,
                    agy_account=account_label,
                    permissions=goal_perms,
                    file_access=goal_file_access,
                    is_p2p_admin=is_p2p_admin_goal,
                )

                tracker = TurnProgressTracker()
                min_interval = self.settings.feishu.card_update_interval_seconds
                last_flush_ts = 0.0
                last_goal_artifact_probe_ts = 0.0
                flush_lock = asyncio.Lock()
                turn_finished = False

                async def _flush_goal_card() -> None:
                    nonlocal last_flush_ts, last_goal_artifact_probe_ts
                    if card_msg_id is None or turn_finished:
                        return
                    async with flush_lock:
                        if turn_finished or card_msg_id is None:
                            return
                        now_ts = time.monotonic()
                        tracker.dirty = False
                        last_flush_ts = now_ts
                        if live_goal_conv_id and (
                            last_goal_artifact_probe_ts == 0.0
                            or (now_ts - last_goal_artifact_probe_ts)
                            >= _LIVE_ARTIFACT_POLL_INTERVAL_SECONDS
                        ):
                            last_goal_artifact_probe_ts = now_ts
                            try:
                                candidate_roots = self._candidate_agy_app_data_roots(
                                    effective_account.name
                                )
                                if candidate_roots:
                                    artifacts = await asyncio.to_thread(
                                        _inspect_live_turn_artifacts,
                                        live_goal_conv_id,
                                        candidate_roots,
                                        turn_started_wall_ts=goal_turn_started_wall_ts,
                                        known_bg_task_ids=tracker.known_bg_task_ids,
                                        include_task_logs=bool(goal_perms.can_run_commands),
                                    )
                                    tracker.sync_live_artifacts(artifacts, now=time.monotonic())
                            except Exception as exc:
                                logger.debug(
                                    "Goal live artifact probe skipped for %s: %s",
                                    live_goal_conv_id,
                                    exc,
                                )
                        if turn_finished or card_msg_id is None:
                            return
                        now_ts = time.monotonic()
                        tracker.dirty = False
                        last_flush_ts = now_ts
                        if is_persistent_goal:
                            streaming_card = build_goal_running_card(
                                goal,
                                next_iter=next_iter,
                                content=tracker.render_display_text(),
                                status_line=tracker.display_status_line,
                                progress_lines=tracker.render_progress_lines(now=now_ts),
                                elapsed_seconds=max(0.0, now_ts - tracker.started_at),
                                completed_steps=tracker.completed_count,
                                active_steps=tracker.effective_active_count,
                                account=account_label,
                                workspace=session.workspace_name,
                            )
                        else:
                            streaming_card = build_streaming_card(
                                session.workspace_name,
                                session.doc_alias,
                                tracker.render_display_text(),
                                status_line=f"[目标 #{next_iter}] {tracker.display_status_line}",
                                progress_lines=tracker.render_progress_lines(now=now_ts),
                                elapsed_seconds=max(0.0, now_ts - tracker.started_at),
                                completed_steps=tracker.completed_count,
                                active_steps=tracker.effective_active_count,
                                account=account_label,
                            )
                        try:
                            await asyncio.to_thread(
                                self.client.update_card_message,
                                card_msg_id,
                                streaming_card,
                            )
                        except Exception as exc:
                            logger.warning("Goal streaming card update failed for %s: %s", card_msg_id, exc)

                async def _on_goal_event(event: AgyStreamEvent) -> None:
                    nonlocal live_goal_conv_id
                    if event.conversation_id:
                        live_goal_conv_id = event.conversation_id
                        self._persist_conversation_id(session_key, session, event.conversation_id)
                    changed = tracker.on_event(event)
                    if not changed or card_msg_id is None or turn_finished:
                        return
                    now_ts = time.monotonic()
                    if last_flush_ts == 0.0 or (now_ts - last_flush_ts) >= min_interval:
                        await _flush_goal_card()

                async def _goal_ticker() -> None:
                    try:
                        while not turn_finished:
                            await asyncio.sleep(0.3)
                            if turn_finished:
                                break
                            now_ts = time.monotonic()
                            since_flush = (
                                now_ts - last_flush_ts
                                if last_flush_ts > 0.0
                                else (now_ts - tracker.started_at)
                            )
                            if (
                                (tracker.dirty and since_flush >= min_interval)
                                or since_flush >= _PROGRESS_HEARTBEAT_SECONDS
                            ):
                                await _flush_goal_card()
                    except asyncio.CancelledError:
                        return

                configured_goal_model = (
                    resolve_goal_model_alias(self.settings.agy.goal_model)
                    if goal.task_kind == "goal"
                    else None
                )
                effective_goal_model = (
                    (goal.model_override or "").strip()
                    or configured_goal_model
                    or (session.model_override or "").strip()
                    or None
                )
                model_session_view = (
                    session.model_copy(update={"model_override": effective_goal_model})
                    if effective_goal_model != session.model_override
                    else session
                )
                # CRITICAL MODEL-STICKINESS GUARD: if this `/goal` check uses a different model
                # override (e.g. `goal_model=gemini-helium-xhigh`) than the thread's normal model,
                # route it via `AgyRunner` so it NEVER mutates the thread's persistent ACP session!
                thread_base_model = (
                    (session.model_override or "").strip()
                    or (self.settings.agy.model or "").strip()
                    or None
                )
                effective_goal_model_norm = (
                    (effective_goal_model or "").strip()
                    or (self.settings.agy.model or "").strip()
                    or None
                )
                goal_allow_acp = effective_goal_model_norm == thread_base_model

                ticker_task = asyncio.create_task(_goal_ticker(), name=f"goal-ticker-{goal.goal_id}")
                goal_used_acp = False
                try:
                    result, goal_used_acp = await self._execute_turn_with_acp_fallback(
                        session_key=session_key,
                        prompt=prompt,
                        workspace_path=workspace_path,
                        conversation_id=session.agy_conversation_id,
                        effective_model=effective_goal_model,
                        effective_account=effective_account,
                        permissions=goal_perms,
                        file_access=goal_file_access,
                        on_event=_on_goal_event,
                        cancel_event=cancel_event,
                        allow_acp=goal_allow_acp,
                    )
                finally:
                    turn_finished = True
                    ticker_task.cancel()
                    await asyncio.gather(ticker_task, return_exceptions=True)

                if result.conversation_id and result.conversation_id != session.agy_conversation_id:
                    latest_session = self.store.get_session(session_key) or session
                    self.store.upsert_session(
                        latest_session.model_copy(update={"agy_conversation_id": result.conversation_id})
                    )

                final_goal_conv_id = (
                    result.conversation_id or session.agy_conversation_id or live_goal_conv_id
                )
                self._record_prompt_slim_success(
                    session_key=session_key,
                    conversation_id=final_goal_conv_id,
                    meta=goal_prompt_meta,
                )

                if (
                    goal_used_acp
                    and final_goal_conv_id
                    and (not result.response.strip() or tracker._last_synced_transcript_step_idx is not None)
                ):
                    try:
                        candidate_roots = self._candidate_agy_app_data_roots(effective_account.name)
                        if candidate_roots:
                            artifacts = await asyncio.to_thread(
                                _inspect_live_turn_artifacts,
                                final_goal_conv_id,
                                candidate_roots,
                                turn_started_wall_ts=goal_turn_started_wall_ts,
                                known_bg_task_ids=tracker.known_bg_task_ids,
                                include_task_logs=False,
                            )
                            tracker.sync_live_artifacts(
                                artifacts,
                                now=time.monotonic(),
                                stream_idle_seconds=0.0,
                                step_min_age_seconds=0.0,
                            )
                    except Exception as exc:
                        logger.debug(
                            "Final ACP goal transcript sync skipped for %s: %s",
                            final_goal_conv_id,
                            exc,
                        )

                if goal_used_acp and tracker._last_synced_transcript_step_idx is not None:
                    raw_reply = (
                        _strip_leading_waiting_lines(tracker.render_display_text())
                        or tracker.resolve_final_text(result.response)
                    )
                else:
                    raw_reply = tracker.resolve_final_text(result.response)
                parsed = parse_goal_directives(raw_reply)
                now = utc_now()
                now_iso = iso_utc(now)
                goal_elapsed = _resolve_turn_duration(
                    time.monotonic() - tracker.started_at,
                    result.duration_seconds,
                )

                # Re-check whether user manually stopped/paused the goal while the check was running
                fresh_goal = self.store.get_goal_task(goal_id)
                if fresh_goal is None or fresh_goal.status in ("cancelled", "paused"):
                    updated_goal = fresh_goal or goal
                else:
                    next_interval = parsed.next_interval_seconds or fresh_goal.interval_seconds
                    new_status: Literal["active", "paused", "completed"] = "active"
                    note = ""
                    if parsed.outcome == "complete":
                        new_status = "completed"
                        note = "目标已完成"
                    elif parsed.outcome == "blocked":
                        new_status = "paused"
                        note = parsed.blocked_reason or "需要人工介入"
                    elif fresh_goal.max_iterations > 0 and next_iter >= fresh_goal.max_iterations:
                        new_status = "completed" if fresh_goal.task_kind == "agent_alarm" else "paused"
                        note = (
                            "定时任务已执行完成"
                            if fresh_goal.task_kind == "agent_alarm"
                            else f"已达最大巡检轮次 ({fresh_goal.max_iterations})"
                        )

                    if (
                        new_status == "active"
                        and fresh_goal.task_kind == "agent_alarm"
                        and parsed.next_interval_seconds is None
                        and fresh_goal.interval_seconds > 0
                    ):
                        next_run_iso = iso_utc(
                            compute_anchored_next_run_at(
                                fresh_goal.next_run_at,
                                fresh_goal.interval_seconds,
                                now=now,
                            )
                        )
                    else:
                        next_run_iso = iso_utc(now + timedelta(seconds=next_interval))

                    history_updates: dict[str, Any] = {}
                    if is_persistent_goal:
                        history_updates["phase_history"] = _append_goal_phase(
                            getattr(fresh_goal, "phase_history", None),
                            {
                                "iter": next_iter,
                                "at": now_iso,
                                "outcome": parsed.outcome,
                                "summary": parsed.cleaned_response[:600],
                                "duration_seconds": round(goal_elapsed, 2),
                                "tool_calls_count": tracker.total_tool_calls,
                            },
                        )
                    model_updates: dict[str, Any] = {}
                    if parsed.has_model_directive:
                        model_updates["model_override"] = parsed.next_model_override
                    updated_goal = (
                        self.store.update_goal_task(
                            goal_id,
                            status=new_status,
                            iteration_count=next_iter,
                            consecutive_failures=0,
                            last_run_at=now_iso,
                            next_run_at=next_run_iso,
                            last_summary=parsed.cleaned_response[:4000],
                            last_note=note,
                            **history_updates,
                            **model_updates,
                        )
                        or fresh_goal
                    )

                resolved_model = self.runtime_info.resolve_effective_model(
                    model_session_view,
                    account_name=effective_account.name,
                )
                is_terminal_or_attention = updated_goal.status in ("completed", "paused", "failed")
                notify_mode = self.settings.feishu.completion_notify_mode
                goal_force_notify = (
                    (not is_persistent_goal)
                    or (notify_mode == "new_card")
                    or is_terminal_or_attention
                )
                will_notify_goal = self._should_notify_completion(
                    elapsed_seconds=goal_elapsed,
                    force_notify=goal_force_notify,
                )
                will_send_new_goal = card_msg_id is None or (
                    will_notify_goal and notify_mode == "new_card"
                )
                should_mention_goal = (not is_persistent_goal) or is_terminal_or_attention
                checkin_card = build_goal_checkin_card(
                    updated_goal,
                    parsed.cleaned_response,
                    duration_seconds=goal_elapsed,
                    model=resolved_model.compact_name or None,
                    account=account_label,
                    tool_calls_count=tracker.total_tool_calls,
                    next_interval_seconds=parsed.next_interval_seconds,
                    mention_open_id=self._mention_open_id_for_card(
                        is_group=is_group_chat,
                        requester_open_id=goal.requester_open_id,
                        will_notify=(will_notify_goal and should_mention_goal),
                        will_send_new_card=will_send_new_goal,
                    ),
                )
                goal_ping_title = (
                    checkin_card.get("header", {}).get("title", {}).get("content", "🎯 目标巡检完成")
                )
                goal_ping_summary = (
                    _goal_alert_text(updated_goal)
                    if is_persistent_goal and is_terminal_or_attention
                    else format_card_summary(goal_ping_title, parsed.cleaned_response)
                )
                delivered_msg_id, delivered_as_card = await self._deliver_final_card_with_meta(
                    chat_id=goal.feishu_chat_id,
                    card=checkin_card,
                    progress_card_msg_id=card_msg_id,
                    reply_to_message_id=goal_reply_to,
                    reply_in_thread=in_thread,
                    elapsed_seconds=goal_elapsed,
                    workspace_name=session.workspace_name,
                    doc_alias=session.doc_alias,
                    requester_open_id=goal.requester_open_id,
                    is_group=is_group_chat,
                    ping_summary=goal_ping_summary,
                    tool_calls_count=tracker.total_tool_calls,
                    force_notify=goal_force_notify,
                    allow_notify=True,
                    timeline_key=goal_tkey,
                    fallback_text=parsed.cleaned_response,
                    mention_on_ping=should_mention_goal,
                )
                if is_persistent_goal:
                    if delivered_as_card and delivered_msg_id:
                        self.store.update_goal_task(goal_id, card_message_id=delivered_msg_id)
                        self._remember_goal_card(delivered_msg_id, checkin_card)
                    if prev_card_id and prev_card_id != delivered_msg_id:
                        await self._retire_previous_goal_card(
                            prev_card_id,
                            goal_id=goal_id,
                            next_iter=next_iter,
                        )
                logger.info(
                    "Goal check #%d completed: goal_id=%s session=%s status=%s outcome=%s "
                    "delivered_id=%s as_card=%s prev_card=%s reply_chars=%d elapsed=%.1fs",
                    next_iter,
                    goal_id,
                    session_key,
                    updated_goal.status,
                    parsed.outcome,
                    delivered_msg_id,
                    delivered_as_card,
                    prev_card_id,
                    len(parsed.cleaned_response),
                    goal_elapsed,
                )

                self.store.append_audit_log(
                    actor_open_id=goal.requester_open_id,
                    chat_id=session_key,
                    action="goal_checkin",
                    target=goal_id,
                    status=updated_goal.status,
                    detail={
                        "iteration": next_iter,
                        "outcome": parsed.outcome,
                        "model": effective_goal_model,
                        "next_interval": parsed.next_interval_seconds or updated_goal.interval_seconds,
                        "delivered_message_id": delivered_msg_id,
                    },
                )

                await self._dispatch_unnotified_approvals(
                    session_key,
                    feishu_chat_id=goal.feishu_chat_id,
                    reply_to_message_id=goal.reply_to_message_id if in_thread else None,
                    reply_in_thread=in_thread,
                )

            except AgyCancelledError:
                self._cancel_unnotified_approvals(session_key, "Goal check aborted")
                steered = session_key in self._steer_interrupts
                self._steer_interrupts.discard(session_key)
                streamed_text = tracker.render_display_text()
                cancel_elapsed = max(0.0, time.monotonic() - turn_started_at)
                if steered and not self._stopping:
                    if streamed_text:
                        configured_goal_model_steer = (
                            resolve_goal_model_alias(self.settings.agy.goal_model)
                            if goal.task_kind == "goal"
                            else None
                        )
                        resolved_model = self.runtime_info.resolve_effective_model(
                            session.model_copy(
                                update={
                                    "model_override": (
                                        (goal.model_override or "").strip()
                                        or configured_goal_model_steer
                                        or (session.model_override or "").strip()
                                        or None
                                    )
                                }
                            ),
                            account_name=effective_account_name,
                        )
                        steered_card = build_steered_partial_card(
                            session.workspace_name,
                            session.doc_alias,
                            streamed_text,
                            duration_seconds=cancel_elapsed,
                            conversation_id=session.agy_conversation_id,
                            model=resolved_model.compact_name or None,
                            account=account_label,
                            tool_calls_count=tracker.total_tool_calls,
                        )
                        await self._deliver_final_card(
                            chat_id=goal.feishu_chat_id,
                            card=steered_card,
                            progress_card_msg_id=card_msg_id,
                            reply_to_message_id=goal_reply_to,
                            reply_in_thread=in_thread,
                            elapsed_seconds=cancel_elapsed,
                            workspace_name=session.workspace_name,
                            doc_alias=session.doc_alias,
                            requester_open_id=goal.requester_open_id,
                            is_group=self._is_group_chat_for_goal(
                                goal.feishu_chat_id, session_key, in_thread
                            ),
                            ping_summary="⚡ 巡检已响应立刻插话",
                            tool_calls_count=tracker.total_tool_calls,
                            allow_notify=False,
                            preserve_position=True,
                            timeline_key=goal_tkey,
                            fallback_text=streamed_text,
                        )
                        logger.info(
                            "Steer preserved %d streamed chars during goal check #%d for %s",
                            len(streamed_text),
                            next_iter,
                            goal_id,
                        )
                    else:
                        await self._cleanup_steered_progress_card(
                            card_msg_id=card_msg_id,
                            workspace_name=session.workspace_name,
                            doc_alias=session.doc_alias,
                            elapsed_seconds=cancel_elapsed,
                            tool_calls_count=tracker.total_tool_calls,
                        )
                elif card_msg_id is not None:
                    fresh_goal = self.store.get_goal_task(goal_id) or goal
                    if self._stopping:
                        msg_text = "后台 `feishu-agent` 服务正在重启，本次目标巡检已中断，重启后将按计划自动继续。"
                    elif fresh_goal.status == "cancelled":
                        msg_text = "目标已停止，本轮巡检已中断。"
                    else:
                        msg_text = f"第 {next_iter} 轮巡检已被取消。"
                    if streamed_text and not self._stopping:
                        msg_text = f"{msg_text}\n\n**中断前已输出内容：**\n\n{streamed_text}"
                    await self._deliver_final_card(
                        chat_id=goal.feishu_chat_id,
                        card=build_error_card("目标巡检已中断", msg_text),
                        progress_card_msg_id=card_msg_id,
                        reply_to_message_id=goal_reply_to,
                        reply_in_thread=in_thread,
                        elapsed_seconds=0.0,
                        workspace_name=session.workspace_name,
                        doc_alias=session.doc_alias,
                        requester_open_id=goal.requester_open_id,
                        is_group=self._is_group_chat_for_goal(
                            goal.feishu_chat_id, session_key, in_thread
                        ),
                        ping_summary="目标巡检已中断",
                        allow_notify=False,
                        fallback_text=streamed_text or msg_text,
                    )
                    if is_persistent_goal and fresh_goal.status == "cancelled" and prev_card_id:
                        await self._retire_previous_goal_card(
                            prev_card_id,
                            goal_id=goal_id,
                            note="目标已停止",
                        )
            except Exception as exc:
                self._cancel_unnotified_approvals(session_key, "Goal check failed")
                logger.exception("Goal check #%d failed for %s", next_iter, goal_id)
                fresh = self.store.get_goal_task(goal_id)
                should_pause = False
                if fresh is not None and fresh.status == "active":
                    failures = fresh.consecutive_failures + 1
                    should_pause = failures >= MAX_CONSECUTIVE_GOAL_FAILURES
                    err_now = utc_now()
                    if fresh.task_kind == "agent_alarm" and fresh.interval_seconds > 0:
                        next_iso = iso_utc(
                            compute_anchored_next_run_at(
                                fresh.next_run_at,
                                fresh.interval_seconds,
                                now=err_now,
                            )
                        )
                    else:
                        next_iso = iso_utc(err_now + timedelta(seconds=fresh.interval_seconds))
                    self.store.update_goal_task(
                        goal_id,
                        status="paused" if should_pause else "active",
                        consecutive_failures=failures,
                        last_run_at=iso_utc(err_now),
                        next_run_at=next_iso,
                        last_note=(
                            f"连续失败 {failures} 次已自动暂停：{str(exc)[:120]}"
                            if should_pause
                            else f"第 {next_iter} 轮异常：{str(exc)[:120]}"
                        ),
                    )
                    err_title = (
                        f"目标巡检连续失败 {failures} 次（已自动暂停）"
                        if should_pause
                        else f"目标巡检 #{next_iter} 异常（下轮自动重试）"
                    )
                else:
                    err_title = f"目标巡检 #{next_iter} 失败"

                is_group_err = self._is_group_chat_for_goal(goal.feishu_chat_id, session_key, in_thread)
                will_notify_err = self._should_notify_completion(
                    elapsed_seconds=0.0,
                    force_notify=True,
                )
                will_send_new_goal_err = card_msg_id is None or (
                    will_notify_err and self.settings.feishu.completion_notify_mode == "new_card"
                )
                err_mention = self._mention_open_id_for_card(
                    is_group=is_group_err,
                    requester_open_id=goal.requester_open_id,
                    will_notify=will_notify_err,
                    will_send_new_card=will_send_new_goal_err,
                )
                if is_persistent_goal:
                    fresh_updated = self.store.get_goal_task(goal_id) or fresh or goal
                    err_body = f"❌ **{err_title}**\n\n{str(exc)[:600]}"
                    if (fresh_updated.last_summary or "").strip():
                        err_body += (
                            "\n\n**上一轮结论**："
                            + fresh_updated.last_summary.strip()[:400]
                        )
                    err_goal_card = build_goal_checkin_card(
                        fresh_updated,
                        err_body,
                        mention_open_id=err_mention,
                    )
                    try:
                        err_msg_id, err_as_card = await self._deliver_final_card_with_meta(
                            chat_id=goal.feishu_chat_id,
                            card=err_goal_card,
                            progress_card_msg_id=card_msg_id,
                            reply_to_message_id=goal_reply_to,
                            reply_in_thread=in_thread,
                            elapsed_seconds=0.0,
                            workspace_name=session.workspace_name,
                            doc_alias=session.doc_alias,
                            requester_open_id=goal.requester_open_id,
                            is_group=is_group_err,
                            ping_summary=(
                                _goal_alert_text(fresh_updated)
                                if should_pause
                                else format_card_summary(f"❌ {err_title}", str(exc))
                            ),
                            force_notify=True,
                            timeline_key=goal_tkey,
                            fallback_text=err_body,
                        )
                        if err_as_card and err_msg_id:
                            self.store.update_goal_task(goal_id, card_message_id=err_msg_id)
                            self._remember_goal_card(err_msg_id, err_goal_card)
                        if prev_card_id and prev_card_id != err_msg_id:
                            await self._retire_previous_goal_card(
                                prev_card_id,
                                goal_id=goal_id,
                                next_iter=next_iter,
                            )
                    except Exception as card_exc:
                        logger.warning(
                            "Failed to deliver goal error card for %s: %s",
                            goal_id,
                            card_exc,
                        )
                    return
                await self._deliver_final_card(
                    chat_id=goal.feishu_chat_id,
                    card=build_error_card(
                        err_title,
                        str(exc),
                        mention_open_id=err_mention,
                    ),
                    progress_card_msg_id=card_msg_id,
                    reply_to_message_id=goal.reply_to_message_id if in_thread else None,
                    reply_in_thread=in_thread,
                    elapsed_seconds=0.0,
                    workspace_name=session.workspace_name,
                    doc_alias=session.doc_alias,
                    requester_open_id=goal.requester_open_id,
                    is_group=is_group_err,
                    ping_summary=format_card_summary(f"❌ {err_title}", str(exc)),
                    force_notify=True,
                    timeline_key=goal_tkey,
                    fallback_text=f"❌ {err_title}\n\n{exc}",
                )
            finally:
                self.store.delete_active_turn(turn.turn_token)
                if self._active_cancels.get(session_key) is cancel_event:
                    self._active_cancels.pop(session_key, None)
                self._running_chats.discard(session_key)
                if self._running_turn_owners.get(session_key) == goal.requester_open_id:
                    self._running_turn_owners.pop(session_key, None)

    async def _dispatch_unnotified_approvals(
        self,
        session_key: str,
        *,
        feishu_chat_id: str | None = None,
        reply_to_message_id: str | None = None,
        reply_in_thread: bool = False,
    ) -> None:
        target_chat_id = feishu_chat_id or session_key.split("::thread::", 1)[0]
        unnotified = self.store.list_pending_approvals(session_key, only_unnotified=True)
        if not unnotified:
            return

        if len(unnotified) >= 2:
            try:
                batch_card = build_batch_approval_card(unnotified)
                batch_msg_id = await asyncio.to_thread(
                    self.client.send_card_message,
                    target_chat_id,
                    batch_card,
                    reply_to_message_id=reply_to_message_id,
                    reply_in_thread=reply_in_thread,
                )
                for approval in unnotified:
                    self.store.mark_approval_card_sent(approval.approval_id, batch_msg_id)
            except Exception:
                logger.exception(
                    "Failed to send batch approval card (%d items) in session %s",
                    len(unnotified),
                    session_key,
                )
            return

        for approval in unnotified:
            try:
                approval_card = build_approval_card(approval)
                apr_msg_id = await asyncio.to_thread(
                    self.client.send_card_message,
                    target_chat_id,
                    approval_card,
                    reply_to_message_id=reply_to_message_id,
                    reply_in_thread=reply_in_thread,
                )
                self.store.mark_approval_card_sent(approval.approval_id, apr_msg_id)
            except Exception:
                logger.exception(
                    "Failed to send approval card for approval_id=%s in session %s",
                    approval.approval_id,
                    session_key,
                )

    def _cancel_unnotified_approvals(self, chat_id: str, reason: str) -> None:
        """Auto-cancel orphaned unnotified approvals staged during a turn that later aborted."""
        unnotified = self.store.list_pending_approvals(chat_id, only_unnotified=True)
        for approval in unnotified:
            won = self.store.transition_approval(
                approval.approval_id,
                expected_status="pending",
                new_status="cancelled",
                result_message=reason,
            )
            if won:
                self.store.append_audit_log(
                    actor_open_id=approval.requester_open_id,
                    chat_id=chat_id,
                    action="approval_auto_cancel",
                    target=approval.document_id,
                    status="cancelled",
                    detail={"approval_id": approval.approval_id, "reason": reason},
                )

    # ------------------------------------------------------------------
    # Tiered Write Protection Approval Resolution (Atomic CAS)
    # ------------------------------------------------------------------
    async def resolve_approval(
        self,
        approval_id: str,
        actor_open_id: str,
        action: Literal["approve", "cancel"],
        *,
        update_card: bool = True,
    ) -> PendingApproval:
        """Atomically approve & execute or cancel a staged high-risk document change."""
        self.store.expire_stale_approvals()
        approval = self.store.get_pending_approval(approval_id)
        if approval is None:
            raise ApprovalNotFoundError(f"未找到审批单：`{approval_id}`")

        # Strict RBAC + requester binding:
        # - Non-admins can NEVER approve high-risk doc/drive approval cards.
        # - Admin-staged approvals remain strictly bound to the original requester.
        # - Non-admin-staged approvals (e.g. +docs_write member) may be approved/cancelled by a group/global admin.
        base_apr_chat = approval.chat_id.split("::thread::", 1)[0]
        apr_chat_type: Literal["p2p", "group"] = (
            "group"
            if "::thread::" in approval.chat_id
            or self._chat_types.get(base_apr_chat) == "group"
            or base_apr_chat in self.settings.feishu.groups
            or bool(self.store.get_group_policy_override(base_apr_chat))
            else "p2p"
        )
        actor_perms = self._resolve_member_permissions(
            actor_open_id,
            chat_id=base_apr_chat,
            chat_type=apr_chat_type,
        )
        if action == "approve" and (actor_perms is None or not actor_perms.can_admin_commands):
            self.store.append_audit_log(
                actor_open_id=actor_open_id or "unknown",
                chat_id=approval.chat_id,
                action="approval_approve",
                target=approval.document_id,
                status="forbidden",
                detail={"approval_id": approval_id, "reason": "non_admin_cannot_approve"},
            )
            raise ApprovalForbiddenError("仅管理员可以确认执行高风险文档/云盘修改。")

        if actor_open_id != approval.requester_open_id:
            requester_perms = self._resolve_member_permissions(
                approval.requester_open_id,
                chat_id=base_apr_chat,
                chat_type=apr_chat_type,
            )
            admin_reviewing_member = bool(
                actor_perms is not None
                and actor_perms.can_admin_commands
                and (requester_perms is None or not requester_perms.can_admin_commands)
            )
            if not admin_reviewing_member:
                self.store.append_audit_log(
                    actor_open_id=actor_open_id or "unknown",
                    chat_id=approval.chat_id,
                    action=f"approval_{action}",
                    target=approval.document_id,
                    status="forbidden",
                    detail={
                        "approval_id": approval_id,
                        "expected_requester": approval.requester_open_id,
                    },
                )
                raise ApprovalForbiddenError("仅发起该操作的原请求人可以确认或取消此审批单。")

        if approval.status == "expired":
            await self._update_approval_card_best_effort(approval)
            raise ApprovalExpiredError(f"审批单 `{approval_id}` 已过期，请重新发起修改请求。")

        if approval.status != "pending":
            raise ApprovalStateError(
                f"审批单 `{approval_id}` 当前状态为 `{approval.status}`，无法重复操作。"
            )

        if datetime.fromisoformat(approval.expires_at) < utc_now():
            self.store.transition_approval(
                approval_id,
                expected_status="pending",
                new_status="expired",
                result_message="审批单已超时过期。",
            )
            expired = self.store.get_pending_approval(approval_id) or approval
            await self._update_approval_card_best_effort(expired)
            raise ApprovalExpiredError(f"审批单 `{approval_id}` 已过期，请重新发起修改请求。")

        if action == "cancel":
            won = self.store.transition_approval(
                approval_id,
                expected_status="pending",
                new_status="cancelled",
                result_message="用户已取消本次文档修改。",
            )
            if not won:
                latest = self.store.get_pending_approval(approval_id)
                status_str = latest.status if latest else "unknown"
                raise ApprovalStateError(
                    f"审批单 `{approval_id}` 已被处理（当前状态：`{status_str}`）。"
                )
            resolved = self.store.get_pending_approval(approval_id)
            assert resolved is not None
            self.store.append_audit_log(
                actor_open_id=actor_open_id,
                chat_id=resolved.chat_id,
                action="approval_cancel",
                target=resolved.document_id,
                status="cancelled",
                detail={"approval_id": approval_id, "action_type": resolved.action_type},
            )
            if update_card:
                await self._update_approval_card_best_effort(resolved)
            return resolved

        # Approve path: atomic CAS `pending -> approved` prevents double execution under races
        won = self.store.transition_approval(
            approval_id,
            expected_status="pending",
            new_status="approved",
            result_message="已确认，正在执行文档修改...",
        )
        if not won:
            latest = self.store.get_pending_approval(approval_id)
            status_str = latest.status if latest else "unknown"
            raise ApprovalStateError(
                f"审批单 `{approval_id}` 已被处理（当前状态：`{status_str}`），不会重复执行。"
            )

        try:
            exec_result = await asyncio.to_thread(
                self.docs_service.execute_approved_action,
                approval,
            )
            result_msg = _format_execution_result(exec_result)
            self.store.transition_approval(
                approval_id,
                expected_status="approved",
                new_status="executed",
                result_message=result_msg,
            )
            audit_status = "executed"
            audit_detail: dict[str, Any] = {
                "approval_id": approval_id,
                "action_type": approval.action_type,
                "result": exec_result,
            }
        except Exception as exc:
            logger.exception("Approved document action failed: approval_id=%s", approval_id)
            self.store.transition_approval(
                approval_id,
                expected_status="approved",
                new_status="failed",
                result_message=f"执行失败：{exc}",
            )
            audit_status = "failed"
            audit_detail = {
                "approval_id": approval_id,
                "action_type": approval.action_type,
                "error": str(exc),
            }

        resolved = self.store.get_pending_approval(approval_id)
        assert resolved is not None
        self.store.append_audit_log(
            actor_open_id=actor_open_id,
            chat_id=resolved.chat_id,
            action=f"execute_{resolved.action_type}",
            target=resolved.document_id,
            status=audit_status,
            detail=audit_detail,
        )
        if update_card:
            await self._update_approval_card_best_effort(resolved)
        return resolved

    async def resolve_batch_approvals(
        self,
        approval_ids: list[str],
        actor_open_id: str,
        action: Literal["approve", "cancel"],
        *,
        batch_card_message_id: str | None = None,
    ) -> list[PendingApproval]:
        """Resolve a batch of approvals sequentially via CAS, updating cards cleanly."""
        results: list[PendingApproval] = []
        for aid in approval_ids:
            apr = self.store.get_pending_approval(aid)
            if apr is None:
                continue
            # If this item shares the batch card, defer updating the shared card until the batch finishes.
            is_shared_card = bool(
                batch_card_message_id and apr.card_message_id == batch_card_message_id
            )
            try:
                resolved = await self.resolve_approval(
                    aid,
                    actor_open_id,
                    action,
                    update_card=not is_shared_card,
                )
                results.append(resolved)
            except (ApprovalStateError, ApprovalExpiredError):
                latest = self.store.get_pending_approval(aid)
                if latest is not None:
                    results.append(latest)
            except ApprovalForbiddenError:
                raise

        if batch_card_message_id and results:
            try:
                batch_resolved_card = build_batch_approval_resolved_card(results)
                await asyncio.to_thread(
                    self.client.update_card_message,
                    batch_card_message_id,
                    batch_resolved_card,
                )
            except Exception as exc:
                logger.warning(
                    "Failed to update batch approval card %s: %s",
                    batch_card_message_id,
                    exc,
                )
        return results

    async def resolve_all_pending_approvals(
        self,
        session_key: str,
        actor_open_id: str,
        action: Literal["approve", "cancel"],
    ) -> list[PendingApproval]:
        """Resolve all currently pending approvals for `session_key` belonging to `actor_open_id`."""
        pending = self.store.list_pending_approvals(session_key)
        owned = [a for a in pending if a.requester_open_id == actor_open_id]
        if not owned:
            return []
        # Detect if all owned approvals share a single batch card message ID
        card_ids = {a.card_message_id for a in owned if a.card_message_id}
        shared_batch_card = next(iter(card_ids)) if len(card_ids) == 1 and len(owned) >= 2 else None
        return await self.resolve_batch_approvals(
            [a.approval_id for a in owned],
            actor_open_id,
            action,
            batch_card_message_id=shared_batch_card,
        )

    async def _update_approval_card_best_effort(self, approval: PendingApproval) -> None:
        if not approval.card_message_id:
            return
        try:
            resolved_card = build_approval_resolved_card(approval)
            await asyncio.to_thread(
                self.client.update_card_message,
                approval.card_message_id,
                resolved_card,
            )
        except Exception as exc:
            logger.warning(
                "Failed to update approval card %s for %s: %s",
                approval.card_message_id,
                approval.approval_id,
                exc,
            )


def _format_execution_result(result: dict[str, Any]) -> str:
    if not isinstance(result, dict):
        return str(result)
    for key in ("message", "summary", "detail"):
        val = result.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()

    action_type = str(result.get("action_type") or "")
    doc_id = str(result.get("document_id") or "")
    if action_type == "replace_block" and result.get("block_id"):
        block_id = str(result["block_id"])
        if doc_id:
            return f"已更新文档 `{doc_id}` 中的块 `{block_id}`。"
        return f"已更新块 `{block_id}`。"

    if action_type == "delete_blocks":
        count = result.get("deleted_count")
        if count is None and isinstance(result.get("deleted_block_ids"), list):
            count = len(result["deleted_block_ids"])
        if count is not None:
            if doc_id:
                return f"已从文档 `{doc_id}` 删除 {count} 个块。"
            return f"已删除 {count} 个块。"

    if action_type == "move_drive_file":
        ft = str(result.get("file_token") or "")
        dst = str(result.get("target_folder_token") or "")
        return f"已将云盘文件 `{ft}` 移动到文件夹 `{dst}`。"

    if action_type == "delete_drive_file":
        ft = str(result.get("file_token") or "")
        return f"已将云盘文件 `{ft}` 移入回收站。"

    if action_type == "delete_sheet_tab":
        st = str(result.get("spreadsheet_token") or "")
        title = str(result.get("sheet_title") or result.get("sheet_id") or "")
        return f"已从电子表格 `{st}` 删除工作表 `{title}`。"

    if action_type == "delete_sheet_dimension":
        st = str(result.get("spreadsheet_token") or "")
        dim = "行" if str(result.get("major_dimension") or "").upper() == "ROWS" else "列"
        start = result.get("start_index")
        end = result.get("end_index")
        title = str(result.get("sheet_title") or result.get("sheet_id") or "")
        return f"已从电子表格 `{st}` 的工作表 `{title}` 删除第 {start}–{end} {dim}。"

    rendered = json.dumps(result, ensure_ascii=False)
    if len(rendered) > 400:
        rendered = rendered[:400].rstrip() + "…"
    return f"执行成功：{rendered}"
