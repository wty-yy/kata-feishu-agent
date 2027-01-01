"""Persistent Antigravity CLI ACP (`agy acp`) stdio JSON-RPC 2.0 client and multi-account pool."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import logging
import os
import re
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from feishu_agent.agy.runner import (
    MAX_CAPTURED_STDERR_BYTES,
    STREAM_READER_LIMIT,
    _drain_stream,
    _format_tool_parameters,
    _iter_lines,
    _terminate_process,
    _truncate_text,
    build_sanitized_env,
)
from feishu_agent.config import Settings
from feishu_agent.exceptions import AgyCancelledError, AgyExecutionError, AgyTimeoutError
from feishu_agent.models import AgyEventType, AgyStreamEvent, AgyTurnResult
from feishu_agent.protocols import StreamEventCallback

logger = logging.getLogger(__name__)

_ACP_PROTOCOL_VERSION = 1
_DEFAULT_INIT_TIMEOUT_SECONDS = 30.0
_DEFAULT_RPC_TIMEOUT_SECONDS = 30.0
_DEFAULT_FORK_TIMEOUT_SECONDS = 60.0
_DEFAULT_CLOSE_SESSION_TIMEOUT_SECONDS = 5.0
_DEFAULT_TERMINATE_GRACE_SECONDS = 3.0
_DEFAULT_CANCEL_WAIT_SECONDS = 5.0
_DEFAULT_WALL_TIMEOUT_GRACE_SECONDS = 15.0
_DEFAULT_MAX_OPEN_SESSIONS = 32
_MAX_TOOL_OUTPUT_CHARS = 4096
_MODEL_NORM_RE = re.compile(r"[\s_()/-]+")


@dataclass(slots=True)
class _OpenAcpSessionState:
    """Tracked configuration for a warm open ACP session on one `AgyAcpClient`."""

    session_id: str
    cwd: str
    requested_mode: str | None = None
    current_model_id: str | None = None
    model_known: bool = True
    last_used_at: float = field(default_factory=time.monotonic)


@dataclass(slots=True)
class AcpPromptHandle:
    """In-flight handle for a single ACP `session/prompt` request."""

    request_id: int
    session_id: str
    future: asyncio.Future[dict[str, Any]]
    on_event: StreamEventCallback | None = None
    handed_off: bool = False
    started_at: float = field(default_factory=time.monotonic)
    chunks: list[str] = field(default_factory=list)
    usage: dict[str, Any] = field(default_factory=dict)

    @property
    def response_text(self) -> str:
        """Return concatenated assistant text chunks accumulated for this prompt."""
        return "".join(self.chunks)


def _extract_content_text(content: Any) -> str:
    """Extract text from ACP content payload (dict block, list of blocks, or plain str)."""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        text = content.get("text")
        if isinstance(text, str):
            return text
        nested = content.get("content")
        if nested is not None and nested is not content:
            return _extract_content_text(nested)
        return ""
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            extracted = _extract_content_text(item)
            if extracted:
                parts.append(extracted)
        return "".join(parts)
    return ""


def _extract_acp_tool_output(update: dict[str, Any]) -> str:
    """Extract concise text output from an ACP `tool_call` / `tool_call_update` payload."""
    raw_output = update.get("rawOutput")
    text = ""
    if isinstance(raw_output, str):
        text = raw_output
    elif isinstance(raw_output, dict):
        for key in ("output", "stdout", "text", "result", "message"):
            val = raw_output.get(key)
            if isinstance(val, str) and val.strip():
                text = val
                break
        if not text:
            text = _extract_content_text(raw_output)
        if not text:
            with contextlib.suppress(TypeError, ValueError):
                text = json.dumps(raw_output, ensure_ascii=False)
    elif isinstance(raw_output, list):
        text = _extract_content_text(raw_output)

    if not text:
        text = _extract_content_text(update.get("content"))

    if len(text) > _MAX_TOOL_OUTPUT_CHARS:
        return text[:_MAX_TOOL_OUTPUT_CHARS]
    return text


def _extract_acp_models_info(res: dict[str, Any]) -> tuple[str | None, list[dict[str, Any]]]:
    """Extract `(currentModelId, availableModels)` from ACP `session/new` or `session/resume`."""
    models_obj = res.get("models")
    if not isinstance(models_obj, dict):
        return None, []
    raw_cur = models_obj.get("currentModelId")
    current_model_id = (
        str(raw_cur).strip() if isinstance(raw_cur, str) and raw_cur.strip() else None
    )
    raw_avail = models_obj.get("availableModels")
    avail: list[dict[str, Any]] = []
    if isinstance(raw_avail, list):
        for item in raw_avail:
            if isinstance(item, dict):
                avail.append(item)
    return current_model_id, avail


def _normalize_model_key(raw: str) -> str:
    return _MODEL_NORM_RE.sub("", (raw or "").strip().lower())


def _resolve_acp_model_id(
    requested_model: str,
    available_models: Sequence[dict[str, Any]],
) -> str | None:
    """Match a CLI/user model name or ID (e.g. 'Gemini 4 Neon (XHigh)') to an ACP `modelId`.

    When `available_models` is non-empty, returns the exact catalog `modelId` or `None` if no
    match exists (preventing silent model downgrade). When `available_models` is empty, returns
    `requested_model` verbatim.
    """
    cleaned = (requested_model or "").strip()
    if not cleaned:
        return None
    if not available_models:
        return cleaned

    entries: list[tuple[str, str]] = []
    for item in available_models:
        mid = str(item.get("modelId") or item.get("id") or "").strip()
        name = str(
            item.get("name") or item.get("displayName") or item.get("display_name") or ""
        ).strip()
        if mid:
            entries.append((mid, name))
    if not entries:
        return cleaned

    low = cleaned.lower()
    for mid, name in entries:
        if mid.lower() == low or (name and name.lower() == low):
            return mid

    norm_req = _normalize_model_key(cleaned)
    for mid, name in entries:
        if _normalize_model_key(mid) == norm_req or (
            name and _normalize_model_key(name) == norm_req
        ):
            return mid

    return None


def _parse_raw_input_dict(raw_input: Any) -> dict[str, Any]:
    """Normalize ACP `tool_call.rawInput` into a dictionary when possible."""
    if isinstance(raw_input, dict):
        return raw_input
    if isinstance(raw_input, str):
        stripped = raw_input.strip()
        if stripped.startswith("{"):
            try:
                parsed = json.loads(stripped)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                return {}
    return {}


def _infer_acp_tool_name(title: str, raw_input: dict[str, Any], kind: str = "") -> str:
    """Infer a canonical tool name compatible with `TurnProgressTracker` from ACP metadata."""
    clean_title = (title or "").strip()
    if clean_title.startswith("Run ") and len(clean_title) > 4:
        candidate = clean_title[4:].strip()
        if candidate:
            return candidate
    if clean_title.startswith("File "):
        if any(k in raw_input for k in ("ReplacementContent", "TargetContent", "Target", "Replacement")):
            return "edit_file"
        if any(k in raw_input for k in ("Content", "CodeContent")):
            return "write_file"
        return "read_file"
    if clean_title:
        return clean_title
    if kind:
        return kind.strip()
    return "tool"


def _map_acp_tool_status(raw_status: str) -> tuple[AgyEventType, str]:
    """Map ACP `tool_call` / `tool_call_update` status string to `(event_type, state)`."""
    low = (raw_status or "").strip().lower()
    if low in ("failed", "error", "cancelled", "canceled"):
        return ("tool_result", "ERROR")
    if low in ("completed", "done", "success", "succeeded"):
        return ("tool_result", "DONE")
    return ("tool_call", "ACTIVE")


def _format_rpc_error(error_obj: Any, *, method: str = "") -> str:
    """Format a JSON-RPC 2.0 error object into a concise human-readable message."""
    prefix = f"ACP {method} failed: " if method else "ACP RPC error: "
    if isinstance(error_obj, dict):
        code = error_obj.get("code")
        msg = str(error_obj.get("message") or error_obj.get("detail") or "").strip()
        data = error_obj.get("data")
        parts: list[str] = []
        if msg:
            parts.append(msg)
        if code is not None:
            parts.append(f"code={code}")
        if data not in (None, "", {}):
            parts.append(str(data)[:300])
        return prefix + (" | ".join(parts) if parts else "unknown error")
    return prefix + (str(error_obj) or "unknown error")


class AgyAcpClient:
    """Manages one persistent `<binary> acp` stdio JSON-RPC 2.0 subprocess."""

    _init_timeout_seconds: float = _DEFAULT_INIT_TIMEOUT_SECONDS
    _rpc_timeout_seconds: float = _DEFAULT_RPC_TIMEOUT_SECONDS
    _fork_timeout_seconds: float = _DEFAULT_FORK_TIMEOUT_SECONDS
    _close_session_timeout_seconds: float = _DEFAULT_CLOSE_SESSION_TIMEOUT_SECONDS
    _terminate_grace_seconds: float = _DEFAULT_TERMINATE_GRACE_SECONDS
    _cancel_wait_seconds: float = _DEFAULT_CANCEL_WAIT_SECONDS
    _wall_timeout_grace_seconds: float = _DEFAULT_WALL_TIMEOUT_GRACE_SECONDS

    def __init__(
        self,
        settings: Settings,
        *,
        binary: str | None = None,
        command_override: Sequence[str] | None = None,
        max_open_sessions: int = _DEFAULT_MAX_OPEN_SESSIONS,
    ) -> None:
        self.settings = settings
        self.binary = (binary or settings.agy.binary).strip() or settings.agy.binary
        self._command_override = list(command_override) if command_override is not None else None
        self._max_open_sessions = max(1, int(max_open_sessions))

        self._proc: asyncio.subprocess.Process | None = None
        self._started: bool = False
        self._closing: bool = False
        self._start_lock = asyncio.Lock()
        self._write_lock = asyncio.Lock()

        self._next_req_id: int = 0
        self._pending_requests: dict[int, tuple[str, asyncio.Future[dict[str, Any]]]] = {}
        self._prompt_handles_by_req_id: dict[int, AcpPromptHandle] = {}
        self._active_session_handles: dict[str, AcpPromptHandle] = {}
        self._session_states: OrderedDict[str, _OpenAcpSessionState] = OrderedDict()
        self._open_sessions: set[str] = set()
        self._pinned_sessions: set[str] = set()
        self._available_models: list[dict[str, Any]] = []
        self._session_default_models: dict[str, str] = {}
        self._session_mutated_models: dict[str, str] = {}
        self._tool_call_state: dict[str, dict[str, tuple[int, str, str]]] = {}
        self._tool_call_counter: dict[str, int] = {}

        self._reader_task: asyncio.Task[None] | None = None
        self._stderr_task: asyncio.Task[str] | None = None
        self._stderr_text: str = ""

    @property
    def is_alive(self) -> bool:
        """Return True if the ACP subprocess is initialized and running."""
        return bool(
            self._started
            and not self._closing
            and self._proc is not None
            and self._proc.returncode is None
            and (self._reader_task is None or not self._reader_task.done())
        )

    @property
    def active_session_count(self) -> int:
        """Return the number of currently open ACP sessions on this client."""
        return len(self._open_sessions)

    @property
    def available_models(self) -> list[dict[str, Any]]:
        """Return the latest `availableModels` catalog advertised by this ACP server."""
        return list(self._available_models)

    def is_session_open(self, session_id: str) -> bool:
        """Return True if `session_id` is currently warm-open on this ACP client."""
        return bool(session_id) and session_id in self._open_sessions

    def has_active_prompt(self, session_id: str) -> bool:
        """Return True if `session_id` currently has an in-flight `session/prompt`."""
        handle = self._active_session_handles.get(session_id)
        return bool(handle is not None and not handle.future.done())

    def get_session_model_id(self, session_id: str) -> str | None:
        """Return the tracked `currentModelId` for an open session, if known."""
        state = self._session_states.get(session_id)
        if state is None or not state.model_known:
            return None
        return state.current_model_id

    def build_command(self) -> list[str]:
        """Build the `<binary> acp ...` command argv list."""
        if self._command_override is not None:
            return list(self._command_override)

        agy_cfg = self.settings.agy
        cmd: list[str] = [self.binary, "acp"]

        if agy_cfg.sandbox:
            cmd.append("--sandbox")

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

        return cmd

    async def start(self) -> None:
        """Spawn the ACP subprocess and complete the JSON-RPC `initialize` handshake (idempotent)."""
        async with self._start_lock:
            if self.is_alive:
                return

            # Clean up any prior dead process remnants before spawning a fresh one.
            if self._proc is not None or self._reader_task is not None or self._stderr_task is not None:
                await self._cleanup_process(fail_reason="ACP client restarting")

            self._closing = False
            self._started = False
            self._stderr_text = ""

            cmd = self.build_command()
            sanitized_env = build_sanitized_env(os.environ, self.settings.agy.strip_env_prefixes)
            try:
                proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    env=sanitized_env,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    limit=STREAM_READER_LIMIT,
                )
            except OSError as exc:
                raise AgyExecutionError(
                    f"Failed to start agy ACP binary '{self.binary}': {exc}"
                ) from exc

            assert proc.stdin is not None
            assert proc.stdout is not None
            assert proc.stderr is not None

            self._proc = proc
            self._stderr_task = asyncio.create_task(
                _drain_stream(proc.stderr, MAX_CAPTURED_STDERR_BYTES),
                name=f"acp-stderr-{self.binary}",
            )
            self._reader_task = asyncio.create_task(
                self._read_stdout_loop(proc),
                name=f"acp-stdout-{self.binary}",
            )

            try:
                await self._send_rpc(
                    "initialize",
                    {"protocolVersion": _ACP_PROTOCOL_VERSION, "clientCapabilities": {}},
                    timeout=self._init_timeout_seconds,
                    allow_unstarted=True,
                )
            except Exception as exc:
                await self._cleanup_process(fail_reason=f"ACP initialize failed: {exc}")
                if isinstance(exc, AgyExecutionError):
                    raise
                raise AgyExecutionError(f"ACP initialize failed: {exc}") from exc

            self._started = True

    async def _apply_session_model(
        self,
        session_id: str,
        state: _OpenAcpSessionState,
        requested_model: str | None,
        *,
        strict_model: bool,
    ) -> None:
        """Ensure `session_id` runs on the exact intended model with zero silent downgrade or leak."""
        clean_model = (requested_model or "").strip() or None
        if clean_model is not None:
            resolved_model_id = _resolve_acp_model_id(clean_model, self._available_models)
            if resolved_model_id is None:
                msg = (
                    f"Requested model '{clean_model}' did not match any model in ACP "
                    f"availableModels for session {session_id}."
                )
                if strict_model:
                    raise AgyExecutionError(msg)
                logger.warning("%s (continuing)", msg)
                state.model_known = False
                return

            if (
                state.model_known
                and state.current_model_id is not None
                and state.current_model_id.lower() == resolved_model_id.lower()
            ):
                return

            try:
                await self._send_rpc(
                    "session/set_model",
                    {"sessionId": session_id, "modelId": resolved_model_id},
                    timeout=self._rpc_timeout_seconds,
                )
            except AgyExecutionError as exc:
                if not self.is_alive or strict_model:
                    raise
                logger.warning(
                    "ACP session/set_model(%s) failed for %s (continuing): %s",
                    resolved_model_id,
                    session_id,
                    exc,
                )
                state.model_known = False
                return

            state.current_model_id = resolved_model_id
            state.model_known = True
            default_mid = self._session_default_models.get(session_id)
            if default_mid is not None and resolved_model_id.lower() == default_mid.lower():
                self._session_mutated_models.pop(session_id, None)
            else:
                self._session_mutated_models[session_id] = resolved_model_id
            return

        # Caller requested un-overridden default (`model=None`): guard against sticky prior `set_model`.
        if session_id not in self._session_mutated_models:
            return
        default_mid = self._session_default_models.get(session_id)
        if not default_mid:
            msg = (
                f"ACP session {session_id} had a prior model override "
                f"('{self._session_mutated_models[session_id]}') and server default model "
                "is unknown; refusing silent model stickiness."
            )
            if strict_model:
                raise AgyExecutionError(msg)
            logger.warning("%s (continuing)", msg)
            state.model_known = False
            return

        if (
            state.model_known
            and state.current_model_id is not None
            and state.current_model_id.lower() == default_mid.lower()
        ):
            self._session_mutated_models.pop(session_id, None)
            return

        try:
            await self._send_rpc(
                "session/set_model",
                {"sessionId": session_id, "modelId": default_mid},
                timeout=self._rpc_timeout_seconds,
            )
        except AgyExecutionError as exc:
            if not self.is_alive or strict_model:
                raise
            logger.warning(
                "ACP session/set_model restore (%s) failed for %s (continuing): %s",
                default_mid,
                session_id,
                exc,
            )
            state.model_known = False
            return

        state.current_model_id = default_mid
        state.model_known = True
        self._session_mutated_models.pop(session_id, None)

    async def _evict_idle_sessions_if_needed(self, *, exclude: str = "") -> None:
        """Bound warm open sessions with LRU eviction, never evicting active or pinned sessions."""
        while len(self._session_states) > self._max_open_sessions:
            victim_id: str | None = None
            for cand_id in list(self._session_states.keys()):
                if (
                    cand_id == exclude
                    or cand_id in self._pinned_sessions
                    or self.has_active_prompt(cand_id)
                ):
                    continue
                victim_id = cand_id
                break
            if victim_id is None:
                break
            await self.close_session(victim_id)

    async def open_session(
        self,
        *,
        cwd: Path | str,
        conversation_id: str | None = None,
        mode: str | None = None,
        model: str | None = None,
        reuse_open: bool = True,
        strict_model: bool = False,
        pin: bool = False,
    ) -> str:
        """Open, reuse warm, or resume an ACP session, enforcing exact `cwd`, `mode`, and `model`."""
        await self.start()

        cwd_path = Path(cwd).expanduser().resolve()
        cwd_str = str(cwd_path)
        clean_cid = (conversation_id or "").strip()
        clean_mode = (mode or "").strip() or None
        clean_model = (model or "").strip() or None

        # Fast path: reuse an already-open warm session on this ACP server (0ms skip of session/resume).
        if reuse_open and clean_cid and clean_cid in self._session_states:
            state = self._session_states[clean_cid]
            needs_reopen = state.cwd != cwd_str or (
                state.requested_mode is not None and clean_mode is None
            )
            if not needs_reopen:
                if clean_mode is not None and state.requested_mode != clean_mode:
                    try:
                        await self._send_rpc(
                            "session/set_mode",
                            {"sessionId": clean_cid, "modeId": clean_mode},
                            timeout=self._rpc_timeout_seconds,
                        )
                        state.requested_mode = clean_mode
                    except AgyExecutionError as exc:
                        if not self.is_alive:
                            raise
                        logger.warning(
                            "ACP session/set_mode(%s) failed for %s (continuing): %s",
                            clean_mode,
                            clean_cid,
                            exc,
                        )
                        state.requested_mode = clean_mode
                await self._apply_session_model(
                    clean_cid,
                    state,
                    clean_model,
                    strict_model=strict_model,
                )
                state.last_used_at = time.monotonic()
                self._session_states.move_to_end(clean_cid)
                if pin:
                    self._pinned_sessions.add(clean_cid)
                return clean_cid

            # `cwd` changed (e.g. `/ws`) or mode reset to server default: close and reopen cleanly.
            if not self.has_active_prompt(clean_cid):
                await self.close_session(clean_cid)

        resolved_session_id: str | None = None
        open_res: dict[str, Any] = {}

        if clean_cid:
            try:
                open_res = await self._send_rpc(
                    "session/resume",
                    {"sessionId": clean_cid, "cwd": cwd_str, "mcpServers": []},
                    timeout=self._rpc_timeout_seconds,
                )
                resolved_session_id = (
                    str(open_res.get("sessionId") or clean_cid).strip() or clean_cid
                )
            except AgyExecutionError as exc:
                if not self.is_alive:
                    raise
                logger.warning(
                    "ACP session/resume failed for %s (%s); falling back to session/new",
                    clean_cid,
                    exc,
                )

        if not resolved_session_id:
            open_res = await self._send_rpc(
                "session/new",
                {"cwd": cwd_str, "mcpServers": []},
                timeout=self._rpc_timeout_seconds,
            )
            resolved_session_id = str(open_res.get("sessionId") or "").strip()
            if not resolved_session_id:
                raise AgyExecutionError("ACP session/new response missing 'sessionId'.")

        current_model_id, avail_models = _extract_acp_models_info(open_res)
        if avail_models:
            self._available_models = avail_models
        if (
            current_model_id is not None
            and resolved_session_id not in self._session_mutated_models
            and resolved_session_id not in self._session_default_models
        ):
            self._session_default_models[resolved_session_id] = current_model_id

        state = _OpenAcpSessionState(
            session_id=resolved_session_id,
            cwd=cwd_str,
            requested_mode=clean_mode,
            current_model_id=current_model_id,
            model_known=True,
        )
        self._session_states[resolved_session_id] = state
        self._session_states.move_to_end(resolved_session_id)
        self._open_sessions.add(resolved_session_id)
        if pin:
            self._pinned_sessions.add(resolved_session_id)

        if clean_mode:
            try:
                await self._send_rpc(
                    "session/set_mode",
                    {"sessionId": resolved_session_id, "modeId": clean_mode},
                    timeout=self._rpc_timeout_seconds,
                )
            except AgyExecutionError as exc:
                if not self.is_alive:
                    raise
                logger.warning(
                    "ACP session/set_mode(%s) failed for %s (continuing): %s",
                    clean_mode,
                    resolved_session_id,
                    exc,
                )

        try:
            await self._apply_session_model(
                resolved_session_id,
                state,
                clean_model,
                strict_model=strict_model,
            )
        except AgyExecutionError:
            if strict_model and self.is_alive:
                await self.close_session(resolved_session_id)
            raise

        await self._evict_idle_sessions_if_needed(exclude=resolved_session_id)
        return resolved_session_id

    async def run_turn(
        self,
        *,
        prompt: str,
        workspace_path: Path | str,
        conversation_id: str | None = None,
        mode: str | None = None,
        model: str | None = None,
        on_event: StreamEventCallback | None = None,
        cancel_event: asyncio.Event | None = None,
        timeout_seconds: int | None = None,
        strict_model: bool = True,
    ) -> AgyTurnResult:
        """Execute a single turn on a warm persistent ACP session with cancel & timeout support."""
        ws_path = Path(workspace_path).expanduser().resolve()
        if not ws_path.is_dir():
            raise AgyExecutionError(f"Workspace directory does not exist: {ws_path}")

        if cancel_event is not None and cancel_event.is_set():
            raise AgyCancelledError("Agy ACP turn was cancelled before execution started.")

        effective_timeout = (
            timeout_seconds
            if timeout_seconds is not None and timeout_seconds >= 0
            else self.settings.agy.timeout_seconds
        )
        wall_timeout: float | None = (
            float(effective_timeout) + self._wall_timeout_grace_seconds
            if effective_timeout > 0
            else None
        )
        started_at = time.monotonic()

        opened_cid = await self.open_session(
            cwd=ws_path,
            conversation_id=conversation_id,
            mode=mode,
            model=model,
            reuse_open=True,
            strict_model=strict_model,
        )
        if self.has_active_prompt(opened_cid):
            raise AgyExecutionError(
                f"ACP session '{opened_cid}' already has an active in-flight prompt."
            )

        handle = await self.send_prompt(opened_cid, prompt, on_event=on_event)

        if on_event is not None:
            init_ev = AgyStreamEvent(
                event_type="init",
                conversation_id=opened_cid,
                raw={"event": "init", "conversation_id": opened_cid, "transport": "acp"},
            )
            try:
                maybe_awaitable = on_event(init_ev)
                if inspect.isawaitable(maybe_awaitable):
                    await maybe_awaitable
            except asyncio.CancelledError:
                await self.cancel_session(opened_cid)
                raise
            except Exception as exc:
                logger.warning("ACP init stream callback failed for %s: %s", opened_cid, exc)

        cancel_task: asyncio.Task[bool] | None = (
            asyncio.create_task(cancel_event.wait()) if cancel_event is not None else None
        )
        wait_targets: set[asyncio.Future[Any]] = {handle.future}
        if cancel_task is not None:
            wait_targets.add(cancel_task)

        try:
            done, _pending = await asyncio.wait(
                wait_targets,
                timeout=wall_timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )

            if not done:
                await self._abort_prompt_and_settle(opened_cid, handle)
                timeout_label = f"{wall_timeout:.0f}s" if wall_timeout is not None else "configured"
                raise AgyTimeoutError(
                    f"Agy ACP turn exceeded wall-clock timeout of {timeout_label}."
                )

            if cancel_task is not None and cancel_task in done and handle.future not in done:
                await self._abort_prompt_and_settle(opened_cid, handle)
                raise AgyCancelledError("Agy ACP turn was cancelled.")

            res = handle.future.result()
        except asyncio.CancelledError:
            with contextlib.suppress(Exception):
                await self._abort_prompt_and_settle(opened_cid, handle)
            raise
        finally:
            if cancel_task is not None and not cancel_task.done():
                cancel_task.cancel()
                await asyncio.gather(cancel_task, return_exceptions=True)

        stop_reason = str(res.get("stopReason") or "").strip().lower()
        if stop_reason in ("cancelled", "canceled"):
            raise AgyCancelledError("Agy ACP turn reported cancelled status.")

        state = self._session_states.get(opened_cid)
        if state is not None:
            state.last_used_at = time.monotonic()
            self._session_states.move_to_end(opened_cid)

        return AgyTurnResult(
            conversation_id=opened_cid,
            status="SUCCESS",
            response=handle.response_text,
            duration_seconds=time.monotonic() - started_at,
            num_turns=1,
            usage=dict(handle.usage),
            stderr="",
            returncode=0,
        )

    async def _abort_prompt_and_settle(
        self,
        session_id: str,
        handle: AcpPromptHandle,
    ) -> None:
        """Send `session/cancel` and wait briefly for settlement; close session if unresponsive."""
        await self.cancel_session(session_id)
        if handle.future.done():
            with contextlib.suppress(Exception):
                handle.future.exception()
            return
        try:
            await asyncio.wait_for(asyncio.shield(handle.future), timeout=self._cancel_wait_seconds)
        except (TimeoutError, AgyExecutionError, asyncio.CancelledError, Exception):
            if not handle.future.done():
                await self.close_session(session_id)

    async def fork_session(
        self,
        *,
        conversation_id: str,
        cwd: Path | str,
        close_after: bool = True,
    ) -> str:
        """Clone an existing `agy` conversation via native ACP `session/fork` and return the new `sessionId`."""
        clean_cid = (conversation_id or "").strip()
        if not clean_cid:
            raise AgyExecutionError("ACP session/fork requires a non-empty conversation_id.")

        await self.start()

        cwd_path = Path(cwd).expanduser().resolve()
        res = await self._send_rpc(
            "session/fork",
            {"sessionId": clean_cid, "cwd": str(cwd_path), "mcpServers": []},
            timeout=self._fork_timeout_seconds,
        )
        forked_id = str(res.get("sessionId") or "").strip()
        if not forked_id:
            raise AgyExecutionError("ACP session/fork response missing 'sessionId'.")
        if forked_id == clean_cid:
            raise AgyExecutionError(
                f"ACP session/fork returned the same sessionId ({forked_id}) as source."
            )

        self._open_sessions.add(forked_id)
        self._session_states[forked_id] = _OpenAcpSessionState(
            session_id=forked_id,
            cwd=str(cwd_path),
        )
        if close_after:
            await self.close_session(forked_id)
        return forked_id

    async def send_prompt(
        self,
        session_id: str,
        prompt: str,
        *,
        on_event: StreamEventCallback | None = None,
    ) -> AcpPromptHandle:
        """Send a non-blocking `session/prompt` request and route session updates to the returned handle."""
        if not self.is_alive:
            raise AgyExecutionError(f"ACP client for '{self.binary}' is not running.")

        loop = asyncio.get_running_loop()
        req_id = self._alloc_request_id()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        handle = AcpPromptHandle(
            request_id=req_id,
            session_id=session_id,
            future=fut,
            on_event=on_event,
        )

        prev_handle = self._active_session_handles.get(session_id)
        prev_was_handed_off = prev_handle.handed_off if prev_handle is not None else False
        if prev_handle is not None and not prev_handle.future.done():
            prev_handle.handed_off = True

        self._pending_requests[req_id] = ("session/prompt", fut)
        self._prompt_handles_by_req_id[req_id] = handle
        self._active_session_handles[session_id] = handle

        payload = {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": "session/prompt",
            "params": {
                "sessionId": session_id,
                "prompt": [{"type": "text", "text": prompt}],
            },
        }
        try:
            await self._write_json(payload)
        except Exception as exc:
            self._pending_requests.pop(req_id, None)
            self._prompt_handles_by_req_id.pop(req_id, None)
            if self._active_session_handles.get(session_id) is handle:
                if prev_handle is not None:
                    prev_handle.handed_off = prev_was_handed_off
                    self._active_session_handles[session_id] = prev_handle
                else:
                    self._active_session_handles.pop(session_id, None)
            if not fut.done():
                fut.cancel()
            raise AgyExecutionError(f"Failed to send ACP session/prompt: {exc}") from exc

        return handle

    async def cancel_session(self, session_id: str) -> None:
        """Send an ACP `session/cancel` JSON-RPC notification (stops active coordinator/Swarm tree)."""
        if not self.is_alive:
            return
        payload = {
            "jsonrpc": "2.0",
            "method": "session/cancel",
            "params": {"sessionId": session_id},
        }
        try:
            await self._write_json(payload)
        except Exception as exc:
            logger.warning("Failed to send ACP session/cancel for %s: %s", session_id, exc)

    async def close_session(self, session_id: str) -> None:
        """Close an ACP session best-effort and clean up local session tracking state."""
        self._open_sessions.discard(session_id)
        self._session_states.pop(session_id, None)
        self._pinned_sessions.discard(session_id)
        self._active_session_handles.pop(session_id, None)
        self._tool_call_state.pop(session_id, None)
        self._tool_call_counter.pop(session_id, None)

        stale_req_ids = [
            req_id
            for req_id, h in list(self._prompt_handles_by_req_id.items())
            if h.session_id == session_id
        ]
        for req_id in stale_req_ids:
            self._prompt_handles_by_req_id.pop(req_id, None)
            pending = self._pending_requests.pop(req_id, None)
            if pending is not None and not pending[1].done():
                pending[1].set_exception(
                    AgyExecutionError(f"ACP session '{session_id}' was closed.")
                )

        if not self.is_alive:
            return
        try:
            await self._send_rpc(
                "session/close",
                {"sessionId": session_id},
                timeout=self._close_session_timeout_seconds,
            )
        except Exception as exc:
            logger.debug("Best-effort ACP session/close failed for %s: %s", session_id, exc)

    async def stop(self) -> None:
        """Shut down the ACP subprocess cleanly (SIGTERM -> grace -> SIGKILL) and fail pending RPCs."""
        self._closing = True
        self._started = False
        await self._cleanup_process(fail_reason=f"ACP client for '{self.binary}' stopped")

    # ------------------------------------------------------------------
    # Internal JSON-RPC & Subprocess Plumbing
    # ------------------------------------------------------------------
    def _alloc_request_id(self) -> int:
        self._next_req_id += 1
        return self._next_req_id

    async def _write_json(self, payload: dict[str, Any]) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None or proc.returncode is not None:
            raise AgyExecutionError(f"ACP subprocess for '{self.binary}' is not running.")
        encoded = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
        async with self._write_lock:
            if proc.stdin is None or proc.returncode is not None or proc.stdin.is_closing():
                raise AgyExecutionError(f"ACP stdin for '{self.binary}' is closed.")
            proc.stdin.write(encoded)
            await proc.stdin.drain()

    async def _send_rpc(
        self,
        method: str,
        params: dict[str, Any],
        *,
        timeout: float,
        allow_unstarted: bool = False,
    ) -> dict[str, Any]:
        if not allow_unstarted and not self.is_alive:
            raise AgyExecutionError(f"ACP client for '{self.binary}' is not running.")

        loop = asyncio.get_running_loop()
        req_id = self._alloc_request_id()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        self._pending_requests[req_id] = (method, fut)

        payload = {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": method,
            "params": params,
        }
        try:
            await self._write_json(payload)
        except Exception as exc:
            self._pending_requests.pop(req_id, None)
            if not fut.done():
                fut.cancel()
            raise AgyExecutionError(f"Failed to send ACP {method}: {exc}") from exc

        try:
            return await asyncio.wait_for(fut, timeout=timeout)
        except TimeoutError as exc:
            self._pending_requests.pop(req_id, None)
            raise AgyExecutionError(
                f"ACP {method} timed out after {timeout:.1f}s."
            ) from exc

    async def _read_stdout_loop(self, proc: asyncio.subprocess.Process) -> None:
        assert proc.stdout is not None
        try:
            async for line in _iter_lines(proc.stdout):
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    obj = json.loads(stripped)
                except json.JSONDecodeError:
                    logger.debug("Ignoring non-JSON ACP stdout line: %s", stripped[:200])
                    continue
                if not isinstance(obj, dict):
                    continue
                await self._handle_incoming_message(obj)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("ACP stdout reader error for '%s': %s", self.binary, exc)
        finally:
            self._started = False
            if not self._closing:
                returncode = proc.returncode
                if returncode is None:
                    with contextlib.suppress(TimeoutError, ProcessLookupError):
                        returncode = await asyncio.wait_for(proc.wait(), timeout=0.5)
                stderr_snippet = await self._collect_stderr_snippet(wait_timeout=0.5)
                msg = f"ACP subprocess for '{self.binary}' exited unexpectedly (code={returncode})"
                if stderr_snippet:
                    msg += f": {stderr_snippet[:500]}"
                self._fail_all_pending(msg)
                self._active_session_handles.clear()
                self._prompt_handles_by_req_id.clear()
                self._open_sessions.clear()
                self._session_states.clear()
                self._pinned_sessions.clear()
                self._available_models.clear()
                self._session_default_models.clear()
                self._session_mutated_models.clear()
                self._tool_call_state.clear()
                self._tool_call_counter.clear()

    async def _handle_incoming_message(self, obj: dict[str, Any]) -> None:
        has_id = "id" in obj and obj["id"] is not None
        method = obj.get("method")

        # 1. Server-to-client JSON-RPC request: reply cleanly so ACP server never stalls.
        if has_id and isinstance(method, str) and method:
            logger.warning("Unsupported ACP server request '%s' (id=%s)", method, obj["id"])
            with contextlib.suppress(Exception):
                await self._write_json(
                    {
                        "jsonrpc": "2.0",
                        "id": obj["id"],
                        "error": {
                            "code": -32601,
                            "message": f"Client method '{method}' is not supported.",
                        },
                    }
                )
            return

        # 2. JSON-RPC response to one of our pending requests.
        if has_id:
            req_id = obj["id"]
            pending_entry = self._pending_requests.pop(req_id, None)
            prompt_handle = self._prompt_handles_by_req_id.pop(req_id, None)
            if prompt_handle is not None:
                if self._active_session_handles.get(prompt_handle.session_id) is prompt_handle:
                    self._active_session_handles.pop(prompt_handle.session_id, None)
                    self._tool_call_state.pop(prompt_handle.session_id, None)
                    self._tool_call_counter.pop(prompt_handle.session_id, None)
                raw_res = obj.get("result")
                if isinstance(raw_res, dict) and isinstance(raw_res.get("usage"), dict):
                    prompt_handle.usage.update(raw_res["usage"])

            if pending_entry is None:
                return
            req_method, fut = pending_entry
            if fut.done():
                return
            if "error" in obj and obj["error"] is not None:
                fut.set_exception(
                    AgyExecutionError(_format_rpc_error(obj["error"], method=req_method))
                )
            else:
                result_val = obj.get("result")
                fut.set_result(
                    result_val if isinstance(result_val, dict) else {"value": result_val}
                )
            return

        # 3. JSON-RPC notification (`session/update`).
        if method == "session/update":
            params = obj.get("params")
            if isinstance(params, dict):
                await self._handle_session_update(params)

    async def _handle_session_update(self, params: dict[str, Any]) -> None:
        session_id = str(params.get("sessionId") or "").strip()
        update = params.get("update")
        if not session_id or not isinstance(update, dict):
            return

        handle = self._active_session_handles.get(session_id)
        event = self._translate_session_update(session_id, update)
        if event is None:
            return

        if handle is None:
            return

        if event.event_type == "text_delta" and event.text:
            handle.chunks.append(event.text)
        elif event.step_type == "usage_update":
            meta = update.get("_meta")
            if isinstance(meta, dict):
                ag_meta = meta.get("antigravity")
                if isinstance(ag_meta, dict) and isinstance(ag_meta.get("turnUsage"), dict):
                    handle.usage.update(ag_meta["turnUsage"])
            if isinstance(update.get("used"), int):
                handle.usage["used"] = update["used"]
            if isinstance(update.get("size"), int):
                handle.usage["size"] = update["size"]

        if handle.on_event is not None:
            try:
                maybe_awaitable = handle.on_event(event)
                if inspect.isawaitable(maybe_awaitable):
                    await maybe_awaitable
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "ACP stream event callback failed for %s (%s): %s",
                    event.event_type,
                    session_id,
                    exc,
                )

    def _translate_session_update(
        self,
        session_id: str,
        update: dict[str, Any],
    ) -> AgyStreamEvent | None:
        update_type = str(update.get("sessionUpdate") or "").strip()

        if update_type == "agent_message_chunk":
            text = _extract_content_text(update.get("content"))
            if not text:
                return None
            return AgyStreamEvent(
                event_type="text_delta",
                conversation_id=session_id,
                text=text,
                step_type="agent_response",
                state="ACTIVE",
                raw=update,
            )

        if update_type == "agent_thought_chunk":
            return AgyStreamEvent(
                event_type="status",
                conversation_id=session_id,
                text="思考中...",
                step_type="thinking",
                state="ACTIVE",
                raw=update,
            )

        if update_type in ("tool_call", "tool_call_update"):
            tool_call_id = str(update.get("toolCallId") or "").strip()
            title = str(update.get("title") or "").strip()
            kind = str(update.get("kind") or "").strip()
            raw_status = str(update.get("status") or "").strip()
            raw_input_dict = _parse_raw_input_dict(update.get("rawInput"))

            session_tools = self._tool_call_state.setdefault(session_id, {})
            cached = session_tools.get(tool_call_id) if tool_call_id else None

            if cached is not None:
                step_idx, prev_name, prev_detail = cached
                tool_name = (
                    _infer_acp_tool_name(title, raw_input_dict, kind)
                    if title or raw_input_dict
                    else prev_name
                )
            else:
                next_idx = self._tool_call_counter.get(session_id, 0) + 1
                self._tool_call_counter[session_id] = next_idx
                step_idx = next_idx
                prev_detail = ""
                tool_name = _infer_acp_tool_name(title, raw_input_dict, kind)

            param_detail = _format_tool_parameters(tool_name, raw_input_dict) if raw_input_dict else ""
            if not param_detail and title and title != tool_name and not title.startswith("Run "):
                fallback_title = title[5:].strip() if title.startswith("File ") else title
                param_detail = _truncate_text(fallback_title, 80)
            detail = param_detail or prev_detail

            if tool_call_id:
                session_tools[tool_call_id] = (step_idx, tool_name, detail)

            event_type, state = _map_acp_tool_status(raw_status)
            summary_text = (
                _truncate_text(f"{tool_name}: {detail}")
                if detail and detail != tool_name
                else _truncate_text(tool_name)
            )

            tool_info: dict[str, Any] = {
                "name": tool_name,
                "parameters": raw_input_dict,
            }
            tool_output = _extract_acp_tool_output(update)
            if tool_output:
                tool_info["output"] = tool_output
            if state == "ERROR":
                err_val = update.get("error") or update.get("rawOutput")
                tool_info["error"] = str(err_val) if err_val else "failed"

            return AgyStreamEvent(
                event_type=event_type,
                conversation_id=session_id,
                text=summary_text,
                step_type="tool",
                state=state,
                raw={
                    "step_update": {
                        "step_index": step_idx,
                        "tool_name": tool_name,
                        "tool_info": tool_info,
                    },
                    "acp_update": update,
                },
            )

        if update_type == "usage_update":
            return AgyStreamEvent(
                event_type="status",
                conversation_id=session_id,
                text="",
                step_type="usage_update",
                state="DONE",
                raw=update,
            )

        return None

    def _fail_all_pending(self, reason: str) -> None:
        pending = list(self._pending_requests.values())
        self._pending_requests.clear()
        for _method, fut in pending:
            if not fut.done():
                fut.set_exception(AgyExecutionError(reason))

    async def _collect_stderr_snippet(self, *, wait_timeout: float) -> str:
        task = self._stderr_task
        if task is None:
            return self._stderr_text.strip()
        if not task.done():
            with contextlib.suppress(TimeoutError, asyncio.CancelledError, Exception):
                self._stderr_text = await asyncio.wait_for(asyncio.shield(task), timeout=wait_timeout)
        elif not task.cancelled():
            with contextlib.suppress(Exception):
                self._stderr_text = task.result()
        return self._stderr_text.strip()

    async def _cleanup_process(self, *, fail_reason: str) -> None:
        proc = self._proc
        self._proc = None
        reader_task = self._reader_task
        self._reader_task = None
        stderr_task = self._stderr_task
        self._stderr_task = None

        if proc is not None:
            if proc.stdin is not None and not proc.stdin.is_closing():
                with contextlib.suppress(Exception):
                    proc.stdin.close()
            await _terminate_process(proc, grace_seconds=self._terminate_grace_seconds)

        for task in (reader_task, stderr_task):
            if task is not None and not task.done():
                task.cancel()
        tasks_to_gather = [t for t in (reader_task, stderr_task) if t is not None]
        if tasks_to_gather:
            await asyncio.gather(*tasks_to_gather, return_exceptions=True)

        self._fail_all_pending(fail_reason)
        self._active_session_handles.clear()
        self._prompt_handles_by_req_id.clear()
        self._open_sessions.clear()
        self._session_states.clear()
        self._pinned_sessions.clear()
        self._available_models.clear()
        self._session_default_models.clear()
        self._session_mutated_models.clear()
        self._tool_call_state.clear()
        self._tool_call_counter.clear()


class AgyAcpPool:
    """Per-account-binary pool of lazily started `AgyAcpClient` instances."""

    def __init__(
        self,
        settings: Settings,
        *,
        client_factory: Callable[[Settings, str], AgyAcpClient] | None = None,
    ) -> None:
        self.settings = settings
        self._client_factory = client_factory
        self._clients: dict[str, AgyAcpClient] = {}
        self._key_locks: dict[str, asyncio.Lock] = {}

    def _resolve_binary(self, binary: str | None) -> str:
        return (binary or self.settings.agy.binary).strip() or self.settings.agy.binary

    def _lock_for(self, key: str) -> asyncio.Lock:
        lock = self._key_locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._key_locks[key] = lock
        return lock

    async def get_client(self, binary: str | None = None) -> AgyAcpClient:
        """Return a live `AgyAcpClient` for `binary`, lazily starting or respawning if dead."""
        key = self._resolve_binary(binary)
        async with self._lock_for(key):
            existing = self._clients.get(key)
            if existing is not None and existing.is_alive:
                return existing
            if existing is not None:
                self._clients.pop(key, None)
                with contextlib.suppress(Exception):
                    await existing.stop()

            client = (
                self._client_factory(self.settings, key)
                if self._client_factory is not None
                else AgyAcpClient(self.settings, binary=key)
            )
            await client.start()
            self._clients[key] = client
            return client

    async def fork_conversation(
        self,
        *,
        conversation_id: str,
        cwd: Path | str,
        binary: str | None = None,
    ) -> str:
        """Fork `conversation_id` on the account binary's ACP server and release cleanly if idle."""
        key = self._resolve_binary(binary)
        client = await self.get_client(key)
        forked_id: str | None = None
        try:
            forked_id = await client.fork_session(
                conversation_id=conversation_id,
                cwd=cwd,
                close_after=False,
            )
            return forked_id
        finally:
            if forked_id:
                await self.release_session(key, forked_id)
            else:
                async with self._lock_for(key):
                    current = self._clients.get(key)
                    if current is client and (
                        current.active_session_count == 0 or not current.is_alive
                    ):
                        self._clients.pop(key, None)
                        with contextlib.suppress(Exception):
                            await current.stop()

    def get_existing_client(self, binary: str | None = None) -> AgyAcpClient | None:
        """Return an already-running live `AgyAcpClient` for `binary` without spawning one."""
        key = self._resolve_binary(binary)
        existing = self._clients.get(key)
        if existing is not None and existing.is_alive:
            return existing
        return None

    async def close_session_keep_alive(self, binary: str | None, session_id: str) -> None:
        """Close `session_id` if warm-open & idle, keeping the persistent ACP server alive."""
        clean_sid = (session_id or "").strip()
        if not clean_sid:
            return
        key = self._resolve_binary(binary)
        client = self.get_existing_client(key)
        if client is None:
            return
        if not client.is_session_open(clean_sid) or client.has_active_prompt(clean_sid):
            return
        with contextlib.suppress(Exception):
            await client.close_session(clean_sid)

    async def release_session(self, binary: str | None, session_id: str) -> None:
        """Close `session_id` and stop/evict the ACP client if zero active sessions remain."""
        key = self._resolve_binary(binary)
        async with self._lock_for(key):
            client = self._clients.get(key)
            if client is None:
                return
            await client.close_session(session_id)
            if client.active_session_count == 0 or not client.is_alive:
                self._clients.pop(key, None)
                with contextlib.suppress(Exception):
                    await client.stop()

    async def stop_all(self) -> None:
        """Stop and remove every pooled ACP client cleanly."""
        clients = list(self._clients.values())
        self._clients.clear()
        if clients:
            await asyncio.gather(*(c.stop() for c in clients), return_exceptions=True)
