"""Persistent Antigravity CLI ACP (`agy acp`) stdio JSON-RPC 2.0 client and multi-account pool."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import logging
import os
import time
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
from feishu_agent.exceptions import AgyExecutionError
from feishu_agent.models import AgyEventType, AgyStreamEvent
from feishu_agent.protocols import StreamEventCallback

logger = logging.getLogger(__name__)

_ACP_PROTOCOL_VERSION = 1
_DEFAULT_INIT_TIMEOUT_SECONDS = 30.0
_DEFAULT_RPC_TIMEOUT_SECONDS = 30.0
_DEFAULT_FORK_TIMEOUT_SECONDS = 60.0
_DEFAULT_CLOSE_SESSION_TIMEOUT_SECONDS = 5.0
_DEFAULT_TERMINATE_GRACE_SECONDS = 3.0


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
        return text if isinstance(text, str) else ""
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str) and text:
                    parts.append(text)
            elif isinstance(item, str) and item:
                parts.append(item)
        return "".join(parts)
    return ""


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

    def __init__(
        self,
        settings: Settings,
        *,
        binary: str | None = None,
        command_override: Sequence[str] | None = None,
    ) -> None:
        self.settings = settings
        self.binary = (binary or settings.agy.binary).strip() or settings.agy.binary
        self._command_override = list(command_override) if command_override is not None else None

        self._proc: asyncio.subprocess.Process | None = None
        self._started: bool = False
        self._closing: bool = False
        self._start_lock = asyncio.Lock()
        self._write_lock = asyncio.Lock()

        self._next_req_id: int = 0
        self._pending_requests: dict[int, tuple[str, asyncio.Future[dict[str, Any]]]] = {}
        self._prompt_handles_by_req_id: dict[int, AcpPromptHandle] = {}
        self._active_session_handles: dict[str, AcpPromptHandle] = {}
        self._open_sessions: set[str] = set()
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

    async def open_session(
        self,
        *,
        cwd: Path | str,
        conversation_id: str | None = None,
        mode: str | None = None,
        model: str | None = None,
    ) -> str:
        """Open (or resume) an ACP session, optionally configuring mode and model."""
        await self.start()

        cwd_path = Path(cwd).expanduser().resolve()
        cwd_str = str(cwd_path)
        resolved_session_id: str | None = None

        clean_cid = (conversation_id or "").strip()
        if clean_cid:
            try:
                res = await self._send_rpc(
                    "session/resume",
                    {"sessionId": clean_cid, "cwd": cwd_str, "mcpServers": []},
                    timeout=self._rpc_timeout_seconds,
                )
                resolved_session_id = str(res.get("sessionId") or clean_cid).strip() or clean_cid
            except AgyExecutionError as exc:
                if not self.is_alive:
                    raise
                logger.warning(
                    "ACP session/resume failed for %s (%s); falling back to session/new",
                    clean_cid,
                    exc,
                )

        if not resolved_session_id:
            res = await self._send_rpc(
                "session/new",
                {"cwd": cwd_str, "mcpServers": []},
                timeout=self._rpc_timeout_seconds,
            )
            resolved_session_id = str(res.get("sessionId") or "").strip()
            if not resolved_session_id:
                raise AgyExecutionError("ACP session/new response missing 'sessionId'.")

        self._open_sessions.add(resolved_session_id)

        clean_mode = (mode or "").strip()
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

        clean_model = (model or "").strip()
        if clean_model:
            try:
                await self._send_rpc(
                    "session/set_model",
                    {"sessionId": resolved_session_id, "modelId": clean_model},
                    timeout=self._rpc_timeout_seconds,
                )
            except AgyExecutionError as exc:
                if not self.is_alive:
                    raise
                logger.warning(
                    "ACP session/set_model(%s) failed for %s (continuing): %s",
                    clean_model,
                    resolved_session_id,
                    exc,
                )

        return resolved_session_id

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
        self._active_session_handles.pop(session_id, None)
        self._tool_call_state.pop(session_id, None)
        self._tool_call_counter.pop(session_id, None)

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
