"""Unit & integration tests for persistent ACP regular turns and continuation prompt slimming."""

from __future__ import annotations

import asyncio
import json
import stat
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from feishu_agent.agy.acp_client import AgyAcpClient, AgyAcpPool
from feishu_agent.agy.prompt_builder import PromptBuilder
from feishu_agent.agy.runtime_info import AgyRuntimeInfoService
from feishu_agent.bridge.orchestrator import BridgeOrchestrator, TurnProgressTracker
from feishu_agent.config import (
    AgyConfig,
    FeishuConfig,
    GroupPolicyConfig,
    MemberConfig,
    Settings,
    WorkspaceEntry,
    WorkspacesConfig,
    load_settings,
)
from feishu_agent.exceptions import AgyCancelledError, AgyExecutionError, AgyTimeoutError
from feishu_agent.models import (
    AgyStreamEvent,
    AgyTurnResult,
    ChatSession,
    IncomingMessage,
)
from feishu_agent.storage.store import StateStore, iso_utc


def _write_fake_acp_v167(tmp_path: Path, name: str, *, log_file: Path) -> Path:
    """Create a realistic fake `agy acp` v1.6.7 stdio server reproducing real live quirks.

    Reproduces verified live `agy acp` v1.6.7 behaviors:
    - `session/new` and `session/resume` default to `currentModelId="gemini-4-neon-high"`
      (even when user's settings.json has `"Gemini 4 Neon (XHigh)"`), while advertising
      `availableModels` including `gemini-4-neon-xhigh`, `gemini-4-neon-high`, `gemini-helium-xhigh`.
    - `session/set_model` rejects display names like `"Gemini 4 Neon (XHigh)"` with -32602,
      and accepts canonical IDs (`gemini-4-neon-xhigh`, `gemini-4-neon-high`, `gemini-helium-xhigh`).
    - `session/set_model` IS STICKY across `session/close` + `session/resume` on the same server!
    - `session/close` + `session/resume` resets `mode` back to `"default"`.
    - Supports concurrent prompts on distinct sessions via background threads, `session/cancel`,
      background task `rawOutput`, pre-output crash, post-output crash, and silent desync simulation.
    """
    script = tmp_path / name
    body = f"""#!{sys.executable}
import json, os, sys, threading, time

LOG_PATH = {str(log_file)!r}
AVAILABLE_MODELS = [
    {{"modelId": "gemini-4-neon-xhigh", "name": "Gemini Neon (XHigh)"}},
    {{"modelId": "gemini-4-neon-high", "name": "Gemini Neon (High)"}},
    {{"modelId": "gemini-helium-xhigh", "name": "Gemini Helium (XHigh)"}},
]
VALID_MODEL_IDS = {{m["modelId"] for m in AVAILABLE_MODELS}}

write_lock = threading.Lock()
state_lock = threading.Lock()
session_counter = 0
session_models = {{}}  # Sticky across close + resume (matches live agy acp v1.6.7!)
session_modes = {{}}
session_cwds = {{}}
cancel_events = {{}}

def emit(obj):
    with write_lock:
        sys.stdout.write(json.dumps(obj) + "\\n")
        sys.stdout.flush()

def record_rpc(method, params):
    with write_lock:
        with open(LOG_PATH, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({{"method": method, "params": params}}, ensure_ascii=False) + "\\n")

def handle_prompt(req_id, sid, text):
    with state_lock:
        cur_model = session_models.get(sid, "gemini-4-neon-high")
        cur_mode = session_modes.get(sid, "default")
        cur_cwd = session_cwds.get(sid, "")
        ev = threading.Event()
        cancel_events[sid] = ev

    try:
        if "PRE_OUTPUT_CRASH" in text:
            sys.stderr.write("fatal pre-output transport error\\n")
            sys.stderr.flush()
            os._exit(99)

        if "POST_OUTPUT_CRASH" in text:
            emit({{
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {{
                    "sessionId": sid,
                    "update": {{
                        "sessionUpdate": "tool_call",
                        "toolCallId": "tc_side_effect",
                        "title": "Run write_file",
                        "status": "in_progress",
                        "rawInput": {{"Path": "/tmp/foo.txt"}},
                    }},
                }},
            }})
            emit({{
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {{
                    "sessionId": sid,
                    "update": {{
                        "sessionUpdate": "agent_message_chunk",
                        "content": {{"type": "text", "text": "Halfway done..."}},
                    }},
                }},
            }})
            time.sleep(0.05)
            os._exit(98)

        if "WAIT_CANCEL_PARTIAL" in text:
            emit({{
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {{
                    "sessionId": sid,
                    "update": {{
                        "sessionUpdate": "agent_message_chunk",
                        "content": {{"type": "text", "text": "Partial ACP output before steer"}},
                    }},
                }},
            }})
            ev.wait(timeout=10.0)
            stop_reason = "cancelled" if ev.is_set() else "end_turn"
            emit({{"jsonrpc": "2.0", "id": req_id, "result": {{"stopReason": stop_reason}}}})
            return

        if "SLOW_TIMEOUT" in text:
            ev.wait(timeout=10.0)
            stop_reason = "cancelled" if ev.is_set() else "end_turn"
            emit({{"jsonrpc": "2.0", "id": req_id, "result": {{"stopReason": stop_reason}}}})
            return

        if "CONCURRENT_WORK:" in text:
            marker = text.split("CONCURRENT_WORK:", 1)[1].split()[0].strip()
            emit({{
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {{
                    "sessionId": sid,
                    "update": {{
                        "sessionUpdate": "agent_message_chunk",
                        "content": {{"type": "text", "text": f"START:{{marker}}:"}},
                    }},
                }},
            }})
            time.sleep(0.15)
            emit({{
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {{
                    "sessionId": sid,
                    "update": {{
                        "sessionUpdate": "agent_message_chunk",
                        "content": {{"type": "text", "text": f"END:{{marker}}"}},
                    }},
                }},
            }})
            emit({{"jsonrpc": "2.0", "id": req_id, "result": {{"stopReason": "end_turn"}}}})
            return

        if "BG_TASK_LAUNCH" in text:
            emit({{
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {{
                    "sessionId": sid,
                    "update": {{
                        "sessionUpdate": "tool_call",
                        "toolCallId": "tc_bg_1",
                        "title": "Run run_command",
                        "status": "in_progress",
                        "rawInput": {{"CommandLine": "python train.py", "toolSummary": "Run training"}},
                    }},
                }},
            }})
            emit({{
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {{
                    "sessionId": sid,
                    "update": {{
                        "sessionUpdate": "tool_call_update",
                        "toolCallId": "tc_bg_1",
                        "status": "completed",
                        "rawOutput": "Tool is running as a background task with task id: conv/task-7",
                    }},
                }},
            }})
            time.sleep(0.25)
            emit({{
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {{
                    "sessionId": sid,
                    "update": {{
                        "sessionUpdate": "agent_message_chunk",
                        "content": {{"type": "text", "text": "Training finished cleanly."}},
                    }},
                }},
            }})
            emit({{"jsonrpc": "2.0", "id": req_id, "result": {{"stopReason": "end_turn"}}}})
            return

        if "DESYNC_EMPTY_STREAM" in text:
            # Emits zero agent_message_chunk updates; caller must recover from transcript!
            emit({{"jsonrpc": "2.0", "id": req_id, "result": {{"stopReason": "end_turn"}}}})
            return

        if "MULTISTEP_SYNC_DEDUP:" in text:
            # Reproduces multi-step ACP turn: interim text -> tool call (mid-turn transcript sync) -> final text
            transcript_path = text.split("MULTISTEP_SYNC_DEDUP:", 1)[1].split()[0].strip()
            emit({{
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {{
                    "sessionId": sid,
                    "update": {{
                        "sessionUpdate": "agent_message_chunk",
                        "content": {{"type": "text", "text": "Checking files..."}},
                    }},
                }},
            }})
            emit({{
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {{
                    "sessionId": sid,
                    "update": {{
                        "sessionUpdate": "tool_call",
                        "toolCallId": "tc_ms_1",
                        "title": "Run pytest",
                        "status": "in_progress",
                        "rawInput": {{"CommandLine": "pytest"}},
                    }},
                }},
            }})
            # Wait briefly so mid-turn artifact sync binds step 412 before final text streams
            time.sleep(0.15)
            emit({{
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {{
                    "sessionId": sid,
                    "update": {{
                        "sessionUpdate": "tool_call_update",
                        "toolCallId": "tc_ms_1",
                        "status": "completed",
                    }},
                }},
            }})
            # Write step 415 to transcript AND stream the same text over ACP (no step_index)
            with open(transcript_path, "a", encoding="utf-8") as tfh:
                tfh.write(json.dumps({{
                    "type": "PLANNER_RESPONSE",
                    "status": "DONE",
                    "step_index": 415,
                    "created_at": "2099-01-01T00:00:05+00:00",
                    "content": "All tests passed cleanly!",
                }}) + "\\n")
            emit({{
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {{
                    "sessionId": sid,
                    "update": {{
                        "sessionUpdate": "agent_message_chunk",
                        "content": {{"type": "text", "text": "All tests passed cleanly!"}},
                    }},
                }},
            }})
            emit({{"jsonrpc": "2.0", "id": req_id, "result": {{"stopReason": "end_turn"}}}})
            return

        reply = json.dumps({{
            "sid": sid,
            "model": cur_model,
            "mode": cur_mode,
            "cwd": cur_cwd,
            "prompt_len": len(text),
            "is_compact": text.startswith("Continuing Feishu session:"),
            "prompt_preview": text[:160],
        }}, ensure_ascii=False)
        emit({{
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {{
                "sessionId": sid,
                "update": {{
                    "sessionUpdate": "agent_message_chunk",
                    "content": {{"type": "text", "text": reply}},
                }},
            }},
        }})
        emit({{
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {{"stopReason": "end_turn", "usage": {{"inputTokens": 42, "outputTokens": 12}}}},
        }})
    finally:
        with state_lock:
            if cancel_events.get(sid) is ev:
                cancel_events.pop(sid, None)

for raw_line in sys.stdin:
    line = raw_line.strip()
    if not line:
        continue
    msg = json.loads(line)
    req_id = msg.get("id")
    method = msg.get("method")
    params = msg.get("params") or {{}}
    record_rpc(method, params)

    if method == "initialize":
        emit({{
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {{
                "protocolVersion": params.get("protocolVersion", 1),
                "agentInfo": {{"name": "Fake ACP v1.6.7", "version": "1.6.7"}},
            }},
        }})
    elif method == "session/new":
        with state_lock:
            session_counter += 1
            sid = f"acp-sess-{{session_counter}}"
            session_models.setdefault(sid, "gemini-4-neon-high")
            session_modes[sid] = "default"
            session_cwds[sid] = params.get("cwd", "")
            cur_m = session_models[sid]
        emit({{
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {{
                "sessionId": sid,
                "models": {{"currentModelId": cur_m, "availableModels": AVAILABLE_MODELS}},
            }},
        }})
    elif method == "session/resume":
        sid = params.get("sessionId", "")
        with state_lock:
            # Sticky model survives close + resume! Mode resets to default!
            session_models.setdefault(sid, "gemini-4-neon-high")
            session_modes[sid] = "default"
            session_cwds[sid] = params.get("cwd", "")
            cur_m = session_models[sid]
        emit({{
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {{
                "sessionId": sid,
                "models": {{"currentModelId": cur_m, "availableModels": AVAILABLE_MODELS}},
            }},
        }})
    elif method == "session/set_mode":
        sid = params.get("sessionId", "")
        mode_id = params.get("modeId", "")
        with state_lock:
            session_modes[sid] = mode_id
        emit({{"jsonrpc": "2.0", "id": req_id, "result": {{}}}})
    elif method == "session/set_model":
        sid = params.get("sessionId", "")
        mid = params.get("modelId", "")
        if mid not in VALID_MODEL_IDS:
            emit({{
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {{"code": -32602, "message": f"Unknown model ID: {{mid}}"}},
            }})
        else:
            with state_lock:
                session_models[sid] = mid
            emit({{"jsonrpc": "2.0", "id": req_id, "result": {{}}}})
    elif method == "session/close":
        emit({{"jsonrpc": "2.0", "id": req_id, "result": {{}}}})
    elif method == "session/cancel":
        sid = params.get("sessionId", "")
        with state_lock:
            ev = cancel_events.get(sid)
        if ev is not None:
            ev.set()
    elif method == "session/prompt":
        sid = params.get("sessionId", "")
        blocks = params.get("prompt") or []
        text = blocks[0].get("text", "") if blocks else ""
        t = threading.Thread(target=handle_prompt, args=(req_id, sid, text), daemon=True)
        t.start()
"""
    script.write_text(body, encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return script


def _read_rpc_log(log_file: Path) -> list[dict[str, Any]]:
    if not log_file.is_file():
        return []
    return [
        json.loads(line)
        for line in log_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


class _DummyDocsService:
    def list_configured_docs(self) -> list[dict[str, str]]:
        return [
            {
                "alias": "diary",
                "target": "https://example.feishu.cn/docx/doxcnDiary123",
                "description": "Personal diary",
            }
        ]

    def execute_approved_action(self, approval: Any) -> dict[str, Any]:
        return {"ok": True}


class _RecordingRunner:
    def __init__(self, *, response: str = "runner fallback reply") -> None:
        self.response = response
        self.calls: list[dict[str, Any]] = []
        self._counter = 0

    async def run_turn(
        self,
        *,
        prompt: str,
        workspace_path: Path,
        conversation_id: str | None = None,
        model: str | None = None,
        binary: str | None = None,
        on_event: Any = None,
        cancel_event: asyncio.Event | None = None,
        allow_slash_commands: bool = False,
        permissions: Any = None,
        file_access: Any = None,
    ) -> AgyTurnResult:
        self._counter += 1
        cid = conversation_id or f"runner-conv-{self._counter}"
        self.calls.append(
            {
                "prompt": prompt,
                "workspace_path": workspace_path,
                "conversation_id": conversation_id,
                "resolved_conversation_id": cid,
                "model": model,
                "binary": binary,
                "allow_slash_commands": allow_slash_commands,
                "permissions": permissions,
                "file_access": file_access,
            }
        )
        return AgyTurnResult(
            conversation_id=cid,
            status="SUCCESS",
            response=self.response,
            duration_seconds=0.25,
        )


def _make_p2p_msg(
    text: str,
    *,
    event_id: str,
    message_id: str,
    chat_id: str = "oc_p2p_admin",
    sender_open_id: str = "ou_owner_1",
) -> IncomingMessage:
    return IncomingMessage(
        event_id=event_id,
        message_id=message_id,
        chat_id=chat_id,
        chat_type="p2p",
        sender_open_id=sender_open_id,
        msg_type="text",
        text=text,
    )


def _make_group_msg(
    text: str,
    *,
    event_id: str,
    message_id: str,
    chat_id: str = "oc_grp_1",
    sender_open_id: str = "ou_owner_1",
    root_id: str | None = None,
    thread_id: str | None = None,
) -> IncomingMessage:
    return IncomingMessage(
        event_id=event_id,
        message_id=message_id,
        chat_id=chat_id,
        chat_type="group",
        sender_open_id=sender_open_id,
        msg_type="text",
        text=text,
        mentions=[{"key": "@_user_1", "name": "Bot", "open_id": ""}],
        root_id=root_id,
        thread_id=thread_id,
    )


def _build_acp_turn_settings(
    test_settings: Settings,
    tmp_path: Path,
    *,
    cli_default_model: str | None = "Gemini 4 Neon (XHigh)",
    groups: dict[str, GroupPolicyConfig] | None = None,
    members: dict[str, MemberConfig] | None = None,
    goal_model: str = "",
    full_prompt_refresh_turns: int = 25,
    compact_continuation_prompt: bool = True,
) -> tuple[Settings, Path, Path, Path]:
    ws1 = tmp_path / "ws_primary"
    ws2 = tmp_path / "ws_secondary"
    ws1.mkdir(parents=True, exist_ok=True)
    ws2.mkdir(parents=True, exist_ok=True)
    app_data = tmp_path / "app_data"
    app_data.mkdir(parents=True, exist_ok=True)
    if cli_default_model is not None:
        (app_data / "settings.json").write_text(
            json.dumps({"model": cli_default_model}),
            encoding="utf-8",
        )

    settings = test_settings.model_copy(
        update={
            "workspaces": WorkspacesConfig(
                default="demo",
                items={
                    "demo": WorkspaceEntry(path=str(ws1), description="Primary"),
                    "other": WorkspaceEntry(path=str(ws2), description="Secondary"),
                },
            ),
            "feishu": FeishuConfig(
                domain="feishu",
                allowed_open_ids=["ou_owner_1"],
                allow_group_at=True,
                require_group_mention=False,
                group_session_scope="chat",
                card_update_interval_seconds=0.2,
                completion_notify_mode="patch_only",
                members=members or {},
                groups=groups or {},
            ),
            "agy": AgyConfig(
                binary="agy",
                mode="accept-edits",
                sandbox=False,
                dangerously_skip_permissions=True,
                allow_all_local_files=True,
                use_acp_for_turns=True,
                compact_continuation_prompt=compact_continuation_prompt,
                full_prompt_refresh_turns=full_prompt_refresh_turns,
                goal_model=goal_model,
                effort="",
                timeout_seconds=0,
                mcp_server_name="feishu-docs",
            ),
            "conversations": test_settings.conversations.model_copy(
                update={"app_data_dirs": [str(app_data)]}
            ),
        }
    )
    return settings, ws1, ws2, app_data


def _extract_card_markdown(card: dict[str, Any]) -> str:
    body = card.get("body") or {}
    parts: list[str] = []
    for el in body.get("elements") or []:
        if isinstance(el, dict) and el.get("tag") == "markdown":
            parts.append(str(el.get("content") or ""))
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# 1. Config Defaults & Validation
# ---------------------------------------------------------------------------


class TestAcpTurnsConfig:
    def test_agy_config_defaults_and_bounds(self) -> None:
        cfg = AgyConfig()
        assert cfg.use_acp_for_turns is True
        assert cfg.compact_continuation_prompt is True
        assert cfg.full_prompt_refresh_turns == 25

        with pytest.raises(ValidationError):
            AgyConfig(full_prompt_refresh_turns=0)
        with pytest.raises(ValidationError):
            AgyConfig(full_prompt_refresh_turns=501)

    def test_repo_config_example_loads_new_flags(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        example_path = repo_root / "config.example.yaml"
        loaded = load_settings(example_path)
        assert loaded.agy.use_acp_for_turns is True
        assert loaded.agy.compact_continuation_prompt is True
        assert loaded.agy.full_prompt_refresh_turns == 25


# ---------------------------------------------------------------------------
# 2. AgyAcpClient Regular-Turn Protocol, Model Stickiness, LRU, Concurrency
# ---------------------------------------------------------------------------


class TestAgyAcpClientRegularTurns:
    async def test_warm_reuse_skips_redundant_resume_and_fixes_silent_downgrade(
        self,
        tmp_path: Path,
        test_settings: Settings,
    ) -> None:
        ws1 = tmp_path / "ws1"
        ws2 = tmp_path / "ws2"
        ws1.mkdir()
        ws2.mkdir()
        rpc_log = tmp_path / "rpc.jsonl"
        fake_bin = _write_fake_acp_v167(tmp_path, "fake_acp_v167.py", log_file=rpc_log)
        client = AgyAcpClient(test_settings, command_override=[str(fake_bin)])
        try:
            # Turn 1 (cold): server defaults to gemini-4-neon-high, but client resolves
            # "Gemini 4 Neon (XHigh)" -> "gemini-4-neon-xhigh" via availableModels and sets it!
            res1 = await client.run_turn(
                prompt="Turn 1 hello",
                workspace_path=ws1,
                conversation_id=None,
                mode="accept-edits",
                model="Gemini 4 Neon (XHigh)",
                strict_model=True,
            )
            sid = res1.conversation_id
            assert sid == "acp-sess-1"
            p1 = json.loads(res1.response)
            assert p1["model"] == "gemini-4-neon-xhigh"
            assert p1["mode"] == "accept-edits"
            assert p1["cwd"] == str(ws1.resolve())

            methods_after_t1 = [e["method"] for e in _read_rpc_log(rpc_log)]
            assert methods_after_t1 == [
                "initialize",
                "session/new",
                "session/set_mode",
                "session/set_model",
                "session/prompt",
            ]

            # Turn 2 (warm hit): ZERO session/resume, ZERO session/set_mode, ZERO session/set_model!
            res2 = await client.run_turn(
                prompt="Turn 2 warm",
                workspace_path=ws1,
                conversation_id=sid,
                mode="accept-edits",
                model="Gemini 4 Neon (XHigh)",
                strict_model=True,
            )
            p2 = json.loads(res2.response)
            assert p2["model"] == "gemini-4-neon-xhigh"
            methods_after_t2 = [e["method"] for e in _read_rpc_log(rpc_log)]
            assert methods_after_t2[len(methods_after_t1) :] == ["session/prompt"]

            # Turn 3 (workspace cwd changed): closes & resumes with new cwd, re-applies mode!
            res3 = await client.run_turn(
                prompt="Turn 3 new ws",
                workspace_path=ws2,
                conversation_id=sid,
                mode="accept-edits",
                model="Gemini 4 Neon (XHigh)",
                strict_model=True,
            )
            p3 = json.loads(res3.response)
            assert p3["cwd"] == str(ws2.resolve())
            assert p3["mode"] == "accept-edits"
            assert p3["model"] == "gemini-4-neon-xhigh"
            methods_t3 = [e["method"] for e in _read_rpc_log(rpc_log)][len(methods_after_t2) :]
            assert "session/close" in methods_t3
            assert "session/resume" in methods_t3
            assert "session/set_mode" in methods_t3
            assert methods_t3[-1] == "session/prompt"
        finally:
            await client.stop()

    async def test_sticky_model_guard_across_close_resume_and_unmatched_model_rejected(
        self,
        tmp_path: Path,
        test_settings: Settings,
    ) -> None:
        ws = tmp_path / "ws"
        ws.mkdir()
        rpc_log = tmp_path / "rpc_sticky.jsonl"
        fake_bin = _write_fake_acp_v167(tmp_path, "fake_acp_sticky.py", log_file=rpc_log)
        client = AgyAcpClient(test_settings, command_override=[str(fake_bin)])
        try:
            # 1. Start on server default (no explicit model -> captures default=gemini-4-neon-high)
            r1 = await client.run_turn(
                prompt="default model turn",
                workspace_path=ws,
                model=None,
                strict_model=True,
            )
            sid = r1.conversation_id
            assert sid is not None
            assert json.loads(r1.response)["model"] == "gemini-4-neon-high"

            # 2. Mutate session to Helium
            r2 = await client.run_turn(
                prompt="helium turn",
                workspace_path=ws,
                conversation_id=sid,
                model="gemini-helium-xhigh",
                strict_model=True,
            )
            assert json.loads(r2.response)["model"] == "gemini-helium-xhigh"

            # 3. Close session (remember: fake server mimics live agy acp keeping Helium sticky on resume!)
            await client.close_session(sid)

            # 4a. Next turn with model=None MUST explicitly restore default instead of leaking Helium!
            r3 = await client.run_turn(
                prompt="back to server default",
                workspace_path=ws,
                conversation_id=sid,
                model=None,
                strict_model=True,
            )
            assert json.loads(r3.response)["model"] == "gemini-4-neon-high"

            # 4b. Mutate again to Helium, close, then request "Gemini 4 Neon (XHigh)" -> restores XHigh!
            await client.run_turn(
                prompt="helium again",
                workspace_path=ws,
                conversation_id=sid,
                model="gemini-helium-xhigh",
                strict_model=True,
            )
            await client.close_session(sid)
            r4 = await client.run_turn(
                prompt="back to xhigh",
                workspace_path=ws,
                conversation_id=sid,
                model="Gemini 4 Neon (XHigh)",
                strict_model=True,
            )
            assert json.loads(r4.response)["model"] == "gemini-4-neon-xhigh"

            # 5. Unmatched model with strict_model=True MUST fail BEFORE session/prompt!
            before_count = len(_read_rpc_log(rpc_log))
            with pytest.raises(AgyExecutionError, match="did not match any model"):
                await client.run_turn(
                    prompt="should not execute",
                    workspace_path=ws,
                    conversation_id=sid,
                    model="nonexistent-model-xyz",
                    strict_model=True,
                )
            after_methods = [e["method"] for e in _read_rpc_log(rpc_log)][before_count:]
            assert "session/prompt" not in after_methods
        finally:
            await client.stop()

    async def test_cancel_timeout_lru_eviction_concurrent_threads_and_bg_task_output(
        self,
        tmp_path: Path,
        test_settings: Settings,
    ) -> None:
        ws = tmp_path / "ws"
        ws.mkdir()
        rpc_log = tmp_path / "rpc_ops.jsonl"
        fake_bin = _write_fake_acp_v167(tmp_path, "fake_acp_ops.py", log_file=rpc_log)
        client = AgyAcpClient(
            test_settings,
            command_override=[str(fake_bin)],
            max_open_sessions=2,
        )
        client._wall_timeout_grace_seconds = 0.0
        try:
            # 1. Concurrent turns on TWO different sessions multiplexed over ONE ACP subprocess
            r_a, r_b = await asyncio.gather(
                client.run_turn(
                    prompt="CONCURRENT_WORK:ALPHA",
                    workspace_path=ws,
                    model="Gemini 4 Neon (XHigh)",
                ),
                client.run_turn(
                    prompt="CONCURRENT_WORK:BETA",
                    workspace_path=ws,
                    model="Gemini 4 Neon (XHigh)",
                ),
            )
            assert r_a.conversation_id != r_b.conversation_id
            assert r_a.response == "START:ALPHA:END:ALPHA"
            assert r_b.response == "START:BETA:END:BETA"
            assert client.active_session_count == 2

            # 2. LRU eviction: touch r_a so r_b is LRU, open a 3rd session -> r_b evicted!
            await client.run_turn(
                prompt="touch alpha",
                workspace_path=ws,
                conversation_id=r_a.conversation_id,
                model="Gemini 4 Neon (XHigh)",
            )
            r_c = await client.run_turn(
                prompt="third session",
                workspace_path=ws,
                model="Gemini 4 Neon (XHigh)",
            )
            assert client.active_session_count == 2
            assert client.is_session_open(r_a.conversation_id or "")
            assert client.is_session_open(r_c.conversation_id or "")
            assert not client.is_session_open(r_b.conversation_id or "")

            # 3. Cancel via cancel_event -> sends session/cancel -> raises AgyCancelledError
            cancel_evt = asyncio.Event()
            saw_partial = asyncio.Event()

            def _on_ev(ev: AgyStreamEvent) -> None:
                if ev.event_type == "text_delta" and ev.text:
                    saw_partial.set()

            cancel_task = asyncio.create_task(
                client.run_turn(
                    prompt="WAIT_CANCEL_PARTIAL",
                    workspace_path=ws,
                    conversation_id=r_a.conversation_id,
                    model="Gemini 4 Neon (XHigh)",
                    on_event=_on_ev,
                    cancel_event=cancel_evt,
                )
            )
            await asyncio.wait_for(saw_partial.wait(), timeout=5.0)
            cancel_evt.set()
            with pytest.raises(AgyCancelledError):
                await asyncio.wait_for(cancel_task, timeout=5.0)
            assert any(e["method"] == "session/cancel" for e in _read_rpc_log(rpc_log))
            assert client.is_alive

            # 4. Wall timeout -> sends session/cancel -> raises AgyTimeoutError
            client._wall_timeout_grace_seconds = 0.0
            with pytest.raises(AgyTimeoutError):
                await client.run_turn(
                    prompt="SLOW_TIMEOUT",
                    workspace_path=ws,
                    conversation_id=r_a.conversation_id,
                    model="Gemini 4 Neon (XHigh)",
                    timeout_seconds=1,
                )
            assert client.is_alive

            # 5. Commit 98e413b parity: tool_call_update rawOutput populates known_bg_task_ids
            tracker = TurnProgressTracker()
            res_bg = await client.run_turn(
                prompt="BG_TASK_LAUNCH",
                workspace_path=ws,
                conversation_id=r_a.conversation_id,
                model="Gemini 4 Neon (XHigh)",
                on_event=tracker.on_event,
            )
            assert "Training finished" in res_bg.response
            assert "task-7" in tracker.known_bg_task_ids
        finally:
            await client.stop()


# ---------------------------------------------------------------------------
# 3. BridgeOrchestrator End-to-End ACP Turns + Compact Prompt Slimming
# ---------------------------------------------------------------------------


class TestOrchestratorAcpTurnsAndPromptSlimming:
    async def test_warm_acp_turn_reuse_compact_prompt_and_workspace_change_refresh(
        self,
        tmp_path: Path,
        test_settings: Settings,
        state_store: StateStore,
        fake_feishu_client: Any,
    ) -> None:
        settings, ws1, ws2, _app_data = _build_acp_turn_settings(test_settings, tmp_path)
        rpc_log = tmp_path / "orch_warm_rpc.jsonl"
        fake_bin = _write_fake_acp_v167(tmp_path, "fake_acp_orch_warm.py", log_file=rpc_log)
        created_clients: list[AgyAcpClient] = []

        def _factory(s: Settings, binary: str) -> AgyAcpClient:
            c = AgyAcpClient(s, binary=binary, command_override=[str(fake_bin)])
            created_clients.append(c)
            return c

        pool = AgyAcpPool(settings, client_factory=_factory)
        runner = _RecordingRunner()
        orch = BridgeOrchestrator(
            settings,
            fake_feishu_client,
            _DummyDocsService(),  # type: ignore[arg-type]
            runner,  # type: ignore[arg-type]
            state_store,
            prompt_builder=PromptBuilder(settings),
            runtime_info=AgyRuntimeInfoService(settings),
            acp_pool=pool,
        )
        await orch.start()
        try:
            # Turn 1: cold ACP session -> resolves Gemini 4 Neon (XHigh) -> FULL prompt
            await orch.handle_message(
                _make_p2p_msg("第一轮你好", event_id="ev_w1", message_id="om_w1")
            )
            assert runner.calls == []
            assert len(created_clients) == 1
            card1_md = _extract_card_markdown(fake_feishu_client.updated_cards[-1]["card"])
            res1 = json.loads(card1_md.splitlines()[0])
            assert res1["model"] == "gemini-4-neon-xhigh"
            assert res1["mode"] == "accept-edits"
            assert res1["is_compact"] is False
            assert res1["prompt_len"] > 3000

            rpcs_after_t1 = _read_rpc_log(rpc_log)

            # Turn 2: warm ACP reuse (0 session/resume, 0 session/set_model) + COMPACT prompt (<1KB)!
            await orch.handle_message(
                _make_p2p_msg("第二轮继续", event_id="ev_w2", message_id="om_w2")
            )
            assert runner.calls == []
            card2_md = _extract_card_markdown(fake_feishu_client.updated_cards[-1]["card"])
            res2 = json.loads(card2_md.splitlines()[0])
            assert res2["sid"] == res1["sid"]
            assert res2["model"] == "gemini-4-neon-xhigh"
            assert res2["is_compact"] is True
            assert res2["prompt_len"] < 1000

            rpcs_t2 = _read_rpc_log(rpc_log)[len(rpcs_after_t1) :]
            assert [r["method"] for r in rpcs_t2] == ["session/prompt"]

            # Turn 3: switch workspace -> context fingerprint changes -> FULL prompt + ACP re-opens in ws2!
            sess = state_store.get_session("oc_p2p_admin")
            assert sess is not None
            state_store.upsert_session(sess.model_copy(update={"workspace_name": "other"}))

            await orch.handle_message(
                _make_p2p_msg("切工作区后第三轮", event_id="ev_w3", message_id="om_w3")
            )
            assert runner.calls == []
            card3_md = _extract_card_markdown(fake_feishu_client.updated_cards[-1]["card"])
            res3 = json.loads(card3_md.splitlines()[0])
            assert res3["cwd"] == str(ws2.resolve())
            assert res3["model"] == "gemini-4-neon-xhigh"
            assert res3["is_compact"] is False
            assert res3["prompt_len"] > 3000
        finally:
            await orch.stop()

    async def test_goal_model_override_never_leaks_onto_human_acp_turns(
        self,
        tmp_path: Path,
        test_settings: Settings,
        state_store: StateStore,
        fake_feishu_client: Any,
    ) -> None:
        settings, _ws1, _ws2, _app_data = _build_acp_turn_settings(
            test_settings,
            tmp_path,
            goal_model="gemini-helium-xhigh",
        )
        rpc_log = tmp_path / "orch_goal_rpc.jsonl"
        fake_bin = _write_fake_acp_v167(tmp_path, "fake_acp_goal.py", log_file=rpc_log)
        created_clients: list[AgyAcpClient] = []

        def _factory(s: Settings, binary: str) -> AgyAcpClient:
            c = AgyAcpClient(s, binary=binary, command_override=[str(fake_bin)])
            created_clients.append(c)
            return c

        pool = AgyAcpPool(settings, client_factory=_factory)
        runner = _RecordingRunner(response="Routine goal check OK.\n<!-- GOAL_CONTINUE -->")
        orch = BridgeOrchestrator(
            settings,
            fake_feishu_client,
            _DummyDocsService(),  # type: ignore[arg-type]
            runner,  # type: ignore[arg-type]
            state_store,
            prompt_builder=PromptBuilder(settings),
            runtime_info=AgyRuntimeInfoService(settings),
            acp_pool=pool,
        )
        await orch.start()
        try:
            # 1. Human Turn 1 runs on persistent ACP with Neon XHigh
            await orch.handle_message(
                _make_p2p_msg("人类第一轮", event_id="ev_g1", message_id="om_g1")
            )
            assert runner.calls == []
            assert len(created_clients) == 1
            acp_client = created_clients[0]
            res1 = json.loads(
                _extract_card_markdown(fake_feishu_client.updated_cards[-1]["card"]).splitlines()[0]
            )
            assert res1["model"] == "gemini-4-neon-xhigh"
            conv_id = res1["sid"]
            assert acp_client.is_session_open(conv_id)

            # 2. Periodic `/goal` check with `goal_model=gemini-helium-xhigh` runs on SAME thread:
            #    MUST route to AgyRunner (NOT mutate ACP!) and evict warm session while keeping ACP alive!
            goal = state_store.create_goal_task(
                session_key="oc_p2p_admin",
                feishu_chat_id="oc_p2p_admin",
                requester_open_id="ou_owner_1",
                goal_prompt="监控训练任务",
                task_kind="goal",
                interval_seconds=300,
            )
            await orch._execute_goal_check(goal.goal_id)
            assert len(runner.calls) == 1
            assert runner.calls[0]["model"] == "gemini-helium-xhigh"
            assert runner.calls[0]["conversation_id"] == conv_id
            # Warm session invalidated so ACP reloads disk transcript next turn, YET ACP process stays alive!
            assert acp_client.is_alive
            assert not acp_client.is_session_open(conv_id)
            # Zero `session/set_model` calls for helium on ACP!
            set_models = [
                r["params"].get("modelId")
                for r in _read_rpc_log(rpc_log)
                if r["method"] == "session/set_model"
            ]
            assert "gemini-helium-xhigh" not in set_models

            # 3. Human Turn 2 resumes on ALREADY-ALIVE ACP process and runs on Neon XHigh!
            await orch.handle_message(
                _make_p2p_msg("人类第二轮", event_id="ev_g2", message_id="om_g2")
            )
            assert len(created_clients) == 1  # Same persistent ACP process!
            assert len(runner.calls) == 1  # Did not fall back to runner
            res2 = json.loads(
                _extract_card_markdown(fake_feishu_client.updated_cards[-1]["card"]).splitlines()[0]
            )
            assert res2["sid"] == conv_id
            assert res2["model"] == "gemini-4-neon-xhigh"

            # 4. `agent_alarm` (uses thread default model, NOT goal_model) CAN run fast on warm ACP!
            alarm = state_store.create_goal_task(
                session_key="oc_p2p_admin",
                feishu_chat_id="oc_p2p_admin",
                requester_open_id="ou_owner_1",
                goal_prompt="写今日总结",
                task_kind="agent_alarm",
                interval_seconds=3600,
                max_iterations=1,
            )
            await orch._execute_goal_check(alarm.goal_id)
            assert len(runner.calls) == 1  # Handled by warm ACP!
            assert acp_client.is_session_open(conv_id)
        finally:
            await orch.stop()

    async def test_restricted_group_and_non_admin_stay_on_scoped_runner_with_compact_prompts(
        self,
        tmp_path: Path,
        test_settings: Settings,
        state_store: StateStore,
        fake_feishu_client: Any,
    ) -> None:
        settings, _ws1, _ws2, _app_data = _build_acp_turn_settings(
            test_settings,
            tmp_path,
            groups={
                "oc_grp_restricted": GroupPolicyConfig(
                    name="Restricted Group",
                    allow_all_members=True,
                    default_member_role="member",
                    session_scope="chat",
                    file_scope="workspace_ro",
                    enforce_scope_for_admins=True,
                    context_enabled=False,
                ),
                "oc_grp_open": GroupPolicyConfig(
                    name="Open Admin Group",
                    allow_all_members=True,
                    default_member_role="member",
                    session_scope="chat",
                    file_scope="",
                    context_enabled=False,
                ),
            },
            members={"ou_member_1": MemberConfig(role="member", display_name="Bob")},
        )
        rpc_log = tmp_path / "orch_rbac_rpc.jsonl"
        fake_bin = _write_fake_acp_v167(tmp_path, "fake_acp_rbac.py", log_file=rpc_log)
        acp_clients: list[AgyAcpClient] = []

        def _factory(s: Settings, binary: str) -> AgyAcpClient:
            c = AgyAcpClient(s, binary=binary, command_override=[str(fake_bin)])
            acp_clients.append(c)
            return c

        pool = AgyAcpPool(settings, client_factory=_factory)
        runner = _RecordingRunner(response="scoped runner reply")
        orch = BridgeOrchestrator(
            settings,
            fake_feishu_client,
            _DummyDocsService(),  # type: ignore[arg-type]
            runner,  # type: ignore[arg-type]
            state_store,
            prompt_builder=PromptBuilder(settings),
            runtime_info=AgyRuntimeInfoService(settings),
            acp_pool=pool,
        )
        await orch.start()
        try:
            # 1. Admin in `workspace_ro` group MUST stay on AgyRunner (zero ACP!)
            await orch.handle_message(
                _make_group_msg(
                    "查看文件 1",
                    event_id="ev_r1",
                    message_id="om_r1",
                    chat_id="oc_grp_restricted",
                    sender_open_id="ou_owner_1",
                )
            )
            assert len(acp_clients) == 0
            assert len(runner.calls) == 1
            assert runner.calls[0]["file_access"].scope == "workspace_ro"
            assert "<file_access_policy>" in runner.calls[0]["prompt"]
            assert not runner.calls[0]["prompt"].startswith("Continuing Feishu session:")

            # 2. Second turn by same admin in restricted group STILL uses AgyRunner AND gets compact prompt
            #    while preserving <file_access_policy> security boundary!
            await orch.handle_message(
                _make_group_msg(
                    "查看文件 2",
                    event_id="ev_r2",
                    message_id="om_r2",
                    chat_id="oc_grp_restricted",
                    sender_open_id="ou_owner_1",
                )
            )
            assert len(acp_clients) == 0
            assert len(runner.calls) == 2
            assert runner.calls[1]["prompt"].startswith("Continuing Feishu session:")
            assert "<file_access_policy>" in runner.calls[1]["prompt"]

            # 3. Non-admin member in unrestricted group MUST stay on AgyRunner (zero ACP!)
            await orch.handle_message(
                _make_group_msg(
                    "普通成员提问",
                    event_id="ev_m1",
                    message_id="om_m1",
                    chat_id="oc_grp_open",
                    sender_open_id="ou_member_1",
                )
            )
            assert len(acp_clients) == 0
            assert len(runner.calls) == 3
            assert runner.calls[2]["permissions"].role == "member"

            # 4. Unrestricted admin in `oc_grp_open` IS eligible for ACP!
            #    (Group control-plane tools are hard-rejected server-side in MCP via turn_token.)
            await orch.handle_message(
                _make_group_msg(
                    "管理员提问",
                    event_id="ev_a1",
                    message_id="om_a1",
                    chat_id="oc_grp_open",
                    sender_open_id="ou_owner_1",
                )
            )
            assert len(acp_clients) == 1
            assert len(runner.calls) == 3
        finally:
            await orch.stop()

    async def test_acp_fallback_before_output_and_no_duplicate_after_side_effects(
        self,
        tmp_path: Path,
        test_settings: Settings,
        state_store: StateStore,
        fake_feishu_client: Any,
    ) -> None:
        # Case A: ACP binary fails to start -> falls back seamlessly to AgyRunner
        settings_a, _ws1, _ws2, _app_data = _build_acp_turn_settings(test_settings, tmp_path)
        bad_pool = AgyAcpPool(
            settings_a,
            client_factory=lambda s, b: AgyAcpClient(
                s, binary=b, command_override=["/nonexistent/acp/binary"]
            ),
        )
        runner_a = _RecordingRunner(response="clean fallback reply")
        orch_a = BridgeOrchestrator(
            settings_a,
            fake_feishu_client,
            _DummyDocsService(),  # type: ignore[arg-type]
            runner_a,  # type: ignore[arg-type]
            state_store,
            prompt_builder=PromptBuilder(settings_a),
            runtime_info=AgyRuntimeInfoService(settings_a),
            acp_pool=bad_pool,
        )
        await orch_a.start()
        try:
            await orch_a.handle_message(
                _make_p2p_msg("hello fallback", event_id="ev_fb1", message_id="om_fb1")
            )
            assert len(runner_a.calls) == 1
            assert "clean fallback reply" in _extract_card_markdown(
                fake_feishu_client.updated_cards[-1]["card"]
            )
        finally:
            await orch_a.stop()

        # Case B: Unrecognized CLI default model in settings.json -> strict_model fails before prompt -> fallback!
        settings_b, _, _, _ = _build_acp_turn_settings(
            test_settings,
            tmp_path / "case_b",
            cli_default_model="Future Unknown Model (Ultra)",
        )
        rpc_b = (tmp_path / "case_b") / "rpc_b.jsonl"
        fake_bin_b = _write_fake_acp_v167(tmp_path / "case_b", "fake_acp_b.py", log_file=rpc_b)
        pool_b = AgyAcpPool(
            settings_b,
            client_factory=lambda s, b: AgyAcpClient(s, binary=b, command_override=[str(fake_bin_b)]),
        )
        runner_b = _RecordingRunner(response="runner honored unknown model")
        orch_b = BridgeOrchestrator(
            settings_b,
            fake_feishu_client,
            _DummyDocsService(),  # type: ignore[arg-type]
            runner_b,  # type: ignore[arg-type]
            state_store,
            prompt_builder=PromptBuilder(settings_b),
            runtime_info=AgyRuntimeInfoService(settings_b),
            acp_pool=pool_b,
        )
        await orch_b.start()
        try:
            await orch_b.handle_message(
                _make_p2p_msg(
                    "check model fallback",
                    event_id="ev_fb2",
                    message_id="om_fb2",
                    chat_id="oc_p2p_b",
                )
            )
            assert len(runner_b.calls) == 1
            assert all(r["method"] != "session/prompt" for r in _read_rpc_log(rpc_b))
        finally:
            await orch_b.stop()

        # Case C: Pre-output crash falls back to runner; POST-output crash does NOT double-execute!
        settings_c, _, _, _ = _build_acp_turn_settings(test_settings, tmp_path / "case_c")
        rpc_c = (tmp_path / "case_c") / "rpc_c.jsonl"
        fake_bin_c = _write_fake_acp_v167(tmp_path / "case_c", "fake_acp_c.py", log_file=rpc_c)
        pool_c = AgyAcpPool(
            settings_c,
            client_factory=lambda s, b: AgyAcpClient(s, binary=b, command_override=[str(fake_bin_c)]),
        )
        runner_c = _RecordingRunner(response="recovered pre-output crash")
        orch_c = BridgeOrchestrator(
            settings_c,
            fake_feishu_client,
            _DummyDocsService(),  # type: ignore[arg-type]
            runner_c,  # type: ignore[arg-type]
            state_store,
            prompt_builder=PromptBuilder(settings_c),
            runtime_info=AgyRuntimeInfoService(settings_c),
            acp_pool=pool_c,
        )
        await orch_c.start()
        try:
            await orch_c.handle_message(
                _make_p2p_msg(
                    "PRE_OUTPUT_CRASH",
                    event_id="ev_c1",
                    message_id="om_c1",
                    chat_id="oc_p2p_c1",
                )
            )
            assert len(runner_c.calls) == 1

            await orch_c.handle_message(
                _make_p2p_msg(
                    "POST_OUTPUT_CRASH",
                    event_id="ev_c2",
                    message_id="om_c2",
                    chat_id="oc_p2p_c2",
                )
            )
            # Must NOT duplicate side effects on AgyRunner!
            assert len(runner_c.calls) == 1
            err_title = fake_feishu_client.updated_cards[-1]["card"]["header"]["title"]["content"]
            assert "失败" in err_title
        finally:
            await orch_c.stop()

    async def test_steer_and_cancel_via_session_cancel_on_acp_turn(
        self,
        tmp_path: Path,
        test_settings: Settings,
        state_store: StateStore,
        fake_feishu_client: Any,
    ) -> None:
        settings, _, _, _ = _build_acp_turn_settings(test_settings, tmp_path)
        rpc_log = tmp_path / "orch_steer_rpc.jsonl"
        fake_bin = _write_fake_acp_v167(tmp_path, "fake_acp_steer.py", log_file=rpc_log)
        pool = AgyAcpPool(
            settings,
            client_factory=lambda s, b: AgyAcpClient(s, binary=b, command_override=[str(fake_bin)]),
        )
        runner = _RecordingRunner()
        orch = BridgeOrchestrator(
            settings,
            fake_feishu_client,
            _DummyDocsService(),  # type: ignore[arg-type]
            runner,  # type: ignore[arg-type]
            state_store,
            prompt_builder=PromptBuilder(settings),
            runtime_info=AgyRuntimeInfoService(settings),
            acp_pool=pool,
        )
        await orch.start()
        try:
            turn1_task = asyncio.create_task(
                orch.handle_message(
                    _make_p2p_msg("WAIT_CANCEL_PARTIAL", event_id="ev_st1", message_id="om_st1")
                )
            )
            # Wait until Turn 1 has streamed partial output into a card update
            for _ in range(100):
                if any(
                    "Partial ACP output before steer" in _extract_card_markdown(u["card"])
                    for u in fake_feishu_client.updated_cards
                ):
                    break
                await asyncio.sleep(0.02)
            assert any(
                "Partial ACP output before steer" in _extract_card_markdown(u["card"])
                for u in fake_feishu_client.updated_cards
            )

            # Queue follow-up message and immediately steer!
            turn2_task = asyncio.create_task(
                orch.handle_message(
                    _make_p2p_msg("立刻改做这个", event_id="ev_st2", message_id="om_st2")
                )
            )
            for _ in range(50):
                if orch.list_queued_messages("oc_p2p_admin"):
                    break
                await asyncio.sleep(0.02)
            status, count, _msg = await orch.steer_queued_messages("oc_p2p_admin", "ou_owner_1")
            assert status == "steering"
            assert count == 1

            await asyncio.wait_for(asyncio.gather(turn1_task, turn2_task), timeout=5.0)
            assert runner.calls == []
            assert any(r["method"] == "session/cancel" for r in _read_rpc_log(rpc_log))
            # Steered partial output was preserved, and Turn 2 completed on ACP!
            all_updated_md = [
                _extract_card_markdown(u["card"]) for u in fake_feishu_client.updated_cards
            ]
            assert any("Partial ACP output before steer" in md for md in all_updated_md)
            final_res = json.loads(all_updated_md[-1].splitlines()[0])
            assert final_res["model"] == "gemini-4-neon-xhigh"
        finally:
            await orch.stop()

    async def test_compaction_detection_refresh_interval_and_explicit_compact(
        self,
        tmp_path: Path,
        test_settings: Settings,
        state_store: StateStore,
        fake_feishu_client: Any,
    ) -> None:
        settings, _, _, app_data = _build_acp_turn_settings(
            test_settings,
            tmp_path,
            full_prompt_refresh_turns=2,
        )
        rpc_log = tmp_path / "orch_compact_rpc.jsonl"
        fake_bin = _write_fake_acp_v167(tmp_path, "fake_acp_compact.py", log_file=rpc_log)
        pool = AgyAcpPool(
            settings,
            client_factory=lambda s, b: AgyAcpClient(s, binary=b, command_override=[str(fake_bin)]),
        )
        runner = _RecordingRunner(response="compacted")
        orch = BridgeOrchestrator(
            settings,
            fake_feishu_client,
            _DummyDocsService(),  # type: ignore[arg-type]
            runner,  # type: ignore[arg-type]
            state_store,
            prompt_builder=PromptBuilder(settings),
            runtime_info=AgyRuntimeInfoService(settings),
            acp_pool=pool,
        )
        await orch.start()
        try:
            # Turn 1 -> full
            await orch.handle_message(_make_p2p_msg("t1", event_id="ev_cp1", message_id="om_cp1"))
            r1 = json.loads(
                _extract_card_markdown(fake_feishu_client.updated_cards[-1]["card"]).splitlines()[0]
            )
            assert r1["is_compact"] is False
            cid = r1["sid"]

            # Turn 2 -> compact #1 (turns_since_full 0 -> 1)
            await orch.handle_message(_make_p2p_msg("t2", event_id="ev_cp2", message_id="om_cp2"))
            r2 = json.loads(
                _extract_card_markdown(fake_feishu_client.updated_cards[-1]["card"]).splitlines()[0]
            )
            assert r2["is_compact"] is True

            # Turn 3 -> compact #2 (turns_since_full 1 -> 2)
            await orch.handle_message(_make_p2p_msg("t3", event_id="ev_cp3", message_id="om_cp3"))
            r3 = json.loads(
                _extract_card_markdown(fake_feishu_client.updated_cards[-1]["card"]).splitlines()[0]
            )
            assert r3["is_compact"] is True

            # Turn 4 -> refresh_interval_reached (2 >= 2) -> FULL refresh!
            await orch.handle_message(_make_p2p_msg("t4", event_id="ev_cp4", message_id="om_cp4"))
            r4 = json.loads(
                _extract_card_markdown(fake_feishu_client.updated_cards[-1]["card"]).splitlines()[0]
            )
            assert r4["is_compact"] is False

            # Simulate auto-compaction CHECKPOINT in transcript.jsonl after Turn 4!
            logs_dir = app_data / "brain" / cid / ".system_generated" / "logs"
            logs_dir.mkdir(parents=True, exist_ok=True)
            ckpt_line = json.dumps(
                {
                    "type": "CHECKPOINT",
                    "source": "SYSTEM",
                    "created_at": datetime.fromtimestamp(time.time() + 1.0, tz=UTC).isoformat(),
                    "content": "# Resuming from a compaction\nSummary here.",
                }
            )
            (logs_dir / "transcript.jsonl").write_text(ckpt_line + "\n", encoding="utf-8")

            # Turn 5 -> auto-compaction detected -> MUST send FULL prompt!
            await orch.handle_message(_make_p2p_msg("t5", event_id="ev_cp5", message_id="om_cp5"))
            r5 = json.loads(
                _extract_card_markdown(fake_feishu_client.updated_cards[-1]["card"]).splitlines()[0]
            )
            assert r5["is_compact"] is False

            # Turn 6 -> back to compact!
            await orch.handle_message(_make_p2p_msg("t6", event_id="ev_cp6", message_id="om_cp6"))
            r6 = json.loads(
                _extract_card_markdown(fake_feishu_client.updated_cards[-1]["card"]).splitlines()[0]
            )
            assert r6["is_compact"] is True

            # Explicit `/compact` invalidates warm ACP session & forces FULL prompt on next turn!
            await orch._run_compact_turn(
                _make_p2p_msg("/compact", event_id="ev_slash_cp", message_id="om_slash_cp"),
                state_store.get_session("oc_p2p_admin") or orch._ensure_session("oc_p2p_admin"),
                conversation_id=cid,
            )
            assert len(runner.calls) == 1
            client = pool.get_existing_client("agy")
            assert client is not None and client.is_alive
            assert not client.is_session_open(cid)

            await orch.handle_message(_make_p2p_msg("t7", event_id="ev_cp7", message_id="om_cp7"))
            r7 = json.loads(
                _extract_card_markdown(fake_feishu_client.updated_cards[-1]["card"]).splitlines()[0]
            )
            assert r7["is_compact"] is False
        finally:
            await orch.stop()

    async def test_acp_live_bg_task_logs_and_transcript_desync_recovery_and_concurrent_threads(
        self,
        tmp_path: Path,
        test_settings: Settings,
        state_store: StateStore,
        fake_feishu_client: Any,
    ) -> None:
        settings, _, _, app_data = _build_acp_turn_settings(test_settings, tmp_path)
        rpc_log = tmp_path / "orch_bg_rpc.jsonl"
        fake_bin = _write_fake_acp_v167(tmp_path, "fake_acp_bg.py", log_file=rpc_log)
        created: list[AgyAcpClient] = []

        def _factory(s: Settings, binary: str) -> AgyAcpClient:
            c = AgyAcpClient(s, binary=binary, command_override=[str(fake_bin)])
            created.append(c)
            return c

        pool = AgyAcpPool(settings, client_factory=_factory)
        runner = _RecordingRunner()
        orch = BridgeOrchestrator(
            settings,
            fake_feishu_client,
            _DummyDocsService(),  # type: ignore[arg-type]
            runner,  # type: ignore[arg-type]
            state_store,
            prompt_builder=PromptBuilder(settings),
            runtime_info=AgyRuntimeInfoService(settings),
            acp_pool=pool,
        )
        await orch.start()
        try:
            # 1. Pre-seed session conversation with a live background task log file
            bg_cid = "conv-bg-acp-1"
            sysgen = app_data / "brain" / bg_cid / ".system_generated"
            (sysgen / "tasks").mkdir(parents=True, exist_ok=True)
            (sysgen / "logs").mkdir(parents=True, exist_ok=True)
            (sysgen / "tasks" / "task-7.log").write_text(
                "epoch 1/10 loss=0.42\nepoch 2/10 loss=0.31\n",
                encoding="utf-8",
            )
            state_store.upsert_session(
                ChatSession(
                    chat_id="oc_bg_chat",
                    workspace_name="demo",
                    doc_alias="diary",
                    agy_conversation_id=bg_cid,
                    updated_at=iso_utc(),
                )
            )
            await orch.handle_message(
                _make_p2p_msg(
                    "BG_TASK_LAUNCH",
                    event_id="ev_bg1",
                    message_id="om_bg1",
                    chat_id="oc_bg_chat",
                )
            )
            all_md = [_extract_card_markdown(u["card"]) for u in fake_feishu_client.updated_cards]
            assert any("task-7" in md and "loss=0.31" in md for md in all_md)
            assert any("Training finished cleanly." in md for md in all_md)

            # 2. Mid-turn transcript desync recovery: ACP emits 0 chunks, transcript has PLANNER_RESPONSE!
            desync_cid = "conv-desync-acp-2"
            d_logs = app_data / "brain" / desync_cid / ".system_generated" / "logs"
            d_logs.mkdir(parents=True, exist_ok=True)
            (d_logs / "transcript_full.jsonl").write_text(
                json.dumps(
                    {
                        "type": "PLANNER_RESPONSE",
                        "status": "DONE",
                        "step_index": 5,
                        "created_at": datetime.fromtimestamp(time.time() + 1.0, tz=UTC).isoformat(),
                        "content": "Recovered ACP response from transcript!",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            state_store.upsert_session(
                ChatSession(
                    chat_id="oc_desync_chat",
                    workspace_name="demo",
                    doc_alias="diary",
                    agy_conversation_id=desync_cid,
                    updated_at=iso_utc(),
                )
            )
            await orch.handle_message(
                _make_p2p_msg(
                    "DESYNC_EMPTY_STREAM",
                    event_id="ev_ds1",
                    message_id="om_ds1",
                    chat_id="oc_desync_chat",
                )
            )
            assert "Recovered ACP response from transcript!" in _extract_card_markdown(
                fake_feishu_client.updated_cards[-1]["card"]
            )

            # 3. Two concurrent Feishu threads share ONE persistent ACP subprocess cleanly!
            await asyncio.gather(
                orch.handle_message(
                    _make_p2p_msg(
                        "CONCURRENT_WORK:T1",
                        event_id="ev_cc1",
                        message_id="om_cc1",
                        chat_id="oc_thread_1",
                    )
                ),
                orch.handle_message(
                    _make_p2p_msg(
                        "CONCURRENT_WORK:T2",
                        event_id="ev_cc2",
                        message_id="om_cc2",
                        chat_id="oc_thread_2",
                    )
                ),
            )
            assert len(created) == 1
            assert runner.calls == []
            recent_md = [
                _extract_card_markdown(u["card"]) for u in fake_feishu_client.updated_cards[-6:]
            ]
            assert any("START:T1:END:T1" in md for md in recent_md)
            assert any("START:T2:END:T2" in md for md in recent_md)
        finally:
            await orch.stop()

    async def test_session_model_override_roundtrip_effort_bypass_and_slash_cancel(
        self,
        tmp_path: Path,
        test_settings: Settings,
        state_store: StateStore,
        fake_feishu_client: Any,
    ) -> None:
        settings, _, _, _ = _build_acp_turn_settings(test_settings, tmp_path)
        rpc_log = tmp_path / "orch_model_rt_rpc.jsonl"
        fake_bin = _write_fake_acp_v167(tmp_path, "fake_acp_model_rt.py", log_file=rpc_log)
        pool = AgyAcpPool(
            settings,
            client_factory=lambda s, b: AgyAcpClient(s, binary=b, command_override=[str(fake_bin)]),
        )
        runner = _RecordingRunner(response="effort runner reply")
        orch = BridgeOrchestrator(
            settings,
            fake_feishu_client,
            _DummyDocsService(),  # type: ignore[arg-type]
            runner,  # type: ignore[arg-type]
            state_store,
            prompt_builder=PromptBuilder(settings),
            runtime_info=AgyRuntimeInfoService(settings),
            acp_pool=pool,
        )
        await orch.start()
        try:
            # 1. Turn 1 with session.model_override="gemini-helium-xhigh" -> ACP runs on Helium
            sess = orch._ensure_session("oc_p2p_admin")
            state_store.upsert_session(sess.model_copy(update={"model_override": "gemini-helium-xhigh"}))
            await orch.handle_message(_make_p2p_msg("use helium", event_id="ev_mr1", message_id="om_mr1"))
            r1 = json.loads(
                _extract_card_markdown(fake_feishu_client.updated_cards[-1]["card"]).splitlines()[0]
            )
            assert r1["model"] == "gemini-helium-xhigh"

            # 2. User resets `/model default` (`model_override=None`) -> Turn 2 MUST restore Neon XHigh!
            sess2 = state_store.get_session("oc_p2p_admin")
            assert sess2 is not None
            state_store.upsert_session(sess2.model_copy(update={"model_override": None}))
            await orch.handle_message(_make_p2p_msg("back to default", event_id="ev_mr2", message_id="om_mr2"))
            r2 = json.loads(
                _extract_card_markdown(fake_feishu_client.updated_cards[-1]["card"]).splitlines()[0]
            )
            assert r2["sid"] == r1["sid"]
            assert r2["model"] == "gemini-4-neon-xhigh"
            assert runner.calls == []

            # 3. Explicit `/cancel` (request_cancel_turn) sends session/cancel and renders cancelled card
            t_cancel = asyncio.create_task(
                orch.handle_message(
                    _make_p2p_msg("WAIT_CANCEL_PARTIAL", event_id="ev_mr3", message_id="om_mr3")
                )
            )
            for _ in range(100):
                if "oc_p2p_admin" in orch._active_cancels:
                    await asyncio.sleep(0.05)
                    break
                await asyncio.sleep(0.02)
            assert orch.request_cancel_turn("oc_p2p_admin") is True
            await asyncio.wait_for(t_cancel, timeout=5.0)
            assert any(r["method"] == "session/cancel" for r in _read_rpc_log(rpc_log))
            assert "任务已取消" in fake_feishu_client.updated_cards[-1]["card"]["header"]["title"]["content"]

            # 4. Non-empty `agy.effort` cleanly bypasses ACP so `--effort` is never silently dropped
            orch.settings.agy.effort = "high"
            await orch.handle_message(_make_p2p_msg("with effort", event_id="ev_mr4", message_id="om_mr4"))
            assert len(runner.calls) == 1
        finally:
            await orch.stop()

    async def test_multistep_acp_turn_no_duplicate_final_reply_and_attach_invalidates_warm_session(
        self,
        tmp_path: Path,
        test_settings: Settings,
        state_store: StateStore,
        fake_feishu_client: Any,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Unit-level proof on TurnProgressTracker: mid-turn sync binds step 412, then unindexed ACP
        # segment 2 streams step 415, then final sync runs -> step 415 MUST appear exactly once!
        from feishu_agent.bridge.orchestrator import _LiveTurnArtifacts

        tracker = TurnProgressTracker(started_at=100.0)
        tracker.on_event(
            AgyStreamEvent(event_type="text_delta", text="Checking files...", step_type="agent_response"),
            now=100.0,
        )
        tracker.on_event(
            AgyStreamEvent(
                event_type="tool_call",
                text="run_command: pytest",
                step_type="tool",
                state="ACTIVE",
                raw={"step_update": {"step_index": 1, "tool_name": "run_command", "tool_info": {"name": "run_command"}}},
            ),
            now=100.5,
        )
        # Mid-turn artifact poll >= 4s idle: binds step 412 onto unindexed segment 0
        tracker.sync_live_artifacts(
            _LiveTurnArtifacts(planner_responses=[(412, "Checking files...", 1000.0)]),
            now=105.0,
            now_wall=1010.0,
        )
        assert tracker._last_synced_transcript_step_idx == 412

        # Tool finishes and ACP streams final answer (no step_index!)
        tracker.on_event(
            AgyStreamEvent(
                event_type="tool_result",
                text="run_command: pytest",
                step_type="tool",
                state="DONE",
                raw={"step_update": {"step_index": 1, "tool_name": "run_command", "tool_info": {"name": "run_command"}}},
            ),
            now=106.0,
        )
        tracker.on_event(
            AgyStreamEvent(event_type="text_delta", text="All tests passed cleanly!", step_type="agent_response"),
            now=106.5,
        )
        # Final ACP turn-end sync sees steps 412 and 415 -> MUST bind step 415 without duplicating!
        tracker.sync_live_artifacts(
            _LiveTurnArtifacts(
                planner_responses=[
                    (412, "Checking files...", 1000.0),
                    (415, "All tests passed cleanly!", 1006.0),
                ]
            ),
            now=107.0,
            now_wall=1007.0,
            stream_idle_seconds=0.0,
            step_min_age_seconds=0.0,
        )
        assert tracker.render_display_text() == "All tests passed cleanly!"
        assert tracker.render_display_text().count("All tests passed cleanly!") == 1

        # End-to-end orchestrator proof: multi-step ACP turn with mid-turn poll + final sync!
        import feishu_agent.bridge.orchestrator as orch_mod

        monkeypatch.setattr(orch_mod, "_LIVE_ARTIFACT_POLL_INTERVAL_SECONDS", 0.01)
        monkeypatch.setattr(orch_mod, "_LIVE_DESYNC_STREAM_IDLE_SECONDS", 0.0)
        monkeypatch.setattr(orch_mod, "_LIVE_DESYNC_STEP_MIN_AGE_SECONDS", 0.0)

        settings, _, _, app_data = _build_acp_turn_settings(test_settings, tmp_path)
        rpc_log = tmp_path / "orch_ms_rpc.jsonl"
        fake_bin = _write_fake_acp_v167(tmp_path, "fake_acp_ms.py", log_file=rpc_log)
        pool = AgyAcpPool(
            settings,
            client_factory=lambda s, b: AgyAcpClient(s, binary=b, command_override=[str(fake_bin)]),
        )
        runner = _RecordingRunner()
        orch = BridgeOrchestrator(
            settings,
            fake_feishu_client,
            _DummyDocsService(),  # type: ignore[arg-type]
            runner,  # type: ignore[arg-type]
            state_store,
            prompt_builder=PromptBuilder(settings),
            runtime_info=AgyRuntimeInfoService(settings),
            acp_pool=pool,
        )
        await orch.start()
        try:
            ms_cid = "conv-multistep-acp-1"
            logs_dir = app_data / "brain" / ms_cid / ".system_generated" / "logs"
            logs_dir.mkdir(parents=True, exist_ok=True)
            tpath = logs_dir / "transcript_full.jsonl"
            tpath.write_text(
                json.dumps(
                    {
                        "type": "PLANNER_RESPONSE",
                        "status": "DONE",
                        "step_index": 412,
                        "created_at": "2099-01-01T00:00:01+00:00",
                        "content": "Checking files...",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            state_store.upsert_session(
                ChatSession(
                    chat_id="oc_ms_chat",
                    workspace_name="demo",
                    doc_alias="diary",
                    agy_conversation_id=ms_cid,
                    updated_at=iso_utc(),
                )
            )
            await orch.handle_message(
                _make_p2p_msg(
                    f"MULTISTEP_SYNC_DEDUP:{tpath}",
                    event_id="ev_ms1",
                    message_id="om_ms1",
                    chat_id="oc_ms_chat",
                )
            )
            final_md = _extract_card_markdown(fake_feishu_client.updated_cards[-1]["card"])
            assert final_md.count("All tests passed cleanly!") == 1

            # Verify warm session is open, then `/new` evicts warm session while keeping ACP alive!
            client = pool.get_existing_client("agy")
            assert client is not None and client.is_alive
            assert client.is_session_open(ms_cid)

            await orch.handle_message(
                _make_p2p_msg(
                    "/new",
                    event_id="ev_ms_new",
                    message_id="om_ms_new",
                    chat_id="oc_ms_chat",
                )
            )
            assert client.is_alive
            assert not client.is_session_open(ms_cid)
            assert "oc_ms_chat" not in orch._prompt_slim_states

            # Verify `/conv attach` invalidates an already-warm ACP session so external disk edits reload!
            await orch.handle_message(
                _make_p2p_msg(
                    "warm up before attach",
                    event_id="ev_ms_warm",
                    message_id="om_ms_warm",
                    chat_id="oc_ms_chat",
                )
            )
            warm_sess = state_store.get_session("oc_ms_chat")
            assert warm_sess is not None and warm_sess.agy_conversation_id
            warm_cid = warm_sess.agy_conversation_id
            assert client.is_session_open(warm_cid)

            await orch._sync_acp_and_prompt_state_after_command(
                "oc_ms_chat",
                warm_sess,
                f"/conv attach {warm_cid}",
            )
            assert client.is_alive
            assert not client.is_session_open(warm_cid)
            assert "oc_ms_chat" not in orch._prompt_slim_states
        finally:
            await orch.stop()
