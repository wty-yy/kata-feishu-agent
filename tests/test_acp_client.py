"""Unit tests for the persistent Antigravity CLI ACP (`agy acp`) client and pool."""

from __future__ import annotations

import asyncio
import json
import os
import stat
import sys
from pathlib import Path

import pytest

from feishu_agent.agy.acp_client import AcpPromptHandle, AgyAcpClient, AgyAcpPool
from feishu_agent.bridge.orchestrator import TurnProgressTracker
from feishu_agent.config import Settings
from feishu_agent.exceptions import AgyExecutionError
from feishu_agent.models import AgyStreamEvent


def _write_fake_acp(tmp_path: Path, name: str, body: str) -> Path:
    """Create an executable Python script implementing a deterministic fake ACP stdio server."""
    script = tmp_path / name
    content = f"#!{sys.executable}\nimport json, os, signal, sys, time\n{body}\n"
    script.write_text(content, encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return script


_FULL_FAKE_ACP_SERVER = """
def emit(obj):
    sys.stdout.write(json.dumps(obj) + "\\n")
    sys.stdout.flush()

active_prompts = {}
session_counter = 0
closed_sessions = []

for raw_line in sys.stdin:
    line = raw_line.strip()
    if not line:
        continue
    msg = json.loads(line)
    req_id = msg.get("id")
    method = msg.get("method")
    params = msg.get("params") or {}

    if method == "initialize":
        emit({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": params.get("protocolVersion", 1),
                "agentInfo": {"name": "Fake ACP", "version": "1.6.1"},
            },
        })
    elif method == "session/new":
        session_counter += 1
        sid = f"sess-new-{session_counter}"
        emit({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"sessionId": sid},
        })
    elif method == "session/resume":
        sid = params.get("sessionId", "")
        if sid == "missing-conv":
            emit({
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32004, "message": f"Session not found: {sid}"},
            })
        else:
            emit({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"sessionId": sid},
            })
    elif method == "session/fork":
        sid = params.get("sessionId", "")
        if sid == "missing-conv":
            emit({
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32004, "message": f"Session not found: {sid}"},
            })
        elif sid == "same-id-bug":
            emit({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"sessionId": sid},
            })
        else:
            session_counter += 1
            emit({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"sessionId": f"sess-fork-{session_counter}-{sid[:8]}"},
            })
    elif method == "session/set_mode":
        if params.get("modeId") == "bad-mode":
            emit({
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": "Unsupported mode: bad-mode"},
            })
        else:
            emit({"jsonrpc": "2.0", "id": req_id, "result": {}})
    elif method == "session/set_model":
        if params.get("modelId") == "bad-model":
            emit({
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": "Unsupported model: bad-model"},
            })
        else:
            emit({"jsonrpc": "2.0", "id": req_id, "result": {}})
    elif method == "session/close":
        closed_sessions.append(params.get("sessionId"))
        emit({"jsonrpc": "2.0", "id": req_id, "result": {}})
    elif method == "session/cancel":
        sid = params.get("sessionId")
        prev_id = active_prompts.pop(sid, None)
        if prev_id is not None:
            emit({
                "jsonrpc": "2.0",
                "id": prev_id,
                "result": {"stopReason": "cancelled"},
            })
    elif method == "session/prompt":
        sid = params.get("sessionId")
        blocks = params.get("prompt") or []
        text = blocks[0].get("text", "") if blocks else ""

        # Simulate native ACP FinishSteer handoff when another prompt is already parked.
        prev_id = active_prompts.pop(sid, None)
        if prev_id is not None:
            emit({
                "jsonrpc": "2.0",
                "id": prev_id,
                "result": {"stopReason": "end_turn", "usage": {"inputTokens": 100, "outputTokens": 20}},
            })

        if text == "CRASH_NOW":
            sys.stderr.write("fatal backend crash\\n")
            sys.stderr.flush()
            sys.exit(42)

        if text == "CHECK_ENV":
            leaked = sorted(k for k in os.environ if k.upper().startswith(("FEISHU_", "LARK_")))
            payload = json.dumps({"leaked": leaked, "safe": os.environ.get("ACP_SAFE_MARKER")})
            emit({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sid,
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": payload},
                    },
                },
            })
            emit({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
            continue

        if text == "PARK_SWARM":
            active_prompts[sid] = req_id
            emit({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sid,
                    "update": {
                        "sessionUpdate": "agent_thought_chunk",
                        "content": {"type": "text", "text": "SECRET_COT"},
                    },
                },
            })
            emit({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sid,
                    "update": {
                        "sessionUpdate": "tool_call",
                        "toolCallId": "call_swarm_1",
                        "title": "Run swarm",
                        "status": "in_progress",
                        "rawInput": {"action": "add", "name": "worker-1", "workspace": "share"},
                    },
                },
            })
            emit({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sid,
                    "update": {
                        "sessionUpdate": "tool_call_update",
                        "toolCallId": "call_swarm_1",
                        "status": "completed",
                    },
                },
            })
            emit({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sid,
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": "Swarm started."},
                    },
                },
            })
            emit({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sid,
                    "update": {
                        "sessionUpdate": "usage_update",
                        "used": 12000,
                        "size": 1048576,
                        "_meta": {
                            "antigravity": {
                                "turnUsage": {"inputTokens": 11500, "outputTokens": 500}
                            }
                        },
                    },
                },
            })
            # Intentionally stay parked without responding to req_id yet.
            continue

        if text == "FOLLOWUP_COMPLETE":
            emit({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sid,
                    "update": {
                        "sessionUpdate": "tool_call",
                        "toolCallId": "call_file_1",
                        "title": "File /tmp/ws/plan.json",
                        "status": "in_progress",
                        "rawInput": {"Path": "/tmp/ws/plan.json", "Content": "{}"},
                    },
                },
            })
            emit({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sid,
                    "update": {
                        "sessionUpdate": "tool_call_update",
                        "toolCallId": "call_file_1",
                        "status": "failed",
                        "error": "disk full",
                    },
                },
            })
            emit({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sid,
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": "ALPHA_"},
                    },
                },
            })
            emit({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sid,
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": "OK"},
                    },
                },
            })
            emit({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "stopReason": "end_turn",
                    "usage": {"inputTokens": 200, "outputTokens": 40, "totalTokens": 240},
                },
            })
            continue

        emit({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": sid,
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": f"ECHO:{text}"},
                },
            },
        })
        emit({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"stopReason": "end_turn"},
        })
"""


class TestAgyAcpClientCommand:
    def test_build_command_flags_and_deduplicated_add_dirs(
        self,
        test_settings: Settings,
        tmp_path: Path,
    ) -> None:
        dir_a = tmp_path / "dir_a"
        dir_b = tmp_path / "dir_b"
        dir_a.mkdir()
        dir_b.mkdir()

        test_settings.agy.sandbox = True
        test_settings.agy.dangerously_skip_permissions = True
        test_settings.agy.add_dirs = [str(dir_a), str(dir_b), str(dir_a), ""]

        client = AgyAcpClient(test_settings, binary="agy2")
        cmd = client.build_command()
        assert cmd[:4] == ["agy2", "acp", "--sandbox", "--dangerously-skip-permissions"]
        add_dirs = [cmd[i + 1] for i, tok in enumerate(cmd) if tok == "--add-dir"]
        assert add_dirs == [str(dir_a.resolve()), str(dir_b.resolve())]

    def test_build_command_omits_optional_flags_and_honors_override(
        self,
        test_settings: Settings,
    ) -> None:
        test_settings.agy.sandbox = False
        test_settings.agy.dangerously_skip_permissions = False
        test_settings.agy.add_dirs = []

        client = AgyAcpClient(test_settings)
        assert client.build_command() == ["agy", "acp"]

        overridden = AgyAcpClient(test_settings, command_override=["/usr/bin/env", "fake-acp"])
        assert overridden.build_command() == ["/usr/bin/env", "fake-acp"]


class TestAgyAcpClientLifecycleAndProtocol:
    async def test_start_idempotent_env_sanitized_and_open_resume_fallback(
        self,
        tmp_path: Path,
        tmp_workspace: Path,
        test_settings: Settings,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("FEISHU_APP_SECRET", "top_secret")
        monkeypatch.setenv("LARK_TOKEN", "lark_secret")
        monkeypatch.setenv("ACP_SAFE_MARKER", "ok_safe")

        fake_bin = _write_fake_acp(tmp_path, "fake_acp.py", _FULL_FAKE_ACP_SERVER)
        client = AgyAcpClient(test_settings, binary=str(fake_bin), command_override=[str(fake_bin)])
        try:
            assert not client.is_alive
            await client.start()
            assert client.is_alive
            # Second start is idempotent and keeps the same process.
            first_proc = client._proc
            await client.start()
            assert client._proc is first_proc

            # Existing session resumes cleanly; unsupported mode/model warn without crashing.
            resumed_sid = await client.open_session(
                cwd=tmp_workspace,
                conversation_id="existing-conv-1",
                mode="bad-mode",
                model="bad-model",
            )
            assert resumed_sid == "existing-conv-1"
            assert client.active_session_count == 1

            # Verify env secrets were stripped inside ACP subprocess.
            handle = await client.send_prompt(resumed_sid, "CHECK_ENV")
            result = await asyncio.wait_for(handle.future, timeout=5.0)
            assert result["stopReason"] == "end_turn"
            env_info = json.loads(handle.response_text)
            assert env_info == {"leaked": [], "safe": "ok_safe"}

            # Missing conversation_id falls back cleanly to session/new.
            fallback_sid = await client.open_session(
                cwd=tmp_workspace,
                conversation_id="missing-conv",
                mode="accept-edits",
                model="gemini-4-neon-medium",
            )
            assert fallback_sid == "sess-new-1"
            assert client.active_session_count == 2

            await client.close_session(resumed_sid)
            assert client.active_session_count == 1
            await client.close_session(fallback_sid)
            assert client.active_session_count == 0
        finally:
            await client.stop()
            assert not client.is_alive

    async def test_mid_swarm_steer_handoff_and_stream_event_translation(
        self,
        tmp_path: Path,
        tmp_workspace: Path,
        test_settings: Settings,
    ) -> None:
        fake_bin = _write_fake_acp(tmp_path, "fake_acp_swarm.py", _FULL_FAKE_ACP_SERVER)
        client = AgyAcpClient(test_settings, command_override=[str(fake_bin)])

        events_turn1: list[AgyStreamEvent] = []
        events_turn2: list[AgyStreamEvent] = []
        turn1_parked = asyncio.Event()

        async def on_ev1(ev: AgyStreamEvent) -> None:
            await asyncio.sleep(0)
            events_turn1.append(ev)
            if ev.step_type == "usage_update":
                turn1_parked.set()

        def on_ev2(ev: AgyStreamEvent) -> None:
            events_turn2.append(ev)

        try:
            sid = await client.open_session(cwd=tmp_workspace, mode="accept-edits")
            h1: AcpPromptHandle = await client.send_prompt(sid, "PARK_SWARM", on_event=on_ev1)
            await asyncio.wait_for(turn1_parked.wait(), timeout=5.0)

            assert not h1.future.done()
            assert not h1.handed_off
            assert h1.response_text == "Swarm started."
            assert h1.usage["inputTokens"] == 11500
            assert h1.usage["used"] == 12000

            # Verify Turn 1 event translation & TurnProgressTracker integration.
            assert [e.event_type for e in events_turn1] == [
                "status",       # agent_thought_chunk (CoT hidden)
                "tool_call",    # Run swarm in_progress
                "tool_result",  # Run swarm completed
                "text_delta",   # agent_message_chunk
                "status",       # usage_update
            ]
            assert all("SECRET_COT" not in e.text for e in events_turn1)
            assert events_turn1[0].step_type == "thinking"
            assert events_turn1[0].text == "思考中..."
            assert "swarm" in events_turn1[1].text
            assert "新增成员 @worker-1 [share]" in events_turn1[1].text
            assert events_turn1[1].raw["step_update"]["step_index"] == events_turn1[2].raw["step_update"]["step_index"]
            assert events_turn1[4].step_type == "usage_update"
            assert events_turn1[4].text == ""

            tracker1 = TurnProgressTracker()
            for ev in events_turn1:
                tracker1.on_event(ev)
            assert tracker1.total_tool_calls == 1
            assert tracker1.completed_count == 1
            assert tracker1.active_count == 0

            # Send follow-up prompt while h1 is parked -> native ACP steer handoff!
            h2 = await client.send_prompt(sid, "FOLLOWUP_COMPLETE", on_event=on_ev2)
            assert h1.handed_off is True

            res1 = await asyncio.wait_for(h1.future, timeout=5.0)
            res2 = await asyncio.wait_for(h2.future, timeout=5.0)
            assert res1["stopReason"] == "end_turn"
            assert res2["stopReason"] == "end_turn"
            assert h2.response_text == "ALPHA_OK"
            assert h2.usage["totalTokens"] == 240
            # Turn 2 updates were routed exclusively to h2, not h1.
            assert h1.response_text == "Swarm started."

            # Verify File tool_call (write_file) + failed tool_call_update translation.
            assert [e.event_type for e in events_turn2] == [
                "tool_call",
                "tool_result",
                "text_delta",
                "text_delta",
            ]
            assert events_turn2[0].raw["step_update"]["tool_name"] == "write_file"
            assert "ws/plan.json" in events_turn2[0].text
            assert events_turn2[1].state == "ERROR"
            assert events_turn2[1].raw["step_update"]["tool_info"]["error"] == "disk full"
        finally:
            await client.stop()

    async def test_cancel_session_resolves_prompt_with_cancelled(
        self,
        tmp_path: Path,
        tmp_workspace: Path,
        test_settings: Settings,
    ) -> None:
        fake_bin = _write_fake_acp(tmp_path, "fake_acp_cancel.py", _FULL_FAKE_ACP_SERVER)
        client = AgyAcpClient(test_settings, command_override=[str(fake_bin)])
        parked = asyncio.Event()

        def on_ev(ev: AgyStreamEvent) -> None:
            if ev.step_type == "usage_update":
                parked.set()

        try:
            sid = await client.open_session(cwd=tmp_workspace)
            handle = await client.send_prompt(sid, "PARK_SWARM", on_event=on_ev)
            await asyncio.wait_for(parked.wait(), timeout=5.0)

            await client.cancel_session(sid)
            res = await asyncio.wait_for(handle.future, timeout=5.0)
            assert res["stopReason"] == "cancelled"
        finally:
            await client.stop()

    async def test_process_crash_fails_pending_futures_and_marks_dead(
        self,
        tmp_path: Path,
        tmp_workspace: Path,
        test_settings: Settings,
    ) -> None:
        fake_bin = _write_fake_acp(tmp_path, "fake_acp_crash.py", _FULL_FAKE_ACP_SERVER)
        client = AgyAcpClient(test_settings, command_override=[str(fake_bin)])
        try:
            sid = await client.open_session(cwd=tmp_workspace)
            handle = await client.send_prompt(sid, "CRASH_NOW")
            with pytest.raises(AgyExecutionError, match="exited unexpectedly"):
                await asyncio.wait_for(handle.future, timeout=5.0)
            assert not client.is_alive
            assert client.active_session_count == 0
        finally:
            await client.stop()

    async def test_stop_escalates_sigkill_and_fails_pending_prompt(
        self,
        tmp_path: Path,
        tmp_workspace: Path,
        test_settings: Settings,
    ) -> None:
        pid_file = tmp_path / "stubborn_acp.pid"
        stubborn = _write_fake_acp(
            tmp_path,
            "fake_acp_stubborn.py",
            f"""
signal.signal(signal.SIGTERM, signal.SIG_IGN)
with open({str(pid_file)!r}, "w") as f:
    f.write(str(os.getpid()))
for raw in sys.stdin:
    msg = json.loads(raw)
    if msg.get("method") == "initialize":
        print(json.dumps({{"jsonrpc": "2.0", "id": msg["id"], "result": {{"protocolVersion": 1}}}}), flush=True)
    elif msg.get("method") == "session/new":
        print(json.dumps({{"jsonrpc": "2.0", "id": msg["id"], "result": {{"sessionId": "s-stubborn"}}}}), flush=True)
    elif msg.get("method") == "session/prompt":
        time.sleep(30)
""",
        )
        client = AgyAcpClient(test_settings, command_override=[str(stubborn)])
        client._terminate_grace_seconds = 0.2

        sid = await client.open_session(cwd=tmp_workspace)
        handle = await client.send_prompt(sid, "hang forever")
        await client.stop()

        assert not client.is_alive
        assert handle.future.done()
        with pytest.raises(AgyExecutionError, match="stopped"):
            handle.future.result()

        pid = int(pid_file.read_text(encoding="utf-8").strip())
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)

    async def test_callback_exception_does_not_kill_reader_loop(
        self,
        tmp_path: Path,
        tmp_workspace: Path,
        test_settings: Settings,
    ) -> None:
        fake_bin = _write_fake_acp(tmp_path, "fake_acp_cb_err.py", _FULL_FAKE_ACP_SERVER)
        client = AgyAcpClient(test_settings, command_override=[str(fake_bin)])

        def bad_cb(_ev: AgyStreamEvent) -> None:
            raise RuntimeError("boom in callback")

        try:
            sid = await client.open_session(cwd=tmp_workspace)
            handle = await client.send_prompt(sid, "hello", on_event=bad_cb)
            res = await asyncio.wait_for(handle.future, timeout=5.0)
            assert res["stopReason"] == "end_turn"
            assert handle.response_text == "ECHO:hello"
            assert client.is_alive
        finally:
            await client.stop()


class TestAgyAcpPool:
    async def test_multi_account_isolation_auto_respawn_and_idle_eviction(
        self,
        tmp_path: Path,
        tmp_workspace: Path,
        test_settings: Settings,
    ) -> None:
        fake_bin = _write_fake_acp(tmp_path, "fake_acp_pool.py", _FULL_FAKE_ACP_SERVER)
        created: list[tuple[str, AgyAcpClient]] = []

        def factory(settings: Settings, binary: str) -> AgyAcpClient:
            c = AgyAcpClient(settings, binary=binary, command_override=[str(fake_bin)])
            created.append((binary, c))
            return c

        pool = AgyAcpPool(test_settings, client_factory=factory)
        try:
            # 1. Separate binaries spawn isolated ACP clients.
            c1 = await pool.get_client("agy")
            c1_again = await pool.get_client("agy")
            c2 = await pool.get_client("agy2")
            assert c1 is c1_again
            assert c1 is not c2
            assert c1.binary == "agy"
            assert c2.binary == "agy2"
            assert len(created) == 2

            # 2. Release keeps client alive while another session remains open; stops when count == 0.
            s1 = await c1.open_session(cwd=tmp_workspace)
            s2 = await c1.open_session(cwd=tmp_workspace)
            assert c1.active_session_count == 2

            await pool.release_session("agy", s1)
            assert c1.is_alive
            assert c1.active_session_count == 1

            await pool.release_session("agy", s2)
            assert not c1.is_alive
            assert c1.active_session_count == 0

            # 3. Dead/evicted client automatically respawns on next get_client.
            c1_reborn = await pool.get_client("agy")
            assert c1_reborn is not c1
            assert c1_reborn.is_alive

            # 4. Crashed client on agy2 is detected and respawned automatically.
            s_crash = await c2.open_session(cwd=tmp_workspace)
            crash_handle = await c2.send_prompt(s_crash, "CRASH_NOW")
            with pytest.raises(AgyExecutionError):
                await asyncio.wait_for(crash_handle.future, timeout=5.0)
            assert not c2.is_alive

            c2_reborn = await pool.get_client("agy2")
            assert c2_reborn is not c2
            assert c2_reborn.is_alive
        finally:
            await pool.stop_all()
            for _name, client in created:
                assert not client.is_alive

    async def test_fork_session_and_pool_lifecycle(
        self,
        tmp_path: Path,
        tmp_workspace: Path,
        test_settings: Settings,
    ) -> None:
        fake_bin = _write_fake_acp(tmp_path, "fake_acp_fork.py", _FULL_FAKE_ACP_SERVER)
        created: list[tuple[str, AgyAcpClient]] = []

        def factory(settings: Settings, binary: str) -> AgyAcpClient:
            c = AgyAcpClient(settings, binary=binary, command_override=[str(fake_bin)])
            created.append((binary, c))
            return c

        pool = AgyAcpPool(test_settings, client_factory=factory)
        try:
            # 1. Idle fork succeeds and evicts/stops the ACP subprocess cleanly afterwards.
            forked_1 = await pool.fork_conversation(
                conversation_id="parent-conv-1234",
                cwd=tmp_workspace,
                binary="agy2",
            )
            assert forked_1.startswith("sess-fork-")
            assert forked_1 != "parent-conv-1234"
            assert len(created) == 1
            assert not created[0][1].is_alive

            # 2. Forking while another session is active on the same binary keeps that client alive.
            active_client = await pool.get_client("agy2")
            swarm_sid = await active_client.open_session(cwd=tmp_workspace)
            assert active_client.active_session_count == 1

            forked_2 = await pool.fork_conversation(
                conversation_id="parent-conv-5678",
                cwd=tmp_workspace,
                binary="agy2",
            )
            assert forked_2.startswith("sess-fork-")
            assert active_client.is_alive
            assert active_client.active_session_count == 1
            assert swarm_sid in active_client._open_sessions

            # 3. Failed fork on a freshly spawned idle client still cleans up and evicts it.
            with pytest.raises(AgyExecutionError, match="Session not found"):
                await pool.fork_conversation(
                    conversation_id="missing-conv",
                    cwd=tmp_workspace,
                    binary="agy",
                )
            agy_clients = [c for b, c in created if b == "agy"]
            assert len(agy_clients) == 1
            assert not agy_clients[0].is_alive

            # 4. Rejects empty conversation_id or broken server returning identical sessionId.
            with pytest.raises(AgyExecutionError, match="non-empty"):
                await pool.fork_conversation(
                    conversation_id="",
                    cwd=tmp_workspace,
                    binary="agy2",
                )
            with pytest.raises(AgyExecutionError, match="same sessionId"):
                await pool.fork_conversation(
                    conversation_id="same-id-bug",
                    cwd=tmp_workspace,
                    binary="agy2",
                )
            # Active swarm session on agy2 remains undisturbed even after a fork error!
            assert active_client.is_alive
            assert active_client.active_session_count == 1
        finally:
            await pool.stop_all()
            for _name, client in created:
                assert not client.is_alive
