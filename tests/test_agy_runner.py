"""Unit and live integration tests for the headless `agy` runner and prompt builder."""

from __future__ import annotations

import asyncio
import json
import os
import stat
import sys
from pathlib import Path
from typing import Any

import pytest

from feishu_agent.agy import (
    AgyRunner,
    PromptBuilder,
    build_sanitized_env,
    parse_stream_json_line,
)
from feishu_agent.config import Settings
from feishu_agent.exceptions import AgyCancelledError, AgyExecutionError, AgyTimeoutError
from feishu_agent.models import AgyStreamEvent, AttachmentRef
from feishu_agent.protocols import AgyRunnerProtocol


def _write_fake_agy(tmp_path: Path, name: str, body: str) -> Path:
    """Create an executable Python script mimicking the `agy` CLI binary."""
    script = tmp_path / name
    content = f"#!{sys.executable}\nimport json, os, signal, sys, time\n{body}\n"
    script.write_text(content, encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return script


# ---------------------------------------------------------------------------
# parse_stream_json_line tests
# ---------------------------------------------------------------------------


class TestParseStreamJsonLine:
    def test_ignores_blank_and_non_json_noise(self) -> None:
        assert parse_stream_json_line("") is None
        assert parse_stream_json_line("   \n\t  ") is None
        assert parse_stream_json_line("Starting sandbox...") is None
        assert parse_stream_json_line("[1, 2, 3]") is None
        assert parse_stream_json_line('"just a string"') is None
        assert parse_stream_json_line('{"no_event_key": true}') is None

    def test_parses_init_event(self) -> None:
        line = json.dumps(
            {
                "event": "init",
                "conversation_id": "conv-123",
                "init": {"cwd": "/tmp/ws", "tools": ["read_file"], "permission_mode": "auto"},
            }
        )
        ev = parse_stream_json_line(line)
        assert ev is not None
        assert ev.event_type == "init"
        assert ev.conversation_id == "conv-123"
        assert ev.raw["init"]["permission_mode"] == "auto"

    def test_parses_step_update_text_delta_active_and_done(self) -> None:
        active_line = json.dumps(
            {
                "event": "step_update",
                "step_update": {
                    "conversation_id": "conv-123",
                    "step_index": 1,
                    "state": "ACTIVE",
                    "step_type": "agent_response",
                    "text_delta": "Hello ",
                },
            }
        )
        done_line = json.dumps(
            {
                "event": "step_update",
                "step_update": {
                    "conversation_id": "conv-123",
                    "step_index": 1,
                    "state": "DONE",
                    "step_type": "agent_response",
                    "text_delta": "\n",
                    "duration_seconds": 5.04,
                    "usage": {"input_tokens": 10},
                },
            }
        )
        ev1 = parse_stream_json_line(active_line)
        assert ev1 is not None
        assert ev1.event_type == "text_delta"
        assert ev1.text == "Hello "
        assert ev1.step_type == "agent_response"
        assert ev1.state == "ACTIVE"
        assert ev1.conversation_id == "conv-123"

        ev2 = parse_stream_json_line(done_line)
        assert ev2 is not None
        assert ev2.event_type == "text_delta"
        assert ev2.text == "\n"
        assert ev2.state == "DONE"

    def test_parses_tool_call_and_tool_result_steps(self) -> None:
        call_line = json.dumps(
            {
                "event": "step_update",
                "step_update": {
                    "conversation_id": "conv-tool",
                    "step_type": "tool_call",
                    "state": "ACTIVE",
                    "tool_name": "mcp_feishu-docs_read_doc",
                    "summary": "Reading diary doc",
                },
            }
        )
        result_line = json.dumps(
            {
                "event": "step_update",
                "step_update": {
                    "conversation_id": "conv-tool",
                    "step_type": "tool_result",
                    "state": "DONE",
                    "tool_result": {"name": "read_doc", "status": "ok"},
                },
            }
        )
        use_line = json.dumps(
            {
                "event": "step_update",
                "step_update": {
                    "conversation_id": "conv-tool",
                    "step_type": "tool_use",
                    "state": "ACTIVE",
                    "name": "list_docs",
                },
            }
        )

        ev_call = parse_stream_json_line(call_line)
        assert ev_call is not None
        assert ev_call.event_type == "tool_call"
        assert "mcp_feishu-docs_read_doc" in ev_call.text
        assert "Reading diary doc" in ev_call.text

        ev_res = parse_stream_json_line(result_line)
        assert ev_res is not None
        assert ev_res.event_type == "tool_result"
        assert "read_doc" in ev_res.text

        ev_use = parse_stream_json_line(use_line)
        assert ev_use is not None
        assert ev_use.event_type == "tool_call"
        assert ev_use.text == "list_docs"

    def test_parses_real_agy_tool_info_active_done_and_humanizes_agent_response(self) -> None:
        agent_done = json.dumps(
            {
                "event": "step_update",
                "step_update": {
                    "conversation_id": "conv-real",
                    "step_index": 1,
                    "state": "DONE",
                    "step_type": "agent_response",
                    "duration_seconds": 5.9,
                },
            }
        )
        ev_agent = parse_stream_json_line(agent_done)
        assert ev_agent is not None
        assert ev_agent.event_type == "status"
        assert "agent_response" not in ev_agent.text
        assert "规划" in ev_agent.text

        tool_active = json.dumps(
            {
                "event": "step_update",
                "step_update": {
                    "conversation_id": "conv-real",
                    "step_index": 2,
                    "state": "ACTIVE",
                    "step_type": "tool",
                    "tool_name": "run_command",
                    "tool_info": {
                        "name": "run_command",
                        "parameters": {"CommandLine": "ssh gpu-node-a nvidia-smi"},
                    },
                },
            }
        )
        ev_active = parse_stream_json_line(tool_active)
        assert ev_active is not None
        assert ev_active.event_type == "tool_call"
        assert "run_command" in ev_active.text
        assert "ssh gpu-node-a nvidia-smi" in ev_active.text

        tool_done = json.dumps(
            {
                "event": "step_update",
                "step_update": {
                    "conversation_id": "conv-real",
                    "step_index": 2,
                    "state": "DONE",
                    "step_type": "tool",
                    "tool_name": "run_command",
                    "duration_seconds": 0.54,
                    "tool_info": {
                        "name": "run_command",
                        "parameters": {"CommandLine": "ssh gpu-node-a nvidia-smi"},
                        "output": "ok",
                    },
                },
            }
        )
        ev_done = parse_stream_json_line(tool_done)
        assert ev_done is not None
        assert ev_done.event_type == "tool_result"

        mcp_active = json.dumps(
            {
                "event": "step_update",
                "step_update": {
                    "conversation_id": "conv-real",
                    "step_index": 3,
                    "state": "ACTIVE",
                    "step_type": "tool",
                    "tool_name": "call_mcp_tool",
                    "tool_info": {
                        "name": "call_mcp_tool",
                        "parameters": {
                            "ServerName": "feishu-docs",
                            "ToolName": "send_image_to_chat",
                            "Arguments": json.dumps({"local_image_path": "/home/tester/workspace/notes/plot.png"}),
                        },
                    },
                },
            }
        )
        ev_mcp = parse_stream_json_line(mcp_active)
        assert ev_mcp is not None
        assert ev_mcp.event_type == "tool_call"
        assert "feishu-docs/send_image_to_chat" in ev_mcp.text
        assert "notes/plot.png" in ev_mcp.text

    def test_parses_status_step_updates(self) -> None:
        thinking_line = json.dumps(
            {
                "event": "step_update",
                "step_update": {
                    "conversation_id": "conv-1",
                    "step_type": "thinking",
                    "state": "ACTIVE",
                },
            }
        )
        user_input_line = json.dumps(
            {
                "event": "step_update",
                "step_update": {
                    "conversation_id": "conv-1",
                    "step_type": "user_input",
                    "state": "DONE",
                },
            }
        )
        system_msg_line = json.dumps(
            {
                "event": "step_update",
                "step_update": {
                    "conversation_id": "conv-1",
                    "step_type": "system_message",
                    "state": "DONE",
                },
            }
        )

        ev1 = parse_stream_json_line(thinking_line)
        assert ev1 is not None
        assert ev1.event_type == "status"
        assert ev1.step_type == "thinking"

        ev2 = parse_stream_json_line(user_input_line)
        assert ev2 is not None
        assert ev2.event_type == "status"
        assert ev2.step_type == "user_input"
        assert ev2.text == ""

        ev3 = parse_stream_json_line(system_msg_line)
        assert ev3 is not None
        assert ev3.event_type == "status"
        assert ev3.step_type == "system_message"
        assert ev3.text == ""

        from feishu_agent.bridge.orchestrator import TurnProgressTracker

        tracker = TurnProgressTracker()
        tracker.on_event(ev1)
        prev_status = tracker.status_line
        assert tracker.on_event(ev3) is False
        assert tracker.status_line == prev_status

    def test_thinking_step_with_text_delta_emits_status_not_text_delta(self) -> None:
        for step_type in ("thinking", "THINKING", "model_thinking_delta"):
            line = json.dumps(
                {
                    "event": "step_update",
                    "step_update": {
                        "conversation_id": "conv-think",
                        "step_type": step_type,
                        "state": "ACTIVE",
                        "text_delta": "INTERNAL_CHAIN_OF_THOUGHT",
                    },
                }
            )
            ev = parse_stream_json_line(line)
            assert ev is not None
            assert ev.event_type == "status"
            assert ev.step_type == step_type
            assert ev.state == "ACTIVE"
            assert ev.conversation_id == "conv-think"
            assert "INTERNAL_CHAIN_OF_THOUGHT" not in ev.text

    def test_parses_result_and_error_events(self) -> None:
        result_obj = {
            "conversation_id": "conv-final",
            "status": "SUCCESS",
            "response": "All done!",
            "duration_seconds": 6.72,
            "num_turns": 2,
            "usage": {"input_tokens": 100, "output_tokens": 25},
        }
        ev_res = parse_stream_json_line(json.dumps({"event": "result", "result": result_obj}))
        assert ev_res is not None
        assert ev_res.event_type == "result"
        assert ev_res.conversation_id == "conv-final"
        assert ev_res.text == "All done!"
        assert ev_res.raw == result_obj

        ev_err = parse_stream_json_line(
            json.dumps(
                {
                    "event": "error",
                    "conversation_id": "conv-err",
                    "error": {"message": "Rate limit exceeded"},
                }
            )
        )
        assert ev_err is not None
        assert ev_err.event_type == "error"
        assert ev_err.conversation_id == "conv-err"
        assert ev_err.text == "Rate limit exceeded"

        ev_err_str = parse_stream_json_line(
            json.dumps({"event": "error", "error": "Unexpected failure"})
        )
        assert ev_err_str is not None
        assert ev_err_str.event_type == "error"
        assert ev_err_str.text == "Unexpected failure"


# ---------------------------------------------------------------------------
# build_sanitized_env tests
# ---------------------------------------------------------------------------


class TestBuildSanitizedEnv:
    def test_strips_prefixes_case_insensitively_and_preserves_others(self) -> None:
        original = {
            "PATH": "/usr/bin:/bin",
            "HOME": "/home/tester",
            "FEISHU_APP_ID": "cli_secret",
            "feishu_app_secret": "sec_secret",
            "Feishu_Encrypt_Key": "enc_123",
            "LARK_TOKEN": "lark_secret",
            "lark_webhook": "https://hook",
            "OTHER_SAFE_VAR": "keep-me",
        }
        snapshot = dict(original)
        sanitized = build_sanitized_env(original, ["FEISHU_", "LARK_"])

        assert original == snapshot  # Never mutates input mapping.
        assert sanitized == {
            "PATH": "/usr/bin:/bin",
            "HOME": "/home/tester",
            "OTHER_SAFE_VAR": "keep-me",
        }

    def test_handles_empty_prefix_list_safely(self) -> None:
        env = {"A": "1", "FEISHU_X": "2"}
        assert build_sanitized_env(env, []) == env
        assert build_sanitized_env(env, [""]) == env


# ---------------------------------------------------------------------------
# AgyRunner.build_command tests
# ---------------------------------------------------------------------------


class TestBuildCommand:
    def test_implements_protocol_and_builds_all_flags(self, test_settings: Settings) -> None:
        test_settings.agy.model = "default-model"
        test_settings.agy.effort = "high"
        runner = AgyRunner(test_settings)
        assert isinstance(runner, AgyRunnerProtocol)

        cmd = runner.build_command(
            prompt="Summarize diary",
            conversation_id="conv-abc",
            model="override-model",
        )
        assert cmd[0] == "agy"
        assert "--sandbox" in cmd
        assert cmd[cmd.index("--mode") + 1] == "auto"
        assert cmd[cmd.index("--output-format") + 1] == "stream-json"
        assert cmd[cmd.index("--print-timeout") + 1] == "60s"
        assert "--disable-slash-commands" in cmd

        settings_json = json.loads(cmd[cmd.index("--settings") + 1])
        assert settings_json == {"permissions": {"allow": ["mcp(feishu-docs/*)"]}}

        assert cmd[cmd.index("--conversation") + 1] == "conv-abc"
        assert cmd[cmd.index("--model") + 1] == "override-model"
        assert cmd[cmd.index("--effort") + 1] == "high"
        assert cmd[-2:] == ["-p", "Summarize diary"]

    def test_omits_optional_flags_when_disabled_or_unset(self, test_settings: Settings) -> None:
        test_settings.agy.sandbox = False
        test_settings.agy.disable_slash_commands = False
        test_settings.agy.model = ""
        test_settings.agy.effort = ""
        runner = AgyRunner(test_settings)

        cmd = runner.build_command(prompt="Hello")
        assert "--sandbox" not in cmd
        assert "--disable-slash-commands" not in cmd
        assert "--conversation" not in cmd
        assert "--model" not in cmd
        assert "--effort" not in cmd
        assert cmd[-2:] == ["-p", "Hello"]

    def test_falls_back_to_configured_model(self, test_settings: Settings) -> None:
        test_settings.agy.model = "configured-model"
        runner = AgyRunner(test_settings)
        cmd = runner.build_command(prompt="Hi")
        assert cmd[cmd.index("--model") + 1] == "configured-model"

    def test_default_agy_config_disables_sandbox_for_full_local_debugging(
        self,
        test_settings: Settings,
    ) -> None:
        from feishu_agent.config import AgyConfig

        default_cfg = AgyConfig()
        assert default_cfg.sandbox is False
        assert default_cfg.mode == "accept-edits"
        assert default_cfg.dangerously_skip_permissions is True
        assert default_cfg.allow_all_local_files is True
        assert default_cfg.timeout_seconds == 0

        default_settings = test_settings.model_copy(update={"agy": default_cfg})
        cmd = AgyRunner(default_settings).build_command(prompt="Debug VPS")
        assert "--sandbox" not in cmd
        assert cmd[cmd.index("--mode") + 1] == "accept-edits"
        assert "--dangerously-skip-permissions" in cmd
        assert cmd[cmd.index("--print-timeout") + 1] == "0s"

    def test_unrestricted_local_debug_flags_and_timeout_override(
        self,
        test_settings: Settings,
        tmp_path: Path,
    ) -> None:
        dir_a = tmp_path / "proj_a"
        dir_b = tmp_path / "proj_b"
        dir_a.mkdir()
        dir_b.mkdir()
        test_settings.agy.sandbox = False
        test_settings.agy.mode = ""
        test_settings.agy.dangerously_skip_permissions = True
        test_settings.agy.allow_all_local_files = True
        test_settings.agy.add_dirs = [str(dir_a), str(dir_b), str(dir_a)]
        test_settings.agy.extra_permission_allows = ["mcp(custom/*)", "read_file(*)"]
        runner = AgyRunner(test_settings)

        cmd = runner.build_command(prompt="Debug", timeout_seconds=900)
        assert "--sandbox" not in cmd
        assert "--mode" not in cmd
        assert "--dangerously-skip-permissions" in cmd
        assert cmd[cmd.index("--print-timeout") + 1] == "900s"

        add_dir_values = [cmd[i + 1] for i, tok in enumerate(cmd) if tok == "--add-dir"]
        assert add_dir_values == [str(dir_a.resolve()), str(dir_b.resolve())]

        settings_json = json.loads(cmd[cmd.index("--settings") + 1])
        allows = settings_json["permissions"]["allow"]
        assert allows == [
            "mcp(feishu-docs/*)",
            "read_file(*)",
            "write_file(*)",
            "command(*)",
            "read_url(*)",
            "execute_url(*)",
            "mcp(custom/*)",
        ]


# ---------------------------------------------------------------------------
# AgyRunner.run_turn subprocess tests (deterministic fake CLI)
# ---------------------------------------------------------------------------


class TestAgyRunnerSubprocess:
    async def test_streaming_sync_and_async_callbacks_and_result(
        self,
        tmp_path: Path,
        tmp_workspace: Path,
        test_settings: Settings,
    ) -> None:
        fake_bin = _write_fake_agy(
            tmp_path,
            "fake_agy_stream.py",
            """
print("non-json startup noise", flush=True)
print(json.dumps({"event": "init", "conversation_id": "conv-stream-1", "init": {"cwd": os.getcwd()}}), flush=True)
print(json.dumps({"event": "step_update", "step_update": {"conversation_id": "conv-stream-1", "step_index": 1, "state": "ACTIVE", "step_type": "tool_call", "tool_name": "read_doc"}}), flush=True)
print(json.dumps({"event": "step_update", "step_update": {"conversation_id": "conv-stream-1", "step_index": 1, "state": "DONE", "step_type": "tool_result", "tool_name": "read_doc"}}), flush=True)
print(json.dumps({"event": "step_update", "step_update": {"conversation_id": "conv-stream-1", "step_index": 2, "state": "ACTIVE", "step_type": "agent_response", "text_delta": "Hello "}}), flush=True)
print(json.dumps({"event": "step_update", "step_update": {"conversation_id": "conv-stream-1", "step_index": 2, "state": "DONE", "step_type": "agent_response", "text_delta": "Feishu!"}}), flush=True)
print("diagnostic warning", file=sys.stderr, flush=True)
print(json.dumps({"event": "result", "result": {"conversation_id": "conv-stream-1", "status": "SUCCESS", "response": "Hello Feishu!", "duration_seconds": 1.25, "num_turns": 1, "usage": {"total_tokens": 42}}}), flush=True)
""",
        )
        test_settings.agy.binary = str(fake_bin)
        runner = AgyRunner(test_settings)

        async_events: list[AgyStreamEvent] = []

        async def async_cb(ev: AgyStreamEvent) -> None:
            await asyncio.sleep(0)
            async_events.append(ev)

        res1 = await runner.run_turn(
            prompt="Hi",
            workspace_path=tmp_workspace,
            on_event=async_cb,
        )
        assert res1.conversation_id == "conv-stream-1"
        assert res1.status == "SUCCESS"
        assert res1.response == "Hello Feishu!"
        assert res1.duration_seconds == pytest.approx(1.25)
        assert res1.num_turns == 1
        assert res1.usage == {"total_tokens": 42}
        assert "diagnostic warning" in res1.stderr
        assert res1.returncode == 0
        assert [e.event_type for e in async_events] == [
            "init",
            "tool_call",
            "tool_result",
            "text_delta",
            "text_delta",
            "result",
        ]

        sync_events: list[AgyStreamEvent] = []
        res2 = await runner.run_turn(
            prompt="Hi",
            workspace_path=tmp_workspace,
            on_event=sync_events.append,
        )
        assert res2.response == "Hello Feishu!"
        assert len(sync_events) == 6

    async def test_falls_back_to_accumulated_deltas_when_result_response_empty(
        self,
        tmp_path: Path,
        tmp_workspace: Path,
        test_settings: Settings,
    ) -> None:
        fake_bin = _write_fake_agy(
            tmp_path,
            "fake_agy_delta_fallback.py",
            """
print(json.dumps({"event": "init", "conversation_id": "conv-fallback"}), flush=True)
print(json.dumps({"event": "step_update", "step_update": {"step_type": "thinking", "text_delta": "secret thought"}}), flush=True)
print(json.dumps({"event": "step_update", "step_update": {"step_type": "agent_response", "text_delta": "Part A "}}), flush=True)
print(json.dumps({"event": "step_update", "step_update": {"step_type": "agent_response", "text_delta": "Part B"}}), flush=True)
print(json.dumps({"event": "result", "result": {"conversation_id": "conv-fallback", "status": "SUCCESS", "response": ""}}), flush=True)
""",
        )
        test_settings.agy.binary = str(fake_bin)
        runner = AgyRunner(test_settings)

        events: list[AgyStreamEvent] = []
        result = await runner.run_turn(
            prompt="test",
            workspace_path=tmp_workspace,
            on_event=events.append,
        )
        assert result.conversation_id == "conv-fallback"
        assert result.response == "Part A Part B"
        # Thinking deltas must be downgraded to status events and never leak into text_delta.
        assert [e.event_type for e in events] == [
            "init",
            "status",
            "text_delta",
            "text_delta",
            "result",
        ]
        assert all("secret thought" not in e.text for e in events)

    async def test_handles_oversized_init_json_line_above_default_and_4mib_limit(
        self,
        tmp_path: Path,
        tmp_workspace: Path,
        test_settings: Settings,
    ) -> None:
        # Emit both a 256 KiB line (> default 64 KiB StreamReader limit) and a >4.2 MiB line.
        fake_bin = _write_fake_agy(
            tmp_path,
            "fake_agy_bigline.py",
            """
big_tools = ["tool_" + str(i) + "_" + ("x" * 200) for i in range(22000)]
print(json.dumps({"event": "init", "conversation_id": "conv-huge", "init": {"tools": big_tools}}), flush=True)
print(json.dumps({"event": "result", "result": {"conversation_id": "conv-huge", "status": "SUCCESS", "response": "Survived huge init line"}}), flush=True)
""",
        )
        test_settings.agy.binary = str(fake_bin)
        runner = AgyRunner(test_settings)

        seen_init: list[AgyStreamEvent] = []
        result = await runner.run_turn(
            prompt="big",
            workspace_path=tmp_workspace,
            on_event=lambda e: seen_init.append(e) if e.event_type == "init" else None,
        )
        assert result.conversation_id == "conv-huge"
        assert result.response == "Survived huge init line"
        assert len(seen_init) == 1
        assert len(seen_init[0].raw["init"]["tools"]) == 22000

    async def test_env_secrets_stripped_in_child_process(
        self,
        tmp_path: Path,
        tmp_workspace: Path,
        test_settings: Settings,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("FEISHU_APP_ID", "cli_should_not_leak")
        monkeypatch.setenv("feishu_app_secret", "sec_should_not_leak")
        monkeypatch.setenv("LARK_INTERNAL_TOKEN", "lark_should_not_leak")
        monkeypatch.setenv("AGY_SAFE_TEST_MARKER", "present_ok")

        fake_bin = _write_fake_agy(
            tmp_path,
            "fake_agy_env.py",
            """
leaked = sorted(k for k in os.environ if k.upper().startswith(("FEISHU_", "LARK_")))
payload = {"leaked": leaked, "safe": os.environ.get("AGY_SAFE_TEST_MARKER"), "cwd": os.getcwd()}
print(json.dumps({"event": "result", "result": {"conversation_id": "conv-env", "status": "SUCCESS", "response": json.dumps(payload)}}), flush=True)
""",
        )
        test_settings.agy.binary = str(fake_bin)
        runner = AgyRunner(test_settings)

        result = await runner.run_turn(prompt="check env", workspace_path=tmp_workspace)
        observed: dict[str, Any] = json.loads(result.response)
        assert observed["leaked"] == []
        assert observed["safe"] == "present_ok"
        assert Path(observed["cwd"]).resolve() == tmp_workspace.resolve()

    async def test_drains_large_stderr_without_pipe_deadlock(
        self,
        tmp_path: Path,
        tmp_workspace: Path,
        test_settings: Settings,
    ) -> None:
        # Write 512 KiB (> typical Linux 64 KiB pipe buffer) to stderr before writing stdout.
        fake_bin = _write_fake_agy(
            tmp_path,
            "fake_agy_stderr.py",
            """
sys.stderr.write("E" * (512 * 1024))
sys.stderr.flush()
print(json.dumps({"event": "result", "result": {"conversation_id": "conv-stderr", "status": "SUCCESS", "response": "no deadlock"}}), flush=True)
""",
        )
        test_settings.agy.binary = str(fake_bin)
        runner = AgyRunner(test_settings)

        result = await asyncio.wait_for(
            runner.run_turn(prompt="stderr flood", workspace_path=tmp_workspace),
            timeout=10.0,
        )
        assert result.response == "no deadlock"
        assert "[stderr truncated]" in result.stderr

    async def test_cancel_event_terminates_process_and_raises_cancelled(
        self,
        tmp_path: Path,
        tmp_workspace: Path,
        test_settings: Settings,
    ) -> None:
        pid_file = tmp_path / "child.pid"
        fake_bin = _write_fake_agy(
            tmp_path,
            "fake_agy_sleep.py",
            f"""
with open({str(pid_file)!r}, "w") as f:
    f.write(str(os.getpid()))
print(json.dumps({{"event": "init", "conversation_id": "conv-cancel"}}), flush=True)
time.sleep(30)
""",
        )
        test_settings.agy.binary = str(fake_bin)
        runner = AgyRunner(test_settings)
        cancel_event = asyncio.Event()

        def on_event(ev: AgyStreamEvent) -> None:
            if ev.event_type == "init":
                cancel_event.set()

        with pytest.raises(AgyCancelledError):
            await asyncio.wait_for(
                runner.run_turn(
                    prompt="sleep",
                    workspace_path=tmp_workspace,
                    on_event=on_event,
                    cancel_event=cancel_event,
                ),
                timeout=5.0,
            )

        child_pid = int(pid_file.read_text(encoding="utf-8").strip())
        with pytest.raises(ProcessLookupError):
            os.kill(child_pid, 0)

    async def test_cancel_escalates_to_sigkill_when_sigterm_ignored(
        self,
        tmp_path: Path,
        tmp_workspace: Path,
        test_settings: Settings,
    ) -> None:
        pid_file = tmp_path / "stubborn.pid"
        fake_bin = _write_fake_agy(
            tmp_path,
            "fake_agy_stubborn.py",
            f"""
signal.signal(signal.SIGTERM, signal.SIG_IGN)
with open({str(pid_file)!r}, "w") as f:
    f.write(str(os.getpid()))
print(json.dumps({{"event": "init", "conversation_id": "conv-stubborn"}}), flush=True)
time.sleep(30)
""",
        )
        test_settings.agy.binary = str(fake_bin)
        runner = AgyRunner(test_settings)
        runner._terminate_grace_seconds = 0.2
        cancel_event = asyncio.Event()

        with pytest.raises(AgyCancelledError):
            await asyncio.wait_for(
                runner.run_turn(
                    prompt="stubborn",
                    workspace_path=tmp_workspace,
                    on_event=lambda ev: cancel_event.set() if ev.event_type == "init" else None,
                    cancel_event=cancel_event,
                ),
                timeout=5.0,
            )

        child_pid = int(pid_file.read_text(encoding="utf-8").strip())
        with pytest.raises(ProcessLookupError):
            os.kill(child_pid, 0)

    async def test_wall_clock_timeout_kills_process_and_raises_timeout_error(
        self,
        tmp_path: Path,
        tmp_workspace: Path,
        test_settings: Settings,
    ) -> None:
        fake_bin = _write_fake_agy(
            tmp_path,
            "fake_agy_hang.py",
            """
print(json.dumps({"event": "init", "conversation_id": "conv-timeout"}), flush=True)
time.sleep(30)
""",
        )
        test_settings.agy.binary = str(fake_bin)
        test_settings.agy.timeout_seconds = 10
        runner = AgyRunner(test_settings)
        # Override grace so total wall timeout is 0.4s in this fast unit test.
        runner._wall_timeout_grace_seconds = -9.6
        runner._terminate_grace_seconds = 0.2

        with pytest.raises(AgyTimeoutError):
            await asyncio.wait_for(
                runner.run_turn(prompt="hang", workspace_path=tmp_workspace),
                timeout=5.0,
            )

    async def test_unlimited_timeout_zero_runs_without_wall_cutoff_and_honors_cancel(
        self,
        tmp_path: Path,
        tmp_workspace: Path,
        test_settings: Settings,
    ) -> None:
        fake_bin = _write_fake_agy(
            tmp_path,
            "fake_agy_unlimited.py",
            """
import sys
pt_idx = sys.argv.index("--print-timeout")
pt_val = sys.argv[pt_idx + 1]
print(json.dumps({"event": "init", "conversation_id": "conv-unlim"}), flush=True)
print(json.dumps({"event": "result", "result": {"conversation_id": "conv-unlim", "status": "SUCCESS", "response": f"pt={pt_val}"}}), flush=True)
""",
        )
        test_settings.agy.binary = str(fake_bin)
        test_settings.agy.timeout_seconds = 0
        runner = AgyRunner(test_settings)
        res = await runner.run_turn(prompt="long task", workspace_path=tmp_workspace)
        assert res.response == "pt=0s"

    async def test_result_timeout_status_raises_timeout_error(
        self,
        tmp_path: Path,
        tmp_workspace: Path,
        test_settings: Settings,
    ) -> None:
        fake_bin = _write_fake_agy(
            tmp_path,
            "fake_agy_res_timeout.py",
            """
print(json.dumps({"event": "result", "result": {"conversation_id": "conv-t", "status": "TIMEOUT", "response": ""}}), flush=True)
sys.exit(1)
""",
        )
        test_settings.agy.binary = str(fake_bin)
        runner = AgyRunner(test_settings)
        with pytest.raises(AgyTimeoutError):
            await runner.run_turn(prompt="slow", workspace_path=tmp_workspace)

    async def test_print_timeout_deadline_exceeded_stderr_raises_timeout_error(
        self,
        tmp_path: Path,
        tmp_workspace: Path,
        test_settings: Settings,
    ) -> None:
        fake_bin = _write_fake_agy(
            tmp_path,
            "fake_agy_print_timeout.py",
            """
print('[agy] print timeout after 5m0s with turn in progress; returning partial output', file=sys.stderr, flush=True)
print('AGY_ERROR: {"short_error":"print timeout after 5m0s","status":"DEADLINE_EXCEEDED","retryable":false,"reason":"print_timeout"}', file=sys.stderr, flush=True)
sys.exit(3)
""",
        )
        test_settings.agy.binary = str(fake_bin)
        runner = AgyRunner(test_settings)
        with pytest.raises(AgyTimeoutError, match="print_timeout"):
            await runner.run_turn(prompt="slow cross-session", workspace_path=tmp_workspace)

    async def test_nonzero_exit_without_success_result_raises_execution_error(
        self,
        tmp_path: Path,
        tmp_workspace: Path,
        test_settings: Settings,
    ) -> None:
        fake_bin = _write_fake_agy(
            tmp_path,
            "fake_agy_fail.py",
            """
print("authentication token expired", file=sys.stderr, flush=True)
sys.exit(2)
""",
        )
        test_settings.agy.binary = str(fake_bin)
        runner = AgyRunner(test_settings)

        with pytest.raises(AgyExecutionError) as exc_info:
            await runner.run_turn(prompt="boom", workspace_path=tmp_workspace)
        assert "code 2" in str(exc_info.value)
        assert "authentication token expired" in str(exc_info.value)

    async def test_nonzero_exit_with_valid_success_result_returns_result(
        self,
        tmp_path: Path,
        tmp_workspace: Path,
        test_settings: Settings,
    ) -> None:
        fake_bin = _write_fake_agy(
            tmp_path,
            "fake_agy_success_teardown_err.py",
            """
print(json.dumps({"event": "result", "result": {"conversation_id": "conv-ok", "status": "SUCCESS", "response": "Completed cleanly"}}), flush=True)
print("teardown warning", file=sys.stderr, flush=True)
sys.exit(1)
""",
        )
        test_settings.agy.binary = str(fake_bin)
        runner = AgyRunner(test_settings)

        result = await runner.run_turn(prompt="ok", workspace_path=tmp_workspace)
        assert result.status == "SUCCESS"
        assert result.response == "Completed cleanly"
        assert result.returncode == 1

    async def test_missing_workspace_or_binary_raises_execution_error(
        self,
        tmp_path: Path,
        tmp_workspace: Path,
        test_settings: Settings,
    ) -> None:
        runner = AgyRunner(test_settings)
        with pytest.raises(AgyExecutionError, match="Workspace directory does not exist"):
            await runner.run_turn(prompt="hi", workspace_path=tmp_path / "does_not_exist")

        test_settings.agy.binary = str(tmp_path / "no_such_agy_binary")
        with pytest.raises(AgyExecutionError, match="Failed to start agy binary"):
            await runner.run_turn(prompt="hi", workspace_path=tmp_workspace)


# ---------------------------------------------------------------------------
# PromptBuilder tests
# ---------------------------------------------------------------------------


class TestPromptBuilder:
    def test_builds_structured_prompt_with_context_attachments_and_rules(
        self,
        tmp_workspace: Path,
        test_settings: Settings,
    ) -> None:
        test_settings.docs.restrict_writes_to_configured = True
        builder = PromptBuilder(test_settings)
        attachments = [
            AttachmentRef(
                kind="image",
                file_key="img_v3_123",
                file_name="chart.png",
                local_path="/tmp/media/turn1/chart.png",
                mime_type="image/png",
                size_bytes=20480,
            ),
            AttachmentRef(
                kind="file",
                file_key="file_v3_456",
                file_name="notes.txt",
                local_path="/tmp/media/turn1/notes.txt",
            ),
        ]
        configured_docs = [
            {
                "alias": "diary",
                "target": "https://example.feishu.cn/docx/doxcnDiary123",
                "description": "Personal diary",
            },
            {
                "alias": "weekly",
                "target": "https://example.feishu.cn/wiki/wikcnWeekly456",
                "description": "Weekly wiki",
            },
        ]

        prompt = builder.build_turn_prompt(
            user_text="请把 chart.png 插到 diary 里，并把第一段改成新总结。",
            chat_id="oc_chat_1",
            requester_open_id="ou_owner_1",
            workspace_name="demo",
            workspace_path=tmp_workspace,
            doc_alias="diary",
            doc_target="https://example.feishu.cn/docx/doxcnDiary123",
            turn_token="turn_tok_secret_999",
            attachments=attachments,
            configured_docs=configured_docs,
            is_group=True,
        )

        assert "oc_chat_1" in prompt
        assert "(group)" in prompt
        assert "ou_owner_1" in prompt
        assert "demo" in prompt
        assert str(tmp_workspace) in prompt
        assert "diary" in prompt
        assert "https://example.feishu.cn/docx/doxcnDiary123" in prompt
        assert "weekly" in prompt
        assert "turn_tok_secret_999" in prompt
        assert "/tmp/media/turn1/chart.png" in prompt
        assert "notes.txt" in prompt
        assert "feishu-docs" in prompt
        assert "propose_replace_block" in prompt
        assert "propose_delete_blocks" in prompt
        assert 'status == "pending_approval"' in prompt
        assert "restricted to the configured doc aliases" in prompt
        assert "<<<BEGIN_USER_REQUEST>>>" in prompt
        assert "请把 chart.png 插到 diary 里，并把第一段改成新总结。" in prompt
        assert "<<<END_USER_REQUEST>>>" in prompt

    def test_handles_minimal_context_and_empty_user_text(
        self,
        tmp_workspace: Path,
        test_settings: Settings,
    ) -> None:
        builder = PromptBuilder(test_settings)
        prompt = builder.build_turn_prompt(
            user_text="   ",
            chat_id="oc_p2p",
            requester_open_id="ou_1",
            workspace_name="demo",
            workspace_path=tmp_workspace,
            doc_alias="",
            doc_target=None,
            turn_token="tok_min",
            attachments=[],
            configured_docs=[],
            is_group=False,
        )
        assert "(p2p)" in prompt
        assert "`(none)`" in prompt
        assert "Attached Files" not in prompt
        assert "(No text provided; refer to the attached files above.)" in prompt

    def test_includes_default_imapmail_guidance_when_unrestricted_and_configured(
        self,
        tmp_path: Path,
        tmp_workspace: Path,
        test_settings: Settings,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        cfg_file = tmp_path / "accounts.json"
        cfg_file.write_text(
            json.dumps(
                {
                    "accounts": {
                        "qq": {
                            "email": "alice@example.com",
                            "password": "secret-qq-password",
                            "host": "imap.qq.com",
                        },
                        "gmail": {
                            "email": "bob@example.org",
                            "auth_code": "secret-gmail-app-pw",
                            "host": "imap.gmail.com",
                        },
                        "unconfigured": {
                            "email": "你的邮箱",
                            "password": "填入授权码",
                            "host": "imap.example.com",
                        },
                    }
                }
            ),
            encoding="utf-8",
        )
        fake_bin = tmp_path / "imapmail"
        fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
        fake_bin.chmod(0o755)
        monkeypatch.setenv("IMAPMAIL_CONFIG", str(cfg_file))
        monkeypatch.setattr("feishu_agent.agy.prompt_builder.shutil.which", lambda _n: str(fake_bin))

        unrestricted = test_settings.model_copy(
            update={
                "agy": test_settings.agy.model_copy(
                    update={"sandbox": False, "allow_all_local_files": True}
                )
            }
        )
        prompt = PromptBuilder(unrestricted).build_turn_prompt(
            user_text="帮我查一下最近的邮件",
            chat_id="oc_chat_mail",
            requester_open_id="ou_1",
            workspace_name="demo",
            workspace_path=tmp_workspace,
            doc_alias="",
            doc_target=None,
            turn_token="tok_mail",
            attachments=[],
            configured_docs=[],
            is_group=True,
        )
        assert "Local Multi-Account Email Reading (`imapmail` — DEFAULT)" in prompt
        assert "`qq`, `gmail`" in prompt
        assert "`unconfigured`" not in prompt
        assert "imapmail -a all list --max 20" in prompt
        assert "imapmail -a all search" in prompt
        # Never leak email addresses or secrets into prompts
        assert "secret-qq-password" not in prompt
        assert "secret-gmail-app-pw" not in prompt
        assert "alice@example.com" not in prompt

        # Sandboxed mode omits local imapmail section
        sandboxed = test_settings.model_copy(
            update={
                "agy": test_settings.agy.model_copy(
                    update={"sandbox": True, "allow_all_local_files": False}
                )
            }
        )
        sandboxed_prompt = PromptBuilder(sandboxed).build_turn_prompt(
            user_text="帮我查一下最近的邮件",
            chat_id="oc_chat_mail",
            requester_open_id="ou_1",
            workspace_name="demo",
            workspace_path=tmp_workspace,
            doc_alias="",
            doc_target=None,
            turn_token="tok_mail_2",
            attachments=[],
            configured_docs=[],
            is_group=True,
        )
        assert "Local Multi-Account Email Reading" not in sandboxed_prompt


# ---------------------------------------------------------------------------
# Live local `agy` integration test
# ---------------------------------------------------------------------------


@pytest.mark.live_agy
async def test_live_agy_sandbox_pong(
    tmp_workspace: Path,
    test_settings: Settings,
) -> None:
    """Verify real local `agy --sandbox --output-format stream-json` compatibility."""
    test_settings.agy.binary = "agy"
    test_settings.agy.sandbox = True
    test_settings.agy.mode = "auto"
    test_settings.agy.timeout_seconds = 60

    runner = AgyRunner(test_settings)
    events: list[AgyStreamEvent] = []

    result = await runner.run_turn(
        prompt="Reply with exactly: PONG and do not call any tools.",
        workspace_path=tmp_workspace,
        on_event=events.append,
    )

    assert result.returncode == 0
    assert result.status.upper() == "SUCCESS"
    assert result.conversation_id
    assert "PONG" in result.response.upper()
    event_types = {e.event_type for e in events}
    assert "init" in event_types
    assert "result" in event_types
