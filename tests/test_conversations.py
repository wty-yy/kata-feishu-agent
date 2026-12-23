"""Tests for local `agy` CLI & Antigravity App conversation listing, reading, sending, MCP, and /conv commands."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from mcp import Client

from feishu_agent.agy.conversations import (
    LocalConversationsService,
    clean_user_input,
    parse_cli_conversations_output,
)
from feishu_agent.bridge.orchestrator import BridgeOrchestrator
from feishu_agent.config import ConversationsConfig, Settings
from feishu_agent.exceptions import AuthorizationError, FeishuAgentError
from feishu_agent.feishu.docs_service import FeishuDocService
from feishu_agent.mcp_server.server import create_mcp_server
from feishu_agent.models import AgyStreamEvent, AgyTurnResult, IncomingMessage
from feishu_agent.storage.store import StateStore
from tests.conftest import FakeFeishuClient


def _write_sample_transcript(
    brain_root: Path,
    conv_id: str,
    *,
    user_text: str,
    assistant_text: str,
    truncate_assistant: bool = False,
) -> Path:
    logs_dir = brain_root / conv_id / ".system_generated" / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    user_entry = {
        "step_index": 0,
        "source": "USER_EXPLICIT",
        "type": "USER_INPUT",
        "status": "DONE",
        "created_at": "2026-12-17T12:00:00Z",
        "content": (
            f"<USER_REQUEST>\n{user_text}\n</USER_REQUEST>\n"
            "<ADDITIONAL_METADATA>\nThe current local time is: 2026-12-17T20:00:00+08:00.\n</ADDITIONAL_METADATA>"
        ),
    }
    tool_step = {
        "step_index": 1,
        "source": "MODEL",
        "type": "PLANNER_RESPONSE",
        "status": "DONE",
        "created_at": "2026-12-17T12:00:02Z",
        "thinking": "PRIVATE_THOUGHT_DO_NOT_SHOW",
        "tool_calls": [{"name": "read_file", "args": {"Path": "/tmp/a.py"}}],
    }
    compact_assistant = {
        "step_index": 2,
        "source": "MODEL",
        "type": "PLANNER_RESPONSE",
        "status": "DONE",
        "created_at": "2026-12-17T12:00:05Z",
        "thinking": "MORE_PRIVATE_THOUGHT",
        "content": assistant_text[:10] + "...<truncated>" if truncate_assistant else assistant_text,
        "truncated_fields": ["content"] if truncate_assistant else [],
    }
    full_assistant = dict(compact_assistant, content=assistant_text, truncated_fields=[])

    transcript_path = logs_dir / "transcript.jsonl"
    transcript_path.write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in [user_entry, tool_step, compact_assistant]) + "\n",
        encoding="utf-8",
    )
    if truncate_assistant:
        (logs_dir / "transcript_full.jsonl").write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in [user_entry, tool_step, full_assistant]) + "\n",
            encoding="utf-8",
        )
    return transcript_path


class FakeAgyRunnerForConv:
    def __init__(self, reply: str = "Synced reply from target conversation") -> None:
        self.reply = reply
        self.calls: list[dict[str, Any]] = []

    async def run_turn(
        self,
        *,
        prompt: str,
        workspace_path: Path,
        conversation_id: str | None = None,
        model: str | None = None,
        on_event: Any = None,
        cancel_event: asyncio.Event | None = None,
    ) -> AgyTurnResult:
        self.calls.append(
            {
                "prompt": prompt,
                "workspace_path": workspace_path,
                "conversation_id": conversation_id,
                "model": model,
            }
        )
        if on_event is not None:
            res = on_event(AgyStreamEvent(event_type="text_delta", text=self.reply))
            if asyncio.iscoroutine(res):
                await res
        return AgyTurnResult(
            conversation_id=conversation_id or "99999999-9999-4999-8999-999999999999",
            status="SUCCESS",
            response=self.reply,
            duration_seconds=0.25,
        )


def _configure_local_brains(test_settings: Settings, tmp_path: Path) -> tuple[Settings, Path, Path]:
    cli_dir = tmp_path / "antigravity-cli"
    app_dir = tmp_path / "antigravity"
    (cli_dir / "brain").mkdir(parents=True)
    (app_dir / "brain").mkdir(parents=True)
    updated = test_settings.model_copy(
        update={
            "conversations": ConversationsConfig(
                enabled=True,
                allow_send=True,
                app_data_dirs=[str(cli_dir), str(app_dir)],
            )
        }
    )
    return updated, cli_dir / "brain", app_dir / "brain"


class TestLocalConversationsService:
    def test_clean_user_input_and_cli_table_parser(self) -> None:
        raw = "<USER_REQUEST>\n帮我查一下状态\n</USER_REQUEST>\n<ADDITIONAL_METADATA>x</ADDITIONAL_METADATA>"
        assert clean_user_input(raw) == "帮我查一下状态"

        cli_out = """Saved conversations: 2 (total 55 MB)

ID                                    SIZE      MODIFIED          STATUS  TITLE
509fe88e-e283-4d71-b0b1-b2ef9125cb53  50.6 MB   2026-12-17 21:14  active  Tmux Ubuntu 雾凇拼音配置更新
bd911c70-32ce-46d1-b835-3c8dda0a702f  45.3 MB   2026-12-17 17:34  idle    Video Split and Rotate Editing
"""
        parsed = parse_cli_conversations_output(cli_out)
        assert len(parsed) == 2
        assert parsed[0].short_id == "509fe88e"
        assert parsed[0].status == "active"
        assert parsed[0].title == "Tmux Ubuntu 雾凇拼音配置更新"

    def test_list_merge_sort_prefix_resolve_and_hydrate_full_transcript(
        self,
        test_settings: Settings,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        settings, cli_brain, app_brain = _configure_local_brains(test_settings, tmp_path)
        conv_cli = "509fe88e-e283-4d71-b0b1-b2ef9125cb53"
        conv_app = "59b93173-4005-45c3-a9d9-7bf43f724b5d"

        _write_sample_transcript(
            cli_brain,
            conv_cli,
            user_text="如何更新雾凇拼音词库？",
            assistant_text="完整解答：运行 rime_update 脚本并重新部署即可生效。",
            truncate_assistant=True,
        )
        _write_sample_transcript(
            app_brain,
            conv_app,
            user_text="Antigravity App 旧会话测试",
            assistant_text="这是桌面 App 会话里的完整回复。",
            truncate_assistant=False,
        )

        svc = LocalConversationsService(settings)
        monkeypatch.setattr(
            svc,
            "_query_cli_conversations",
            lambda: parse_cli_conversations_output(
                f"{conv_cli}  50.6 MB   2026-12-17 21:14  active  Tmux Ubuntu 雾凇拼音配置更新\n"
            ),
        )

        items = svc.list_conversations(limit=10)
        ids = [i.conversation_id for i in items]
        assert conv_cli in ids
        assert conv_app in ids

        # Prefix match & filtering
        matched = svc.list_conversations(query="雾凇")
        assert len(matched) == 1 and matched[0].conversation_id == conv_cli

        resolved = svc.resolve_conversation("509fe88e")
        assert resolved.conversation_id == conv_cli

        # Invalid / path traversal prefix rejected
        with pytest.raises(FeishuAgentError):
            svc.resolve_conversation("../../etc/passwd")

        # Read hydrates truncated full content and never leaks private thinking
        transcript = svc.read_conversation("509fe88e", include_tool_names=True)
        assert transcript.total_messages == 2
        assert "完整解答：运行 rime_update 脚本" in transcript.markdown
        assert "PRIVATE_THOUGHT" not in transcript.markdown
        assert "read_file" in transcript.markdown

        # Legacy Antigravity App brain conversation is also readable
        app_transcript = svc.read_conversation("59b93173")
        assert "桌面 App 会话里的完整回复" in app_transcript.markdown

    async def test_send_to_conversation_guardrails_and_execution(
        self,
        test_settings: Settings,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        settings, cli_brain, _ = _configure_local_brains(test_settings, tmp_path)
        conv_id = "4783f69c-ebc2-4f93-87a2-cca6447c1760"
        _write_sample_transcript(
            cli_brain,
            conv_id,
            user_text="问题分析",
            assistant_text="已分析完成",
        )
        fake_runner = FakeAgyRunnerForConv(reply="已补充最新进度")
        svc = LocalConversationsService(settings, agy_runner=fake_runner)
        monkeypatch.setattr(svc, "_query_cli_conversations", lambda: [])

        # Self-recursion blocked
        with pytest.raises(FeishuAgentError, match="recursive"):
            await svc.send_to_conversation(
                "4783f69c",
                "ping",
                current_conversation_id=conv_id,
            )

        # Disabled allow_send blocked
        locked_settings = settings.model_copy(
            update={
                "conversations": settings.conversations.model_copy(update={"allow_send": False})
            }
        )
        locked_svc = LocalConversationsService(locked_settings, agy_runner=fake_runner)
        monkeypatch.setattr(locked_svc, "_query_cli_conversations", lambda: [])
        with pytest.raises(AuthorizationError):
            await locked_svc.send_to_conversation("4783f69c", "ping")

        # Explicit synchronous send (`wait=True`) succeeds and passes exact UUID
        res = await svc.send_to_conversation("4783f69c", "同步一下结论", wait=True)
        assert res["conversation_id"] == conv_id
        assert res["delivery"] == "sync"
        assert res["waited"] is True
        assert res["response"] == "已补充最新进度"
        assert fake_runner.calls[0]["conversation_id"] == conv_id

    async def test_send_to_conversation_non_blocking_tmux_and_async_modes(
        self,
        test_settings: Settings,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import subprocess

        from feishu_agent.agy import conversations as conv_mod
        from feishu_agent.agy.conversations import TmuxAgyPane

        settings, cli_brain, _ = _configure_local_brains(test_settings, tmp_path)
        conv_tmux = "57adb2bd-d34f-484a-bf7d-579e96c59bdd"
        conv_idle = "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee"
        _write_sample_transcript(cli_brain, conv_tmux, user_text="VPS 任务", assistant_text="就绪")
        _write_sample_transcript(cli_brain, conv_idle, user_text="离线会话", assistant_text="已保存")

        fake_runner = FakeAgyRunnerForConv(reply="should_not_be_called_in_nonblocking")
        svc = LocalConversationsService(settings, agy_runner=fake_runner)
        monkeypatch.setattr(svc, "_query_cli_conversations", lambda: [])

        live_pane = TmuxAgyPane(
            pane_target="host:4.1",
            pane_id="%46",
            pane_pid=164063,
            command="agy",
            cwd=str(tmp_path),
            title=f"agy --conversation={conv_tmux}",
            conversation_id=conv_tmux,
        )
        monkeypatch.setattr(svc, "_discover_tmux_panes", lambda: [live_pane])

        # 1. list_conversations enriches live tmux pane metadata
        listed = svc.list_conversations(limit=10)
        by_id = {c.conversation_id: c for c in listed}
        assert by_id[conv_tmux].tmux_pane == "host:4.1"
        assert by_id[conv_idle].tmux_pane == ""

        # 2. Default delivery="auto" (wait=False) injects directly into live tmux pane via bracketed paste
        tmux_cmds: list[list[str]] = []
        monkeypatch.setattr(conv_mod.shutil, "which", lambda name: "/usr/bin/tmux" if name == "tmux" else None)

        def _fake_tmux_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            tmux_cmds.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        monkeypatch.setattr(conv_mod.subprocess, "run", _fake_tmux_run)

        tmux_res = await svc.send_to_conversation("57adb2bd", "第一行\n第二行测试")
        assert tmux_res["status"] == "dispatched_tmux"
        assert tmux_res["delivery"] == "tmux"
        assert tmux_res["waited"] is False
        assert tmux_res["tmux_pane"] == "host:4.1"
        assert len(fake_runner.calls) == 0
        assert len(tmux_cmds) == 3
        assert tmux_cmds[0][1] == "set-buffer"
        assert tmux_cmds[0][-1] == "第一行\n第二行测试"
        assert tmux_cmds[1][1:4] == ["paste-buffer", "-d", "-p"]
        assert tmux_cmds[1][-1] == "%46"
        assert tmux_cmds[2][1:] == ["send-keys", "-t", "%46", "Enter"]

        # 3. Direct tmux_pane targeting works without conversation_id and blocks self-recursion
        with pytest.raises(FeishuAgentError, match="recursive"):
            await svc.send_to_conversation("", "loop", tmux_pane="host:4.1", current_conversation_id=conv_tmux)
        with pytest.raises(FeishuAgentError, match="No live `agy` tmux pane"):
            await svc.send_to_conversation("", "nope", tmux_pane="host:99.9")

        # 4. Explicit delivery="tmux" on non-tmux conversation raises clear guidance
        with pytest.raises(FeishuAgentError, match="delivery='async'"):
            await svc.send_to_conversation("aaaaaaaa", "hello", delivery="tmux")

        # 5. Default delivery="auto" on non-tmux conversation launches detached async subprocess
        popen_calls: list[dict[str, Any]] = []

        class _FakePopen:
            def __init__(self, cmd: list[str], **kwargs: Any) -> None:
                self.pid = 424242
                popen_calls.append({"cmd": cmd, "kwargs": kwargs})

        monkeypatch.setattr(conv_mod.subprocess, "Popen", _FakePopen)
        async_res = await svc.send_to_conversation("aaaaaaaa", "后台执行长任务")
        assert async_res["status"] == "dispatched_async"
        assert async_res["delivery"] == "async"
        assert async_res["waited"] is False
        assert async_res["pid"] == 424242
        assert Path(async_res["log_path"]).parent.name == "async_dispatches"
        assert len(popen_calls) == 1
        assert popen_calls[0]["kwargs"]["start_new_session"] is True
        assert conv_idle in popen_calls[0]["cmd"]

    def test_discover_tmux_panes_parses_cmdline_and_title(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import subprocess

        from feishu_agent.agy import conversations as conv_mod

        monkeypatch.setattr(conv_mod.shutil, "which", lambda name: "/usr/bin/tmux" if name == "tmux" else None)

        conv_a = "57adb2bd-d34f-484a-bf7d-579e96c59bdd"
        conv_b = "715c716a-e4e7-4f85-bb53-1280d18c598e"
        tmux_stdout = (
            f"host:4.1\t%46\t999001\tagy\t/home/tester/project-a\tagy --conversation={conv_a}\n"
            "host:4.2\t%47\t999002\tzsh\t/home/tester\ttester@host:~\n"
            f"host:9.1\t%63\t999003\tagy\t/home/tester/train\tAntigravity CLI · Training\n"
        )
        ps_stdout = (
            "999001 1 /usr/bin/zsh\n"
            f"999011 999001 agy --conversation={conv_a}\n"
            "999002 1 /usr/bin/zsh\n"
            "999003 1 /usr/bin/zsh\n"
            f"999013 999003 agy --conversation {conv_b}\n"
        )

        def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            if cmd[0].endswith("tmux"):
                return subprocess.CompletedProcess(cmd, 0, stdout=tmux_stdout, stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout=ps_stdout, stderr="")

        monkeypatch.setattr(conv_mod.subprocess, "run", _fake_run)
        panes = conv_mod.discover_tmux_agy_panes()
        assert len(panes) == 2
        by_target = {p.pane_target: p for p in panes}
        assert by_target["host:4.1"].conversation_id == conv_a
        assert by_target["host:4.1"].pane_id == "%46"
        assert by_target["host:9.1"].conversation_id == conv_b
        assert by_target["host:9.1"].cwd == "/home/tester/train"


class TestConversationsMCPAndSlashCommands:
    async def test_mcp_conversation_tools_and_audit(
        self,
        test_settings: Settings,
        state_store: StateStore,
        fake_feishu_client: FakeFeishuClient,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        settings, cli_brain, _ = _configure_local_brains(test_settings, tmp_path)
        conv_id = "27cb1134-847b-4e69-97fb-125d69efb06d"
        _write_sample_transcript(
            cli_brain,
            conv_id,
            user_text="SHM 架构重构进展",
            assistant_text="已完成共享内存读写锁优化。",
        )
        fake_runner = FakeAgyRunnerForConv(reply="已在原对话里追加 benchmark 任务。")
        conv_svc = LocalConversationsService(settings, agy_runner=fake_runner)
        monkeypatch.setattr(conv_svc, "_query_cli_conversations", lambda: [])

        docs_svc = FeishuDocService(fake_feishu_client, settings)
        server = create_mcp_server(
            settings,
            docs_service=docs_svc,
            store=state_store,
            conversations_service=conv_svc,
        )
        turn = state_store.create_active_turn(
            chat_id="oc_chat_1",
            requester_open_id="ou_owner_1",
            workspace_name="demo",
            doc_alias="diary",
        )

        async with Client(server) as client:
            listed = await client.call_tool("list_local_conversations", {"limit": 10})
            assert not listed.is_error
            listed_data = listed.structured_content or json.loads(listed.content[0].text)
            assert listed_data["count"] == 1
            assert listed_data["conversations"][0]["short_id"] == "27cb1134"

            read_res = await client.call_tool(
                "read_local_conversation",
                {"conversation_id": "27cb1134", "last_n_turns": 5},
            )
            assert not read_res.is_error
            read_data = read_res.structured_content or json.loads(read_res.content[0].text)
            assert "共享内存读写锁优化" in read_data["markdown"]

            send_res = await client.call_tool(
                "send_to_local_conversation",
                {
                    "conversation_id": "27cb1134",
                    "message": "请跑一下 benchmark",
                    "turn_token": turn.turn_token,
                    "wait": True,
                },
            )
            assert not send_res.is_error
            send_data = send_res.structured_content or json.loads(send_res.content[0].text)
            assert send_data["conversation_id"] == conv_id
            assert send_data["delivery"] == "sync"
            assert "benchmark" in send_data["response"]

        audits = state_store.list_recent_audit_logs(limit=5, chat_id="oc_chat_1")
        assert any(a.action == "send_to_local_conversation" and a.status == "ok" for a in audits)

    async def test_slash_conv_list_show_attach_send_and_detach(
        self,
        test_settings: Settings,
        state_store: StateStore,
        fake_feishu_client: FakeFeishuClient,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        settings, cli_brain, _ = _configure_local_brains(test_settings, tmp_path)
        conv_a = "715c716a-e4e7-4f85-bb53-1280d18c598e"
        conv_b = "9424f7ba-42f9-40e6-b320-bc9ea97a2834"
        _write_sample_transcript(cli_brain, conv_a, user_text="ETA 面板", assistant_text="ETA 已上线")
        _write_sample_transcript(cli_brain, conv_b, user_text="性能优化", assistant_text="CPU 降低 30%")

        fake_runner = FakeAgyRunnerForConv(reply="目标对话已收到并回复")
        conv_svc = LocalConversationsService(settings, agy_runner=fake_runner)
        monkeypatch.setattr(conv_svc, "_query_cli_conversations", lambda: [])

        orch = BridgeOrchestrator(
            settings=settings,
            client=fake_feishu_client,
            docs_service=FeishuDocService(fake_feishu_client, settings),
            agy_runner=fake_runner,
            store=state_store,
            conversations_service=conv_svc,
        )
        await orch.start()
        try:
            def _msg(eid: str, text: str) -> IncomingMessage:
                return IncomingMessage(
                    event_id=eid,
                    message_id=f"om_{eid}",
                    chat_id="oc_1",
                    chat_type="p2p",
                    sender_open_id="ou_owner_1",
                    msg_type="text",
                    text=text,
                )

            # 1. /conv list
            await orch.handle_message(_msg("e1", "/conv list"))
            assert "715c716a" in json.dumps(fake_feishu_client.sent_messages[-1]["card"], ensure_ascii=False)

            # 2. /conv show
            await orch.handle_message(_msg("e2", "/conv show 715c716a 5"))
            assert "ETA 已上线" in json.dumps(fake_feishu_client.sent_messages[-1]["card"], ensure_ascii=False)

            # 3. /conv attach binds session
            await orch.handle_message(_msg("e3", "/conv attach 715c716a"))
            sess = state_store.get_session("oc_1")
            assert sess is not None and sess.agy_conversation_id == conv_a

            # 4. /conv send forwards to conv_b WITHOUT overriding attached conv_a
            await orch.handle_message(_msg("e4", "/conv send 9424f7ba 汇报一下 CPU 指标"))
            assert fake_runner.calls[-1]["conversation_id"] == conv_b
            assert "汇报一下 CPU 指标" in fake_runner.calls[-1]["prompt"]
            sess_after = state_store.get_session("oc_1")
            assert sess_after is not None and sess_after.agy_conversation_id == conv_a

            # 5. Normal message continues attached conv_a
            await orch.handle_message(_msg("e5", "继续处理 ETA"))
            assert fake_runner.calls[-1]["conversation_id"] == conv_a

            # 6. /conv detach clears attachment
            await orch.handle_message(_msg("e6", "/conv detach"))
            sess_detached = state_store.get_session("oc_1")
            assert sess_detached is not None and sess_detached.agy_conversation_id is None
        finally:
            await orch.stop()
