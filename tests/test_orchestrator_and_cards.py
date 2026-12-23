"""End-to-end mocked tests for Interactive Cards, WS Bridge parsers, Slash Commands, and BridgeOrchestrator."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from feishu_agent.bridge.orchestrator import BridgeOrchestrator
from feishu_agent.config import FeishuConfig, Settings, WorkspaceEntry, WorkspacesConfig
from feishu_agent.exceptions import (
    AgyCancelledError,
    ApprovalForbiddenError,
    ApprovalStateError,
)
from feishu_agent.feishu.cards import (
    MAX_CARD_MARKDOWN_CHARS,
    build_approval_card,
    build_approval_resolved_card,
    build_error_card,
    build_help_card,
    build_result_card,
    build_status_card,
    build_streaming_card,
    build_thinking_card,
)
from feishu_agent.feishu.ws_bridge import (
    FeishuWSBridge,
    parse_card_action_event,
    parse_im_message_event,
    strip_bot_mentions,
)
from feishu_agent.models import (
    AgyStreamEvent,
    AgyTurnResult,
    AttachmentRef,
    CardActionEvent,
    ChatSession,
    DocContent,
    DocRef,
    IncomingMessage,
    PendingApproval,
)
from feishu_agent.protocols import StreamEventCallback
from feishu_agent.storage.store import StateStore, iso_utc
from tests.conftest import FakeFeishuClient


class FakeDocsService:
    """In-memory DocsServiceProtocol fake for orchestrator & approval execution tests."""

    def __init__(self, settings: Settings, *, exec_delay: float = 0.0) -> None:
        self.settings = settings
        self.exec_delay = exec_delay
        self.executed_approvals: list[PendingApproval] = []
        self.fail_execution = False

    def list_configured_docs(self) -> list[dict[str, str]]:
        return [
            {"alias": alias, "target": entry.target, "description": entry.description}
            for alias, entry in self.settings.docs.items.items()
        ]

    def resolve_doc(self, target_or_alias: str) -> DocRef:
        return DocRef(
            alias=target_or_alias,
            raw_target=target_or_alias,
            target_type="docx",
            token="doxcnDiary123",
            document_id="doxcnDiary123",
            title="2026 日记",
        )

    def read_doc(self, target_or_alias: str, *, max_chars: int = 30000) -> DocContent:
        return DocContent(document_id="doxcnDiary123", title="2026 日记", markdown="# Test")

    def get_outline(self, target_or_alias: str) -> dict[str, Any]:
        return {"document_id": "doxcnDiary123", "blocks": []}

    def append_markdown(
        self,
        target_or_alias: str,
        markdown: str,
        *,
        parent_block_id: str | None = None,
        after_block_id: str | None = None,
    ) -> dict[str, Any]:
        return {"ok": True}

    def upload_image_to_doc(
        self,
        target_or_alias: str,
        local_image_path: str,
        *,
        caption: str | None = None,
        parent_block_id: str | None = None,
    ) -> dict[str, Any]:
        return {"ok": True}

    def prepare_replace_block(
        self,
        target_or_alias: str,
        block_id: str,
        new_markdown: str,
    ) -> dict[str, Any]:
        return {"block_id": block_id}

    def prepare_delete_blocks(
        self,
        target_or_alias: str,
        block_ids: list[str],
    ) -> dict[str, Any]:
        return {"block_ids": block_ids}

    def execute_approved_action(self, approval: PendingApproval) -> dict[str, Any]:
        if self.exec_delay > 0:
            time.sleep(self.exec_delay)
        if self.fail_execution:
            raise RuntimeError("Feishu docx patch failed")
        self.executed_approvals.append(approval)
        return {"ok": True, "message": f"Executed {approval.action_type} on {approval.document_id}"}


class FakeAgyRunner:
    """Configurable async AgyRunnerProtocol fake for testing streaming, FIFO, cancel, and approvals."""

    def __init__(self, handler: Any = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self._handler = handler

    async def run_turn(
        self,
        *,
        prompt: str,
        workspace_path: Path,
        conversation_id: str | None = None,
        model: str | None = None,
        on_event: StreamEventCallback | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> AgyTurnResult:
        call = {
            "prompt": prompt,
            "workspace_path": workspace_path,
            "conversation_id": conversation_id,
            "model": model,
        }
        self.calls.append(call)
        if self._handler is not None:
            return await self._handler(
                prompt=prompt,
                workspace_path=workspace_path,
                conversation_id=conversation_id,
                model=model,
                on_event=on_event,
                cancel_event=cancel_event,
            )
        return AgyTurnResult(
            conversation_id=conversation_id or "conv_001",
            status="SUCCESS",
            response="Done!",
            duration_seconds=0.5,
        )


def _make_message(
    *,
    event_id: str = "evt_1",
    message_id: str = "om_1",
    chat_id: str = "oc_chat_1",
    chat_type: str = "p2p",
    sender_open_id: str = "ou_owner_1",
    msg_type: str = "text",
    text: str = "Hello agent",
    mentions: list[dict[str, Any]] | None = None,
    root_id: str | None = None,
    thread_id: str | None = None,
) -> IncomingMessage:
    return IncomingMessage(
        event_id=event_id,
        message_id=message_id,
        chat_id=chat_id,
        chat_type=chat_type,  # type: ignore[arg-type]
        sender_open_id=sender_open_id,
        msg_type=msg_type,
        text=text,
        raw_content={"text": text},
        mentions=mentions or [],
        root_id=root_id,
        thread_id=thread_id,
    )


def _all_card_markdown(card: dict[str, Any]) -> str:
    parts: list[str] = []
    for elem in card.get("body", {}).get("elements", []):
        if elem.get("tag") == "markdown":
            parts.append(elem.get("content", ""))
    return "\n".join(parts)


# ----------------------------------------------------------------------
# Card Builder Tests
# ----------------------------------------------------------------------
class TestCardBuilders:
    def test_schema_2_cards_and_truncation(self, test_settings: Settings) -> None:
        thinking = build_thinking_card("demo", "diary", "帮我总结今天的日志")
        assert thinking["schema"] == "2.0"
        assert "wide_screen_mode" not in thinking["config"]
        assert thinking["header"]["subtitle"]["content"].startswith("开始于 ")
        assert "demo" in _all_card_markdown(thinking)

        streaming = build_streaming_card("demo", "diary", "部分回复", "正在调用工具...")
        assert streaming["schema"] == "2.0"
        assert streaming["header"]["subtitle"]["content"].startswith("更新于 ")
        assert "部分回复" in _all_card_markdown(streaming)

        streaming_elapsed = build_streaming_card(
            "demo",
            "diary",
            "部分回复",
            "正在调用工具...",
            elapsed_seconds=12.4,
            updated_at_clock="13:45:00",
        )
        assert streaming_elapsed["header"]["subtitle"]["content"] == "已耗时 12s · 更新于 13:45:00"
        assert "更新于 `13:45:00`" in _all_card_markdown(streaming_elapsed)

        streaming_minutes = build_streaming_card(
            "demo",
            "diary",
            "部分回复",
            "正在调用工具...",
            elapsed_seconds=125.0,
            updated_at_clock="13:47:05",
        )
        assert streaming_minutes["header"]["subtitle"]["content"] == "已耗时 2m 05s · 更新于 13:47:05"

        oversized = "A" * (MAX_CARD_MARKDOWN_CHARS + 5000)
        result_card = build_result_card(
            "demo",
            "diary",
            oversized,
            duration_seconds=3.2,
            conversation_id="conv_1234567890abcdef",
            model="gemini-pro",
        )
        assert result_card["schema"] == "2.0"
        assert "subtitle" not in result_card["header"]
        first_md = result_card["body"]["elements"][0]["content"]
        assert len(first_md) <= MAX_CARD_MARKDOWN_CHARS
        assert "已截断" in first_md
        footer = _all_card_markdown(result_card)
        assert "3.2s" in footer
        assert "gemini-pro" in footer

        err = build_error_card("出错了", "详细信息")
        assert err["header"]["template"] == "red"

        help_card = build_help_card()
        help_md = _all_card_markdown(help_card)
        for cmd in ("/help", "/status", "/new", "/ws", "/doc", "/model", "/approvals", "/confirm", "/cancel"):
            assert cmd in help_md

        session = ChatSession(
            chat_id="oc_1",
            workspace_name="demo",
            doc_alias="diary",
            agy_conversation_id="conv_1",
            model_override="custom-model",
            updated_at=iso_utc(),
        )
        status_card = build_status_card(
            session,
            settings=test_settings,
            pending_count=2,
            active_running=True,
        )
        status_md = _all_card_markdown(status_card)
        assert "demo" in status_md
        assert "custom-model" in status_md
        assert "`2`" in status_md

    def test_approval_card_buttons_and_resolved_states(self) -> None:
        now = iso_utc()
        apr = PendingApproval(
            approval_id="apr_abc123",
            chat_id="oc_1",
            requester_open_id="ou_owner_1",
            action_type="replace_block",
            document_id="doxcnDiary123",
            doc_label="2026 日记",
            summary="修改第一段",
            preview_before="旧内容",
            preview_after="新内容",
            payload={"block_id": "blk_p1"},
            status="pending",
            created_at=now,
            expires_at=now,
            updated_at=now,
        )
        card = build_approval_card(apr)
        assert card["schema"] == "2.0"
        # Ensure Schema 2.0 does not use deprecated `action` container
        tags = [e["tag"] for e in card["body"]["elements"]]
        assert "action" not in tags
        assert "column_set" in tags

        col_set = next(e for e in card["body"]["elements"] if e["tag"] == "column_set")
        assert col_set["flex_mode"] == "bisect"
        assert all(col["width"] == "weighted" for col in col_set["columns"])
        buttons = [col["elements"][0] for col in col_set["columns"]]
        assert len(buttons) == 2
        assert all(btn["width"] == "fill" for btn in buttons)
        values = [btn["behaviors"][0]["value"] for btn in buttons]
        assert {"action": "approve", "approval_id": "apr_abc123"} in values
        assert {"action": "cancel", "approval_id": "apr_abc123"} in values

        md_text = _all_card_markdown(card)
        assert "/confirm apr_abc123" in md_text
        assert "/cancel apr_abc123" in md_text
        assert "旧内容" in md_text
        assert "新内容" in md_text

        for status, expected_badge in [
            ("executed", "✅ 已执行"),
            ("cancelled", "🚫 已取消"),
            ("expired", "⏰ 已过期"),
            ("failed", "❌ 执行失败"),
        ]:
            resolved = build_approval_resolved_card(
                apr.model_copy(update={"status": status, "result_message": "详情文本"})
            )
            assert expected_badge in resolved["header"]["title"]["content"]
            assert "column_set" not in [e["tag"] for e in resolved["body"]["elements"]]


# ----------------------------------------------------------------------
# WS Bridge Parsing Tests
# ----------------------------------------------------------------------
class TestWSBridgeParsers:
    def test_parse_text_post_and_mentions(self) -> None:
        raw_text_evt = SimpleNamespace(
            header=SimpleNamespace(event_id="evt_txt_1"),
            event=SimpleNamespace(
                sender=SimpleNamespace(sender_id=SimpleNamespace(open_id="ou_owner_1")),
                message=SimpleNamespace(
                    message_id="om_txt_1",
                    chat_id="oc_grp_1",
                    chat_type="group",
                    message_type="text",
                    content=json.dumps({"text": "@_user_1   总结一下\n第二行"}),
                    mentions=[
                        SimpleNamespace(
                            key="@_user_1",
                            name="Antigravity",
                            id=SimpleNamespace(open_id="ou_bot", user_id=None, union_id=None),
                            tenant_key="tk_1",
                        )
                    ],
                    root_id="",
                    parent_id="om_parent",
                    thread_id=None,
                ),
            ),
        )
        msg = parse_im_message_event(raw_text_evt)
        assert msg.event_id == "evt_txt_1"
        assert msg.chat_type == "group"
        assert msg.parent_id == "om_parent"
        assert msg.root_id is None
        assert strip_bot_mentions(msg.text, msg.mentions) == "总结一下\n第二行"
        # Group `post` messages render @<name> instead of @_user_N; ensure both are stripped
        assert (
            strip_bot_mentions("@Antigravity /status", [{"key": "@_user_1", "name": "Antigravity"}])
            == "/status"
        )
        assert (
            strip_bot_mentions("contact dev@Antigravity.io", [{"key": "@_user_1", "name": "Antigravity"}])
            == "contact dev@Antigravity.io"
        )

        raw_post_evt = SimpleNamespace(
            header=SimpleNamespace(event_id="evt_post_1"),
            event=SimpleNamespace(
                sender=SimpleNamespace(sender_id=SimpleNamespace(open_id="ou_owner_1")),
                message=SimpleNamespace(
                    message_id="om_post_1",
                    chat_id="oc_dm_1",
                    chat_type="p2p",
                    message_type="post",
                    content=json.dumps(
                        {
                            "zh_cn": {
                                "title": "今日需求",
                                "content": [
                                    [
                                        {"tag": "text", "text": "请查看 "},
                                        {"tag": "a", "text": "文档", "href": "https://feishu.cn/docx/abc"},
                                    ],
                                    [{"tag": "img", "image_key": "img_v3_1"}],
                                ],
                            }
                        }
                    ),
                    mentions=[],
                ),
            ),
        )
        post_msg = parse_im_message_event(raw_post_evt)
        assert "今日需求" in post_msg.text
        assert "https://feishu.cn/docx/abc" in post_msg.text
        assert "[图片]" in post_msg.text

    def test_parse_card_action_and_bridge_error_safety(self, test_settings: Settings) -> None:
        raw_cb = SimpleNamespace(
            header=SimpleNamespace(event_id="evt_cb_1"),
            event=SimpleNamespace(
                operator=SimpleNamespace(open_id="ou_owner_1"),
                context=SimpleNamespace(open_message_id="om_card_1", open_chat_id="oc_1"),
                action=SimpleNamespace(value={"action": "approve", "approval_id": "apr_1"}),
            ),
        )
        evt = parse_card_action_event(raw_cb)
        assert evt.operator_open_id == "ou_owner_1"
        assert evt.open_message_id == "om_card_1"
        assert evt.chat_id == "oc_1"
        assert evt.action_value == {"action": "approve", "approval_id": "apr_1"}

        def _boom_msg(_msg: IncomingMessage) -> None:
            raise RuntimeError("boom")

        def _ok_card(_evt: CardActionEvent) -> dict[str, Any]:
            return {
                "toast": {"type": "success", "content": "ok"},
                "card": {"schema": "2.0", "body": {"elements": []}},
            }

        bridge = FeishuWSBridge(test_settings, _boom_msg, _ok_card)
        # Must swallow exception without crashing WS loop
        bridge._handle_im_message(
            SimpleNamespace(
                header=SimpleNamespace(event_id="evt_x"),
                event=SimpleNamespace(
                    sender=SimpleNamespace(sender_id=SimpleNamespace(open_id="ou_1")),
                    message=SimpleNamespace(
                        message_id="om_x",
                        chat_id="oc_x",
                        chat_type="p2p",
                        message_type="text",
                        content='{"text":"hi"}',
                        mentions=[],
                    ),
                ),
            )
        )
        resp = bridge._handle_card_action(raw_cb)
        assert resp.toast is not None
        assert resp.toast.content == "ok"
        assert resp.card is not None
        assert resp.card.type == "raw"


# ----------------------------------------------------------------------
# Orchestrator E2E Tests
# ----------------------------------------------------------------------
class TestBridgeOrchestrator:
    async def test_dedup_drops_duplicate_event_id(
        self,
        test_settings: Settings,
        state_store: StateStore,
        fake_feishu_client: FakeFeishuClient,
    ) -> None:
        runner = FakeAgyRunner()
        docs = FakeDocsService(test_settings)
        orch = BridgeOrchestrator(test_settings, fake_feishu_client, docs, runner, state_store)
        await orch.start()
        try:
            msg = _make_message(event_id="evt_dup_1", message_id="om_dup_1", text="Ping")
            await orch.handle_message(msg)
            await orch.handle_message(msg)
            assert len(runner.calls) == 1
        finally:
            await orch.stop()

    async def test_unauthorized_sender_logged_and_blocked(
        self,
        test_settings: Settings,
        state_store: StateStore,
        fake_feishu_client: FakeFeishuClient,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        runner = FakeAgyRunner()
        docs = FakeDocsService(test_settings)
        orch = BridgeOrchestrator(test_settings, fake_feishu_client, docs, runner, state_store)
        await orch.start()
        try:
            with caplog.at_level(logging.WARNING):
                await orch.handle_message(
                    _make_message(
                        event_id="evt_unauth_p2p",
                        chat_type="p2p",
                        sender_open_id="ou_intruder_99",
                        text="hi",
                    )
                )
            assert "ou_intruder_99" in caplog.text
            assert len(runner.calls) == 0
            # Polite refusal text sent in p2p
            assert len(fake_feishu_client.sent_messages) == 1
            assert fake_feishu_client.sent_messages[0]["kind"] == "text"
            assert "ou_intruder_99" in fake_feishu_client.sent_messages[0]["text"]

            # Silent in group chat (no spam)
            await orch.handle_message(
                _make_message(
                    event_id="evt_unauth_grp",
                    chat_type="group",
                    sender_open_id="ou_intruder_99",
                    text="@_user_1 hi",
                    mentions=[{"key": "@_user_1", "name": "Bot"}],
                )
            )
            assert len(fake_feishu_client.sent_messages) == 1
        finally:
            await orch.stop()

    async def test_group_mentions_and_chat_whitelist(
        self,
        test_settings: Settings,
        state_store: StateStore,
        fake_feishu_client: FakeFeishuClient,
    ) -> None:
        settings = test_settings.model_copy(
            update={
                "feishu": FeishuConfig(
                    allowed_open_ids=["ou_owner_1"],
                    allow_group_at=True,
                    allowed_chat_ids=["oc_allowed_grp"],
                    card_update_interval_seconds=0.2,
                )
            }
        )
        runner = FakeAgyRunner()
        docs = FakeDocsService(settings)
        orch = BridgeOrchestrator(settings, fake_feishu_client, docs, runner, state_store)
        await orch.start()
        try:
            # 1. Group message without mention -> ignored
            await orch.handle_message(
                _make_message(
                    event_id="evt_g1",
                    chat_id="oc_allowed_grp",
                    chat_type="group",
                    text="just chatting",
                    mentions=[],
                )
            )
            assert len(runner.calls) == 0

            # 2. Group message in disallowed chat -> ignored
            await orch.handle_message(
                _make_message(
                    event_id="evt_g2",
                    chat_id="oc_blocked_grp",
                    chat_type="group",
                    text="@_user_1 hello",
                    mentions=[{"key": "@_user_1", "name": "Bot"}],
                )
            )
            assert len(runner.calls) == 0

            # 3. Group message in allowed chat with mention -> mention stripped & processed
            await orch.handle_message(
                _make_message(
                    event_id="evt_g3",
                    chat_id="oc_allowed_grp",
                    chat_type="group",
                    text="@_user_1 请总结周报",
                    mentions=[{"key": "@_user_1", "name": "Bot"}],
                )
            )
            assert len(runner.calls) == 1
            assert "请总结周报" in runner.calls[0]["prompt"]
            assert "@_user_1" not in runner.calls[0]["prompt"]
        finally:
            await orch.stop()

    async def test_per_chat_fifo_order(
        self,
        test_settings: Settings,
        state_store: StateStore,
        fake_feishu_client: FakeFeishuClient,
    ) -> None:
        timeline: list[str] = []

        async def _handler(**kwargs: Any) -> AgyTurnResult:
            label = "first" if "FIRST_MSG" in kwargs["prompt"] else "second"
            timeline.append(f"start:{label}")
            await asyncio.sleep(0.08 if label == "first" else 0.01)
            timeline.append(f"end:{label}")
            return AgyTurnResult(conversation_id="conv_fifo", status="SUCCESS", response=label)

        runner = FakeAgyRunner(_handler)
        docs = FakeDocsService(test_settings)
        orch = BridgeOrchestrator(test_settings, fake_feishu_client, docs, runner, state_store)
        await orch.start()
        try:
            t1 = asyncio.create_task(
                orch.handle_message(_make_message(event_id="evt_f1", message_id="om_f1", text="FIRST_MSG"))
            )
            await asyncio.sleep(0.01)
            t2 = asyncio.create_task(
                orch.handle_message(_make_message(event_id="evt_f2", message_id="om_f2", text="SECOND_MSG"))
            )
            await asyncio.gather(t1, t2)
            assert timeline == ["start:first", "end:first", "start:second", "end:second"]
        finally:
            await orch.stop()

    async def test_cancel_interrupts_running_turn_immediately(
        self,
        test_settings: Settings,
        state_store: StateStore,
        fake_feishu_client: FakeFeishuClient,
    ) -> None:
        started = asyncio.Event()

        async def _slow_handler(**kwargs: Any) -> AgyTurnResult:
            started.set()
            cancel_event: asyncio.Event = kwargs["cancel_event"]
            await asyncio.wait_for(cancel_event.wait(), timeout=5.0)
            raise AgyCancelledError("cancelled by user")

        runner = FakeAgyRunner(_slow_handler)
        docs = FakeDocsService(test_settings)
        orch = BridgeOrchestrator(test_settings, fake_feishu_client, docs, runner, state_store)
        await orch.start()
        try:
            slow_task = asyncio.create_task(
                orch.handle_message(_make_message(event_id="evt_slow", message_id="om_slow", text="Long job"))
            )
            await asyncio.wait_for(started.wait(), timeout=2.0)

            # /cancel must NOT block behind slow_task in FIFO queue!
            await asyncio.wait_for(
                orch.handle_message(_make_message(event_id="evt_cancel", message_id="om_cancel", text="/cancel")),
                timeout=1.0,
            )
            await asyncio.wait_for(slow_task, timeout=2.0)

            # Thinking card was updated to cancelled error card
            assert any(
                "任务已取消" in u["card"]["header"]["title"]["content"]
                for u in fake_feishu_client.updated_cards
            )
        finally:
            await orch.stop()

    async def test_streaming_card_throttling(
        self,
        test_settings: Settings,
        state_store: StateStore,
        fake_feishu_client: FakeFeishuClient,
    ) -> None:
        settings = test_settings.model_copy(
            update={
                "feishu": test_settings.feishu.model_copy(
                    update={"card_update_interval_seconds": 0.3}
                )
            }
        )

        async def _burst_handler(**kwargs: Any) -> AgyTurnResult:
            on_event = kwargs["on_event"]
            for i in range(10):
                await on_event(AgyStreamEvent(event_type="text_delta", text=f"chunk-{i} "))
                await asyncio.sleep(0.005)
            return AgyTurnResult(conversation_id="conv_stream", status="SUCCESS", response="Final answer")

        runner = FakeAgyRunner(_burst_handler)
        docs = FakeDocsService(settings)
        orch = BridgeOrchestrator(settings, fake_feishu_client, docs, runner, state_store)
        await orch.start()
        try:
            await orch.handle_message(_make_message(event_id="evt_stream", text="Stream please"))
            # 1 initial throttled streaming update + 1 final result update (NOT 11!)
            assert len(fake_feishu_client.updated_cards) == 2
            assert "Final answer" in _all_card_markdown(fake_feishu_client.updated_cards[-1]["card"])
        finally:
            await orch.stop()

    async def test_post_turn_approval_dispatch_cas_race_and_auth(
        self,
        test_settings: Settings,
        state_store: StateStore,
        fake_feishu_client: FakeFeishuClient,
    ) -> None:
        staged_ids: list[str] = []

        async def _staging_handler(**kwargs: Any) -> AgyTurnResult:
            # Simulate MCP server staging a PendingApproval in SQLite during the turn
            apr = state_store.create_pending_approval(
                chat_id="oc_chat_1",
                requester_open_id="ou_owner_1",
                action_type="replace_block",
                document_id="doxcnDiary123",
                doc_label="2026 日记",
                summary="替换第一段",
                preview_before="旧正文",
                preview_after="新正文",
                payload={"block_id": "blk_p1", "elements": [{"text_run": {"content": "新正文"}}]},
                ttl_minutes=30,
            )
            staged_ids.append(apr.approval_id)
            return AgyTurnResult(
                conversation_id="conv_apr",
                status="SUCCESS",
                response=f"已提交修改审批 `{apr.approval_id}`，请确认。",
            )

        runner = FakeAgyRunner(_staging_handler)
        docs = FakeDocsService(test_settings, exec_delay=0.05)
        orch = BridgeOrchestrator(test_settings, fake_feishu_client, docs, runner, state_store)
        await orch.start()
        try:
            await orch.handle_message(_make_message(event_id="evt_stage", text="修改第一段"))
            assert len(staged_ids) == 1
            apr_id = staged_ids[0]

            # Sent messages: 1 thinking card + 1 approval card
            assert len(fake_feishu_client.sent_messages) == 2
            approval_msg = fake_feishu_client.sent_messages[1]
            assert "高风险文档修改审批" in approval_msg["card"]["header"]["title"]["content"]

            stored = state_store.get_pending_approval(apr_id)
            assert stored is not None
            assert stored.card_message_id == approval_msg["message_id"]

            # Unauthorized operator rejected
            with pytest.raises(ApprovalForbiddenError):
                await orch.resolve_approval(apr_id, "ou_other_user", "approve")
            assert len(docs.executed_approvals) == 0

            # Concurrent double-approve race: strictly ONE executes!
            res1, res2 = await asyncio.gather(
                orch.resolve_approval(apr_id, "ou_owner_1", "approve"),
                orch.resolve_approval(apr_id, "ou_owner_1", "approve"),
                return_exceptions=True,
            )
            successes = [r for r in (res1, res2) if isinstance(r, PendingApproval)]
            state_errs = [r for r in (res1, res2) if isinstance(r, ApprovalStateError)]
            assert len(successes) == 1
            assert len(state_errs) == 1
            assert successes[0].status == "executed"
            assert len(docs.executed_approvals) == 1

            # Audit log recorded
            logs = state_store.list_recent_audit_logs(chat_id="oc_chat_1")
            assert any(log.action == "execute_replace_block" and log.status == "executed" for log in logs)
        finally:
            await orch.stop()

    async def test_confirm_and_cancel_text_fallbacks_and_slash_commands(
        self,
        test_settings: Settings,
        tmp_path: Path,
        state_store: StateStore,
        fake_feishu_client: FakeFeishuClient,
    ) -> None:
        ws2 = tmp_path / "ws_notes"
        ws2.mkdir()
        settings = test_settings.model_copy(
            update={
                "workspaces": WorkspacesConfig(
                    default="demo",
                    items={
                        "demo": test_settings.workspaces.items["demo"],
                        "notes": WorkspaceEntry(path=str(ws2), description="Notes"),
                    },
                )
            }
        )
        runner = FakeAgyRunner()
        docs = FakeDocsService(settings)
        orch = BridgeOrchestrator(settings, fake_feishu_client, docs, runner, state_store)
        await orch.start()
        try:
            # First run a turn so session gets a conversation_id
            await orch.handle_message(_make_message(event_id="e0", message_id="m0", text="Start"))
            sess = state_store.get_session("oc_chat_1")
            assert sess is not None and sess.agy_conversation_id == "conv_001"

            # /help and /status
            await orch.handle_message(_make_message(event_id="e1", message_id="m1", text="/help"))
            assert "使用指南" in fake_feishu_client.sent_messages[-1]["card"]["header"]["title"]["content"]

            await orch.handle_message(_make_message(event_id="e2", message_id="m2", text="/status"))
            assert "conv_001" in _all_card_markdown(fake_feishu_client.sent_messages[-1]["card"])

            # /ws list & /ws switch (must clear conversation_id!)
            await orch.handle_message(_make_message(event_id="e3", message_id="m3", text="/ws"))
            assert "notes" in _all_card_markdown(fake_feishu_client.sent_messages[-1]["card"])

            await orch.handle_message(_make_message(event_id="e4", message_id="m4", text="/ws notes"))
            sess_after_ws = state_store.get_session("oc_chat_1")
            assert sess_after_ws is not None
            assert sess_after_ws.workspace_name == "notes"
            assert sess_after_ws.agy_conversation_id is None

            # /ws unknown -> error card
            await orch.handle_message(_make_message(event_id="e5", message_id="m5", text="/ws hack"))
            assert fake_feishu_client.sent_messages[-1]["card"]["header"]["template"] == "red"

            # /doc list & /doc switch
            await orch.handle_message(_make_message(event_id="e6", message_id="m6", text="/doc"))
            assert "weekly" in _all_card_markdown(fake_feishu_client.sent_messages[-1]["card"])

            await orch.handle_message(_make_message(event_id="e7", message_id="m7", text="/doc weekly"))
            assert state_store.get_session("oc_chat_1").doc_alias == "weekly"  # type: ignore[union-attr]

            # /model set & /model default
            await orch.handle_message(_make_message(event_id="e8", message_id="m8", text="/model gemini-4"))
            assert state_store.get_session("oc_chat_1").model_override == "gemini-4"  # type: ignore[union-attr]

            await orch.handle_message(_make_message(event_id="e9", message_id="m9", text="/model default"))
            assert state_store.get_session("oc_chat_1").model_override is None  # type: ignore[union-attr]

            # /new clears conversation_id
            state_store.upsert_session(
                state_store.get_session("oc_chat_1").model_copy(update={"agy_conversation_id": "conv_999"})  # type: ignore[union-attr]
            )
            await orch.handle_message(_make_message(event_id="e10", message_id="m10", text="/new"))
            assert state_store.get_session("oc_chat_1").agy_conversation_id is None  # type: ignore[union-attr]

            # Stage two approvals to test /approvals, /confirm <id>, and /cancel <id>
            apr1 = state_store.create_pending_approval(
                chat_id="oc_chat_1",
                requester_open_id="ou_owner_1",
                action_type="replace_block",
                document_id="doxcnDiary123",
                doc_label="2026 日记",
                summary="Change A",
                preview_before="A",
                preview_after="B",
                payload={"block_id": "blk_p1"},
            )
            apr2 = state_store.create_pending_approval(
                chat_id="oc_chat_1",
                requester_open_id="ou_owner_1",
                action_type="delete_blocks",
                document_id="doxcnDiary123",
                doc_label="2026 日记",
                summary="Delete B",
                preview_before="B",
                preview_after="",
                payload={"block_ids": ["blk_p1"]},
            )

            await orch.handle_message(_make_message(event_id="e11", message_id="m11", text="/approvals"))
            apr_list_md = _all_card_markdown(fake_feishu_client.sent_messages[-1]["card"])
            assert apr1.approval_id in apr_list_md
            assert apr2.approval_id in apr_list_md

            await orch.handle_message(
                _make_message(event_id="e12", message_id="m12", text=f"/confirm {apr1.approval_id}")
            )
            assert state_store.get_pending_approval(apr1.approval_id).status == "executed"  # type: ignore[union-attr]
            assert len(docs.executed_approvals) == 1

            await orch.handle_message(
                _make_message(event_id="e13", message_id="m13", text=f"/cancel {apr2.approval_id}")
            )
            assert state_store.get_pending_approval(apr2.approval_id).status == "cancelled"  # type: ignore[union-attr]
        finally:
            await orch.stop()

    def test_threadsafe_submit_and_card_action_sync_across_threads(
        self,
        test_settings: Settings,
        state_store: StateStore,
        fake_feishu_client: FakeFeishuClient,
    ) -> None:
        runner = FakeAgyRunner()
        docs = FakeDocsService(test_settings)
        orch = BridgeOrchestrator(test_settings, fake_feishu_client, docs, runner, state_store)

        loop = asyncio.new_event_loop()
        ready = threading.Event()

        def _bg() -> None:
            asyncio.set_event_loop(loop)
            loop.run_until_complete(orch.start())
            ready.set()
            loop.run_forever()
            loop.close()

        thread = threading.Thread(target=_bg, daemon=True)
        thread.start()
        assert ready.wait(timeout=5.0)
        try:
            # 1. submit_message_threadsafe returns immediately and processes asynchronously
            t0 = time.monotonic()
            orch.submit_message_threadsafe(
                _make_message(event_id="evt_ts_1", message_id="om_ts_1", text="Hello from WS thread")
            )
            assert time.monotonic() - t0 < 0.2

            deadline = time.monotonic() + 3.0
            while len(runner.calls) < 1 and time.monotonic() < deadline:
                time.sleep(0.02)
            assert len(runner.calls) == 1

            # 2. handle_card_action_sync approves cleanly and returns toast + resolved card
            apr = state_store.create_pending_approval(
                chat_id="oc_chat_1",
                requester_open_id="ou_owner_1",
                action_type="replace_block",
                document_id="doxcnDiary123",
                doc_label="2026 日记",
                summary="Threadsafe test",
                preview_before="old",
                preview_after="new",
                payload={"block_id": "blk_p1"},
            )
            # Unauthorized user rejected cleanly with error toast
            denied = orch.handle_card_action_sync(
                CardActionEvent(
                    operator_open_id="ou_stranger",
                    open_message_id="om_card_x",
                    chat_id="oc_chat_1",
                    action_value={"action": "approve", "approval_id": apr.approval_id},
                )
            )
            assert denied["toast"]["type"] == "error"

            # Owner confirms -> executed + resolved card returned
            ok_resp = orch.handle_card_action_sync(
                CardActionEvent(
                    operator_open_id="ou_owner_1",
                    open_message_id="om_card_x",
                    chat_id="oc_chat_1",
                    action_value={"action": "approve", "approval_id": apr.approval_id},
                )
            )
            assert ok_resp["toast"]["type"] == "success"
            assert ok_resp["card"]["type"] == "raw"
            assert "✅ 已执行" in ok_resp["card"]["data"]["header"]["title"]["content"]
            assert len(docs.executed_approvals) == 1
        finally:
            fut = asyncio.run_coroutine_threadsafe(orch.stop(), loop)
            fut.result(timeout=5.0)
            loop.call_soon_threadsafe(loop.stop)
            thread.join(timeout=5.0)

    async def test_media_attachments_and_global_concurrency_and_failed_expired_approvals(
        self,
        test_settings: Settings,
        state_store: StateStore,
        fake_feishu_client: FakeFeishuClient,
    ) -> None:
        class FakeMediaManager:
            def download_incoming_attachments(
                self,
                message: IncomingMessage,
                turn_id: str,
            ) -> list[AttachmentRef]:
                if message.msg_type == "image":
                    return [
                        AttachmentRef(
                            kind="image",
                            file_key="img_k1",
                            file_name="shot.png",
                            local_path=f"/tmp/{turn_id}/shot.png",
                        )
                    ]
                return []

        active = 0
        max_active = 0

        async def _concurrent_handler(**kwargs: Any) -> AgyTurnResult:
            nonlocal active, max_active
            active += 1
            max_active = max(max_active, active)
            await asyncio.sleep(0.06)
            active -= 1
            return AgyTurnResult(conversation_id="conv_c", status="SUCCESS", response="ok")

        runner = FakeAgyRunner(_concurrent_handler)
        docs = FakeDocsService(test_settings)
        orch = BridgeOrchestrator(
            test_settings,
            fake_feishu_client,
            docs,
            runner,
            state_store,
            media_manager=FakeMediaManager(),
        )
        await orch.start()
        try:
            # 1. Image-only message (empty text) still runs and passes attachment path to prompt
            await orch.handle_message(
                _make_message(
                    event_id="evt_img_1",
                    message_id="om_img_1",
                    chat_id="oc_img",
                    msg_type="image",
                    text="",
                )
            )
            assert len(runner.calls) == 1
            assert "shot.png" in runner.calls[0]["prompt"]

            # 2. Global max_concurrency=2 enforced across 3 distinct chats
            await asyncio.gather(
                orch.handle_message(_make_message(event_id="evt_c1", message_id="m_c1", chat_id="oc_c1", text="c1")),
                orch.handle_message(_make_message(event_id="evt_c2", message_id="m_c2", chat_id="oc_c2", text="c2")),
                orch.handle_message(_make_message(event_id="evt_c3", message_id="m_c3", chat_id="oc_c3", text="c3")),
            )
            assert max_active == 2

            # 3. Failed approval execution marks status="failed" and updates card
            docs.fail_execution = True
            apr_fail = state_store.create_pending_approval(
                chat_id="oc_chat_1",
                requester_open_id="ou_owner_1",
                action_type="delete_blocks",
                document_id="doxcnDiary123",
                doc_label="2026 日记",
                summary="Delete failing block",
                preview_before="x",
                preview_after="",
                payload={"block_ids": ["blk_p1"]},
            )
            state_store.mark_approval_card_sent(apr_fail.approval_id, "om_card_fail")
            resolved_fail = await orch.resolve_approval(apr_fail.approval_id, "ou_owner_1", "approve")
            assert resolved_fail.status == "failed"
            assert any(
                u["message_id"] == "om_card_fail"
                and "❌ 执行失败" in u["card"]["header"]["title"]["content"]
                for u in fake_feishu_client.updated_cards
            )

            # 4. Expired approval rejected via /confirm text fallback cleanly
            apr_exp = state_store.create_pending_approval(
                chat_id="oc_chat_1",
                requester_open_id="ou_owner_1",
                action_type="replace_block",
                document_id="doxcnDiary123",
                doc_label="2026 日记",
                summary="Expired change",
                preview_before="a",
                preview_after="b",
                payload={"block_id": "blk_p1"},
                ttl_minutes=-2,
            )
            await orch.handle_message(
                _make_message(
                    event_id="evt_exp_confirm",
                    message_id="m_exp_confirm",
                    text=f"/confirm {apr_exp.approval_id}",
                )
            )
            last_card = fake_feishu_client.sent_messages[-1]["card"]
            assert last_card["header"]["template"] == "red"
            assert "已过期" in _all_card_markdown(last_card)
        finally:
            await orch.stop()

    async def test_verifier_regressions_thinking_status_abort_stop_and_result_format(
        self,
        test_settings: Settings,
        state_store: StateStore,
        fake_feishu_client: FakeFeishuClient,
    ) -> None:
        # 1. Thinking deltas must never leak into streaming cards or final response fallback
        async def _thinking_handler(**kwargs: Any) -> AgyTurnResult:
            on_event = kwargs["on_event"]
            await on_event(
                AgyStreamEvent(
                    event_type="text_delta",
                    step_type="thinking",
                    text="SECRET_CHAIN_OF_THOUGHT",
                )
            )
            await on_event(
                AgyStreamEvent(
                    event_type="text_delta",
                    step_type="agent_response",
                    text="Visible answer only",
                )
            )
            return AgyTurnResult(conversation_id="conv_t1", status="SUCCESS", response="")

        docs = FakeDocsService(test_settings)
        orch = BridgeOrchestrator(
            test_settings,
            fake_feishu_client,
            docs,
            FakeAgyRunner(_thinking_handler),
            state_store,
        )
        await orch.start()
        try:
            await orch.handle_message(_make_message(event_id="evt_think", message_id="om_think", text="Think"))
            for upd in fake_feishu_client.updated_cards:
                assert "SECRET_CHAIN_OF_THOUGHT" not in _all_card_markdown(upd["card"])
            assert "Visible answer only" in _all_card_markdown(fake_feishu_client.updated_cards[-1]["card"])
        finally:
            await orch.stop()

        # 2. Out-of-band /status reports active_running=True while a turn is in flight,
        #    and stop() skips queued messages behind an active turn.
        started = asyncio.Event()
        ran_prompts: list[str] = []

        async def _blocking_handler(**kwargs: Any) -> AgyTurnResult:
            ran_prompts.append(kwargs["prompt"])
            started.set()
            cancel_event: asyncio.Event = kwargs["cancel_event"]
            await asyncio.wait_for(cancel_event.wait(), timeout=5.0)
            raise AgyCancelledError("stopped")

        fake_feishu_client.sent_messages.clear()
        orch2 = BridgeOrchestrator(
            test_settings,
            fake_feishu_client,
            docs,
            FakeAgyRunner(_blocking_handler),
            state_store,
        )
        await orch2.start()
        t_running = asyncio.create_task(
            orch2.handle_message(
                _make_message(
                    event_id="evt_run_1",
                    message_id="om_run_1",
                    chat_type="group",
                    text="@Antigravity RUN_FIRST",
                    mentions=[{"key": "@_user_1", "name": "Antigravity"}],
                )
            )
        )
        await asyncio.wait_for(started.wait(), timeout=2.0)

        # Queue a second turn behind t_running in the same thread
        t_queued = asyncio.create_task(
            orch2.handle_message(
                _make_message(
                    event_id="evt_run_2",
                    message_id="om_run_2",
                    chat_type="group",
                    text="@Antigravity SHOULD_NOT_RUN",
                    mentions=[{"key": "@_user_1", "name": "Antigravity"}],
                    root_id="om_run_1",
                )
            )
        )
        await asyncio.sleep(0.02)

        # /status via group `post` style @Bot mention in the same thread must respond immediately with 🟢 执行中
        await asyncio.wait_for(
            orch2.handle_message(
                _make_message(
                    event_id="evt_status_oob",
                    message_id="om_status_oob",
                    chat_type="group",
                    msg_type="post",
                    text="@Antigravity /status",
                    mentions=[{"key": "@_user_1", "name": "Antigravity"}],
                    root_id="om_run_1",
                )
            ),
            timeout=1.0,
        )
        assert "🟢 执行中" in _all_card_markdown(fake_feishu_client.sent_messages[-1]["card"])

        # Stopping cancels running turn AND does not start queued turn
        await orch2.stop()
        await asyncio.gather(t_running, t_queued, return_exceptions=True)
        assert len(ran_prompts) == 1
        assert "SHOULD_NOT_RUN" not in ran_prompts[0]

        # 3. Aborted turn auto-cancels unnotified approvals staged during that turn
        staged_id: list[str] = []

        async def _aborting_handler(**kwargs: Any) -> AgyTurnResult:
            apr = state_store.create_pending_approval(
                chat_id="oc_chat_1",
                requester_open_id="ou_owner_1",
                action_type="replace_block",
                document_id="doxcnDiary123",
                doc_label="2026 日记",
                summary="Orphan change",
                preview_before="old",
                preview_after="new",
                payload={"block_id": "blk_p1"},
            )
            staged_id.append(apr.approval_id)
            raise RuntimeError("subprocess crashed mid-turn")

        orch3 = BridgeOrchestrator(
            test_settings,
            fake_feishu_client,
            docs,
            FakeAgyRunner(_aborting_handler),
            state_store,
        )
        await orch3.start()
        try:
            await orch3.handle_message(_make_message(event_id="evt_abort", message_id="om_abort", text="Crash"))
            assert len(staged_id) == 1
            reloaded = state_store.get_pending_approval(staged_id[0])
            assert reloaded is not None
            assert reloaded.status == "cancelled"
            assert reloaded.result_message == "Turn aborted before completion"
            assert state_store.list_pending_approvals("oc_chat_1", only_unnotified=True) == []
        finally:
            await orch3.stop()

        # 4. Concise human-readable formatting for FeishuDocService execute_approved_action dicts (no "message" key)
        class StructuredDocsService(FakeDocsService):
            def execute_approved_action(self, approval: PendingApproval) -> dict[str, Any]:
                if approval.action_type == "replace_block":
                    return {
                        "status": "executed",
                        "action_type": "replace_block",
                        "document_id": approval.document_id,
                        "block_id": "blk_p1",
                        "updated_block": {"block_id": "blk_p1", "huge": "raw json"},
                    }
                return {
                    "status": "executed",
                    "action_type": "delete_blocks",
                    "document_id": approval.document_id,
                    "deleted_block_ids": ["blk_1", "blk_2"],
                    "deleted_count": 2,
                    "deleted_ranges": [{"parent_block_id": approval.document_id, "start_index": 0, "end_index": 2}],
                }

        sdocs = StructuredDocsService(test_settings)
        orch4 = BridgeOrchestrator(test_settings, fake_feishu_client, sdocs, FakeAgyRunner(), state_store)
        await orch4.start()
        try:
            apr_rep = state_store.create_pending_approval(
                chat_id="oc_chat_1",
                requester_open_id="ou_owner_1",
                action_type="replace_block",
                document_id="doxcnDiary123",
                doc_label="2026 日记",
                summary="Replace",
                preview_before="old",
                preview_after="new",
                payload={"block_id": "blk_p1"},
            )
            res_rep = await orch4.resolve_approval(apr_rep.approval_id, "ou_owner_1", "approve")
            assert res_rep.result_message == "已更新文档 `doxcnDiary123` 中的块 `blk_p1`。"
            assert "updated_block" not in (res_rep.result_message or "")

            apr_del = state_store.create_pending_approval(
                chat_id="oc_chat_1",
                requester_open_id="ou_owner_1",
                action_type="delete_blocks",
                document_id="doxcnDiary123",
                doc_label="2026 日记",
                summary="Delete",
                preview_before="x",
                preview_after="",
                payload={"block_ids": ["blk_1", "blk_2"]},
            )
            res_del = await orch4.resolve_approval(apr_del.approval_id, "ou_owner_1", "approve")
            assert res_del.result_message == "已从文档 `doxcnDiary123` 删除 2 个块。"
            assert "deleted_ranges" not in (res_del.result_message or "")
        finally:
            await orch4.stop()

    async def test_topic_group_thread_isolation_concurrency_and_reply_in_thread(
        self,
        test_settings: Settings,
        state_store: StateStore,
        fake_feishu_client: FakeFeishuClient,
    ) -> None:
        # 1. Verify `topic_group` event chat_type normalizes to "group"
        raw_topic_event = SimpleNamespace(
            header=SimpleNamespace(event_id="evt_tg_parse"),
            event=SimpleNamespace(
                sender=SimpleNamespace(sender_id=SimpleNamespace(open_id="ou_owner_1")),
                message=SimpleNamespace(
                    message_id="om_topic_root_1",
                    chat_id="oc_topic_grp",
                    chat_type="topic_group",
                    message_type="text",
                    content=json.dumps({"text": "@_user_1 开始话题1"}),
                    mentions=[SimpleNamespace(key="@_user_1", name="Antigravity 助手", id=None, tenant_key=None)],
                    root_id=None,
                    parent_id=None,
                    thread_id="omt_1",
                ),
            ),
        )
        parsed_topic = parse_im_message_event(raw_topic_event)
        assert parsed_topic.chat_type == "group"
        assert parsed_topic.thread_id == "omt_1"

        # 2. Thread-scoped isolation: 2 topics in the SAME group run concurrently & keep separate agy sessions
        active = 0
        max_active = 0
        seq = 0

        async def _thread_handler(**kwargs: Any) -> AgyTurnResult:
            nonlocal active, max_active, seq
            active += 1
            max_active = max(max_active, active)
            await asyncio.sleep(0.05)
            active -= 1
            if kwargs.get("conversation_id"):
                conv_id = kwargs["conversation_id"]
            else:
                seq += 1
                conv_id = f"conv_topic_{seq}"
            # Stage an approval inside topic 1's first turn
            if "需要审批" in kwargs["prompt"]:
                state_store.create_pending_approval(
                    chat_id="oc_topic_grp::thread::om_t1_root",
                    requester_open_id="ou_owner_1",
                    action_type="move_drive_file",
                    document_id="doxcnDiary123",
                    doc_label="日记",
                    summary="移动日记",
                    preview_before="root",
                    preview_after="archive",
                    payload={"file_token": "doxcnDiary123", "file_type": "docx", "target_folder_token": "fld_1"},
                )
            return AgyTurnResult(conversation_id=conv_id, status="SUCCESS", response=f"reply:{conv_id}")

        runner = FakeAgyRunner(_thread_handler)
        docs = FakeDocsService(test_settings)
        orch = BridgeOrchestrator(test_settings, fake_feishu_client, docs, runner, state_store)
        await orch.start()
        try:
            mention = [{"key": "@_user_1", "name": "Antigravity 助手"}]
            t1_root = _make_message(
                event_id="evt_t1_1",
                message_id="om_t1_root",
                chat_id="oc_topic_grp",
                chat_type="group",
                text="@_user_1 话题1 需要审批",
                mentions=mention,
            )
            t2_root = _make_message(
                event_id="evt_t2_1",
                message_id="om_t2_root",
                chat_id="oc_topic_grp",
                chat_type="group",
                text="@_user_1 话题2 独立任务",
                mentions=mention,
            )
            # Both topics in the SAME group run concurrently!
            await asyncio.gather(orch.handle_message(t1_root), orch.handle_message(t2_root))
            assert max_active == 2

            s1 = state_store.get_session("oc_topic_grp::thread::om_t1_root")
            s2 = state_store.get_session("oc_topic_grp::thread::om_t2_root")
            assert s1 is not None and s2 is not None
            assert s1.agy_conversation_id is not None and s2.agy_conversation_id is not None
            assert s1.agy_conversation_id != s2.agy_conversation_id

            # All group cards (thinking + approval card) replied inside their threads!
            assert all(m["reply_in_thread"] is True for m in fake_feishu_client.sent_messages)
            assert any(
                m["reply_to_message_id"] == "om_t1_root"
                and m["reply_in_thread"] is True
                and "高风险" in m["card"]["header"]["title"]["content"]
                for m in fake_feishu_client.sent_messages
            )

            # Follow-up inside topic 1 (root_id == om_t1_root) resumes s1's exact agy_conversation_id!
            t1_followup = _make_message(
                event_id="evt_t1_2",
                message_id="om_t1_reply2",
                chat_id="oc_topic_grp",
                chat_type="group",
                text="@_user_1 继续话题1",
                mentions=mention,
                root_id="om_t1_root",
                thread_id="omt_1",
            )
            await orch.handle_message(t1_followup)
            assert runner.calls[-1]["conversation_id"] == s1.agy_conversation_id

            # /status inside topic 1 shows thread subtitle
            t1_status = _make_message(
                event_id="evt_t1_3",
                message_id="om_t1_reply3",
                chat_id="oc_topic_grp",
                chat_type="group",
                text="@_user_1 /status",
                mentions=mention,
                root_id="om_t1_root",
                thread_id="omt_1",
            )
            await orch.handle_message(t1_status)
            assert "话题独立会话" in fake_feishu_client.sent_messages[-1]["card"]["header"]["subtitle"]["content"]
        finally:
            await orch.stop()

        # 3. require_group_mention=False allows mention-free messages from allowed user & ignores bot self-echoes
        mention_free_settings = test_settings.model_copy(
            update={
                "feishu": test_settings.feishu.model_copy(update={"require_group_mention": False})
            }
        )
        runner2 = FakeAgyRunner()
        orch2 = BridgeOrchestrator(
            mention_free_settings, fake_feishu_client, docs, runner2, state_store
        )
        await orch2.start()
        try:
            # Bot self-echo (`sender_type="app"`) is silently ignored
            await orch2.handle_message(
                IncomingMessage(
                    event_id="evt_bot_echo",
                    message_id="om_bot_echo",
                    chat_id="oc_topic_grp",
                    chat_type="group",
                    sender_open_id="",
                    sender_type="app",
                    msg_type="interactive",
                    text="echo",
                )
            )
            assert len(runner2.calls) == 0

            # Owner message without @mention works cleanly in thread!
            await orch2.handle_message(
                _make_message(
                    event_id="evt_no_at",
                    message_id="om_no_at",
                    chat_id="oc_topic_grp",
                    chat_type="group",
                    text="/help",
                    mentions=[],
                    root_id="om_t1_root",
                )
            )
            assert "Feishu Agent 使用指南" in fake_feishu_client.sent_messages[-1]["card"]["header"]["title"]["content"]
        finally:
            await orch2.stop()
