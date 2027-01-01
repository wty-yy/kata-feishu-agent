"""Unit tests for Feishu completion notifications (new_card / ping / patch_only, summary, @mention, recall)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from feishu_agent.agy.runtime_info import AgyRuntimeInfoService
from feishu_agent.bridge.orchestrator import BridgeOrchestrator
from feishu_agent.config import FeishuConfig, Settings
from feishu_agent.exceptions import (
    AgyCancelledError,
    AgyExecutionError,
    AgyTimeoutError,
    FeishuAPIError,
)
from feishu_agent.feishu.cards import (
    build_approval_card,
    build_batch_approval_card,
    build_error_card,
    build_progress_collapsed_card,
    build_result_card,
    format_card_at_mention,
    format_card_summary,
    is_valid_open_id,
)
from feishu_agent.models import (
    AgyTurnResult,
    ChatSession,
    IncomingMessage,
    PendingApproval,
)
from feishu_agent.storage.store import StateStore, iso_utc


class _DummyDocsService:
    def list_configured_docs(self) -> list[dict[str, str]]:
        return []

    def execute_approved_action(self, approval: Any) -> dict[str, Any]:
        return {"ok": True}


class _ControlledRunner:
    """Stub AgyRunner that returns a scripted result or raises an exception."""

    def __init__(
        self,
        *,
        response: str = "任务已完成，指标一切正常。",
        duration_seconds: float = 1.0,
        error: Exception | None = None,
    ) -> None:
        self.response = response
        self.duration_seconds = duration_seconds
        self.error = error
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
        allow_slash_commands: bool = False,
    ) -> AgyTurnResult:
        self.calls.append(
            {
                "prompt": prompt,
                "conversation_id": conversation_id,
                "allow_slash_commands": allow_slash_commands,
            }
        )
        if self.error is not None:
            raise self.error
        return AgyTurnResult(
            conversation_id=conversation_id or "conv_notify_001",
            status="SUCCESS",
            response=self.response,
            duration_seconds=self.duration_seconds,
        )


def _make_msg(
    text: str,
    *,
    event_id: str = "ev_1",
    message_id: str = "om_u1",
    chat_id: str = "oc_group_1",
    chat_type: str = "group",
    sender_open_id: str = "ou_owner_1",
    root_id: str | None = None,
) -> IncomingMessage:
    return IncomingMessage(
        event_id=event_id,
        message_id=message_id,
        chat_id=chat_id,
        chat_type=chat_type,  # type: ignore[arg-type]
        sender_open_id=sender_open_id,
        msg_type="text",
        text=text,
        root_id=root_id,
    )


def _card_md(card: dict[str, Any]) -> str:
    return "\n".join(
        str(el.get("content", ""))
        for el in card.get("body", {}).get("elements", [])
        if el.get("tag") == "markdown"
    )


def _with_feishu(settings: Settings, **overrides: Any) -> Settings:
    overrides.setdefault("require_group_mention", False)
    return settings.model_copy(
        update={"feishu": settings.feishu.model_copy(update=overrides)}
    )


# ======================================================================
# 1. Config Validation & Card Helpers (Summary + @Mention)
# ======================================================================
def test_feishu_notify_config_defaults_and_validation() -> None:
    cfg = FeishuConfig()
    assert cfg.completion_notify_mode == "new_card"
    assert cfg.recall_progress_card is True
    assert cfg.notify_min_seconds == 6.0
    assert cfg.notify_mention_in_group is True

    with pytest.raises(ValidationError):
        FeishuConfig(completion_notify_mode="invalid_mode")  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        FeishuConfig(notify_min_seconds=-1.0)


def test_open_id_validation_and_card_summary_formatting() -> None:
    assert is_valid_open_id("ou_0123456789abcdef0123456789abcdef") is True
    assert is_valid_open_id("ou_owner_1") is True
    assert is_valid_open_id("") is False
    assert is_valid_open_id(None) is False
    assert is_valid_open_id("all") is False
    assert is_valid_open_id('ou_bad"><script>') is False

    assert format_card_at_mention("ou_owner_1") == '<at id="ou_owner_1"></at>'
    assert format_card_at_mention("bad_id") == ""

    raw = '<at id="ou_1"></at> **训练完成**：查看 [详细报告](https://example.com) `loss=0.12`\n> 第二行'
    summary = format_card_summary("✅ Antigravity 已回复", raw)
    assert "<at" not in summary
    assert "https://example.com" not in summary
    assert "详细报告" in summary
    assert "loss=0.12" in summary
    assert "\n" not in summary

    long_summary = format_card_summary("✅ 回复", "字" * 200, max_chars=40)
    assert len(long_summary) <= 40
    assert long_summary.endswith("…")

    # Verify Schema 2.0 config.summary on key cards
    res_card = build_result_card("demo", "", "一切顺利", mention_open_id="ou_owner_1")
    assert res_card["schema"] == "2.0"
    assert "subtitle" not in res_card["header"]
    assert "一切顺利" in res_card["config"]["summary"]["content"]
    assert '<at id="ou_owner_1"></at>' in _card_md(res_card)

    err_card = build_error_card("执行超时", "命令超时 600s", mention_open_id="ou_owner_1")
    assert "执行超时" in err_card["config"]["summary"]["content"]
    assert '<at id="ou_owner_1"></at>' in _card_md(err_card)

    collapsed = build_progress_collapsed_card("demo", "", duration_seconds=12.3, tool_calls_count=4)
    assert collapsed["header"]["template"] == "grey"
    assert "subtitle" not in collapsed["header"]
    assert "执行进度已收起" in collapsed["config"]["summary"]["content"]

    apr = PendingApproval(
        approval_id="apr_1",
        chat_id="oc_1",
        requester_open_id="ou_owner_1",
        document_id="dox_1",
        doc_label="diary",
        action_type="replace_block",
        payload={},
        summary="更新今日总结",
        preview_before="旧",
        preview_after="新",
        created_at=iso_utc(),
        updated_at=iso_utc(),
        expires_at=iso_utc(),
    )
    assert "待审批" in build_approval_card(apr)["config"]["summary"]["content"]
    assert "批量操作待审批" in build_batch_approval_card([apr, apr])["config"]["summary"]["content"]


# ======================================================================
# 2. Fast vs Slow Turn Delivery in `new_card` Mode (Group Thread & P2P)
# ======================================================================
async def test_fast_reply_patches_silently_without_recall_or_mention(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
) -> None:
    settings = _with_feishu(test_settings, completion_notify_mode="new_card", notify_min_seconds=6.0)
    runner = _ControlledRunner(response="秒回测试结果", duration_seconds=1.2)
    orch = BridgeOrchestrator(
        settings,
        fake_feishu_client,
        _DummyDocsService(),  # type: ignore[arg-type]
        runner,  # type: ignore[arg-type]
        state_store,
        runtime_info=AgyRuntimeInfoService(settings),
    )
    await orch.start()
    try:
        await orch.handle_message(_make_msg("快速问题", chat_type="group"))
        # Only thinking card was sent; final result patched in-place quietly
        assert len(fake_feishu_client.sent_messages) == 1
        assert len(fake_feishu_client.updated_cards) == 1
        assert fake_feishu_client.deleted_messages == []
        final_card = fake_feishu_client.updated_cards[-1]["card"]
        assert "秒回测试结果" in _card_md(final_card)
        assert "<at id=" not in _card_md(final_card)
    finally:
        await orch.stop()


async def test_slow_reply_new_card_mode_group_thread_and_p2p(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
) -> None:
    settings = _with_feishu(
        test_settings,
        completion_notify_mode="new_card",
        recall_progress_card=True,
        notify_min_seconds=6.0,
        notify_mention_in_group=True,
    )
    runner = _ControlledRunner(response="长任务分析完成：准确率提升 3.2%。", duration_seconds=14.8)
    orch = BridgeOrchestrator(
        settings,
        fake_feishu_client,
        _DummyDocsService(),  # type: ignore[arg-type]
        runner,  # type: ignore[arg-type]
        state_store,
        runtime_info=AgyRuntimeInfoService(settings),
    )
    await orch.start()
    try:
        # 1. Group topic thread -> new final card in thread with @mention + summary, old progress card recalled
        await orch.handle_message(
            _make_msg("跑一个长任务", event_id="ev_g1", message_id="om_g1", chat_id="oc_grp", chat_type="group")
        )
        assert len(fake_feishu_client.sent_messages) == 2
        thinking_msg = fake_feishu_client.sent_messages[0]
        final_msg = fake_feishu_client.sent_messages[1]
        assert final_msg["kind"] == "interactive"
        assert final_msg["reply_in_thread"] is True
        assert final_msg["reply_to_message_id"] == "om_g1"
        assert fake_feishu_client.deleted_messages == [thinking_msg["message_id"]]
        assert fake_feishu_client.updated_cards == []
        assert '<at id="ou_owner_1"></at>' in _card_md(final_msg["card"])
        assert "准确率提升 3.2%" in final_msg["card"]["config"]["summary"]["content"]

        # 2. Direct P2P -> new final card with summary, NO @mention, old progress card recalled
        await orch.handle_message(
            _make_msg("私聊长任务", event_id="ev_p1", message_id="om_p1", chat_id="oc_p2p", chat_type="p2p")
        )
        assert len(fake_feishu_client.sent_messages) == 4
        p2p_thinking = fake_feishu_client.sent_messages[2]
        p2p_final = fake_feishu_client.sent_messages[3]
        assert p2p_final["reply_in_thread"] is False
        assert "<at id=" not in _card_md(p2p_final["card"])
        assert "准确率提升 3.2%" in p2p_final["card"]["config"]["summary"]["content"]
        assert fake_feishu_client.deleted_messages == [
            thinking_msg["message_id"],
            p2p_thinking["message_id"],
        ]
    finally:
        await orch.stop()


async def test_new_card_mode_group_mention_can_be_disabled(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
) -> None:
    settings = _with_feishu(
        test_settings,
        completion_notify_mode="new_card",
        notify_min_seconds=6.0,
        notify_mention_in_group=False,
    )
    runner = _ControlledRunner(response="无艾特完成", duration_seconds=9.0)
    orch = BridgeOrchestrator(
        settings,
        fake_feishu_client,
        _DummyDocsService(),  # type: ignore[arg-type]
        runner,  # type: ignore[arg-type]
        state_store,
        runtime_info=AgyRuntimeInfoService(settings),
    )
    await orch.start()
    try:
        await orch.handle_message(_make_msg("不要艾特我", chat_type="group"))
        assert len(fake_feishu_client.sent_messages) == 2
        assert "<at id=" not in _card_md(fake_feishu_client.sent_messages[-1]["card"])
    finally:
        await orch.stop()


# ======================================================================
# 3. `new_card` Graceful Fallbacks (No Recall, Delete Error, Send Error)
# ======================================================================
async def test_new_card_without_recall_collapses_progress_card(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
) -> None:
    settings = _with_feishu(
        test_settings,
        completion_notify_mode="new_card",
        recall_progress_card=False,
        notify_min_seconds=6.0,
    )
    runner = _ControlledRunner(response="不撤回但收起旧进度卡", duration_seconds=10.0)
    orch = BridgeOrchestrator(
        settings,
        fake_feishu_client,
        _DummyDocsService(),  # type: ignore[arg-type]
        runner,  # type: ignore[arg-type]
        state_store,
        runtime_info=AgyRuntimeInfoService(settings),
    )
    await orch.start()
    try:
        await orch.handle_message(_make_msg("不撤回测试", chat_type="group"))
        assert len(fake_feishu_client.sent_messages) == 2
        assert fake_feishu_client.deleted_messages == []
        assert len(fake_feishu_client.updated_cards) == 1
        collapsed = fake_feishu_client.updated_cards[0]["card"]
        assert collapsed["header"]["template"] == "grey"
        assert "执行进度已收起" in collapsed["header"]["title"]["content"]
    finally:
        await orch.stop()


async def test_new_card_falls_back_to_collapse_when_delete_fails(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
) -> None:
    def _failing_delete(message_id: str) -> None:
        raise FeishuAPIError("recall denied", code=230027)

    fake_feishu_client.delete_message = _failing_delete
    settings = _with_feishu(
        test_settings,
        completion_notify_mode="new_card",
        recall_progress_card=True,
        notify_min_seconds=6.0,
    )
    runner = _ControlledRunner(response="撤回失败仍成功送达", duration_seconds=10.0)
    orch = BridgeOrchestrator(
        settings,
        fake_feishu_client,
        _DummyDocsService(),  # type: ignore[arg-type]
        runner,  # type: ignore[arg-type]
        state_store,
        runtime_info=AgyRuntimeInfoService(settings),
    )
    await orch.start()
    try:
        await orch.handle_message(_make_msg("撤回失败兜底", chat_type="group"))
        # New final card delivered intact
        assert len(fake_feishu_client.sent_messages) == 2
        assert "撤回失败仍成功送达" in _card_md(fake_feishu_client.sent_messages[-1]["card"])
        # Old progress card cleanly collapsed instead of crashing
        assert len(fake_feishu_client.updated_cards) == 1
        assert fake_feishu_client.updated_cards[0]["card"]["header"]["template"] == "grey"
    finally:
        await orch.stop()


async def test_new_card_falls_back_to_patch_when_final_send_fails(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
) -> None:
    orig_send_card = fake_feishu_client.send_card_message
    call_count = 0

    def _flaky_send_card(*args: Any, **kwargs: Any) -> str:
        nonlocal call_count
        call_count += 1
        if call_count == 2:
            raise FeishuAPIError("temporary send failure")
        return orig_send_card(*args, **kwargs)

    fake_feishu_client.send_card_message = _flaky_send_card
    settings = _with_feishu(
        test_settings,
        completion_notify_mode="new_card",
        notify_min_seconds=6.0,
    )
    runner = _ControlledRunner(response="发新卡失败时原地补写", duration_seconds=11.0)
    orch = BridgeOrchestrator(
        settings,
        fake_feishu_client,
        _DummyDocsService(),  # type: ignore[arg-type]
        runner,  # type: ignore[arg-type]
        state_store,
        runtime_info=AgyRuntimeInfoService(settings),
    )
    await orch.start()
    try:
        await orch.handle_message(_make_msg("发新卡异常兜底", chat_type="group"))
        # Fell back to patching the progress card so user never loses the answer, and never recalled it
        assert fake_feishu_client.deleted_messages == []
        assert len(fake_feishu_client.updated_cards) == 1
        assert "发新卡失败时原地补写" in _card_md(fake_feishu_client.updated_cards[0]["card"])
    finally:
        await orch.stop()


# ======================================================================
# 4. `ping` and `patch_only` Modes
# ======================================================================
async def test_ping_mode_patches_card_and_sends_one_line_text_notification(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
) -> None:
    settings = _with_feishu(
        test_settings,
        completion_notify_mode="ping",
        notify_min_seconds=6.0,
        notify_mention_in_group=True,
    )
    runner = _ControlledRunner(response="Ping 模式完成汇报", duration_seconds=9.5)
    orch = BridgeOrchestrator(
        settings,
        fake_feishu_client,
        _DummyDocsService(),  # type: ignore[arg-type]
        runner,  # type: ignore[arg-type]
        state_store,
        runtime_info=AgyRuntimeInfoService(settings),
    )
    await orch.start()
    try:
        # Group thread: in-place patched card (no <at>) + 1-line text with <at user_id="...">
        await orch.handle_message(
            _make_msg("群聊 ping", event_id="ev_pg", message_id="om_pg", chat_id="oc_grp", chat_type="group")
        )
        assert fake_feishu_client.deleted_messages == []
        assert len(fake_feishu_client.updated_cards) == 1
        assert "<at id=" not in _card_md(fake_feishu_client.updated_cards[-1]["card"])
        ping_msg = fake_feishu_client.sent_messages[-1]
        assert ping_msg["kind"] == "text"
        assert ping_msg["reply_in_thread"] is True
        assert ping_msg["reply_to_message_id"] == "om_pg"
        assert ping_msg["text"].startswith('<at user_id="ou_owner_1">你</at> ')
        assert "Ping 模式完成汇报" in ping_msg["text"]

        # P2P: in-place patched card + 1-line text WITHOUT <at user_id=...>
        await orch.handle_message(
            _make_msg("私聊 ping", event_id="ev_pp", message_id="om_pp", chat_id="oc_p2p", chat_type="p2p")
        )
        p2p_ping = fake_feishu_client.sent_messages[-1]
        assert p2p_ping["kind"] == "text"
        assert "<at " not in p2p_ping["text"]
        assert "Ping 模式完成汇报" in p2p_ping["text"]
    finally:
        await orch.stop()


async def test_patch_only_mode_stays_silent_even_for_long_turns_and_errors(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
) -> None:
    settings = _with_feishu(
        test_settings,
        completion_notify_mode="patch_only",
        notify_min_seconds=0.0,
    )
    runner = _ControlledRunner(response="静默原地更新", duration_seconds=30.0)
    orch = BridgeOrchestrator(
        settings,
        fake_feishu_client,
        _DummyDocsService(),  # type: ignore[arg-type]
        runner,  # type: ignore[arg-type]
        state_store,
        runtime_info=AgyRuntimeInfoService(settings),
    )
    await orch.start()
    try:
        await orch.handle_message(_make_msg("长任务静默", event_id="ev_po1", message_id="om_po1"))
        assert len(fake_feishu_client.sent_messages) == 1
        assert len(fake_feishu_client.updated_cards) == 1
        assert fake_feishu_client.deleted_messages == []
        assert "<at id=" not in _card_md(fake_feishu_client.updated_cards[-1]["card"])

        runner.error = AgyTimeoutError("command timed out")
        await orch.handle_message(_make_msg("超时也静默", event_id="ev_po2", message_id="om_po2"))
        assert len(fake_feishu_client.sent_messages) == 2
        assert len(fake_feishu_client.updated_cards) == 2
        assert fake_feishu_client.deleted_messages == []
        assert "<at id=" not in _card_md(fake_feishu_client.updated_cards[-1]["card"])
    finally:
        await orch.stop()


# ======================================================================
# 5. Errors Always Notify; User `/cancel` Patches Quietly; `/compact` Error Notifies
# ======================================================================
@pytest.mark.parametrize(
    ("exc", "expected_title"),
    [
        (AgyTimeoutError("运行超过 600s 超时"), "执行超时"),
        (AgyExecutionError("agy CLI exit 1"), "Antigravity 执行失败"),
    ],
)
async def test_timeout_and_execution_error_always_notify_immediately(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
    exc: Exception,
    expected_title: str,
) -> None:
    settings = _with_feishu(
        test_settings,
        completion_notify_mode="new_card",
        notify_min_seconds=60.0,  # high threshold, yet errors must still force-notify
    )
    runner = _ControlledRunner(error=exc)
    orch = BridgeOrchestrator(
        settings,
        fake_feishu_client,
        _DummyDocsService(),  # type: ignore[arg-type]
        runner,  # type: ignore[arg-type]
        state_store,
        runtime_info=AgyRuntimeInfoService(settings),
    )
    await orch.start()
    try:
        await orch.handle_message(_make_msg("触发异常", chat_type="group"))
        assert len(fake_feishu_client.sent_messages) == 2
        err_card = fake_feishu_client.sent_messages[-1]["card"]
        assert err_card["header"]["template"] == "red"
        assert expected_title in err_card["header"]["title"]["content"]
        assert '<at id="ou_owner_1"></at>' in _card_md(err_card)
        assert expected_title in err_card["config"]["summary"]["content"]
        assert len(fake_feishu_client.deleted_messages) == 1
    finally:
        await orch.stop()


async def test_user_cancel_does_not_trigger_completion_notification(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
) -> None:
    settings = _with_feishu(
        test_settings,
        completion_notify_mode="new_card",
        notify_min_seconds=0.0,
    )
    runner = _ControlledRunner(error=AgyCancelledError("cancelled by user"))
    orch = BridgeOrchestrator(
        settings,
        fake_feishu_client,
        _DummyDocsService(),  # type: ignore[arg-type]
        runner,  # type: ignore[arg-type]
        state_store,
        runtime_info=AgyRuntimeInfoService(settings),
    )
    await orch.start()
    try:
        await orch.handle_message(_make_msg("取消任务", chat_type="group"))
        assert len(fake_feishu_client.sent_messages) == 1
        assert len(fake_feishu_client.updated_cards) == 1
        assert fake_feishu_client.deleted_messages == []
        cancel_card = fake_feishu_client.updated_cards[-1]["card"]
        assert "任务已取消" in cancel_card["header"]["title"]["content"]
        assert "<at id=" not in _card_md(cancel_card)
    finally:
        await orch.stop()


async def test_compact_error_forces_notification_and_fast_compact_patches_quietly(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
) -> None:
    settings = _with_feishu(
        test_settings,
        completion_notify_mode="new_card",
        notify_min_seconds=6.0,
    )
    runner = _ControlledRunner(response="", duration_seconds=1.5)
    orch = BridgeOrchestrator(
        settings,
        fake_feishu_client,
        _DummyDocsService(),  # type: ignore[arg-type]
        runner,  # type: ignore[arg-type]
        state_store,
        runtime_info=AgyRuntimeInfoService(settings),
    )
    state_store.upsert_session(
        ChatSession(
            chat_id="oc_group_1::thread::om_c1",
            workspace_name="demo",
            doc_alias="diary",
            agy_conversation_id="conv_compact_notify",
            updated_at=iso_utc(),
        )
    )
    await orch.start()
    try:
        # 1. Fast compact (<6s) -> patches quietly
        await orch.handle_message(
            _make_msg("/compact", event_id="ev_c1", message_id="om_c1", chat_type="group")
        )
        assert len(fake_feishu_client.sent_messages) == 1
        assert len(fake_feishu_client.updated_cards) == 1
        assert fake_feishu_client.deleted_messages == []

        # 2. Failed compact -> force-notifies with new red card + @mention + recalls progress card
        runner.error = AgyExecutionError("compact subprocess crashed")
        await orch.handle_message(
            _make_msg(
                "/compact",
                event_id="ev_c2",
                message_id="om_c2",
                chat_type="group",
                root_id="om_c1",
            )
        )
        assert len(fake_feishu_client.sent_messages) == 3
        err_card = fake_feishu_client.sent_messages[-1]["card"]
        assert err_card["header"]["template"] == "red"
        assert "上下文压缩失败" in err_card["header"]["title"]["content"]
        assert '<at id="ou_owner_1"></at>' in _card_md(err_card)
        assert len(fake_feishu_client.deleted_messages) == 1
    finally:
        await orch.stop()


# ======================================================================
# 6. `ping` Mode Fixes (notify_min_seconds=0.0, progress_card=None, Queued Order, Fallbacks, Chat-Scoped Group Goals)
# ======================================================================
async def test_ping_mode_zero_threshold_notifies_fast_and_slow_but_not_cancel(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
) -> None:
    settings = _with_feishu(
        test_settings,
        completion_notify_mode="ping",
        recall_progress_card=False,
        notify_min_seconds=0.0,
        notify_mention_in_group=True,
    )
    runner = _ControlledRunner(response="秒回也发完成提醒", duration_seconds=0.3)
    orch = BridgeOrchestrator(
        settings,
        fake_feishu_client,
        _DummyDocsService(),  # type: ignore[arg-type]
        runner,  # type: ignore[arg-type]
        state_store,
        runtime_info=AgyRuntimeInfoService(settings),
    )
    await orch.start()
    try:
        # 1. Fast group thread turn -> patches in-place (zero recall) + sends <at user_id> ping
        await orch.handle_message(
            _make_msg("快问群聊", event_id="ev_z1", message_id="om_z1", chat_id="oc_zgrp", chat_type="group")
        )
        assert fake_feishu_client.deleted_messages == []
        assert len(fake_feishu_client.updated_cards) == 1
        ping1 = fake_feishu_client.sent_messages[-1]
        assert ping1["kind"] == "text"
        assert ping1["reply_in_thread"] is True
        assert ping1["text"].startswith('<at user_id="ou_owner_1">你</at> ')
        assert "秒回也发完成提醒" in ping1["text"]

        # 2. Fast P2P turn -> patches in-place + plain text ping (no <at>)
        await orch.handle_message(
            _make_msg("快问私聊", event_id="ev_z2", message_id="om_z2", chat_id="oc_zp2p", chat_type="p2p")
        )
        ping2 = fake_feishu_client.sent_messages[-1]
        assert ping2["kind"] == "text"
        assert "<at " not in ping2["text"]
        assert "秒回也发完成提醒" in ping2["text"]

        # 3. Cancelled turn stays silent (no ping)
        sent_before_cancel = len(fake_feishu_client.sent_messages)
        runner.error = AgyCancelledError("user cancelled")
        await orch.handle_message(
            _make_msg("取消不提醒", event_id="ev_z3", message_id="om_z3", chat_id="oc_zgrp", chat_type="group")
        )
        # Only thinking card sent, no text ping
        new_msgs = fake_feishu_client.sent_messages[sent_before_cancel:]
        assert len(new_msgs) == 1
        assert new_msgs[0]["kind"] == "interactive"
    finally:
        await orch.stop()


async def test_ping_mode_queued_turns_preserve_order_and_ping_immediately(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
) -> None:
    turn1_started = asyncio.Event()
    release_turn1 = asyncio.Event()

    class _TwoStepRunner:
        async def run_turn(self, *, prompt: str, **kwargs: Any) -> AgyTurnResult:
            if "PING_Q1" in prompt:
                turn1_started.set()
                await asyncio.wait_for(release_turn1.wait(), timeout=5.0)
                return AgyTurnResult(
                    conversation_id="conv_pq",
                    status="SUCCESS",
                    response="PING_A1",
                    duration_seconds=1.0,
                )
            return AgyTurnResult(
                conversation_id="conv_pq",
                status="SUCCESS",
                response="PING_A2",
                duration_seconds=1.0,
            )

    settings = _with_feishu(
        test_settings,
        completion_notify_mode="ping",
        recall_progress_card=False,
        notify_min_seconds=0.0,
        notify_mention_in_group=True,
        preserve_reply_order_on_queue=True,
    )
    orch = BridgeOrchestrator(
        settings,
        fake_feishu_client,
        _DummyDocsService(),  # type: ignore[arg-type]
        _TwoStepRunner(),  # type: ignore[arg-type]
        state_store,
        runtime_info=AgyRuntimeInfoService(settings),
    )
    await orch.start()
    try:
        t1 = asyncio.create_task(
            orch.handle_message(_make_msg("PING_Q1", event_id="ev_pq1", message_id="om_pq1", root_id="om_pq_root"))
        )
        await asyncio.wait_for(turn1_started.wait(), timeout=2.0)
        q1_card_id = fake_feishu_client.sent_messages[0]["message_id"]

        t2 = asyncio.create_task(
            orch.handle_message(_make_msg("PING_Q2", event_id="ev_pq2", message_id="om_pq2", root_id="om_pq_root"))
        )
        await asyncio.sleep(0.03)
        release_turn1.set()
        await asyncio.wait_for(asyncio.gather(t1, t2), timeout=5.0)

        # Zero recalls anywhere (even on receipt card!)
        assert fake_feishu_client.deleted_messages == []
        # Q1 patched in-place right on its original card
        q1_updates = [u for u in fake_feishu_client.updated_cards if u["message_id"] == q1_card_id]
        assert any("PING_A1" in _card_md(u["card"]) for u in q1_updates)
        # BOTH Q1 and Q2 emitted completion @mention pings
        pings = [m for m in fake_feishu_client.sent_messages if m["kind"] == "text"]
        assert len(pings) == 2
        assert all(p["text"].startswith('<at user_id="ou_owner_1">你</at> ') for p in pings)
        assert any("PING A1" in p["text"] for p in pings)
        assert any("PING A2" in p["text"] for p in pings)
    finally:
        await orch.stop()


async def test_ping_mode_with_none_progress_card_embeds_at_mention(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
) -> None:
    settings = _with_feishu(
        test_settings,
        completion_notify_mode="ping",
        notify_min_seconds=0.0,
        notify_mention_in_group=True,
    )
    orch = BridgeOrchestrator(
        settings,
        fake_feishu_client,
        _DummyDocsService(),  # type: ignore[arg-type]
        _ControlledRunner(),  # type: ignore[arg-type]
        state_store,
        runtime_info=AgyRuntimeInfoService(settings),
    )
    await orch.start()
    try:
        msg = _make_msg("无进度卡测试", event_id="ev_np1", message_id="om_np1", chat_type="group")
        preserve_pos, effective_force, mention_id, _ = orch._plan_turn_delivery(
            session_key="oc_group_1::thread::om_np1",
            tkey="oc_group_1::thread::om_np1",
            msg=msg,
            source_messages=None,
            card_msg_id=None,
            prompt_arrival_seq=1,
            interleaved_before_card=False,
            elapsed_seconds=1.0,
            force_notify=False,
            ping_summary="✅ 回复已完成",
        )
        assert preserve_pos is False
        assert mention_id == "ou_owner_1"

        res_card = build_result_card("demo", "", "直接新发卡结果", mention_open_id=mention_id)
        await orch._deliver_final_card(
            chat_id="oc_group_1",
            card=res_card,
            progress_card_msg_id=None,
            reply_to_message_id="om_np1",
            reply_in_thread=True,
            elapsed_seconds=1.0,
            workspace_name="demo",
            doc_alias="diary",
            requester_open_id="ou_owner_1",
            is_group=True,
            ping_summary="✅ 回复已完成",
            force_notify=effective_force,
        )
        assert len(fake_feishu_client.sent_messages) == 1
        assert '<at id="ou_owner_1"></at>' in _card_md(fake_feishu_client.sent_messages[0]["card"])
    finally:
        await orch.stop()


async def test_new_card_send_failure_fallback_still_sends_mention_ping(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
) -> None:
    orig_send_card = fake_feishu_client.send_card_message
    call_count = 0

    def _flaky_send_card(*args: Any, **kwargs: Any) -> str:
        nonlocal call_count
        call_count += 1
        if call_count == 2:
            raise FeishuAPIError("temporary send failure")
        return orig_send_card(*args, **kwargs)

    fake_feishu_client.send_card_message = _flaky_send_card
    settings = _with_feishu(
        test_settings,
        completion_notify_mode="new_card",
        notify_min_seconds=6.0,
        notify_mention_in_group=True,
    )
    runner = _ControlledRunner(response="新卡失败兜底仍艾特", duration_seconds=12.0)
    orch = BridgeOrchestrator(
        settings,
        fake_feishu_client,
        _DummyDocsService(),  # type: ignore[arg-type]
        runner,  # type: ignore[arg-type]
        state_store,
        runtime_info=AgyRuntimeInfoService(settings),
    )
    await orch.start()
    try:
        await orch.handle_message(_make_msg("兜底艾特", event_id="ev_fb1", message_id="om_fb1", chat_type="group"))
        assert len(fake_feishu_client.updated_cards) == 1
        assert "新卡失败兜底仍艾特" in _card_md(fake_feishu_client.updated_cards[0]["card"])
        pings = [m for m in fake_feishu_client.sent_messages if m["kind"] == "text"]
        assert len(pings) == 1
        assert pings[0]["text"].startswith('<at user_id="ou_owner_1">你</at> ')
        assert "新卡失败兜底仍艾特" in pings[0]["text"]
    finally:
        await orch.stop()


async def test_chat_scoped_group_goal_reminder_still_mentions_user(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
) -> None:
    settings = _with_feishu(
        test_settings,
        group_session_scope="chat",
        completion_notify_mode="ping",
        notify_min_seconds=0.0,
        notify_mention_in_group=True,
    )
    runner = _ControlledRunner(response="定时巡检完成", duration_seconds=1.0)
    orch = BridgeOrchestrator(
        settings,
        fake_feishu_client,
        _DummyDocsService(),  # type: ignore[arg-type]
        runner,  # type: ignore[arg-type]
        state_store,
        runtime_info=AgyRuntimeInfoService(settings),
    )
    await orch.start()
    try:
        # First message in chat-scoped group records chat_type="group" (persisted in SQLite)
        await orch.handle_message(
            _make_msg(
                "/remind 10m 站会开始",
                event_id="ev_rem_grp",
                message_id="om_rem_grp",
                chat_id="oc_chat_scope_grp",
                chat_type="group",
            )
        )
        goals = state_store.list_goal_tasks(session_key="oc_chat_scope_grp")
        assert len(goals) == 1
        # Simulate restart by clearing in-memory cache (must still read persisted chat_type)
        orch._chat_types.clear()
        await orch._execute_goal_check(goals[0].goal_id)
        rem_cards = [
            m["card"]
            for m in fake_feishu_client.sent_messages
            if m["kind"] == "interactive" and "站会开始" in _card_md(m["card"])
        ]
        assert rem_cards
        assert '<at id="ou_owner_1"></at>' in _card_md(rem_cards[-1])
    finally:
        await orch.stop()


def test_turn_duration_guard_and_final_segment_summary() -> None:
    from feishu_agent.bridge.orchestrator import TurnProgressTracker, _resolve_turn_duration
    from feishu_agent.models import AgyStreamEvent

    # Cumulative conversation lifetime from resumed agy sessions (e.g. 36h) must be ignored
    assert _resolve_turn_duration(12.5, 129349.3) == pytest.approx(12.5)
    assert _resolve_turn_duration(125.0, 125.4) == pytest.approx(125.4)
    # Instant mocked unit-test turns preserve mock duration_seconds
    assert _resolve_turn_duration(0.002, 12.0) == pytest.approx(12.0)

    # Final segment text ignores interim pre-tool notes and captures the real final summary
    tracker = TurnProgressTracker()
    tracker.on_event(AgyStreamEvent(event_type="text_delta", text="正在等待单元测试结果。"))
    tracker.on_event(
        AgyStreamEvent(
            event_type="tool_call",
            text="run_command: pytest",
            step_type="tool",
            state="ACTIVE",
            raw={"step_update": {"step_index": 1, "tool_name": "run_command"}},
        )
    )
    tracker.on_event(
        AgyStreamEvent(
            event_type="tool_result",
            text="run_command: pytest",
            step_type="tool",
            state="DONE",
            raw={"step_update": {"step_index": 1, "tool_name": "run_command"}},
        )
    )
    tracker.on_event(AgyStreamEvent(event_type="text_delta", text="全部修复完成并已通过 202 项测试！"))
    assert tracker.final_segment_text == "全部修复完成并已通过 202 项测试！"


# ======================================================================
# 7. RC3 Regressions: UTF-8 Byte Budget, Plain-Text Fallback & Thinking Card Guard
# ======================================================================
def test_card_utf8_byte_budget_enforced_for_large_cjk_and_goal_history() -> None:
    from feishu_agent.feishu.cards import (
        MAX_CARD_JSON_BYTES,
        build_goal_checkin_card,
        card_json_byte_size,
    )
    from feishu_agent.models import GoalTask

    # 1. >12k CJK chars (>36 KB UTF-8) with an unclosed fenced code block stays <= 28 KB
    huge_cjk = "测试中文报告段落，包含关键指标与链接。\n" * 800 + "```python\n" + "甲乙丙丁" * 1000 + "\n```"
    assert len(huge_cjk.encode("utf-8")) > 36_000
    card = build_result_card("demo", "notes", huge_cjk, mention_open_id="ou_owner_1")
    assert card_json_byte_size(card) <= MAX_CARD_JSON_BYTES
    md = _card_md(card)
    assert "超出飞书卡片单条大小限制" in md
    assert '<at id="ou_owner_1"></at>' in md
    # Balanced code fences after truncation
    assert md.count("```") % 2 == 0

    # 2. Goal card with heavy history + huge current report drops oldest panels first & stays <= 28 KB
    now = iso_utc()
    history = [
        {
            "iter": idx,
            "at": now,
            "outcome": "continue",
            "summary": f"历史阶段 {idx}：" + ("详细日志内容" * 150),
            "duration_seconds": 3.0,
            "tool_calls_count": 2,
        }
        for idx in range(1, 8)
    ]
    goal = GoalTask(
        goal_id="goal_big01",
        session_key="oc_big::thread::om_b1",
        feishu_chat_id="oc_big",
        requester_open_id="ou_owner_1",
        goal_prompt="监控大型任务",
        status="active",
        interval_seconds=600,
        iteration_count=8,
        next_run_at=now,
        phase_history=history,
        created_at=now,
        updated_at=now,
    )
    big_goal_card = build_goal_checkin_card(goal, "最新巡检报告：" + ("中文总结条目\n" * 1200))
    assert card_json_byte_size(big_goal_card) <= MAX_CARD_JSON_BYTES


@pytest.mark.parametrize(
    ("mode", "preserve_position", "progress_id"),
    [
        ("new_card", False, "om_prog_1"),
        ("new_card", True, "om_prog_1"),
        ("ping", False, "om_prog_1"),
        ("new_card", False, None),
    ],
)
async def test_deliver_final_card_falls_back_to_chunked_plain_text_when_card_apis_fail(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
    mode: str,
    preserve_position: bool,
    progress_id: str | None,
) -> None:
    """When both send_card_message and update_card_message fail, deliver full text in chunks inside the thread."""
    def _always_fail_send(*args: Any, **kwargs: Any) -> str:
        raise FeishuAPIError("card payload rejected", code=230099)

    def _always_fail_update(*args: Any, **kwargs: Any) -> None:
        raise FeishuAPIError("card patch rejected", code=230099)

    fake_feishu_client.send_card_message = _always_fail_send
    fake_feishu_client.update_card_message = _always_fail_update

    settings = _with_feishu(
        test_settings,
        completion_notify_mode=mode,
        notify_min_seconds=0.0,
        notify_mention_in_group=True,
    )
    orch = BridgeOrchestrator(
        settings,
        fake_feishu_client,
        _DummyDocsService(),  # type: ignore[arg-type]
        _ControlledRunner(),  # type: ignore[arg-type]
        state_store,
        runtime_info=AgyRuntimeInfoService(settings),
    )
    await orch.start()
    try:
        # >12 KB UTF-8 forces multiple plain-text chunks
        long_reply = "\n".join(f"第 {i:03d} 条关键分析结论：参数收敛正常。" for i in range(1, 320))
        assert len(long_reply.encode("utf-8")) > 14_000
        card = build_result_card("demo", "", long_reply)
        delivered_id = await orch._deliver_final_card(
            chat_id="oc_grp_fb",
            card=card,
            progress_card_msg_id=progress_id,
            reply_to_message_id="om_anchor_1",
            reply_in_thread=True,
            elapsed_seconds=12.0,
            workspace_name="demo",
            doc_alias="",
            requester_open_id="ou_owner_1",
            is_group=True,
            ping_summary="✅ 回复已完成",
            force_notify=True,
            preserve_position=preserve_position,
            fallback_text=long_reply,
        )
        assert delivered_id is not None
        text_msgs = [m for m in fake_feishu_client.sent_messages if m["kind"] == "text"]
        assert len(text_msgs) >= 2
        assert all(m["reply_in_thread"] is True for m in text_msgs)
        assert all(m["reply_to_message_id"] == "om_anchor_1" for m in text_msgs)
        combined = "\n".join(m["text"] for m in text_msgs)
        assert "第 001 条关键分析结论" in combined
        assert "第 319 条关键分析结论" in combined
    finally:
        await orch.stop()


async def test_run_ai_turn_survives_thinking_card_failure_and_card_delivery_failure(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
) -> None:
    """Initial thinking_card failure never aborts a turn; final card API error falls back cleanly to text."""
    orig_send_card = fake_feishu_client.send_card_message
    send_calls = 0

    def _fail_first_then_succeed(*args: Any, **kwargs: Any) -> str:
        nonlocal send_calls
        send_calls += 1
        if send_calls == 1:
            raise FeishuAPIError("transient thinking card error", code=500)
        return orig_send_card(*args, **kwargs)

    fake_feishu_client.send_card_message = _fail_first_then_succeed
    settings = _with_feishu(
        test_settings,
        completion_notify_mode="new_card",
        notify_min_seconds=0.0,
    )
    runner = _ControlledRunner(response="即使初始思考卡失败也照常送达最终回复", duration_seconds=2.0)
    orch = BridgeOrchestrator(
        settings,
        fake_feishu_client,
        _DummyDocsService(),  # type: ignore[arg-type]
        runner,  # type: ignore[arg-type]
        state_store,
        runtime_info=AgyRuntimeInfoService(settings),
    )
    await orch.start()
    try:
        await orch.handle_message(
            _make_msg("测试思考卡失败恢复", event_id="ev_tf1", message_id="om_tf1", chat_type="group")
        )
        assert len(runner.calls) == 1
        assert len(fake_feishu_client.sent_messages) == 1
        final_msg = fake_feishu_client.sent_messages[0]
        assert final_msg["kind"] == "interactive"
        assert final_msg["reply_in_thread"] is True
        assert final_msg["reply_to_message_id"] == "om_tf1"
        assert "即使初始思考卡失败也照常送达最终回复" in _card_md(final_msg["card"])
    finally:
        await orch.stop()


async def test_run_ai_turn_never_replaces_completed_reply_with_error_card_on_card_api_failure(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
) -> None:
    """When final card send+patch both fail after agy succeeds, deliver plain text — never an error card."""
    orig_send_card = fake_feishu_client.send_card_message
    send_calls = 0

    def _thinking_ok_final_fails(*args: Any, **kwargs: Any) -> str:
        nonlocal send_calls
        send_calls += 1
        if send_calls == 1:
            return orig_send_card(*args, **kwargs)
        raise FeishuAPIError("card rejected", code=230099)

    def _update_fails(*args: Any, **kwargs: Any) -> None:
        raise FeishuAPIError("card patch rejected", code=230099)

    fake_feishu_client.send_card_message = _thinking_ok_final_fails
    fake_feishu_client.update_card_message = _update_fails
    settings = _with_feishu(
        test_settings,
        completion_notify_mode="new_card",
        notify_min_seconds=0.0,
    )
    runner = _ControlledRunner(response="这是已完成的重要答复内容", duration_seconds=5.0)
    orch = BridgeOrchestrator(
        settings,
        fake_feishu_client,
        _DummyDocsService(),  # type: ignore[arg-type]
        runner,  # type: ignore[arg-type]
        state_store,
        runtime_info=AgyRuntimeInfoService(settings),
    )
    await orch.start()
    try:
        await orch.handle_message(
            _make_msg("测试卡片全失败降级", event_id="ev_cf1", message_id="om_cf1", chat_type="group")
        )
        text_msgs = [m for m in fake_feishu_client.sent_messages if m["kind"] == "text"]
        assert len(text_msgs) == 1
        assert text_msgs[0]["reply_in_thread"] is True
        assert "这是已完成的重要答复内容" in text_msgs[0]["text"]
        assert "处理消息时发生异常" not in text_msgs[0]["text"]
    finally:
        await orch.stop()


# ======================================================================
# 8. Interim Waiting / Progress Segment Filtering Regressions
# ======================================================================
def test_tracker_filters_interim_waiting_and_progress_segments_but_keeps_real_reports() -> None:
    from feishu_agent.bridge.orchestrator import TurnProgressTracker
    from feishu_agent.models import AgyStreamEvent

    # 1. Exact reproduction of multi-background-task `Waiting for ... (task-XXXX)` chain
    tracker = TurnProgressTracker()
    w1 = "Waiting for the quick cluster & config check (`task-6863`) to finish."
    w2 = "Waiting for prewarm enqueue and asset SHA256 verification (`task-6869`) to finish."
    w3 = "Waiting for pure-CPU E2E smoke tests (`suite_a` & `suite_b`) and `[gpu-node-2]` prewarm check (`task-6873`)."
    final_body = "**Stage 1 批量任务已在双卡同步启动！**\n\n### 1. 算力与任务实时状态\n全部正常。"

    tracker.on_event(
        AgyStreamEvent(
            event_type="text_delta",
            text=w1,
            step_type="agent_response",
            state="DONE",
            raw={"step_update": {"step_index": 6864}},
        )
    )
    assert tracker.render_display_text() == w1

    tracker.on_event(
        AgyStreamEvent(
            event_type="status",
            text="",
            step_type="system_message",
            state="DONE",
            raw={"step_update": {"step_index": 6865}},
        )
    )
    tracker.on_event(
        AgyStreamEvent(
            event_type="tool_call",
            text="run_command: prewarm",
            step_type="tool",
            state="ACTIVE",
            raw={"step_update": {"step_index": 6868, "tool_name": "run_command"}},
        )
    )
    tracker.on_event(
        AgyStreamEvent(
            event_type="tool_result",
            text="run_command: prewarm",
            step_type="tool",
            state="DONE",
            raw={"step_update": {"step_index": 6868, "tool_name": "run_command"}},
        )
    )
    tracker.on_event(
        AgyStreamEvent(
            event_type="text_delta",
            text=w2,
            step_type="agent_response",
            state="DONE",
            raw={"step_update": {"step_index": 6870}},
        )
    )
    # Streaming card must replace stale Waiting line instead of stacking them
    assert tracker.render_display_text() == w2

    tracker.on_event(
        AgyStreamEvent(
            event_type="text_delta",
            text=w3,
            step_type="agent_response",
            state="DONE",
            raw={"step_update": {"step_index": 6874}},
        )
    )
    assert tracker.render_display_text() == w3

    tracker.on_event(
        AgyStreamEvent(
            event_type="text_delta",
            text=final_body,
            step_type="agent_response",
            state="DONE",
            raw={"step_update": {"step_index": 7038}},
        )
    )
    concatenated_cli_result = "\n".join([w1, w2, w3, final_body])
    resolved = tracker.resolve_final_text(concatenated_cli_result)
    assert resolved == final_body
    assert "Waiting for" not in resolved
    assert tracker.final_segment_text == final_body

    # 2. Background task wakeup with ONLY `system_message` (NO tool call between Waiting and final reply)
    t_notool = TurnProgressTracker()
    wait_line = "Waiting for live GPU fleet check (`task-6843`) to finish."
    real_reply = "**目前没有卡在训练**，全部 GPU 均已空闲。"
    t_notool.on_event(
        AgyStreamEvent(
            event_type="text_delta",
            text=wait_line,
            step_type="agent_response",
            state="ACTIVE",
        )
    )
    assert (
        t_notool.on_event(
            AgyStreamEvent(
                event_type="status",
                text="",
                step_type="system_message",
                state="DONE",
            )
        )
        is False
    )
    t_notool.on_event(
        AgyStreamEvent(
            event_type="text_delta",
            text=real_reply,
            step_type="agent_response",
            state="ACTIVE",
        )
    )
    assert t_notool.resolve_final_text(f"{wait_line}\n{real_reply}") == real_reply
    assert t_notool.final_segment_text == real_reply

    # 3. Dual substantive structured reports (e.g. scorecard + deep-dive) must BOTH be preserved
    t_dual = TurnProgressTracker()
    report_1 = "### 21:08 CST 里程碑复查\n\n| 节点 | 状态 |\n|---|---|\n| gpu-node-1 | 完成 |"
    report_2 = "### 21:14 CST 根因定位\n\n已确认无评测逻辑 Bug 并完成配置修复。"
    t_dual.on_event(
        AgyStreamEvent(
            event_type="text_delta",
            text=report_1,
            step_type="agent_response",
            state="DONE",
            raw={"step_update": {"step_index": 10}},
        )
    )
    t_dual.on_event(
        AgyStreamEvent(
            event_type="text_delta",
            text=report_2,
            step_type="agent_response",
            state="DONE",
            raw={"step_update": {"step_index": 20}},
        )
    )
    dual_resolved = t_dual.resolve_final_text(f"{report_1}\n{report_2}")
    assert report_1 in dual_resolved
    assert report_2 in dual_resolved

    # 4. Goal directives in an earlier segment are NEVER dropped
    t_goal = TurnProgressTracker()
    seg_dir = "Waiting for verification (`task-99`) to finish.\n<!-- GOAL_INTERVAL: 10m -->"
    seg_end = "巡检完成，训练正常。"
    t_goal.on_event(AgyStreamEvent(event_type="text_delta", text=seg_dir, state="DONE"))
    t_goal.on_event(AgyStreamEvent(event_type="text_delta", text=seg_end, state="DONE"))
    goal_resolved = t_goal.resolve_final_text(f"{seg_dir}\n{seg_end}")
    assert "<!-- GOAL_INTERVAL: 10m -->" in goal_resolved
    assert seg_end in goal_resolved

    # 5. Fallback leading-Waiting-line stripping when no multi-segment stream events arrived,
    #    and guard against emptying a reply that ONLY contains a waiting line.
    t_empty = TurnProgressTracker()
    assert t_empty.resolve_final_text(f"{w1}\n{w2}\n{final_body}") == final_body
    assert t_empty.resolve_final_text(w1) == w1


async def test_orchestrator_final_card_strips_interim_waiting_lines(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
) -> None:
    from feishu_agent.models import AgyStreamEvent

    w1 = "Waiting for the quick cluster & config check (`task-6863`) to finish."
    w2 = "Waiting for prewarm enqueue (`task-6869`) to finish."
    final_body = "Stage 1 批量任务已在双卡同步启动，全部校验通过。"

    class _MultiSegmentWaitingRunner:
        async def run_turn(self, **kwargs: Any) -> AgyTurnResult:
            on_event = kwargs.get("on_event")
            if on_event is not None:
                await on_event(
                    AgyStreamEvent(
                        event_type="text_delta",
                        text=w1,
                        step_type="agent_response",
                        state="DONE",
                        raw={"step_update": {"step_index": 1}},
                    )
                )
                await on_event(
                    AgyStreamEvent(
                        event_type="tool_call",
                        text="run_command: check fleet",
                        step_type="tool",
                        state="ACTIVE",
                        raw={"step_update": {"step_index": 2, "tool_name": "run_command"}},
                    )
                )
                await on_event(
                    AgyStreamEvent(
                        event_type="tool_result",
                        text="run_command: check fleet",
                        step_type="tool",
                        state="DONE",
                        raw={"step_update": {"step_index": 2, "tool_name": "run_command"}},
                    )
                )
                await on_event(
                    AgyStreamEvent(
                        event_type="text_delta",
                        text=w2,
                        step_type="agent_response",
                        state="DONE",
                        raw={"step_update": {"step_index": 3}},
                    )
                )
                await on_event(
                    AgyStreamEvent(
                        event_type="status",
                        text="",
                        step_type="system_message",
                        state="DONE",
                        raw={"step_update": {"step_index": 4}},
                    )
                )
                await on_event(
                    AgyStreamEvent(
                        event_type="text_delta",
                        text=final_body,
                        step_type="agent_response",
                        state="DONE",
                        raw={"step_update": {"step_index": 5}},
                    )
                )
            return AgyTurnResult(
                conversation_id="conv_wait_fix",
                status="SUCCESS",
                response=f"{w1}\n{w2}\n{final_body}",
                duration_seconds=8.0,
            )

    settings = _with_feishu(
        test_settings,
        completion_notify_mode="new_card",
        notify_min_seconds=0.0,
    )
    orch = BridgeOrchestrator(
        settings,
        fake_feishu_client,
        _DummyDocsService(),  # type: ignore[arg-type]
        _MultiSegmentWaitingRunner(),  # type: ignore[arg-type]
        state_store,
        runtime_info=AgyRuntimeInfoService(settings),
    )
    await orch.start()
    try:
        await orch.handle_message(
            _make_msg("启动 Stage 1", event_id="ev_wait_fix", message_id="om_wait_fix", chat_type="group")
        )
        final_cards = [
            m["card"]
            for m in fake_feishu_client.sent_messages
            if m["kind"] == "interactive" and final_body in _card_md(m["card"])
        ]
        assert len(final_cards) == 1
        md = _card_md(final_cards[0])
        assert final_body in md
        assert "Waiting for" not in md
        assert "task-6863" not in md
        assert "task-6869" not in md
    finally:
        await orch.stop()
