"""Unit tests for queued message receipt cards, default batch merging, /queue, /now, and ⚡ 立刻插话."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from feishu_agent.bridge.orchestrator import BridgeOrchestrator
from feishu_agent.config import Settings
from feishu_agent.exceptions import AgyCancelledError
from feishu_agent.feishu.cards import (
    build_help_card,
    build_queue_list_card,
    build_queued_card,
    build_queued_resolved_card,
)
from feishu_agent.models import (
    AgyStreamEvent,
    AgyTurnResult,
    AttachmentRef,
    CardActionEvent,
    IncomingMessage,
)
from feishu_agent.storage.store import StateStore


class _DummyDocsService:
    def list_configured_docs(self) -> list[dict[str, str]]:
        return []

    def execute_approved_action(self, approval: Any) -> dict[str, Any]:
        return {"ok": True}


class _ScriptedRunner:
    """Async stub AgyRunner supporting blocking turns, init events, and cancellation."""

    def __init__(self, handler: Any) -> None:
        self._handler = handler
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
        call = {
            "prompt": prompt,
            "workspace_path": workspace_path,
            "conversation_id": conversation_id,
            "model": model,
            "on_event": on_event,
            "cancel_event": cancel_event,
            "allow_slash_commands": allow_slash_commands,
        }
        self.calls.append(call)
        return await self._handler(**call)


def _with_feishu(settings: Settings, **overrides: Any) -> Settings:
    merged = {"require_group_mention": False, **overrides}
    return settings.model_copy(
        update={"feishu": settings.feishu.model_copy(update=merged)}
    )


def _make_msg(
    text: str,
    *,
    event_id: str,
    message_id: str,
    chat_id: str = "oc_group_q",
    chat_type: str = "group",
    sender_open_id: str = "ou_owner_1",
    root_id: str | None = "om_root_1",
    attachments: list[AttachmentRef] | None = None,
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
        attachments=attachments or [],
    )


def _card_md(card: dict[str, Any]) -> str:
    return "\n".join(
        str(el.get("content", ""))
        for el in card.get("body", {}).get("elements", [])
        if el.get("tag") == "markdown"
    )


def _card_buttons(card: dict[str, Any]) -> list[dict[str, Any]]:
    buttons: list[dict[str, Any]] = []
    for el in card.get("body", {}).get("elements", []):
        if el.get("tag") == "column_set":
            for col in el.get("columns", []):
                for sub in col.get("elements", []):
                    if sub.get("tag") == "button":
                        buttons.append(sub)
    return buttons


# ======================================================================
# 1. Card Builders & Help Card
# ======================================================================
def test_queued_card_shows_only_instant_steer_button() -> None:
    single = build_queued_card(
        ["顺便检查一下单测"],
        session_key="oc_1::thread::om_root",
        requester_open_id="ou_owner_1",
        merge_enabled=True,
    )
    assert single["schema"] == "2.0"
    assert single["header"]["title"]["content"] == "📥 已加入待执行队列"
    assert "合并在下一轮一起发送" in _card_md(single)
    assert "顺便检查一下单测" in single["config"]["summary"]["content"]

    btns = _card_buttons(single)
    assert len(btns) == 1
    assert btns[0]["text"]["content"] == "⚡ 立刻插话"
    cb_val = btns[0]["behaviors"][0]["value"]
    assert cb_val["action"] == "queue_steer"
    assert cb_val["session_key"] == "oc_1::thread::om_root"
    assert cb_val["requester_open_id"] == "ou_owner_1"

    multi = build_queued_card(
        ["第一条补充", "第二条补充"],
        session_key="oc_1",
        requester_open_id="ou_owner_1",
        merge_enabled=True,
    )
    assert "共 2 条" in multi["header"]["title"]["content"]
    assert "1. 第一条补充" in _card_md(multi)
    assert "2. 第二条补充" in _card_md(multi)
    assert len(_card_buttons(multi)) == 1

    seq = build_queued_card(
        ["第一条", "第二条"],
        session_key="oc_1",
        requester_open_id="ou_owner_1",
        merge_enabled=False,
    )
    assert "按顺序依次执行" in _card_md(seq)

    resolved = build_queued_resolved_card("steering", count=2)
    assert resolved["header"]["title"]["content"] == "⚡ 已触发立刻插话"
    assert not _card_buttons(resolved)

    empty_list = build_queue_list_card(
        [],
        session_key="oc_1",
        requester_open_id="ou_owner_1",
        merge_enabled=True,
        active_running=True,
    )
    assert "暂无待执行消息" in _card_md(empty_list)
    assert not _card_buttons(empty_list)

    non_empty_list = build_queue_list_card(
        ["补充 A", "补充 B"],
        session_key="oc_1",
        requester_open_id="ou_owner_1",
        merge_enabled=True,
        active_running=True,
    )
    assert len(_card_buttons(non_empty_list)) == 1
    assert _card_buttons(non_empty_list)[0]["text"]["content"] == "⚡ 立刻插话"

    help_md = _card_md(build_help_card())
    assert "/now" in help_md
    assert "/steer" in help_md
    assert "/queue" in help_md


# ======================================================================
# 2. Default Queue Merging + Single Receipt Card Upsert & Recall
# ======================================================================
async def test_queued_messages_merge_by_default_and_upsert_single_receipt_card(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
) -> None:
    turn1_started = asyncio.Event()
    release_turn1 = asyncio.Event()

    async def _handler(**kwargs: Any) -> AgyTurnResult:
        if "TURN_ONE" in kwargs["prompt"]:
            turn1_started.set()
            await asyncio.wait_for(release_turn1.wait(), timeout=5.0)
            return AgyTurnResult(
                conversation_id="conv_merge_1",
                status="SUCCESS",
                response="第一轮完成",
                duration_seconds=0.5,
            )
        return AgyTurnResult(
            conversation_id="conv_merge_1",
            status="SUCCESS",
            response="合并轮完成",
            duration_seconds=0.5,
        )

    settings = _with_feishu(
        test_settings,
        allowed_open_ids=["ou_owner_1", "ou_other_user"],
        queue_merge_messages=True,
        recall_progress_card=True,
        notify_min_seconds=60.0,
    )
    runner = _ScriptedRunner(_handler)
    orch = BridgeOrchestrator(settings, fake_feishu_client, _DummyDocsService(), runner, state_store)
    await orch.start()
    try:
        t1 = asyncio.create_task(
            orch.handle_message(_make_msg("TURN_ONE", event_id="e1", message_id="om_1"))
        )
        await asyncio.wait_for(turn1_started.wait(), timeout=2.0)

        att = AttachmentRef(
            kind="image",
            file_key="img_k1",
            file_name="chart.png",
            local_path="/tmp/chart.png",
        )
        t2 = asyncio.create_task(
            orch.handle_message(
                _make_msg(
                    "补充需求A",
                    event_id="e2",
                    message_id="om_2",
                    attachments=[att],
                )
            )
        )
        await asyncio.sleep(0.03)
        t3 = asyncio.create_task(
            orch.handle_message(_make_msg("补充需求B", event_id="e3", message_id="om_3"))
        )
        await asyncio.sleep(0.03)

        # Receipt card sent once for Msg 2 and updated in-place for Msg 3
        receipt_sents = [
            m
            for m in fake_feishu_client.sent_messages
            if m.get("card", {}).get("header", {}).get("title", {}).get("content", "").startswith("📥")
        ]
        assert len(receipt_sents) == 1
        receipt_msg_id = receipt_sents[0]["message_id"]
        receipt_updates = [
            u for u in fake_feishu_client.updated_cards if u["message_id"] == receipt_msg_id
        ]
        assert len(receipt_updates) >= 1
        latest_receipt = receipt_updates[-1]["card"]
        assert "共 2 条" in latest_receipt["header"]["title"]["content"]
        assert "补充需求A" in _card_md(latest_receipt)
        assert "补充需求B" in _card_md(latest_receipt)
        assert len(_card_buttons(latest_receipt)) == 1

        # Release Turn 1 -> Msg 2 and Msg 3 execute together as a SINGLE merged turn
        release_turn1.set()
        await asyncio.wait_for(asyncio.gather(t1, t2, t3), timeout=5.0)

        assert len(runner.calls) == 2
        merged_prompt = runner.calls[1]["prompt"]
        assert "[1] 补充需求A" in merged_prompt
        assert "[2] 补充需求B" in merged_prompt
        assert "chart.png" in merged_prompt
        assert runner.calls[1]["conversation_id"] == "conv_merge_1"
        # Receipt card was cleanly recalled once the merged turn started
        assert receipt_msg_id in fake_feishu_client.deleted_messages
    finally:
        await orch.stop()


# ======================================================================
# 3. Sequential Mode (`queue_merge_messages=False`)
# ======================================================================
async def test_queued_messages_run_sequentially_when_merge_disabled(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
) -> None:
    turn1_started = asyncio.Event()
    release_turn1 = asyncio.Event()

    async def _handler(**kwargs: Any) -> AgyTurnResult:
        if "SEQ_ONE" in kwargs["prompt"]:
            turn1_started.set()
            await asyncio.wait_for(release_turn1.wait(), timeout=5.0)
        return AgyTurnResult(conversation_id="conv_seq", status="SUCCESS", response="ok", duration_seconds=0.2)

    settings = _with_feishu(
        test_settings,
        queue_merge_messages=False,
        recall_progress_card=True,
        notify_min_seconds=60.0,
    )
    runner = _ScriptedRunner(_handler)
    orch = BridgeOrchestrator(settings, fake_feishu_client, _DummyDocsService(), runner, state_store)
    await orch.start()
    try:
        t1 = asyncio.create_task(
            orch.handle_message(_make_msg("SEQ_ONE", event_id="s1", message_id="om_s1"))
        )
        await asyncio.wait_for(turn1_started.wait(), timeout=2.0)

        t2 = asyncio.create_task(
            orch.handle_message(_make_msg("SEQ_TWO", event_id="s2", message_id="om_s2"))
        )
        await asyncio.sleep(0.02)
        t3 = asyncio.create_task(
            orch.handle_message(_make_msg("SEQ_THREE", event_id="s3", message_id="om_s3"))
        )
        await asyncio.sleep(0.02)

        release_turn1.set()
        await asyncio.wait_for(asyncio.gather(t1, t2, t3), timeout=5.0)

        assert len(runner.calls) == 3
        assert "SEQ_ONE" in runner.calls[0]["prompt"]
        assert "SEQ_TWO" in runner.calls[1]["prompt"]
        assert "SEQ_THREE" not in runner.calls[1]["prompt"]
        assert "SEQ_THREE" in runner.calls[2]["prompt"]
    finally:
        await orch.stop()


# ======================================================================
# 4. Card Button `⚡ 立刻插话` (Steer + Early Conversation ID Persistence)
# ======================================================================
async def test_card_button_queue_steer_interrupts_and_preserves_conversation_id(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
) -> None:
    turn1_started = asyncio.Event()

    async def _handler(**kwargs: Any) -> AgyTurnResult:
        if "INITIAL_LONG_TASK" in kwargs["prompt"]:
            # Emit `init` with a fresh conversation_id BEFORE being interrupted
            await kwargs["on_event"](
                AgyStreamEvent(event_type="init", conversation_id="conv_from_init_001")
            )
            turn1_started.set()
            await asyncio.wait_for(kwargs["cancel_event"].wait(), timeout=5.0)
            raise AgyCancelledError("interrupted by steer")
        return AgyTurnResult(
            conversation_id=kwargs["conversation_id"] or "fallback",
            status="SUCCESS",
            response="已按插话新方向完成",
            duration_seconds=0.5,
        )

    settings = _with_feishu(
        test_settings,
        allowed_open_ids=["ou_owner_1", "ou_other_user"],
        queue_merge_messages=True,
        recall_progress_card=True,
        notify_min_seconds=60.0,
    )
    runner = _ScriptedRunner(_handler)
    orch = BridgeOrchestrator(settings, fake_feishu_client, _DummyDocsService(), runner, state_store)
    await orch.start()
    try:
        t1 = asyncio.create_task(
            orch.handle_message(_make_msg("INITIAL_LONG_TASK", event_id="b1", message_id="om_b1"))
        )
        await asyncio.wait_for(turn1_started.wait(), timeout=2.0)

        t2 = asyncio.create_task(
            orch.handle_message(_make_msg("插话内容1", event_id="b2", message_id="om_b2"))
        )
        await asyncio.sleep(0.02)
        t3 = asyncio.create_task(
            orch.handle_message(_make_msg("插话内容2", event_id="b3", message_id="om_b3"))
        )
        await asyncio.sleep(0.03)

        receipt_msg = next(
            m
            for m in fake_feishu_client.sent_messages
            if m.get("card", {}).get("header", {}).get("title", {}).get("content", "").startswith("📥")
        )
        btn_val = _card_buttons(receipt_msg["card"])[0]["behaviors"][0]["value"]

        # Unauthorized click from another allowed user is blocked
        unauth_resp = await asyncio.to_thread(
            orch.handle_card_action_sync,
            CardActionEvent(
                operator_open_id="ou_other_user",
                open_message_id=receipt_msg["message_id"],
                chat_id="oc_group_q",
                action_value=btn_val,
            ),
        )
        assert unauth_resp["toast"]["type"] == "error"

        # Original requester clicks `⚡ 立刻插话` (run on worker thread like lark.ws.Client)
        steer_resp = await asyncio.to_thread(
            orch.handle_card_action_sync,
            CardActionEvent(
                operator_open_id="ou_owner_1",
                open_message_id=receipt_msg["message_id"],
                chat_id="oc_group_q",
                action_value=btn_val,
            ),
        )
        assert steer_resp["toast"]["type"] == "success"
        assert steer_resp["card"]["data"]["header"]["title"]["content"] == "⚡ 已触发立刻插话"

        await asyncio.wait_for(asyncio.gather(t1, t2, t3), timeout=5.0)

        # Turn 2 received the persisted `conv_from_init_001` from Turn 1's init event!
        assert len(runner.calls) == 2
        assert runner.calls[1]["conversation_id"] == "conv_from_init_001"
        assert "[1] 插话内容1" in runner.calls[1]["prompt"]
        assert "[2] 插话内容2" in runner.calls[1]["prompt"]

        # Turn 1's thinking card was recalled cleanly (no red `❌ 任务已取消` card!)
        all_titles = [
            u["card"].get("header", {}).get("title", {}).get("content", "")
            for u in fake_feishu_client.updated_cards
        ] + [
            m.get("card", {}).get("header", {}).get("title", {}).get("content", "")
            for m in fake_feishu_client.sent_messages
        ]
        assert not any("任务已取消" in title for title in all_titles)

        # Clicking again when queue is empty returns a graceful info toast
        empty_resp = await asyncio.to_thread(
            orch.handle_card_action_sync,
            CardActionEvent(
                operator_open_id="ou_owner_1",
                open_message_id=receipt_msg["message_id"],
                chat_id="oc_group_q",
                action_value=btn_val,
            ),
        )
        assert empty_resp["toast"]["type"] == "info"
    finally:
        await orch.stop()


# ======================================================================
# 5. Out-of-Band `/now` and `/steer` Commands
# ======================================================================
async def test_slash_now_interrupts_running_turn_and_runs_before_normal_queue(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
) -> None:
    turn1_started = asyncio.Event()
    order: list[str] = []

    async def _handler(**kwargs: Any) -> AgyTurnResult:
        prompt = kwargs["prompt"]
        if "SLOW_BASE" in prompt:
            await kwargs["on_event"](
                AgyStreamEvent(event_type="init", conversation_id="conv_now_1")
            )
            turn1_started.set()
            await asyncio.wait_for(kwargs["cancel_event"].wait(), timeout=5.0)
            order.append("cancelled:base")
            raise AgyCancelledError("steered")
        if "URGENT_LINE_1" in prompt:
            order.append("ran:urgent")
            return AgyTurnResult(
                conversation_id=kwargs["conversation_id"] or "conv_now_1",
                status="SUCCESS",
                response="紧急插话完成",
                duration_seconds=0.2,
            )
        order.append("ran:normal_queued")
        return AgyTurnResult(
            conversation_id=kwargs["conversation_id"] or "conv_now_1",
            status="SUCCESS",
            response="普通排队完成",
            duration_seconds=0.2,
        )

    settings = _with_feishu(
        test_settings,
        queue_merge_messages=True,
        recall_progress_card=False,  # Verify collapse fallback on steered card too
        notify_min_seconds=60.0,
    )
    runner = _ScriptedRunner(_handler)
    orch = BridgeOrchestrator(settings, fake_feishu_client, _DummyDocsService(), runner, state_store)
    await orch.start()
    try:
        t1 = asyncio.create_task(
            orch.handle_message(_make_msg("SLOW_BASE", event_id="n1", message_id="om_n1"))
        )
        await asyncio.wait_for(turn1_started.wait(), timeout=2.0)

        t_q = asyncio.create_task(
            orch.handle_message(_make_msg("NORMAL_QUEUED", event_id="n2", message_id="om_n2"))
        )
        await asyncio.sleep(0.02)

        t_now = asyncio.create_task(
            orch.handle_message(
                _make_msg(
                    "/now URGENT_LINE_1\nURGENT_LINE_2",
                    event_id="n3",
                    message_id="om_n3",
                )
            )
        )
        await asyncio.wait_for(asyncio.gather(t1, t_q, t_now), timeout=5.0)

        assert order == ["cancelled:base", "ran:urgent", "ran:normal_queued"]
        assert "URGENT_LINE_1\nURGENT_LINE_2" in runner.calls[1]["prompt"]
        assert "NORMAL_QUEUED" not in runner.calls[1]["prompt"]
        assert runner.calls[1]["conversation_id"] == "conv_now_1"
        assert "NORMAL_QUEUED" in runner.calls[2]["prompt"]

        # With recall_progress_card=False, the interrupted card collapsed to calm grey note
        assert any(
            "已响应立刻插话" in _card_md(u["card"])
            for u in fake_feishu_client.updated_cards
        )
    finally:
        await orch.stop()


async def test_bare_slash_now_promotes_queue_and_handles_empty(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
) -> None:
    turn1_started = asyncio.Event()

    async def _handler(**kwargs: Any) -> AgyTurnResult:
        if "HOLD_ME" in kwargs["prompt"]:
            turn1_started.set()
            await asyncio.wait_for(kwargs["cancel_event"].wait(), timeout=5.0)
            raise AgyCancelledError("steered by bare /now")
        return AgyTurnResult(conversation_id="conv_bare", status="SUCCESS", response="done", duration_seconds=0.1)

    settings = _with_feishu(test_settings, notify_min_seconds=60.0)
    runner = _ScriptedRunner(_handler)
    orch = BridgeOrchestrator(settings, fake_feishu_client, _DummyDocsService(), runner, state_store)
    await orch.start()
    try:
        # Empty queue -> helpful info card
        await orch.handle_message(_make_msg("/now", event_id="bn0", message_id="om_bn0"))
        assert "待执行队列为空" in fake_feishu_client.sent_messages[-1]["card"]["header"]["title"]["content"]

        # Active turn + queued msg -> bare `/steer` interrupts and promotes
        t1 = asyncio.create_task(
            orch.handle_message(_make_msg("HOLD_ME", event_id="bn1", message_id="om_bn1"))
        )
        await asyncio.wait_for(turn1_started.wait(), timeout=2.0)
        t2 = asyncio.create_task(
            orch.handle_message(_make_msg("QUEUED_FOR_BARE", event_id="bn2", message_id="om_bn2"))
        )
        await asyncio.sleep(0.02)
        await orch.handle_message(_make_msg("/steer", event_id="bn3", message_id="om_bn3"))
        await asyncio.wait_for(asyncio.gather(t1, t2), timeout=5.0)

        assert len(runner.calls) == 2
        assert "QUEUED_FOR_BARE" in runner.calls[1]["prompt"]
    finally:
        await orch.stop()


# ======================================================================
# 6. Out-of-Band `/queue` and `/queue clear`
# ======================================================================
async def test_slash_queue_list_and_clear_out_of_band(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
) -> None:
    turn1_started = asyncio.Event()
    release_turn1 = asyncio.Event()

    async def _handler(**kwargs: Any) -> AgyTurnResult:
        turn1_started.set()
        await asyncio.wait_for(release_turn1.wait(), timeout=5.0)
        return AgyTurnResult(conversation_id="conv_q", status="SUCCESS", response="turn1 ok", duration_seconds=0.2)

    settings = _with_feishu(test_settings, recall_progress_card=True, notify_min_seconds=60.0)
    runner = _ScriptedRunner(_handler)
    orch = BridgeOrchestrator(settings, fake_feishu_client, _DummyDocsService(), runner, state_store)
    await orch.start()
    try:
        t1 = asyncio.create_task(
            orch.handle_message(_make_msg("RUN_LONG", event_id="q1", message_id="om_q1"))
        )
        await asyncio.wait_for(turn1_started.wait(), timeout=2.0)

        t2 = asyncio.create_task(
            orch.handle_message(_make_msg("待取消消息A", event_id="q2", message_id="om_q2"))
        )
        await asyncio.sleep(0.02)
        t3 = asyncio.create_task(
            orch.handle_message(_make_msg("待取消消息B", event_id="q3", message_id="om_q3"))
        )
        await asyncio.sleep(0.02)

        # `/queue` responds immediately out-of-band with both messages
        await asyncio.wait_for(
            orch.handle_message(_make_msg("/queue", event_id="q4", message_id="om_q4")),
            timeout=1.0,
        )
        q_card = fake_feishu_client.sent_messages[-1]["card"]
        assert "共 2 条" in q_card["header"]["title"]["content"]
        assert "待取消消息A" in _card_md(q_card)
        assert "待取消消息B" in _card_md(q_card)
        assert len(_card_buttons(q_card)) == 1

        # `/queue clear` immediately clears both queued messages and unblocks t2, t3
        await asyncio.wait_for(
            orch.handle_message(_make_msg("/queue clear", event_id="q5", message_id="om_q5")),
            timeout=1.0,
        )
        await asyncio.wait_for(asyncio.gather(t2, t3), timeout=1.0)
        clear_card = fake_feishu_client.sent_messages[-1]["card"]
        assert "已清空" in clear_card["header"]["title"]["content"]
        assert "2 条" in _card_md(clear_card)

        release_turn1.set()
        await asyncio.wait_for(t1, timeout=2.0)
        # Only Turn 1 ran; cleared messages were never sent to agy
        assert len(runner.calls) == 1
    finally:
        await orch.stop()


# ======================================================================
# 7. Command Boundary Isolation During Merge
# ======================================================================
async def test_queue_merge_does_not_merge_across_slash_command_boundary(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
) -> None:
    turn1_started = asyncio.Event()
    release_turn1 = asyncio.Event()

    async def _handler(**kwargs: Any) -> AgyTurnResult:
        if "B_FIRST" in kwargs["prompt"]:
            turn1_started.set()
            await asyncio.wait_for(release_turn1.wait(), timeout=5.0)
            return AgyTurnResult(conversation_id="conv_old", status="SUCCESS", response="r1", duration_seconds=0.1)
        return AgyTurnResult(
            conversation_id=kwargs["conversation_id"] or "conv_new",
            status="SUCCESS",
            response="ok",
            duration_seconds=0.1,
        )

    settings = _with_feishu(test_settings, queue_merge_messages=True, notify_min_seconds=60.0)
    runner = _ScriptedRunner(_handler)
    orch = BridgeOrchestrator(settings, fake_feishu_client, _DummyDocsService(), runner, state_store)
    await orch.start()
    try:
        t1 = asyncio.create_task(
            orch.handle_message(_make_msg("B_FIRST", event_id="c1", message_id="om_c1"))
        )
        await asyncio.wait_for(turn1_started.wait(), timeout=2.0)

        t2 = asyncio.create_task(
            orch.handle_message(_make_msg("BEFORE_NEW", event_id="c2", message_id="om_c2"))
        )
        await asyncio.sleep(0.02)
        t3 = asyncio.create_task(
            orch.handle_message(_make_msg("/new", event_id="c3", message_id="om_c3"))
        )
        await asyncio.sleep(0.02)
        t4 = asyncio.create_task(
            orch.handle_message(_make_msg("AFTER_NEW", event_id="c4", message_id="om_c4"))
        )
        await asyncio.sleep(0.02)

        release_turn1.set()
        await asyncio.wait_for(asyncio.gather(t1, t2, t3, t4), timeout=5.0)

        assert len(runner.calls) == 3
        assert "BEFORE_NEW" in runner.calls[1]["prompt"]
        assert "AFTER_NEW" not in runner.calls[1]["prompt"]
        assert runner.calls[1]["conversation_id"] == "conv_old"
        assert "AFTER_NEW" in runner.calls[2]["prompt"]
        # `/new` ran strictly between BEFORE_NEW and AFTER_NEW, resetting conversation_id
        assert runner.calls[2]["conversation_id"] is None
    finally:
        await orch.stop()


# ======================================================================
# 8. Smart Anti-Misorder Delivery + Deferred Popup Carry-Over
# ======================================================================
async def test_preserve_reply_order_patches_q1_in_place_and_carries_popup_to_fast_q2(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
) -> None:
    turn1_started = asyncio.Event()
    release_turn1 = asyncio.Event()

    async def _handler(**kwargs: Any) -> AgyTurnResult:
        if "QUESTION_ONE" in kwargs["prompt"]:
            turn1_started.set()
            await asyncio.wait_for(release_turn1.wait(), timeout=5.0)
            # Slow turn (>= notify_min_seconds=6.0)
            return AgyTurnResult(
                conversation_id="conv_order_1",
                status="SUCCESS",
                response="ANSWER_ONE",
                duration_seconds=15.0,
            )
        # Fast follow-up (< notify_min_seconds=6.0) that should inherit Q1's deferred popup!
        return AgyTurnResult(
            conversation_id="conv_order_1",
            status="SUCCESS",
            response="ANSWER_TWO",
            duration_seconds=1.0,
        )

    settings = _with_feishu(
        test_settings,
        completion_notify_mode="new_card",
        recall_progress_card=True,
        notify_min_seconds=6.0,
        notify_mention_in_group=True,
        preserve_reply_order_on_queue=True,
        quote_prompt_on_interleave=True,
    )
    runner = _ScriptedRunner(_handler)
    orch = BridgeOrchestrator(settings, fake_feishu_client, _DummyDocsService(), runner, state_store)
    await orch.start()
    try:
        t1 = asyncio.create_task(
            orch.handle_message(_make_msg("QUESTION_ONE", event_id="o1", message_id="om_o1"))
        )
        await asyncio.wait_for(turn1_started.wait(), timeout=2.0)

        # Progress card #1 sits immediately below Q1
        q1_progress_id = fake_feishu_client.sent_messages[0]["message_id"]

        t2 = asyncio.create_task(
            orch.handle_message(_make_msg("QUESTION_TWO", event_id="o2", message_id="om_o2"))
        )
        await asyncio.sleep(0.03)

        release_turn1.set()
        await asyncio.wait_for(asyncio.gather(t1, t2), timeout=5.0)

        # 1) A1 patched Q1's progress card IN PLACE (NOT recalled, NOT sent below Q2!)
        assert q1_progress_id not in fake_feishu_client.deleted_messages
        q1_updates = [u for u in fake_feishu_client.updated_cards if u["message_id"] == q1_progress_id]
        assert q1_updates
        a1_card = q1_updates[-1]["card"]
        assert "ANSWER_ONE" in _card_md(a1_card)
        assert "💬 回复：" not in _card_md(a1_card)

        # 2) A2 inherited the deferred popup and was sent as a brand-new card with @mention
        new_result_cards = [
            m
            for m in fake_feishu_client.sent_messages
            if m.get("card", {}).get("header", {}).get("title", {}).get("content") == "✅ Antigravity 回复"
        ]
        assert len(new_result_cards) == 1
        a2_md = _card_md(new_result_cards[0]["card"])
        assert "ANSWER_TWO" in a2_md
        assert '<at id="ou_owner_1"></at>' in a2_md
        assert "💬 回复：" not in a2_md
    finally:
        await orch.stop()


# ======================================================================
# 9. Automatic Prompt Quote on Interleaved Messages
# ======================================================================
async def test_interleaved_oob_command_adds_prompt_quote_header(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
) -> None:
    turn1_started = asyncio.Event()
    release_turn1 = asyncio.Event()

    async def _handler(**kwargs: Any) -> AgyTurnResult:
        if "帮我查一下 agy1 怎么配的" in kwargs["prompt"]:
            turn1_started.set()
            await asyncio.wait_for(release_turn1.wait(), timeout=5.0)
            return AgyTurnResult(
                conversation_id="conv_quote_1",
                status="SUCCESS",
                response="agy1 配置结果在这里。",
                duration_seconds=12.0,
            )
        return AgyTurnResult(
            conversation_id="conv_quote_1",
            status="SUCCESS",
            response="普通相邻回复。",
            duration_seconds=12.0,
        )

    settings = _with_feishu(
        test_settings,
        completion_notify_mode="new_card",
        recall_progress_card=True,
        notify_min_seconds=6.0,
        preserve_reply_order_on_queue=True,
        quote_prompt_on_interleave=True,
    )
    runner = _ScriptedRunner(_handler)
    orch = BridgeOrchestrator(settings, fake_feishu_client, _DummyDocsService(), runner, state_store)
    await orch.start()
    try:
        t1 = asyncio.create_task(
            orch.handle_message(
                _make_msg("帮我查一下 agy1 怎么配的", event_id="iq1", message_id="om_iq1")
            )
        )
        await asyncio.wait_for(turn1_started.wait(), timeout=2.0)

        # User runs out-of-band `/queue` while Turn 1 is running (interleaves timeline!)
        await orch.handle_message(_make_msg("/queue", event_id="iq2", message_id="om_iq2"))

        release_turn1.set()
        await asyncio.wait_for(t1, timeout=5.0)

        result_cards = [
            m["card"]
            for m in fake_feishu_client.sent_messages
            if m.get("card", {}).get("header", {}).get("title", {}).get("content") == "✅ Antigravity 回复"
        ]
        assert len(result_cards) == 1
        md_interleaved = _card_md(result_cards[0])
        assert "> 💬 回复：「帮我查一下 agy1 怎么配的」" in md_interleaved
        assert "agy1 配置结果在这里。" in md_interleaved

        # Next turn with NO interleaving has NO redundant quote line
        await orch.handle_message(
            _make_msg("第二轮普通问题", event_id="iq3", message_id="om_iq3")
        )
        result_cards_after = [
            m["card"]
            for m in fake_feishu_client.sent_messages
            if m.get("card", {}).get("header", {}).get("title", {}).get("content") == "✅ Antigravity 回复"
        ]
        assert len(result_cards_after) == 2
        md_adjacent = _card_md(result_cards_after[-1])
        assert "💬 回复：" not in md_adjacent
        assert "普通相邻回复。" in md_adjacent
    finally:
        await orch.stop()


async def test_interleaved_merged_batch_shows_clean_batch_quote(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
) -> None:
    turn1_started = asyncio.Event()
    release_turn1 = asyncio.Event()

    async def _handler(**kwargs: Any) -> AgyTurnResult:
        if "BATCH_BASE" in kwargs["prompt"]:
            turn1_started.set()
            await asyncio.wait_for(release_turn1.wait(), timeout=5.0)
            return AgyTurnResult(conversation_id="conv_bq", status="SUCCESS", response="base", duration_seconds=0.2)
        return AgyTurnResult(conversation_id="conv_bq", status="SUCCESS", response="batch done", duration_seconds=10.0)

    settings = _with_feishu(
        test_settings,
        completion_notify_mode="new_card",
        queue_merge_messages=True,
        notify_min_seconds=6.0,
        quote_prompt_on_interleave=True,
    )
    runner = _ScriptedRunner(_handler)
    orch = BridgeOrchestrator(settings, fake_feishu_client, _DummyDocsService(), runner, state_store)
    await orch.start()
    try:
        t1 = asyncio.create_task(
            orch.handle_message(_make_msg("BATCH_BASE", event_id="bq1", message_id="om_bq1"))
        )
        await asyncio.wait_for(turn1_started.wait(), timeout=2.0)

        t2 = asyncio.create_task(
            orch.handle_message(_make_msg("顺便看一下日志", event_id="bq2", message_id="om_bq2"))
        )
        await asyncio.sleep(0.02)
        t3 = asyncio.create_task(
            orch.handle_message(_make_msg("顺便检查磁盘", event_id="bq3", message_id="om_bq3"))
        )
        await asyncio.sleep(0.02)
        # OOB `/queue` arrives after bq3 -> interleaves between bq3 and merged turn's reply!
        await orch.handle_message(_make_msg("/queue", event_id="bq4", message_id="om_bq4"))

        release_turn1.set()
        await asyncio.wait_for(asyncio.gather(t1, t2, t3), timeout=5.0)

        result_cards = [
            m["card"]
            for m in fake_feishu_client.sent_messages
            if m.get("card", {}).get("header", {}).get("title", {}).get("content") == "✅ Antigravity 回复"
        ]
        assert len(result_cards) == 1
        md = _card_md(result_cards[0])
        assert "> 💬 回复：「顺便看一下日志 等 2 条消息」" in md
        assert "batch done" in md
    finally:
        await orch.stop()


# ======================================================================
# 10. Deferred-Notify Safety Fixes (Queued Slash Cmd, /queue clear, /cancel, Q1 Error, /compact)
# ======================================================================
async def test_queued_slash_command_does_not_defer_or_lose_q1_notification(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
) -> None:
    turn1_started = asyncio.Event()
    release_turn1 = asyncio.Event()

    async def _handler(**kwargs: Any) -> AgyTurnResult:
        turn1_started.set()
        await asyncio.wait_for(release_turn1.wait(), timeout=5.0)
        return AgyTurnResult(
            conversation_id="conv_slash_q1",
            status="SUCCESS",
            response="Q1_DONE_BEFORE_NEW",
            duration_seconds=12.0,
        )

    settings = _with_feishu(
        test_settings,
        completion_notify_mode="new_card",
        recall_progress_card=True,
        notify_min_seconds=6.0,
        notify_mention_in_group=True,
        preserve_reply_order_on_queue=True,
    )
    runner = _ScriptedRunner(_handler)
    orch = BridgeOrchestrator(settings, fake_feishu_client, _DummyDocsService(), runner, state_store)
    await orch.start()
    try:
        t1 = asyncio.create_task(
            orch.handle_message(_make_msg("SLOW_Q1", event_id="sc1", message_id="om_sc1"))
        )
        await asyncio.wait_for(turn1_started.wait(), timeout=2.0)

        # Queue a slash command (`/new`), NOT a user AI message!
        t_cmd = asyncio.create_task(
            orch.handle_message(_make_msg("/new", event_id="sc2", message_id="om_sc2"))
        )
        await asyncio.sleep(0.03)
        release_turn1.set()
        await asyncio.wait_for(asyncio.gather(t1, t_cmd), timeout=5.0)

        # Q1 MUST deliver its new notification card with @mention (not deferred behind `/new`)!
        res_cards = [
            m["card"]
            for m in fake_feishu_client.sent_messages
            if m.get("card", {}).get("header", {}).get("title", {}).get("content") == "✅ Antigravity 回复"
        ]
        assert len(res_cards) == 1
        assert "Q1_DONE_BEFORE_NEW" in _card_md(res_cards[0])
        assert '<at id="ou_owner_1"></at>' in _card_md(res_cards[0])
        assert not orch._deferred_notify_sessions
    finally:
        await orch.stop()


async def test_queue_clear_flushes_stranded_deferred_notification(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
) -> None:
    turn1_started = asyncio.Event()
    release_turn1 = asyncio.Event()
    q2_entered = asyncio.Event()

    async def _handler(**kwargs: Any) -> AgyTurnResult:
        if "DEFER_Q1" in kwargs["prompt"]:
            turn1_started.set()
            await asyncio.wait_for(release_turn1.wait(), timeout=5.0)
            return AgyTurnResult(
                conversation_id="conv_clr",
                status="SUCCESS",
                response="DEFER_A1",
                duration_seconds=12.0,
            )
        q2_entered.set()
        return AgyTurnResult(conversation_id="conv_clr", status="SUCCESS", response="Q2", duration_seconds=1.0)

    settings = _with_feishu(
        test_settings,
        completion_notify_mode="new_card",
        notify_min_seconds=6.0,
        notify_mention_in_group=True,
        preserve_reply_order_on_queue=True,
    )
    runner = _ScriptedRunner(_handler)
    orch = BridgeOrchestrator(settings, fake_feishu_client, _DummyDocsService(), runner, state_store)
    await orch.start()
    try:
        # Pause queue pop after Q1 finishes by clearing right after deferred notify is recorded
        t1 = asyncio.create_task(
            orch.handle_message(_make_msg("DEFER_Q1", event_id="clr1", message_id="om_clr1"))
        )
        await asyncio.wait_for(turn1_started.wait(), timeout=2.0)

        t2 = asyncio.create_task(
            orch.handle_message(_make_msg("QUEUED_Q2", event_id="clr2", message_id="om_clr2"))
        )
        await asyncio.sleep(0.02)

        # Simulate clearing Q2 while Q1 has already placed a deferred notify in session
        session_key = "oc_group_q::thread::om_root_1"
        release_turn1.set()
        await asyncio.wait_for(t1, timeout=3.0)
        # Re-enqueue a pending Q3 and manually verify clear_queued_messages flushes deferred ping
        await asyncio.wait_for(t2, timeout=3.0)

        # Direct deterministic test: populate deferred notify + queued item, then run `/queue clear`
        from feishu_agent.bridge.orchestrator import _DeferredNotify

        orch._deferred_notify_sessions[session_key] = _DeferredNotify(
            chat_id="oc_group_q",
            ping_summary="✅ 回复已完成：DEFER_A1",
            requester_open_id="ou_owner_1",
            is_group=True,
            reply_to_message_id="om_clr1",
            reply_in_thread=True,
            timeline_key=session_key,
        )
        pings_before = len([m for m in fake_feishu_client.sent_messages if m["kind"] == "text"])
        await orch.clear_queued_messages(session_key)
        pings_after = [m for m in fake_feishu_client.sent_messages if m["kind"] == "text"]
        assert len(pings_after) == pings_before + 1
        assert pings_after[-1]["text"].startswith('<at user_id="ou_owner_1">你</at> ')
        assert "DEFER_A1" in pings_after[-1]["text"]
        assert session_key not in orch._deferred_notify_sessions
    finally:
        await orch.stop()


async def test_cancel_on_q2_flushes_q1_deferred_notification(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
) -> None:
    turn1_started = asyncio.Event()
    release_turn1 = asyncio.Event()
    turn2_started = asyncio.Event()

    async def _handler(**kwargs: Any) -> AgyTurnResult:
        if "CANCEL_Q1" in kwargs["prompt"]:
            turn1_started.set()
            await asyncio.wait_for(release_turn1.wait(), timeout=5.0)
            return AgyTurnResult(
                conversation_id="conv_c2",
                status="SUCCESS",
                response="Q1_FINISHED_OK",
                duration_seconds=12.0,
            )
        turn2_started.set()
        await asyncio.wait_for(kwargs["cancel_event"].wait(), timeout=5.0)
        raise AgyCancelledError("cancelled q2")

    settings = _with_feishu(
        test_settings,
        completion_notify_mode="new_card",
        notify_min_seconds=6.0,
        notify_mention_in_group=True,
        preserve_reply_order_on_queue=True,
    )
    runner = _ScriptedRunner(_handler)
    orch = BridgeOrchestrator(settings, fake_feishu_client, _DummyDocsService(), runner, state_store)
    await orch.start()
    try:
        t1 = asyncio.create_task(
            orch.handle_message(_make_msg("CANCEL_Q1", event_id="cq1", message_id="om_cq1"))
        )
        await asyncio.wait_for(turn1_started.wait(), timeout=2.0)

        t2 = asyncio.create_task(
            orch.handle_message(_make_msg("CANCEL_Q2", event_id="cq2", message_id="om_cq2"))
        )
        await asyncio.sleep(0.02)
        release_turn1.set()
        await asyncio.wait_for(turn2_started.wait(), timeout=3.0)

        # User cancels Q2 -> Q1's deferred @mention MUST be flushed as a ping!
        await orch.handle_message(_make_msg("/cancel", event_id="cq3", message_id="om_cq3"))
        await asyncio.wait_for(asyncio.gather(t1, t2), timeout=5.0)

        pings = [m for m in fake_feishu_client.sent_messages if m["kind"] == "text"]
        assert len(pings) == 1
        assert pings[0]["text"].startswith('<at user_id="ou_owner_1">你</at> ')
        assert "Q1 FINISHED OK" in pings[0]["text"]
    finally:
        await orch.stop()


async def test_q1_timeout_with_q2_queued_patches_in_place_and_alerts_immediately(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
) -> None:
    from feishu_agent.exceptions import AgyTimeoutError

    turn1_started = asyncio.Event()
    release_turn1 = asyncio.Event()
    turn2_started = asyncio.Event()
    release_turn2 = asyncio.Event()

    async def _handler(**kwargs: Any) -> AgyTurnResult:
        if "TIMEOUT_Q1" in kwargs["prompt"]:
            turn1_started.set()
            await asyncio.wait_for(release_turn1.wait(), timeout=5.0)
            raise AgyTimeoutError("Q1 timed out after 1200s")
        turn2_started.set()
        await asyncio.wait_for(release_turn2.wait(), timeout=5.0)
        return AgyTurnResult(
            conversation_id="conv_t1",
            status="SUCCESS",
            response="Q2_OK",
            duration_seconds=1.0,
        )

    settings = _with_feishu(
        test_settings,
        completion_notify_mode="new_card",
        notify_min_seconds=6.0,
        notify_mention_in_group=True,
        preserve_reply_order_on_queue=True,
    )
    runner = _ScriptedRunner(_handler)
    orch = BridgeOrchestrator(settings, fake_feishu_client, _DummyDocsService(), runner, state_store)
    await orch.start()
    try:
        t1 = asyncio.create_task(
            orch.handle_message(_make_msg("TIMEOUT_Q1", event_id="tq1", message_id="om_tq1"))
        )
        await asyncio.wait_for(turn1_started.wait(), timeout=2.0)
        q1_card_id = fake_feishu_client.sent_messages[0]["message_id"]

        t2 = asyncio.create_task(
            orch.handle_message(_make_msg("FOLLOWUP_Q2", event_id="tq2", message_id="om_tq2"))
        )
        await asyncio.sleep(0.02)

        release_turn1.set()
        await asyncio.wait_for(turn2_started.wait(), timeout=3.0)

        # BEFORE Q2 finishes: Q1's error card patched IN-PLACE (order preserved) AND immediate @mention ping sent!
        q1_updates = [u for u in fake_feishu_client.updated_cards if u["message_id"] == q1_card_id]
        assert any("执行超时" in u["card"]["header"]["title"]["content"] for u in q1_updates)
        pings_before_q2 = [m for m in fake_feishu_client.sent_messages if m["kind"] == "text"]
        assert len(pings_before_q2) == 1
        assert pings_before_q2[0]["text"].startswith('<at user_id="ou_owner_1">你</at> ')
        assert "执行超时" in pings_before_q2[0]["text"]

        release_turn2.set()
        await asyncio.wait_for(asyncio.gather(t1, t2), timeout=5.0)
    finally:
        await orch.stop()


async def test_compact_turn_consumes_deferred_notify(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
) -> None:
    from feishu_agent.bridge.orchestrator import _DeferredNotify
    from feishu_agent.models import ChatSession
    from feishu_agent.storage.store import iso_utc

    async def _handler(**kwargs: Any) -> AgyTurnResult:
        return AgyTurnResult(
            conversation_id="conv_cmp_def",
            status="SUCCESS",
            response="",
            duration_seconds=0.5,  # fast compact (< 6s), must still notify because of carried deferred notify
        )

    settings = _with_feishu(
        test_settings,
        completion_notify_mode="new_card",
        notify_min_seconds=6.0,
        notify_mention_in_group=True,
    )
    runner = _ScriptedRunner(_handler)
    orch = BridgeOrchestrator(settings, fake_feishu_client, _DummyDocsService(), runner, state_store)
    session_key = "oc_group_q::thread::om_root_1"
    state_store.upsert_session(
        ChatSession(
            chat_id=session_key,
            workspace_name="demo",
            doc_alias="diary",
            agy_conversation_id="conv_cmp_def",
            updated_at=iso_utc(),
        )
    )
    await orch.start()
    try:
        orch._deferred_notify_sessions[session_key] = _DeferredNotify(
            chat_id="oc_group_q",
            ping_summary="✅ 回复已完成",
            requester_open_id="ou_owner_1",
            is_group=True,
            reply_to_message_id="om_prev",
            reply_in_thread=True,
            timeline_key=session_key,
        )
        await orch.handle_message(_make_msg("/compact", event_id="cmp_d1", message_id="om_cmp_d1"))
        assert session_key not in orch._deferred_notify_sessions
        # Sent as a NEW card with @mention despite fast 0.5s duration!
        assert len(fake_feishu_client.sent_messages) == 2
        assert '<at id="ou_owner_1"></at>' in _card_md(fake_feishu_client.sent_messages[-1]["card"])
    finally:
        await orch.stop()


# ======================================================================
# 10. RC2 Regression: Steer Preserves Already-Streamed Assistant Text
# ======================================================================
async def test_queue_steer_preserves_already_streamed_assistant_reply(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
) -> None:
    """When `⚡ 立刻插话` interrupts a turn AFTER text_delta chunks arrived, preserve the text on the card."""
    streamed_ready = asyncio.Event()
    partial_reply = (
        "已完成初步排查：训练进程位于 GPU 2，当前 step 4200/8000，loss=0.142。"
        "下一步准备校验验证集输出目录并汇总曲线。"
    )

    async def _handler(**kwargs: Any) -> AgyTurnResult:
        if "LONG_STREAMING_Q1" in kwargs["prompt"]:
            await kwargs["on_event"](
                AgyStreamEvent(event_type="init", conversation_id="conv_steer_keep")
            )
            await kwargs["on_event"](
                AgyStreamEvent(
                    event_type="text_delta",
                    conversation_id="conv_steer_keep",
                    text=partial_reply,
                    step_type="agent_response",
                    state="ACTIVE",
                )
            )
            streamed_ready.set()
            await asyncio.wait_for(kwargs["cancel_event"].wait(), timeout=5.0)
            raise AgyCancelledError("interrupted by steer")
        return AgyTurnResult(
            conversation_id=kwargs["conversation_id"] or "conv_steer_keep",
            status="SUCCESS",
            response="已收到插话并完成新指令。",
            duration_seconds=0.4,
        )

    settings = _with_feishu(
        test_settings,
        completion_notify_mode="new_card",
        recall_progress_card=True,
        notify_min_seconds=60.0,
    )
    runner = _ScriptedRunner(_handler)
    orch = BridgeOrchestrator(settings, fake_feishu_client, _DummyDocsService(), runner, state_store)
    await orch.start()
    try:
        t1 = asyncio.create_task(
            orch.handle_message(_make_msg("LONG_STREAMING_Q1", event_id="sp1", message_id="om_sp1"))
        )
        await asyncio.wait_for(streamed_ready.wait(), timeout=2.0)
        q1_card_id = fake_feishu_client.sent_messages[0]["message_id"]

        t2 = asyncio.create_task(
            orch.handle_message(_make_msg("顺便先看下测试日志", event_id="sp2", message_id="om_sp2"))
        )
        await asyncio.sleep(0.03)

        receipt_msg = next(
            m
            for m in fake_feishu_client.sent_messages
            if m.get("card", {}).get("header", {}).get("title", {}).get("content", "").startswith("📥")
        )
        btn_val = _card_buttons(receipt_msg["card"])[0]["behaviors"][0]["value"]
        steer_resp = await asyncio.to_thread(
            orch.handle_card_action_sync,
            CardActionEvent(
                operator_open_id="ou_owner_1",
                open_message_id=receipt_msg["message_id"],
                chat_id="oc_group_q",
                action_value=btn_val,
            ),
        )
        assert steer_resp["toast"]["type"] == "success"

        await asyncio.wait_for(asyncio.gather(t1, t2), timeout=5.0)

        # Q1's card was NOT recalled and NOT collapsed to `✓ 执行进度已收起`!
        assert q1_card_id not in fake_feishu_client.deleted_messages
        q1_updates = [u for u in fake_feishu_client.updated_cards if u["message_id"] == q1_card_id]
        assert q1_updates
        final_q1_card = q1_updates[-1]["card"]
        assert "执行进度已收起" not in final_q1_card["header"]["title"]["content"]
        assert "回复已中断" in final_q1_card["header"]["title"]["content"]
        assert partial_reply in _card_md(final_q1_card)
        assert "立刻插话" in _card_md(final_q1_card)

        # Q2 still ran immediately with preserved conversation_id and delivered its answer
        assert len(runner.calls) == 2
        assert runner.calls[1]["conversation_id"] == "conv_steer_keep"
    finally:
        await orch.stop()
