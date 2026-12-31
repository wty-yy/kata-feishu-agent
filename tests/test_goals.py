"""Tests for persistent `/goal` autonomous supervision, scheduler, directives, and card actions."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from typing import Any

from mcp import Client

from feishu_agent.agy.runtime_info import AgyRuntimeInfoService
from feishu_agent.bridge.orchestrator import BridgeOrchestrator
from feishu_agent.config import Settings
from feishu_agent.exceptions import AgyCancelledError
from feishu_agent.goals import (
    compute_anchored_next_run_at,
    format_duration_cn,
    parse_duration_seconds,
    parse_goal_directives,
    parse_schedule_run_at,
)
from feishu_agent.mcp_server import create_mcp_server
from feishu_agent.models import AgyTurnResult, CardActionEvent, IncomingMessage
from feishu_agent.storage.store import StateStore, iso_utc, utc_now


def _card_md(card: dict[str, Any]) -> str:
    return "\n".join(
        str(el.get("content") or "")
        for el in card.get("body", {}).get("elements", [])
        if el.get("tag") == "markdown"
    )


def _make_msg(
    text: str,
    *,
    event_id: str,
    message_id: str,
    chat_id: str = "oc_goal_chat",
    chat_type: str = "p2p",
    root_id: str | None = None,
) -> IncomingMessage:
    return IncomingMessage(
        event_id=event_id,
        message_id=message_id,
        chat_id=chat_id,
        chat_type=chat_type,  # type: ignore[arg-type]
        sender_open_id="ou_owner_1",
        msg_type="text",
        text=text,
        root_id=root_id,
    )


def _latest_card(client: Any, message_id: str) -> dict[str, Any]:
    """Return the latest rendered state of card `message_id` (last in-place patch, else as sent)."""
    for upd in reversed(client.updated_cards):
        if upd["message_id"] == message_id:
            return upd["card"]
    for sent in client.sent_messages:
        if sent["message_id"] == message_id and sent.get("kind") == "interactive":
            return sent["card"]
    raise AssertionError(f"card {message_id} was never sent")


def _goal_cards_sent(client: Any, *, include_deleted: bool = False) -> list[dict[str, Any]]:
    """Visible Goal cards (startup / check-in states) sent as NEW messages (excluding recalled running cards by default)."""
    markers = ("目标巡检", "目标已", "目标监督已启动")
    deleted = set(getattr(client, "deleted_messages", []) or [])
    return [
        m
        for m in client.sent_messages
        if m.get("kind") == "interactive"
        and any(k in m["card"]["header"]["title"]["content"] for k in markers)
        and (include_deleted or m["message_id"] not in deleted)
    ]


def _texts_sent(client: Any) -> list[str]:
    return [m["text"] for m in client.sent_messages if m.get("kind") == "text"]


def _collapsed_panels(card: dict[str, Any]) -> list[dict[str, Any]]:
    return [el for el in card["body"]["elements"] if el.get("tag") == "collapsible_panel"]


def _has_goal_buttons(card: dict[str, Any]) -> bool:
    return any(el.get("tag") == "column_set" for el in card["body"]["elements"])


class _DummyDocsService:
    def list_configured_docs(self) -> list[dict[str, str]]:
        return []

    def resolve_doc(self, target_or_alias: str) -> Any:  # pragma: no cover
        raise NotImplementedError

    def read_doc(self, target_or_alias: str, *, max_chars: int = 30000) -> Any:  # pragma: no cover
        raise NotImplementedError

    def get_outline(self, target_or_alias: str) -> dict[str, Any]:  # pragma: no cover
        raise NotImplementedError

    def append_markdown(self, *args: Any, **kwargs: Any) -> dict[str, Any]:  # pragma: no cover
        raise NotImplementedError

    def upload_image_to_doc(self, *args: Any, **kwargs: Any) -> dict[str, Any]:  # pragma: no cover
        raise NotImplementedError

    def prepare_replace_block(self, *args: Any, **kwargs: Any) -> dict[str, Any]:  # pragma: no cover
        raise NotImplementedError

    def prepare_delete_blocks(self, *args: Any, **kwargs: Any) -> dict[str, Any]:  # pragma: no cover
        raise NotImplementedError

    def execute_approved_action(self, *args: Any, **kwargs: Any) -> dict[str, Any]:  # pragma: no cover
        raise NotImplementedError


class _ScriptedGoalRunner:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        self.call_event = asyncio.Event()

    async def run_turn(self, **kwargs: Any) -> AgyTurnResult:
        self.calls.append(kwargs)
        self.call_event.set()
        text = self._responses.pop(0) if self._responses else "ok <!-- GOAL_COMPLETE -->"
        return AgyTurnResult(
            conversation_id=kwargs.get("conversation_id") or "conv_goal_001",
            status="SUCCESS",
            response=text,
            duration_seconds=1.2,
        )


def test_parse_duration_seconds_and_formatting() -> None:
    assert parse_duration_seconds("5m") == 300
    assert parse_duration_seconds("30分钟") == 1800
    assert parse_duration_seconds("1.5h") == 5400
    assert parse_duration_seconds("90s") == 90
    assert parse_duration_seconds("10s") == 60  # clamped to min 1m
    assert parse_duration_seconds("24h") == 14400  # clamped to max 4h
    assert parse_duration_seconds("invalid") is None

    assert format_duration_cn(45) == "45 秒"
    assert format_duration_cn(300) == "5 分钟"
    assert format_duration_cn(5400) == "1 小时 30 分钟"
    assert format_duration_cn(3600) == "1 小时"


def test_parse_goal_directives_extracts_and_strips_markers() -> None:
    r1 = parse_goal_directives("当前 iter 2500/5000，一切正常。\n\n<!-- GOAL_NEXT: 30m -->")
    assert r1.outcome == "continue"
    assert r1.next_interval_seconds == 1800
    assert "GOAL_NEXT" not in r1.cleaned_response
    assert "2500/5000" in r1.cleaned_response

    r2 = parse_goal_directives("训练已完赛并通过全部验收！\n<!-- GOAL_COMPLETE -->")
    assert r2.outcome == "complete"
    assert "GOAL_COMPLETE" not in r2.cleaned_response

    r3 = parse_goal_directives("卡在磁盘已满。\n<!-- GOAL_BLOCKED: /data 剩余空间不足 -->")
    assert r3.outcome == "blocked"
    assert r3.blocked_reason == "/data 剩余空间不足"
    assert "GOAL_BLOCKED" not in r3.cleaned_response


async def test_goal_lifecycle_scheduler_completion_and_status(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
) -> None:
    runner = _ScriptedGoalRunner(
        [
            "第 1 轮检查：GPU 4 正在 5200/8000，正常。\n<!-- GOAL_NEXT: 10m -->",
            "第 2 轮检查：已完赛 8000/8000，指标全部达标！\n<!-- GOAL_COMPLETE -->",
        ]
    )
    group_settings = test_settings.model_copy(
        update={
            "feishu": test_settings.feishu.model_copy(
                update={"require_group_mention": False}
            )
        }
    )
    orch = BridgeOrchestrator(
        group_settings,
        fake_feishu_client,
        _DummyDocsService(),  # type: ignore[arg-type]
        runner,  # type: ignore[arg-type]
        state_store,
        runtime_info=AgyRuntimeInfoService(group_settings),
    )
    orch._goal_poll_interval_seconds = 0.05
    await orch.start()
    try:
        # 1. Start `/goal every 5m ...` -> runs Check #1 immediately
        await orch.handle_message(
            _make_msg(
                "/goal every 5m 盯着 gpu-node-a 上 cuda4 的训练直到完赛",
                event_id="g1",
                message_id="gm1",
                chat_type="group",
            )
        )
        assert len(runner.calls) == 1
        assert "GOAL SUPERVISOR" in runner.calls[0]["prompt"]

        goals = state_store.list_goal_tasks()
        assert len(goals) == 1
        g = goals[0]
        assert g.status == "active"
        assert g.iteration_count == 1
        assert g.interval_seconds == 300
        assert g.reply_in_thread is True

        # Check #1 delivers one visible Goal card at the bottom (temporary running card recalled cleanly)
        assert g.card_message_id
        card1_id = g.card_message_id
        goal_cards = _goal_cards_sent(fake_feishu_client)
        assert [m["message_id"] for m in goal_cards] == [card1_id]
        assert goal_cards[0]["reply_in_thread"] is True
        card1 = _latest_card(fake_feishu_client, card1_id)
        assert "目标巡检 #1" in card1["header"]["title"]["content"]
        assert "更新于" in card1["header"]["subtitle"]["content"]
        assert "5200/8000" in _card_md(card1)
        assert "GOAL_NEXT" not in _card_md(card1)
        assert "目标巡检 #1" in card1["config"]["summary"]["content"]
        assert _has_goal_buttons(card1)
        # Routine continuing check-in in new_card mode: zero extra pings
        assert _texts_sent(fake_feishu_client) == []

        # 2. `/status` in same thread displays active goal
        await orch.handle_message(
            _make_msg("/status", event_id="g2", message_id="gm2", chat_type="group", root_id="gm1")
        )
        assert g.goal_id in _card_md(fake_feishu_client.sent_messages[-1]["card"])

        # 3. Attempting a second `/goal` in the same thread is politely rejected
        await orch.handle_message(
            _make_msg(
                "/goal 另一个目标",
                event_id="g3",
                message_id="gm3",
                chat_type="group",
                root_id="gm1",
            )
        )
        assert fake_feishu_client.sent_messages[-1]["card"]["header"]["template"] == "red"

        # 4. Fast-forward `next_run_at` to the past -> background scheduler auto-fires Check #2 -> GOAL_COMPLETE!
        runner.call_event.clear()
        state_store.update_goal_task(
            g.goal_id,
            next_run_at=iso_utc(utc_now() - timedelta(seconds=5)),
        )
        await asyncio.wait_for(runner.call_event.wait(), timeout=2.0)
        # Allow check-in completion & new bottom card persistence
        for _ in range(30):
            refreshed = state_store.get_goal_task(g.goal_id)
            if (
                refreshed is not None
                and refreshed.status == "completed"
                and refreshed.card_message_id != card1_id
            ):
                break
            await asyncio.sleep(0.05)

        final_goal = state_store.get_goal_task(g.goal_id)
        assert final_goal is not None
        assert final_goal.status == "completed"
        assert final_goal.iteration_count == 2
        # Shares same agy_conversation_id across Check #1 and Check #2!
        assert runner.calls[1]["conversation_id"] == "conv_goal_001"
        # Check #2 delivered a FRESH visible card at the bottom of the thread (NOT buried on card1)
        assert final_goal.card_message_id and final_goal.card_message_id != card1_id
        assert [m["message_id"] for m in _goal_cards_sent(fake_feishu_client)] == [
            card1_id,
            final_goal.card_message_id,
        ]
        # Card #1 preserved full Check #1 text while its interactive buttons were retired
        retired_card1 = _latest_card(fake_feishu_client, card1_id)
        assert "5200/8000" in _card_md(retired_card1)
        assert not _has_goal_buttons(retired_card1)
        # Card #2 sits at the bottom with completion header, @mention, and collapsed Round 1 history
        final_card = _latest_card(fake_feishu_client, final_goal.card_message_id)
        assert "目标已完成" in final_card["header"]["title"]["content"]
        assert final_card["header"]["template"] == "green"
        assert "8000/8000" in _card_md(final_card)
        assert '<at id="ou_owner_1"></at>' in _card_md(final_card)
        panels = _collapsed_panels(final_card)
        assert len(panels) == 1
        assert panels[0]["expanded"] is False
        assert "第 1 轮" in panels[0]["header"]["title"]["content"]
        assert not _has_goal_buttons(final_card)
        assert _texts_sent(fake_feishu_client) == []
    finally:
        await orch.stop()


async def test_goal_blocked_pause_resume_stop_buttons_and_restart_recovery(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
) -> None:
    runner1 = _ScriptedGoalRunner(
        ["发现磁盘不足。\n<!-- GOAL_BLOCKED: 磁盘剩余 2GB -->"]
    )
    orch1 = BridgeOrchestrator(
        test_settings,
        fake_feishu_client,
        _DummyDocsService(),  # type: ignore[arg-type]
        runner1,  # type: ignore[arg-type]
        state_store,
        runtime_info=AgyRuntimeInfoService(test_settings),
    )
    orch1._goal_poll_interval_seconds = 0.05
    await orch1.start()
    try:
        # 1. Start goal -> agent returns GOAL_BLOCKED -> auto-paused with orange card
        await orch1.handle_message(_make_msg("/goal 10m 监控磁盘", event_id="b1", message_id="bm1"))
        g = state_store.list_goal_tasks()[0]
        assert g.status == "paused"
        assert "磁盘剩余 2GB" in g.last_note
        assert g.card_message_id
        card1_id = g.card_message_id
        assert _latest_card(fake_feishu_client, card1_id)["header"]["template"] == "orange"
        assert [m["message_id"] for m in _goal_cards_sent(fake_feishu_client)] == [card1_id]

        # 2. Unauthorized operator clicking goal card button is rejected
        unauth = orch1.handle_card_action_sync(
            CardActionEvent(
                operator_open_id="ou_intruder",
                action_value={"action": "goal_stop", "goal_id": g.goal_id},
            )
        )
        assert unauth["toast"]["type"] == "error"

        # 3. `/goal list` and `/goal interval 20m`
        await orch1.handle_message(_make_msg("/goal list", event_id="b2", message_id="bm2"))
        assert g.goal_id in _card_md(fake_feishu_client.sent_messages[-1]["card"])

        await orch1.handle_message(_make_msg("/goal interval 20m", event_id="b3", message_id="bm3"))
        assert state_store.get_goal_task(g.goal_id).interval_seconds == 1200  # type: ignore[union-attr]
        # `/goal interval` refreshes the persistent Goal card in-place
        refreshed_card = _latest_card(fake_feishu_client, g.card_message_id)
        assert "20 分钟" in refreshed_card["header"]["subtitle"]["content"]

        # 4. Mark active & due in SQLite, then simulate service restart (stop orch1 -> start orch2)
        state_store.update_goal_task(
            g.goal_id,
            status="active",
            next_run_at=iso_utc(utc_now() - timedelta(seconds=2)),
        )
    finally:
        await orch1.stop()

    # Restarted orchestrator on the same SQLite DB automatically picks up and runs the due goal!
    runner2 = _ScriptedGoalRunner(["重启后已自动恢复巡检，磁盘正常。\n<!-- GOAL_NEXT: 20m -->"])
    orch2 = BridgeOrchestrator(
        test_settings,
        fake_feishu_client,
        _DummyDocsService(),  # type: ignore[arg-type]
        runner2,  # type: ignore[arg-type]
        state_store,
        runtime_info=AgyRuntimeInfoService(test_settings),
    )
    orch2._goal_poll_interval_seconds = 0.05
    await orch2.start()
    try:
        await asyncio.wait_for(runner2.call_event.wait(), timeout=2.0)
        for _ in range(30):
            refreshed = state_store.get_goal_task(g.goal_id)
            if refreshed is not None and refreshed.iteration_count == 2:
                break
            await asyncio.sleep(0.05)
        assert state_store.get_goal_task(g.goal_id).iteration_count == 2  # type: ignore[union-attr]
        # Restarted Check #2 delivers a FRESH visible card at the bottom and updates card_message_id
        for _ in range(30):
            refreshed = state_store.get_goal_task(g.goal_id)
            if refreshed is not None and refreshed.card_message_id != card1_id:
                break
            await asyncio.sleep(0.05)
        after_restart = state_store.get_goal_task(g.goal_id)
        assert after_restart is not None
        assert after_restart.card_message_id and after_restart.card_message_id != card1_id
        assert [m["message_id"] for m in _goal_cards_sent(fake_feishu_client)] == [
            card1_id,
            after_restart.card_message_id,
        ]
        assert "目标巡检 #2" in _latest_card(fake_feishu_client, after_restart.card_message_id)["header"]["title"]["content"]
        # Prior pre-restart card #1 was NOT overwritten/truncated!
        assert "发现磁盘不足" in _card_md(_latest_card(fake_feishu_client, card1_id))

        # 5. Interactive buttons: pause -> stop
        p_resp = orch2.handle_card_action_sync(
            CardActionEvent(
                operator_open_id="ou_owner_1",
                action_value={"action": "goal_pause", "goal_id": g.goal_id},
            )
        )
        assert p_resp["toast"]["type"] == "info"
        assert state_store.get_goal_task(g.goal_id).status == "paused"  # type: ignore[union-attr]

        s_resp = orch2.handle_card_action_sync(
            CardActionEvent(
                operator_open_id="ou_owner_1",
                action_value={"action": "goal_stop", "goal_id": g.goal_id},
            )
        )
        assert s_resp["toast"]["type"] == "info"
        assert state_store.get_goal_task(g.goal_id).status == "cancelled"  # type: ignore[union-attr]
    finally:
        await orch2.stop()


async def test_agent_self_scheduled_alarms_mcp_and_remind_command(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
) -> None:
    """Verify agent can schedule/list/cancel alarms via MCP, and scheduler fires both reminder & agent_alarm."""
    # 1. Schedule time parsing checks
    assert parse_schedule_run_at(delay="15m") is not None
    assert parse_schedule_run_at(run_at="08:30") is not None
    assert parse_schedule_run_at(run_at="2026-12-20 09:15") is not None
    assert parse_schedule_run_at(delay="bad") is None

    # 2. Agent calls MCP `schedule_feishu_alarm` (both `remind` and `agent` modes)
    server = create_mcp_server(
        test_settings,
        docs_service=_DummyDocsService(),  # type: ignore[arg-type]
        store=state_store,
    )
    turn = state_store.create_active_turn(
        chat_id="oc_alarm_chat::thread::om_t1",
        requester_open_id="ou_owner_1",
        workspace_name="demo",
        doc_alias="",
        reply_to_message_id="om_t1",
        reply_in_thread=True,
    )

    async with Client(server) as client:
        res_rem = await client.call_tool(
            "schedule_feishu_alarm",
            {
                "message_or_prompt": "喝水并检查 GPU 温度",
                "turn_token": turn.turn_token,
                "delay": "10m",
                "mode": "remind",
            },
        )
        assert not res_rem.is_error
        rem_data = dict(res_rem.structured_content)
        rem_id = rem_data["alarm_id"]
        assert rem_data["task_kind"] == "reminder"
        assert rem_data["recurring"] is False

        res_ag = await client.call_tool(
            "schedule_feishu_alarm",
            {
                "message_or_prompt": "检查 gpu-node-a 上 cuda7 训练是否跑完并汇报",
                "turn_token": turn.turn_token,
                "delay": "20m",
                "mode": "agent",
            },
        )
        assert not res_ag.is_error
        ag_data = dict(res_ag.structured_content)
        ag_id = ag_data["alarm_id"]
        assert ag_data["task_kind"] == "agent_alarm"

        # List alarms via MCP
        res_list = await client.call_tool("list_feishu_alarms", {"turn_token": turn.turn_token})
        assert not res_list.is_error
        assert res_list.structured_content["count"] == 2

        # Schedule a 3rd alarm and cancel it via MCP
        res_tmp = await client.call_tool(
            "schedule_feishu_alarm",
            {
                "message_or_prompt": "临时闹钟",
                "turn_token": turn.turn_token,
                "delay": "1h",
                "mode": "remind",
            },
        )
        tmp_id = res_tmp.structured_content["alarm_id"]
        res_cancel = await client.call_tool(
            "cancel_feishu_alarm",
            {"alarm_id": tmp_id, "turn_token": turn.turn_token},
        )
        assert not res_cancel.is_error
        assert state_store.get_goal_task(tmp_id).status == "cancelled"  # type: ignore[union-attr]

    # 3. Fire both alarms via BridgeOrchestrator scheduler!
    runner = _ScriptedGoalRunner(["cuda7 已在 5000/5000 完赛，指标全部达标！"])
    orch = BridgeOrchestrator(
        test_settings,
        fake_feishu_client,
        _DummyDocsService(),  # type: ignore[arg-type]
        runner,  # type: ignore[arg-type]
        state_store,
        runtime_info=AgyRuntimeInfoService(test_settings),
    )
    orch._goal_poll_interval_seconds = 0.05
    await orch.start()
    try:
        # Fast-forward reminder to due -> direct zero-LLM yellow reminder card sent in thread!
        state_store.update_goal_task(rem_id, next_run_at=iso_utc(utc_now() - timedelta(seconds=2)))
        for _ in range(40):
            if state_store.get_goal_task(rem_id).status == "completed":  # type: ignore[union-attr]
                break
            await asyncio.sleep(0.05)
        assert state_store.get_goal_task(rem_id).status == "completed"  # type: ignore[union-attr]
        assert len(runner.calls) == 0  # zero LLM call for `reminder`!
        rem_msg = fake_feishu_client.sent_messages[-1]
        assert rem_msg["reply_in_thread"] is True
        assert rem_msg["reply_to_message_id"] == "om_t1"
        assert "定时提醒" in rem_msg["card"]["header"]["title"]["content"]
        assert "喝水并检查 GPU 温度" in _card_md(rem_msg["card"])
        assert '<at id="ou_owner_1"></at>' in _card_md(rem_msg["card"])
        assert "定时提醒" in rem_msg["card"]["config"]["summary"]["content"]

        # Fast-forward agent_alarm to due -> wakes up agy, sends new notification card, recalls progress card!
        state_store.update_goal_task(ag_id, next_run_at=iso_utc(utc_now() - timedelta(seconds=2)))
        await asyncio.wait_for(runner.call_event.wait(), timeout=2.0)
        for _ in range(40):
            if state_store.get_goal_task(ag_id).status == "completed":  # type: ignore[union-attr]
                break
            await asyncio.sleep(0.05)
        assert state_store.get_goal_task(ag_id).status == "completed"  # type: ignore[union-attr]
        assert len(runner.calls) == 1
        assert "SCHEDULED ALARM" in runner.calls[0]["prompt"]
        ag_card = fake_feishu_client.sent_messages[-1]["card"]
        assert "定时任务已完成" in ag_card["header"]["title"]["content"]
        assert "cuda7 已在 5000/5000 完赛" in _card_md(ag_card)
        assert '<at id="ou_owner_1"></at>' in _card_md(ag_card)
        assert len(fake_feishu_client.deleted_messages) == 1

        # 4. `/remind` slash command creates a direct reminder and `/remind cancel` cancels it
        await orch.handle_message(_make_msg("/remind 30m 喝水休息", event_id="rm1", message_id="rmm1"))
        rm_card = fake_feishu_client.sent_messages[-1]["card"]
        assert "已设定定时提醒" in rm_card["header"]["title"]["content"]
        active_alarms = state_store.list_goal_tasks(statuses=("active",))
        assert len(active_alarms) == 1
        await orch.handle_message(
            _make_msg(f"/remind cancel {active_alarms[0].goal_id}", event_id="rm2", message_id="rmm2")
        )
        assert state_store.get_goal_task(active_alarms[0].goal_id).status == "cancelled"  # type: ignore[union-attr]
    finally:
        await orch.stop()


def test_goal_card_action_buttons_mobile_safe_layout() -> None:
    """Goal action buttons use max-2-col weighted/fill rows so mobile never truncates labels."""
    from feishu_agent.feishu.cards import build_goal_checkin_card
    from feishu_agent.models import GoalTask

    now = iso_utc()
    base = GoalTask(
        goal_id="goal_mobile01",
        session_key="oc_chat::thread::om_1",
        feishu_chat_id="oc_chat",
        requester_open_id="ou_owner_1",
        workspace_name="notes",
        goal_prompt="监控训练任务",
        status="active",
        interval_seconds=600,
        iteration_count=1,
        next_run_at=now,
        created_at=now,
        updated_at=now,
    )

    active_card = build_goal_checkin_card(base, "正常")
    active_rows = [el for el in active_card["body"]["elements"] if el.get("tag") == "column_set"]
    assert len(active_rows) == 2
    assert active_rows[0]["flex_mode"] == "bisect"
    assert len(active_rows[0]["columns"]) == 2
    assert active_rows[1]["flex_mode"] == "none"
    assert len(active_rows[1]["columns"]) == 1
    row1_labels = [c["elements"][0]["text"]["content"] for c in active_rows[0]["columns"]]
    row2_labels = [c["elements"][0]["text"]["content"] for c in active_rows[1]["columns"]]
    assert row1_labels == ["🔄 立即巡检", "⏸ 暂停监督"]
    assert row2_labels == ["🛑 停止目标"]
    for row in active_rows:
        for col in row["columns"]:
            assert col["width"] == "weighted"
            assert col["elements"][0]["width"] == "fill"

    paused_card = build_goal_checkin_card(
        base.model_copy(update={"status": "paused"}),
        "已暂停",
    )
    paused_rows = [el for el in paused_card["body"]["elements"] if el.get("tag") == "column_set"]
    assert len(paused_rows) == 1
    assert paused_rows[0]["flex_mode"] == "bisect"
    assert [c["elements"][0]["text"]["content"] for c in paused_rows[0]["columns"]] == [
        "▶️ 恢复监督",
        "🛑 停止目标",
    ]
    assert paused_rows[0]["columns"][0]["elements"][0]["type"] == "default"
    assert paused_rows[0]["columns"][1]["elements"][0]["type"] == "danger"

    done_card = build_goal_checkin_card(
        base.model_copy(update={"status": "completed"}),
        "已完成",
    )
    assert not any(el.get("tag") == "column_set" for el in done_card["body"]["elements"])


def test_compute_anchored_next_run_at_prevents_drift_and_skips_missed_slots() -> None:
    # 1. Scheduled at 15:00:00Z (23:00 CST), finished 2m45s late -> stays locked at exact 15:00:00Z next day
    scheduled = "2026-12-20T15:00:00Z"
    finished = datetime(2026, 12, 20, 15, 2, 45, tzinfo=UTC)
    assert compute_anchored_next_run_at(scheduled, 86_400, now=finished) == datetime(
        2026, 12, 21, 15, 0, 0, tzinfo=UTC
    )

    # 2. Machine offline for >2 days -> skips missed runs and aligns cleanly to next future 15:00:00Z
    after_outage = datetime(2026, 12, 22, 18, 10, 0, tzinfo=UTC)
    assert compute_anchored_next_run_at(scheduled, 86_400, now=after_outage) == datetime(
        2026, 12, 23, 15, 0, 0, tzinfo=UTC
    )

    # 3. Exact boundary match advances to strictly future slot
    exact_next = datetime(2026, 12, 21, 15, 0, 0, tzinfo=UTC)
    assert compute_anchored_next_run_at(scheduled, 86_400, now=exact_next) == datetime(
        2026, 12, 22, 15, 0, 0, tzinfo=UTC
    )

    # 4. Future scheduled slot preserved if manually triggered early
    early = datetime(2026, 12, 20, 6, 0, 0, tzinfo=UTC)
    assert compute_anchored_next_run_at(scheduled, 86_400, now=early) == datetime(
        2026, 12, 20, 15, 0, 0, tzinfo=UTC
    )


async def test_recurring_agent_alarm_preserves_wall_clock_anchor(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
) -> None:
    """A 24h recurring `agent_alarm` stays locked to its original scheduled wall-clock second."""
    scheduled_dt = (utc_now() - timedelta(seconds=125)).replace(microsecond=0)
    created = state_store.create_goal_task(
        session_key="oc_daily::thread::om_d1",
        feishu_chat_id="oc_daily",
        requester_open_id="ou_owner_1",
        goal_prompt="自动生成今日日志",
        task_kind="agent_alarm",
        interval_seconds=86_400,
        max_iterations=0,
        reply_to_message_id="om_d1",
        reply_in_thread=True,
        next_run_at=iso_utc(scheduled_dt),
    )

    runner = _ScriptedGoalRunner(["已完成今日日志写入与出图！"])
    orch = BridgeOrchestrator(
        test_settings,
        fake_feishu_client,
        _DummyDocsService(),  # type: ignore[arg-type]
        runner,  # type: ignore[arg-type]
        state_store,
        runtime_info=AgyRuntimeInfoService(test_settings),
    )
    await orch._execute_goal_check(created.goal_id)

    updated = state_store.get_goal_task(created.goal_id)
    assert updated is not None
    assert updated.status == "active"
    assert updated.iteration_count == 1
    assert updated.next_run_at == iso_utc(scheduled_dt + timedelta(seconds=86_400))



def _create_thread_goal(state_store: StateStore, **overrides: Any) -> Any:
    params: dict[str, Any] = {
        "session_key": "oc_goal_grp::thread::om_gt1",
        "feishu_chat_id": "oc_goal_grp",
        "requester_open_id": "ou_owner_1",
        "goal_prompt": "盯着 gpu-node-a 上 cuda7 的训练直到完赛",
        "interval_seconds": 600,
        "reply_to_message_id": "om_gt1",
        "reply_in_thread": True,
        "next_run_at": iso_utc(),
    }
    params.update(overrides)
    return state_store.create_goal_task(**params)


def _make_orch(settings: Settings, client: Any, runner: Any, store: StateStore) -> BridgeOrchestrator:
    return BridgeOrchestrator(
        settings,
        client,
        _DummyDocsService(),  # type: ignore[arg-type]
        runner,
        store,
        runtime_info=AgyRuntimeInfoService(settings),
    )


async def test_multi_round_goal_delivers_visible_bottom_cards_after_interleaved_chat(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
) -> None:
    """Each `/goal` check-in delivers a fresh visible card at the bottom, preserves prior full reports, and retires prior buttons."""
    round_1_full = (
        "第 1 轮完整报告：训练正常推进。\n"
        "| 指标 | 数值 |\n|---|---|\n| step | `1000/8000` |\n| link | https://example.test/v1.mp4 |\n"
        "<!-- GOAL_NEXT: 10m -->"
    )
    round_2_full = (
        "第 2 轮完整报告：已产出 3 个新产物链接 https://example.test/a.mp4 https://example.test/b.mp4"
    )
    round_3_full = "第 3 轮完整报告：iter 6000/8000，各项指标稳定。"
    round_4_full = "第 4 轮完整报告：8000/8000 已完赛，全部达标！\n<!-- GOAL_COMPLETE -->"

    runner = _ScriptedGoalRunner([round_1_full, round_2_full, round_3_full, round_4_full])
    goal = _create_thread_goal(state_store)
    orch = _make_orch(test_settings, fake_feishu_client, runner, state_store)

    # Check #1
    await orch._execute_goal_check(goal.goal_id)
    card1_id = state_store.get_goal_task(goal.goal_id).card_message_id  # type: ignore[union-attr]
    assert card1_id
    assert [m["message_id"] for m in _goal_cards_sent(fake_feishu_client)] == [card1_id]
    assert _has_goal_buttons(_latest_card(fake_feishu_client, card1_id))

    # Simulate interleaved user/bot messages in the same thread between Check #1 and Check #2
    interleaved_1 = fake_feishu_client.send_text_message(
        goal.feishu_chat_id,
        "普通对话插播消息 A",
        reply_to_message_id=goal.reply_to_message_id,
        reply_in_thread=True,
    )
    sent_order_ids = lambda: [m["message_id"] for m in fake_feishu_client.sent_messages]  # noqa: E731

    # Check #2 arrives AFTER interleaved_1 at the bottom of the thread
    await orch._execute_goal_check(goal.goal_id)
    cur2 = state_store.get_goal_task(goal.goal_id)
    assert cur2 is not None and cur2.status == "active" and cur2.iteration_count == 2
    card2_id = cur2.card_message_id
    assert card2_id and card2_id != card1_id
    assert sent_order_ids().index(card2_id) > sent_order_ids().index(interleaved_1)

    # Card #1 preserved 100% of its full report + table, and its interactive buttons were retired!
    card1_after = _latest_card(fake_feishu_client, card1_id)
    assert "https://example.test/v1.mp4" in _card_md(card1_after)
    assert "| 指标 | 数值 |" in _card_md(card1_after)
    assert not _has_goal_buttons(card1_after)
    # Card #2 is now the sole card with live buttons
    card2_live = _latest_card(fake_feishu_client, card2_id)
    assert "目标巡检 #2" in card2_live["header"]["title"]["content"]
    assert "https://example.test/a.mp4" in _card_md(card2_live)
    assert _has_goal_buttons(card2_live)

    # Another interleaved message before Check #3
    interleaved_2 = fake_feishu_client.send_text_message(
        goal.feishu_chat_id,
        "普通对话插播消息 B",
        reply_to_message_id=goal.reply_to_message_id,
        reply_in_thread=True,
    )
    await orch._execute_goal_check(goal.goal_id)
    cur3 = state_store.get_goal_task(goal.goal_id)
    assert cur3 is not None and cur3.status == "active" and cur3.iteration_count == 3
    card3_id = cur3.card_message_id
    assert card3_id and card3_id not in (card1_id, card2_id)
    assert sent_order_ids().index(card3_id) > sent_order_ids().index(interleaved_2)
    # Card #2 kept its full report & had buttons stripped; only Card #3 has buttons
    assert "https://example.test/b.mp4" in _card_md(_latest_card(fake_feishu_client, card2_id))
    assert not _has_goal_buttons(_latest_card(fake_feishu_client, card2_id))
    assert _has_goal_buttons(_latest_card(fake_feishu_client, card3_id))

    # Check #4 completes -> fresh green card at the bottom with @mention & collapsed history
    await orch._execute_goal_check(goal.goal_id)
    final_goal = state_store.get_goal_task(goal.goal_id)
    assert final_goal is not None and final_goal.status == "completed"
    assert [h["iter"] for h in final_goal.phase_history] == [1, 2, 3, 4]
    assert final_goal.phase_history[-1]["outcome"] == "complete"
    card4_id = final_goal.card_message_id
    assert card4_id and card4_id not in (card1_id, card2_id, card3_id)

    # All 4 check-in cards remain visibly preserved in thread; only temporary running cards were recalled
    assert [m["message_id"] for m in _goal_cards_sent(fake_feishu_client)] == [
        card1_id,
        card2_id,
        card3_id,
        card4_id,
    ]
    assert not _has_goal_buttons(_latest_card(fake_feishu_client, card3_id))
    final_card = _latest_card(fake_feishu_client, card4_id)
    assert final_card["header"]["template"] == "green"
    assert "目标已完成 · 第 4 轮" in final_card["header"]["title"]["content"]
    assert '<at id="ou_owner_1"></at>' in _card_md(final_card)
    panels = _collapsed_panels(final_card)
    assert len(panels) == 3
    assert all(p["expanded"] is False for p in panels)
    assert "第 3 轮" in panels[0]["header"]["title"]["content"]
    assert not _has_goal_buttons(final_card)


async def test_multi_round_goal_ping_mode_delivers_bottom_card_and_mentions_on_completion(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
) -> None:
    """In `ping` mode, each check-in creates a fresh bottom card and @mentions on terminal completion."""
    ping_settings = test_settings.model_copy(
        update={
            "feishu": test_settings.feishu.model_copy(
                update={
                    "completion_notify_mode": "ping",
                    "recall_progress_card": False,
                    "notify_min_seconds": 0.0,
                    "notify_mention_in_group": True,
                }
            )
        }
    )
    runner = _ScriptedGoalRunner(
        [
            "第 1 轮巡检正常。\n<!-- GOAL_NEXT: 10m -->",
            "第 2 轮全部完赛！\n<!-- GOAL_COMPLETE -->",
        ]
    )
    goal = _create_thread_goal(state_store)
    orch = _make_orch(ping_settings, fake_feishu_client, runner, state_store)

    await orch._execute_goal_check(goal.goal_id)
    c1 = state_store.get_goal_task(goal.goal_id).card_message_id  # type: ignore[union-attr]
    assert c1
    pings_after_1 = _texts_sent(fake_feishu_client)
    assert len(pings_after_1) == 1
    assert "<at " not in pings_after_1[0]  # routine active check-in does not @mention-spam

    await orch._execute_goal_check(goal.goal_id)
    c2 = state_store.get_goal_task(goal.goal_id).card_message_id  # type: ignore[union-attr]
    assert c2 and c2 != c1
    assert fake_feishu_client.deleted_messages == []
    assert not _has_goal_buttons(_latest_card(fake_feishu_client, c1))
    pings_after_2 = _texts_sent(fake_feishu_client)
    assert len(pings_after_2) == 2
    assert '<at user_id="ou_owner_1">' in pings_after_2[1]
    assert "已完成" in pings_after_2[1]


class _GoalStartingRunner(_ScriptedGoalRunner):
    """Simulates the agent calling MCP `start_feishu_goal` during a normal chat turn."""

    def __init__(self, store: StateStore, session_key: str, responses: list[str]) -> None:
        super().__init__(responses)
        self._store = store
        self._session_key = session_key
        self.started_goal_id: str | None = None

    async def run_turn(self, **kwargs: Any) -> AgyTurnResult:
        if self.started_goal_id is None:
            now_iso = iso_utc()
            created = self._store.create_goal_task(
                session_key=self._session_key,
                feishu_chat_id=self._session_key.split("::thread::", 1)[0],
                requester_open_id="ou_owner_1",
                goal_prompt="每 10 分钟检查磁盘空间直到清理完成",
                interval_seconds=600,
                next_run_at=iso_utc(utc_now() + timedelta(minutes=10)),
                last_summary="初始检查：/data 剩余 120GB。",
                phase_history=[
                    {
                        "iter": 0,
                        "at": now_iso,
                        "outcome": "startup",
                        "summary": "初始检查：/data 剩余 120GB。",
                        "duration_seconds": 0.0,
                        "tool_calls_count": 0,
                    }
                ],
            )
            self.started_goal_id = created.goal_id
            self.calls.append(kwargs)
            return AgyTurnResult(
                conversation_id="conv_nl_goal",
                status="SUCCESS",
                response="已开启目标监督，10 分钟后首次巡检。",
                duration_seconds=1.0,
            )
        return await super().run_turn(**kwargs)


async def test_natural_language_start_goal_posts_persistent_card_then_check_updates_it(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
) -> None:
    runner = _GoalStartingRunner(
        state_store,
        "oc_goal_chat",
        ["第 1 轮：/data 剩余 150GB，清理进行中。\n<!-- GOAL_NEXT: 10m -->"],
    )
    orch = _make_orch(test_settings, fake_feishu_client, runner, state_store)
    await orch.start()
    try:
        await orch.handle_message(_make_msg("帮我持续盯着磁盘清理", event_id="nl1", message_id="nlm1"))
        gid = runner.started_goal_id
        assert gid is not None
        goal = state_store.get_goal_task(gid)
        assert goal is not None and goal.card_message_id
        goal_cards = _goal_cards_sent(fake_feishu_client)
        assert [m["message_id"] for m in goal_cards] == [goal.card_message_id]
        startup = goal_cards[0]["card"]
        assert startup["header"]["title"]["content"] == "🎯 目标监督已启动"
        assert startup["header"]["template"] == "blue"
        assert "初始检查：/data 剩余 120GB" in _card_md(startup)
        assert _has_goal_buttons(startup)
        assert _collapsed_panels(startup) == []  # startup phase shown on top, not collapsed

        await orch._execute_goal_check(gid)
        after = state_store.get_goal_task(gid)
        assert after is not None and after.iteration_count == 1
        # Check #1 delivered a fresh visible card at the bottom & retired the startup card's buttons
        assert after.card_message_id and after.card_message_id != goal.card_message_id
        assert [m["message_id"] for m in _goal_cards_sent(fake_feishu_client)] == [
            goal.card_message_id,
            after.card_message_id,
        ]
        startup_after = _latest_card(fake_feishu_client, goal.card_message_id)
        assert "初始检查：/data 剩余 120GB" in _card_md(startup_after)
        assert not _has_goal_buttons(startup_after)
        card = _latest_card(fake_feishu_client, after.card_message_id)
        assert "目标巡检 #1" in card["header"]["title"]["content"]
        assert "150GB" in _card_md(card)
        assert _has_goal_buttons(card)
        assert len(_collapsed_panels(card)) == 1
        assert "初始状态" in _collapsed_panels(card)[0]["header"]["title"]["content"]
        assert _texts_sent(fake_feishu_client) == []
    finally:
        await orch.stop()


async def test_stale_goal_card_falls_back_to_fresh_card_and_persists_id(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
) -> None:
    goal = _create_thread_goal(state_store, card_message_id="om_card_deleted_001")
    original_update = fake_feishu_client.update_card_message

    def _flaky_update(message_id: str, card: dict[str, Any]) -> None:
        if message_id == "om_card_deleted_001":
            raise RuntimeError("message has been deleted")
        original_update(message_id, card)

    fake_feishu_client.update_card_message = _flaky_update
    runner = _ScriptedGoalRunner(["第 1 轮：一切正常。"])
    orch = _make_orch(test_settings, fake_feishu_client, runner, state_store)
    await orch._execute_goal_check(goal.goal_id)

    updated = state_store.get_goal_task(goal.goal_id)
    assert updated is not None
    assert updated.card_message_id and updated.card_message_id != "om_card_deleted_001"
    goal_cards = _goal_cards_sent(fake_feishu_client)
    assert [m["message_id"] for m in goal_cards] == [updated.card_message_id]
    final_card = _latest_card(fake_feishu_client, updated.card_message_id)
    assert "目标巡检 #1" in final_card["header"]["title"]["content"]
    assert "一切正常" in _card_md(final_card)


class _CancellableGoalRunner(_ScriptedGoalRunner):
    """Second call blocks until the turn is cancelled, then raises like the real runner."""

    async def run_turn(self, **kwargs: Any) -> AgyTurnResult:
        if len(self.calls) == 1:
            self.calls.append(kwargs)
            self.call_event.set()
            await kwargs["cancel_event"].wait()
            raise AgyCancelledError("cancelled")
        return await super().run_turn(**kwargs)


async def test_steer_cancel_during_check_preserves_prior_goal_card_and_cleans_temp_running(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
) -> None:
    runner = _CancellableGoalRunner(["第 1 轮：iter 2000/8000，正常。"])
    goal = _create_thread_goal(state_store)
    orch = _make_orch(test_settings, fake_feishu_client, runner, state_store)
    await orch._execute_goal_check(goal.goal_id)
    card_id = state_store.get_goal_task(goal.goal_id).card_message_id  # type: ignore[union-attr]
    assert card_id

    runner.call_event.clear()
    task = asyncio.create_task(orch._execute_goal_check(goal.goal_id))
    await asyncio.wait_for(runner.call_event.wait(), timeout=2.0)
    # Check #2 opened a fresh temporary running card while leaving Check #1's card untouched!
    running_msg = fake_feishu_client.sent_messages[-1]
    assert running_msg["message_id"] != card_id
    assert "目标巡检 #2 · 巡检中" in running_msg["card"]["header"]["title"]["content"]
    orch._steer_interrupts.add(goal.session_key)
    assert orch.request_cancel_turn(goal.session_key)
    await asyncio.wait_for(task, timeout=2.0)

    after = state_store.get_goal_task(goal.goal_id)
    assert after is not None
    assert after.status == "active"
    assert after.iteration_count == 1
    assert after.card_message_id == card_id
    # Temporary running card for steered Check #2 was recalled cleanly; Check #1 card stayed intact!
    assert running_msg["message_id"] in fake_feishu_client.deleted_messages
    assert card_id not in fake_feishu_client.deleted_messages
    assert [m["message_id"] for m in _goal_cards_sent(fake_feishu_client)] == [card_id]
    preserved = _latest_card(fake_feishu_client, card_id)
    assert "目标巡检 #1" in preserved["header"]["title"]["content"]
    assert "2000/8000" in _card_md(preserved)
    assert _has_goal_buttons(preserved)
    assert _texts_sent(fake_feishu_client) == []


def test_goal_cards_and_general_cards_never_exceed_feishu_table_limit(
    state_store: StateStore,
) -> None:
    """Regression test for Feishu ErrCode 11310 (`card table number over limit`, max 5 tables/card)."""
    from feishu_agent.feishu.cards import (
        MAX_CARD_TABLES,
        build_goal_checkin_card,
        build_goal_running_card,
        build_result_card,
        count_card_tables,
        downgrade_markdown_tables,
    )

    def _table_md(tag: str) -> str:
        return (
            f"### {tag}\n"
            "| 任务 | GPU | 状态 | 指标 |\n"
            "|---|---|---|---|\n"
            f"| **Phase 1 ({tag})** | `CUDA 4` | ✅ 运行中 | `iter 4510` |\n"
            f"| **Phase 2 ({tag})** | `CUDA 3` | ✅ 收敛 | `loss=0.10` |\n"
        )

    # 1. Persistent goal card with 8 prior table-bearing phases (reproduces Check #15 6-table crash).
    history = [
        {
            "iter": idx,
            "at": "2026-12-23T00:00:00+00:00",
            "outcome": "continue",
            "summary": _table_md(f"Check #{idx}"),
            "duration_seconds": 4.2,
            "tool_calls_count": 2,
        }
        for idx in range(7, 15)
    ]
    goal = _create_thread_goal(state_store)
    state_store.update_goal_task(
        goal.goal_id,
        iteration_count=14,
        last_summary=_table_md("Check #14"),
        phase_history=history,
    )
    loaded = state_store.get_goal_task(goal.goal_id)
    assert loaded is not None

    running_card = build_goal_running_card(loaded, next_iter=15)
    assert count_card_tables(running_card) <= MAX_CARD_TABLES
    assert count_card_tables(running_card) == 0  # preview & collapsed history downgrade all tables
    run_panels = _collapsed_panels(running_card)
    assert len(run_panels) == 6
    assert "Phase 1 (Check #14)" in run_panels[0]["elements"][0]["content"]

    checkin_card = build_goal_checkin_card(loaded, _table_md("Check #14"))
    assert count_card_tables(checkin_card) == 1  # current check-in keeps its native table
    assert count_card_tables(checkin_card) <= MAX_CARD_TABLES
    checkin_panels = _collapsed_panels(checkin_card)
    assert len(checkin_panels) == 6
    assert all(
        count_card_tables({"body": {"elements": p["elements"]}}) == 0 for p in checkin_panels
    )

    # 2. General card with 8 tables in a single response caps cleanly at MAX_CARD_TABLES (5).
    many_tables = "\n\n".join(_table_md(f"Section {i}") for i in range(1, 9))
    final_card = build_result_card("notes", "", many_tables)
    assert count_card_tables(final_card) == MAX_CARD_TABLES
    final_md = _card_md(final_card)
    assert "Phase 1 (Section 8)" in final_md

    # 3. Fenced code blocks containing pipe tables must remain untouched.
    fenced = "```markdown\n| a | b |\n|---|---|\n| 1 | 2 |\n```\n"
    assert downgrade_markdown_tables(fenced, max_tables=0) == fenced


def test_goal_model_alias_and_directive_parsing() -> None:
    from feishu_agent.goals import parse_goal_directives, resolve_goal_model_alias

    assert resolve_goal_model_alias("he") == "gemini-helium-xhigh"
    assert resolve_goal_model_alias("helium") == "gemini-helium-xhigh"
    assert resolve_goal_model_alias("helium-xhigh") == "gemini-helium-xhigh"
    assert resolve_goal_model_alias("neon") == "gemini-4-neon-xhigh"
    assert resolve_goal_model_alias("default") is None
    assert resolve_goal_model_alias("none") is None
    assert resolve_goal_model_alias("") is None
    assert resolve_goal_model_alias("claude-sonnet-5-5-high") == "claude-sonnet-5-5-high"

    r1 = parse_goal_directives("状态正常。\n<!-- GOAL_NEXT: 15m -->\n<!-- GOAL_MODEL: he -->")
    assert r1.cleaned_response == "状态正常。"
    assert r1.next_interval_seconds == 900
    assert r1.has_model_directive is True
    assert r1.next_model_override == "gemini-helium-xhigh"

    r2 = parse_goal_directives("即将进入里程碑分析。\n<!-- GOAL_MODEL: default -->")
    assert r2.cleaned_response == "即将进入里程碑分析。"
    assert r2.has_model_directive is True
    assert r2.next_model_override is None

    r3 = parse_goal_directives("常规输出。")
    assert r3.has_model_directive is False
    assert r3.next_model_override is None


async def test_goal_model_override_runs_without_changing_session_model_and_supports_dynamic_switch(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
) -> None:
    runner = _ScriptedGoalRunner(
        [
            "第 1 轮例行检查正常，下轮切回默认模型做里程碑分析。\n<!-- GOAL_MODEL: default -->",
            "第 2 轮里程碑分析完成，切回 Helium 例行盯盘。\n<!-- GOAL_MODEL: he -->",
        ]
    )
    goal = state_store.create_goal_task(
        session_key="oc_group_1::thread::om_root_model_1",
        feishu_chat_id="oc_group_1",
        requester_open_id="ou_owner_1",
        goal_prompt="盯盘训练并区分例行检查与里程碑",
        model_override="gemini-helium-xhigh",
        interval_seconds=900,
        reply_to_message_id="om_root_model_1",
        reply_in_thread=True,
    )
    orch = _make_orch(test_settings, fake_feishu_client, runner, state_store)

    # Check #1 uses goal.model_override (gemini-helium-xhigh), session model stays None
    await orch._execute_goal_check(goal.goal_id)
    assert runner.calls[0]["model"] == "gemini-helium-xhigh"
    sess = state_store.get_session(goal.session_key)
    assert sess is not None and sess.model_override is None
    after1 = state_store.get_goal_task(goal.goal_id)
    assert after1 is not None and after1.model_override is None
    card1 = _latest_card(fake_feishu_client, after1.card_message_id or "")
    assert "gemini-helium-xhigh" in _card_md(card1)

    # Check #2 inherits session default (None -> Neon XHigh), then switches back to he
    await orch._execute_goal_check(goal.goal_id)
    assert runner.calls[1]["model"] is None
    after2 = state_store.get_goal_task(goal.goal_id)
    assert after2 is not None and after2.model_override == "gemini-helium-xhigh"


async def test_goal_model_slash_command_and_mcp_parameter(
    test_settings: Settings,
    state_store: StateStore,
) -> None:
    from feishu_agent.bridge.commands import SlashCommandHandler
    from feishu_agent.mcp_server.server import create_mcp_server
    from feishu_agent.models import ChatSession
    from feishu_agent.storage.store import iso_utc

    docs = _DummyDocsService()
    session = state_store.upsert_session(
        ChatSession(
            chat_id="oc_goal_cmd",
            workspace_name="notes",
            doc_alias="",
            updated_at=iso_utc(),
        )
    )
    turn = state_store.create_active_turn(
        chat_id=session.chat_id,
        requester_open_id="ou_owner_1",
        workspace_name="notes",
        doc_alias="",
    )
    mcp = create_mcp_server(test_settings, store=state_store, docs_service=docs)  # type: ignore[arg-type]
    tools = mcp._tool_manager._tools

    started = tools["start_feishu_goal"].fn(
        goal_prompt="定时检查训练状态",
        turn_token=turn.turn_token,
        interval="15m",
        model="he",
    )
    assert started["model_override"] == "gemini-helium-xhigh"
    gid = started["goal_id"]
    loaded = state_store.get_goal_task(gid)
    assert loaded is not None and loaded.model_override == "gemini-helium-xhigh"

    alarm = tools["schedule_feishu_alarm"].fn(
        message_or_prompt="检查脚本是否出错",
        turn_token=turn.turn_token,
        delay="10m",
        mode="agent",
        model="helium",
    )
    assert alarm["model_override"] == "gemini-helium-xhigh"

    listed = tools["list_feishu_alarms"].fn(turn_token=turn.turn_token)
    by_id = {item["alarm_id"]: item for item in listed["items"]}
    assert by_id[gid]["model_override"] == "gemini-helium-xhigh"
    assert by_id[alarm["alarm_id"]]["model_override"] == "gemini-helium-xhigh"

    handler = SlashCommandHandler(test_settings, state_store)
    resp_reset = await handler.execute(
        chat_id=session.chat_id,
        sender_open_id="ou_owner_1",
        text=f"/goal model default {gid}",
        session=session,
    )
    assert resp_reset is not None
    assert state_store.get_goal_task(gid).model_override is None  # type: ignore[union-attr]

    resp_he = await handler.execute(
        chat_id=session.chat_id,
        sender_open_id="ou_owner_1",
        text=f"/goal model he {gid}",
        session=session,
    )
    assert resp_he is not None
    assert state_store.get_goal_task(gid).model_override == "gemini-helium-xhigh"  # type: ignore[union-attr]


async def test_config_goal_model_applies_to_goals_only_and_respects_milestone_override(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
) -> None:
    cfg = test_settings.model_copy(
        update={
            "agy": test_settings.agy.model_copy(update={"goal_model": "gemini-helium-xhigh"})
        }
    )
    runner = _ScriptedGoalRunner(
        [
            "常规巡检 OK。",
            "里程碑深度分析 OK。",
            "每日日记完成。",
            "短闹钟检查 OK。",
        ]
    )
    # 1. Routine goal (no explicit model_override) -> uses settings.agy.goal_model (Helium XHigh)
    routine_goal = state_store.create_goal_task(
        session_key="oc_group_1::thread::om_cfg_1",
        feishu_chat_id="oc_group_1",
        requester_open_id="ou_owner_1",
        goal_prompt="定时检查训练状态",
        task_kind="goal",
        interval_seconds=900,
        reply_to_message_id="om_cfg_1",
        reply_in_thread=True,
    )
    # 2. Milestone goal (explicitly pinned to Neon XHigh) -> overrides settings.agy.goal_model
    milestone_goal = state_store.create_goal_task(
        session_key="oc_group_1::thread::om_cfg_2",
        feishu_chat_id="oc_group_1",
        requester_open_id="ou_owner_1",
        goal_prompt="4h 战略里程碑深度验收",
        task_kind="goal",
        model_override="gemini-4-neon-xhigh",
        interval_seconds=14400,
        reply_to_message_id="om_cfg_2",
        reply_in_thread=True,
    )
    # 3. Content agent_alarm (diary/weekly report, no override) -> ignores goal_model, stays session default (None -> Neon)
    diary_alarm = state_store.create_goal_task(
        session_key="oc_group_1::thread::om_cfg_3",
        feishu_chat_id="oc_group_1",
        requester_open_id="ou_owner_1",
        goal_prompt="每晚 23:00 写日记",
        task_kind="agent_alarm",
        interval_seconds=86400,
        max_iterations=0,
        reply_to_message_id="om_cfg_3",
        reply_in_thread=True,
    )
    # 4. Short status agent_alarm (explicitly model='gemini-helium-xhigh') -> uses Helium XHigh
    status_alarm = state_store.create_goal_task(
        session_key="oc_group_1::thread::om_cfg_4",
        feishu_chat_id="oc_group_1",
        requester_open_id="ou_owner_1",
        goal_prompt="3 分钟后检查渲染完了没",
        task_kind="agent_alarm",
        model_override="gemini-helium-xhigh",
        interval_seconds=0,
        max_iterations=1,
        reply_to_message_id="om_cfg_4",
        reply_in_thread=True,
    )

    orch = _make_orch(cfg, fake_feishu_client, runner, state_store)
    await orch._execute_goal_check(routine_goal.goal_id)
    await orch._execute_goal_check(milestone_goal.goal_id)
    await orch._execute_goal_check(diary_alarm.goal_id)
    await orch._execute_goal_check(status_alarm.goal_id)

    assert [c["model"] for c in runner.calls] == [
        "gemini-helium-xhigh",
        "gemini-4-neon-xhigh",
        None,
        "gemini-helium-xhigh",
    ]



