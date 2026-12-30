"""Unit & integration tests for persistent ACP `/swarm` non-interruptible live coordinator chat."""

from __future__ import annotations

import asyncio
import inspect
import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from feishu_agent.agy.acp_client import AcpPromptHandle, AgyAcpPool
from feishu_agent.agy.runtime_info import (
    DEFAULT_ACCOUNT_SETTING_KEY,
    AgyAccountInfo,
    AgyRuntimeInfoService,
)
from feishu_agent.bridge.orchestrator import BridgeOrchestrator
from feishu_agent.config import AgyConfig, Settings
from feishu_agent.exceptions import AgyExecutionError
from feishu_agent.models import (
    AgyStreamEvent,
    AgyTurnResult,
    CardActionEvent,
    ChatSession,
    IncomingMessage,
)
from feishu_agent.storage.store import StateStore, iso_utc


class _DummyDocsService:
    def list_configured_docs(self) -> list[dict[str, str]]:
        return []

    def execute_approved_action(self, approval: Any) -> dict[str, Any]:
        return {"ok": True}


class _TrackingRunner:
    def __init__(self, *, response: str = "normal agy-p reply") -> None:
        self.response = response
        self.calls: list[dict[str, Any]] = []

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
    ) -> AgyTurnResult:
        self.calls.append(
            {
                "prompt": prompt,
                "conversation_id": conversation_id,
                "binary": binary,
                "allow_slash_commands": allow_slash_commands,
            }
        )
        return AgyTurnResult(
            conversation_id=conversation_id or "conv_normal_runner",
            status="SUCCESS",
            response=self.response,
            duration_seconds=0.4,
        )


class _FakeAcpClient:
    """Deterministic in-process ACP client stub matching `AgyAcpClient` semantics."""

    def __init__(self, settings: Settings, binary: str, *, default_session_id: str) -> None:
        self.settings = settings
        self.binary = binary
        self.default_session_id = default_session_id
        self._alive = False
        self._next_req_id = 0
        self._open_sessions: set[str] = set()
        self._active_handles: dict[str, AcpPromptHandle] = {}

        self.start_count = 0
        self.stop_count = 0
        self.open_calls: list[dict[str, Any]] = []
        self.prompt_calls: list[dict[str, Any]] = []
        self.cancel_calls: list[str] = []
        self.close_calls: list[str] = []

    @property
    def is_alive(self) -> bool:
        return self._alive

    @property
    def active_session_count(self) -> int:
        return len(self._open_sessions)

    async def start(self) -> None:
        if not self._alive:
            self._alive = True
            self.start_count += 1

    async def open_session(
        self,
        *,
        cwd: Path | str,
        conversation_id: str | None = None,
        mode: str | None = None,
        model: str | None = None,
    ) -> str:
        await self.start()
        cid = (conversation_id or "").strip() or self.default_session_id
        self.open_calls.append(
            {"cwd": str(cwd), "conversation_id": conversation_id, "mode": mode, "model": model, "resolved": cid}
        )
        self._open_sessions.add(cid)
        return cid

    async def send_prompt(
        self,
        session_id: str,
        prompt: str,
        *,
        on_event: Any = None,
    ) -> AcpPromptHandle:
        if not self._alive:
            raise AgyExecutionError(f"ACP client '{self.binary}' is dead")
        loop = asyncio.get_running_loop()
        self._next_req_id += 1
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        handle = AcpPromptHandle(
            request_id=self._next_req_id,
            session_id=session_id,
            future=fut,
            on_event=on_event,
        )
        prev = self._active_handles.get(session_id)
        if prev is not None and not prev.future.done():
            prev.handed_off = True
            # Emulate native ACP `FinishSteer` resolving the prior parked prompt in ~5-20ms
            loop.call_later(0.005, lambda f=prev.future: f.set_result({"stopReason": "end_turn"}) if not f.done() else None)
        self._active_handles[session_id] = handle
        self.prompt_calls.append({"session_id": session_id, "prompt": prompt, "handle": handle})
        return handle

    async def emit_event(self, session_id: str, event: AgyStreamEvent) -> None:
        handle = self._active_handles.get(session_id)
        if handle is None:
            return
        if event.event_type == "text_delta" and event.text:
            handle.chunks.append(event.text)
        if handle.on_event is not None:
            res = handle.on_event(event)
            if inspect.isawaitable(res):
                await res

    async def emit_text(self, session_id: str, text: str) -> None:
        await self.emit_event(
            session_id,
            AgyStreamEvent(
                event_type="text_delta",
                conversation_id=session_id,
                text=text,
                step_type="agent_response",
                state="ACTIVE",
            ),
        )

    async def emit_usage(self, session_id: str) -> None:
        await self.emit_event(
            session_id,
            AgyStreamEvent(
                event_type="status",
                conversation_id=session_id,
                text="",
                step_type="usage_update",
                state="DONE",
                raw={"sessionUpdate": "usage_update"},
            ),
        )

    def resolve_active(self, session_id: str, *, stop_reason: str = "end_turn") -> None:
        handle = self._active_handles.get(session_id)
        if handle is not None and not handle.future.done():
            handle.future.set_result({"stopReason": stop_reason})

    def crash(self, reason: str = "ACP subprocess exited unexpectedly (code=1)") -> None:
        self._alive = False
        for handle in list(self._active_handles.values()):
            if not handle.future.done():
                handle.future.set_exception(AgyExecutionError(reason))
        self._active_handles.clear()
        self._open_sessions.clear()

    async def cancel_session(self, session_id: str) -> None:
        self.cancel_calls.append(session_id)
        self.resolve_active(session_id, stop_reason="cancelled")

    async def close_session(self, session_id: str) -> None:
        self.close_calls.append(session_id)
        self._open_sessions.discard(session_id)
        self._active_handles.pop(session_id, None)

    async def stop(self) -> None:
        self._alive = False
        self.stop_count += 1
        for handle in list(self._active_handles.values()):
            if not handle.future.done():
                handle.future.set_exception(AgyExecutionError("ACP client stopped"))
        self._active_handles.clear()
        self._open_sessions.clear()


def _seed_swarm_state(
    app_data_dir: Path,
    swarm_id: str,
    *,
    title: str = "ACP Live Swarm",
    coord_state: str = "waiting",
    worker_state: str = "working",
) -> Path:
    sdir = app_data_dir / "brain" / swarm_id / ".system_generated" / "swarm"
    sdir.mkdir(parents=True, exist_ok=True)
    (sdir / "swarm.json").write_text(
        json.dumps({"version": 1, "backend": "local", "swarm_id": swarm_id}),
        encoding="utf-8",
    )
    members = {
        "coordinator": {
            "conversation_id": swarm_id,
            "role": "coordinator",
            "phase": "RUNNING",
            "wake_mode": "working" if coord_state == "working" else "mentions",
            "killed": False,
            "applied_model": "gemini-4-neon-xhigh",
        },
        "worker-a": {
            "conversation_id": "11111111-1111-1111-1111-111111111111",
            "role": "worker",
            "phase": "KILLED" if worker_state == "killed" else "RUNNING",
            "wake_mode": "working" if worker_state == "working" else "mentions",
            "killed": worker_state == "killed",
            "applied_model": "gemini-4-neon-high",
        },
        "verifier": {
            "conversation_id": "22222222-2222-2222-2222-222222222222",
            "role": "worker",
            "phase": "KILLED" if worker_state == "killed" else "RUNNING",
            "wake_mode": "mentions",
            "killed": worker_state == "killed",
            "applied_model": "gemini-4-carbon-high",
        },
    }
    (sdir / "members.json").write_text(
        json.dumps({"title": title, "members": members}, ensure_ascii=False),
        encoding="utf-8",
    )
    posts = [
        {"seq": 1, "agent": "coordinator", "text": "@worker-a Build module A", "kind": "brief"},
        {"seq": 2, "agent": "worker-a", "text": "@coordinator Working on module A..."},
    ]
    with (sdir / "board.jsonl").open("w", encoding="utf-8") as fh:
        for p in posts:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    return sdir


def _make_settings(
    test_settings: Settings,
    app_data_dir: Path,
    *,
    agy_overrides: dict[str, Any] | None = None,
    feishu_overrides: dict[str, Any] | None = None,
) -> Settings:
    feishu = {
        "require_group_mention": False,
        "completion_notify_mode": "ping",
        "recall_progress_card": False,
        "notify_min_seconds": 0.0,
        "notify_mention_in_group": True,
        "swarm_auto_graph": True,
        **(feishu_overrides or {}),
    }
    agy = {
        "swarm_use_acp": True,
        "swarm_timeout_seconds": 3600,
        **(agy_overrides or {}),
    }
    return test_settings.model_copy(
        update={
            "feishu": test_settings.feishu.model_copy(update=feishu),
            "agy": test_settings.agy.model_copy(update=agy),
            "conversations": test_settings.conversations.model_copy(
                update={"app_data_dirs": [str(app_data_dir)]}
            ),
        }
    )


def _make_msg(
    text: str,
    *,
    event_id: str,
    message_id: str,
    chat_id: str = "oc_acp_1",
    chat_type: str = "group",
    sender_open_id: str = "ou_owner_1",
    root_id: str | None = "om_acp_root",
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


# ======================================================================
# 1. Config Validation & Non-Blocking Semaphore / Session Resume
# ======================================================================
def test_agy_config_swarm_acp_defaults_and_bounds() -> None:
    cfg = AgyConfig()
    assert cfg.swarm_use_acp is True
    assert cfg.timeout_seconds == 0
    assert cfg.swarm_timeout_seconds == 0

    with pytest.raises(ValidationError):
        AgyConfig(swarm_timeout_seconds=-1)
    with pytest.raises(ValidationError):
        AgyConfig(swarm_timeout_seconds=99999)
    with pytest.raises(ValidationError):
        AgyConfig(timeout_seconds=-1)


async def test_acp_swarm_launch_resumes_session_and_does_not_starve_other_chats(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
    tmp_path: Path,
) -> None:
    app_dir = tmp_path / "antigravity-cli"
    cid = "aaaa0001-1111-2222-3333-444455556666"
    _seed_swarm_state(app_dir, cid)

    settings = _make_settings(test_settings, app_dir).model_copy(
        update={"app": test_settings.app.model_copy(update={"max_concurrency": 1})}
    )
    created_clients: dict[str, _FakeAcpClient] = {}

    def _factory(s: Settings, binary: str) -> Any:
        client = _FakeAcpClient(s, binary, default_session_id=cid)
        created_clients[binary] = client
        return client

    pool = AgyAcpPool(settings, client_factory=_factory)
    runner = _TrackingRunner(response="other chat fast reply")
    orch = BridgeOrchestrator(
        settings,
        fake_feishu_client,
        _DummyDocsService(),  # type: ignore[arg-type]
        runner,  # type: ignore[arg-type]
        state_store,
        acp_pool=pool,
    )
    session_key = "oc_acp_1::thread::om_acp_root"
    state_store.upsert_session(
        ChatSession(
            chat_id=session_key,
            workspace_name="demo",
            doc_alias="diary",
            agy_conversation_id=cid,
            model_override="gemini-4-neon-high",
            updated_at=iso_utc(),
        )
    )
    await orch.start()
    try:
        # Launching `/swarm` returns immediately (releases FIFO worker & holds 0 semaphore slots!)
        await asyncio.wait_for(
            orch.handle_message(_make_msg("/swarm 并行构建模块", event_id="ev_s1", message_id="om_s1")),
            timeout=1.0,
        )
        assert session_key in orch._active_swarm_sessions
        client = created_clients["agy"]
        assert len(client.open_calls) == 1
        assert client.open_calls[0]["conversation_id"] == cid
        assert client.open_calls[0]["mode"] == settings.agy.mode
        assert client.open_calls[0]["model"] == "gemini-4-neon-high"

        # With max_concurrency=1, another chat's normal turn STILL runs immediately (not starved!)
        await asyncio.wait_for(
            orch.handle_message(
                _make_msg(
                    "另一个群的普通消息",
                    event_id="ev_other",
                    message_id="om_other",
                    chat_id="oc_other",
                    chat_type="p2p",
                    root_id=None,
                )
            ),
            timeout=1.0,
        )
        assert len(runner.calls) == 1

        # Complete the swarm cleanly
        client.resolve_active(cid)
        await asyncio.sleep(0.1)
        assert session_key not in orch._active_swarm_sessions
    finally:
        await orch.stop()


# ======================================================================
# 2. Full Non-Interruptible Mid-Swarm Follow-Up -> Reply Split -> Final Summary + Auto Graph PNG
# ======================================================================
async def test_acp_swarm_mid_run_followup_handoff_reply_split_and_final_graph(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
    tmp_path: Path,
) -> None:
    app_dir = tmp_path / "antigravity-cli"
    cid = "bbbb0002-1111-2222-3333-444455556666"
    _seed_swarm_state(app_dir, cid, coord_state="waiting", worker_state="working")

    settings = _make_settings(test_settings, app_dir)
    created_clients: dict[str, _FakeAcpClient] = {}

    def _factory(s: Settings, binary: str) -> Any:
        c = _FakeAcpClient(s, binary, default_session_id=cid)
        created_clients[binary] = c
        return c

    pool = AgyAcpPool(settings, client_factory=_factory)
    runner = _TrackingRunner()
    orch = BridgeOrchestrator(
        settings,
        fake_feishu_client,
        _DummyDocsService(),  # type: ignore[arg-type]
        runner,  # type: ignore[arg-type]
        state_store,
        acp_pool=pool,
    )
    await orch.start()
    try:
        # 1. Start `/swarm`
        await orch.handle_message(
            _make_msg("/swarm 并行开发与验证", event_id="ev_f1", message_id="om_f1")
        )
        client = created_clients["agy"]
        assert len(client.prompt_calls) == 1
        assert client.prompt_calls[0]["prompt"] == "/swarm 并行开发与验证"
        card1_id = fake_feishu_client.sent_messages[0]["message_id"]

        # Coordinator emits brief initial status while spawning workers
        await client.emit_text(cid, "已派出 @worker-a 和 @verifier 并行执行。")
        await client.emit_usage(cid)
        await asyncio.sleep(0.05)

        # 2. User sends normal follow-up M2 mid-Swarm -> bypasses FIFO queue & queued receipt card!
        await orch.handle_message(
            _make_msg("现在进展怎么样？", event_id="ev_f2", message_id="om_f2")
        )
        await asyncio.sleep(0.05)

        # ZERO queued receipt cards, ZERO session/cancel, ZERO normal runner calls!
        assert not any(
            m.get("card", {}).get("header", {}).get("title", {}).get("content", "").startswith("📥")
            for m in fake_feishu_client.sent_messages
        )
        assert client.cancel_calls == []
        assert runner.calls == []
        assert len(client.prompt_calls) == 2
        assert "现在进展怎么样？" in client.prompt_calls[1]["prompt"]

        # Card 1 was cleanly finalized IN-PLACE with neutral grey handoff header (NO green ✅, NO red!)
        card1_updates = [u for u in fake_feishu_client.updated_cards if u["message_id"] == card1_id]
        assert any("后续对话已转入下方最新回复" in _card_md(u["card"]) for u in card1_updates)
        handoff_card = next(
            u["card"] for u in reversed(card1_updates) if "后续对话已转入下方最新回复" in _card_md(u["card"])
        )
        assert handoff_card["header"]["template"] == "grey"
        assert not handoff_card["header"]["title"]["content"].startswith("✅")
        assert not any(u["card"]["header"]["template"] == "red" for u in card1_updates)

        # 3. Coordinator answers M2 and parks again while worker-a is STILL running!
        card2_id = next(
            m["message_id"]
            for m in reversed(fake_feishu_client.sent_messages)
            if m["kind"] == "interactive"
        )
        await client.emit_text(cid, "目前 @worker-a 正在构建模块 A，预计 1 分钟完成。")
        await client.emit_usage(cid)
        await asyncio.sleep(0.05)

        # Card 2 finalized immediately as BLUE in-progress interim reply (NOT green ✅!) + @mention ping!
        card2_updates = [u for u in fake_feishu_client.updated_cards if u["message_id"] == card2_id]
        assert any("预计 1 分钟完成" in _card_md(u["card"]) for u in card2_updates)
        interim_card = card2_updates[-1]["card"]
        assert interim_card["header"]["template"] == "blue"
        assert "协同进行中" in interim_card["header"]["title"]["content"]
        assert not interim_card["header"]["title"]["content"].startswith("✅")
        assert "仍在后台协同运行中" in _card_md(interim_card)

        pings_after_m2 = [m for m in fake_feishu_client.sent_messages if m["kind"] == "text"]
        assert len(pings_after_m2) == 1
        assert pings_after_m2[0]["text"].startswith('<at user_id="ou_owner_1">你</at> ')
        assert not pings_after_m2[0]["text"].startswith('<at user_id="ou_owner_1">你</at> ✅')
        assert "预计 1 分钟完成" in pings_after_m2[0]["text"]

        # A fresh live `🐝 Swarm 分布式协同中...` tracker card is automatically opened underneath!
        live_tracker_msgs = [
            m
            for m in fake_feishu_client.sent_messages
            if m["kind"] == "interactive"
            and m["message_id"] not in (card1_id, card2_id)
            and m["card"]["header"]["template"] == "wathet"
        ]
        assert len(live_tracker_msgs) == 1
        assert "Swarm 分布式协同中" in live_tracker_msgs[0]["card"]["header"]["title"]["content"]
        assert "预计 1 分钟完成" not in _card_md(live_tracker_msgs[0]["card"])

        # Swarm is STILL active waiting for workers!
        session_key = "oc_acp_1::thread::om_acp_root"
        assert session_key in orch._active_swarm_sessions

        # 4. Workers finish and wake coordinator up for the final Swarm summary!
        watcher = orch._active_swarm_sessions[session_key].current_watcher_task
        assert watcher is not None
        _seed_swarm_state(app_dir, cid, coord_state="waiting", worker_state="killed")
        await client.emit_text(cid, "全部成员已完成验收，单测 100% 通过！")
        client.resolve_active(cid, stop_reason="end_turn")
        await asyncio.wait_for(watcher, timeout=5.0)

        # Final card updated in-place on the resumed live tracker is GREEN `✅ Swarm 协作回复`!
        final_live_updates = [
            u
            for u in fake_feishu_client.updated_cards
            if u["message_id"] == live_tracker_msgs[0]["message_id"]
        ]
        assert final_live_updates
        assert final_live_updates[-1]["card"]["header"]["template"] == "green"
        assert final_live_updates[-1]["card"]["header"]["title"]["content"] == "✅ Swarm 协作回复"

        # Session cleaned up + idle ACP client released & stopped!
        assert session_key not in orch._active_swarm_sessions
        assert client.close_calls == [cid]
        assert client.stop_count == 1

        # Final summary card does NOT duplicate M2's text, triggers 2nd @mention ping + auto graph PNG!
        pings_final = [m for m in fake_feishu_client.sent_messages if m["kind"] == "text"]
        assert len(pings_final) == 2
        assert pings_final[1]["text"].startswith('<at user_id="ou_owner_1">你</at> ✅')
        assert "全部成员已完成验收" in pings_final[1]["text"]
        assert "预计 1 分钟完成" not in pings_final[1]["text"]

        imgs = [m for m in fake_feishu_client.sent_messages if m["kind"] == "image"]
        assert len(imgs) == 1
        assert imgs[0]["reply_in_thread"] is True
        assert fake_feishu_client.uploaded_media[-1]["bytes"][:8] == b"\x89PNG\r\n\x1a\n"
    finally:
        await orch.stop()


async def test_acp_swarm_new_card_mode_multiple_mid_followups_never_show_false_green(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
    tmp_path: Path,
) -> None:
    """Reproduces production `new_card` mode with multiple mid-Swarm follow-ups."""
    app_dir = tmp_path / "antigravity-cli"
    cid = "bbbb0099-1111-2222-3333-444455556666"
    _seed_swarm_state(app_dir, cid, coord_state="waiting", worker_state="working")

    settings = _make_settings(
        test_settings,
        app_dir,
        feishu_overrides={
            "completion_notify_mode": "new_card",
            "recall_progress_card": False,
            "swarm_auto_graph": False,
        },
    )
    created_clients: dict[str, _FakeAcpClient] = {}
    pool = AgyAcpPool(
        settings,
        client_factory=lambda s, b: created_clients.setdefault(
            b, _FakeAcpClient(s, b, default_session_id=cid)
        ),
    )
    orch = BridgeOrchestrator(
        settings,
        fake_feishu_client,
        _DummyDocsService(),  # type: ignore[arg-type]
        _TrackingRunner(),  # type: ignore[arg-type]
        state_store,
        acp_pool=pool,
    )
    await orch.start()
    try:
        # 1. Start `/swarm`
        await orch.handle_message(
            _make_msg("/swarm 重构界面", event_id="ev_nc1", message_id="om_nc1")
        )
        client = created_clients["agy"]

        # 2. Follow-up 1 mid-Swarm -> coordinator replies & parks while worker still working
        await orch.handle_message(
            _make_msg("开始更新到服务器上吧", event_id="ev_nc2", message_id="om_nc2")
        )
        await client.emit_text(cid, "已把两路新增任务一并派进 Swarm 并行推进，当前三条线同时运行。")
        await client.emit_usage(cid)
        await asyncio.sleep(0.05)

        # ZERO green cards yet! Both sent & updated cards must NOT have template=="green" or "✅ Swarm"
        all_cards_so_far = [
            m["card"] for m in fake_feishu_client.sent_messages if m["kind"] == "interactive"
        ] + [u["card"] for u in fake_feishu_client.updated_cards]
        assert not any(c["header"]["template"] == "green" for c in all_cards_so_far)
        assert not any(
            c["header"]["title"]["content"].startswith("✅") for c in all_cards_so_far
        )

        # Last sent card is the resumed live `wathet` tracker card
        last_sent = fake_feishu_client.sent_messages[-1]
        assert last_sent["kind"] == "interactive"
        assert last_sent["card"]["header"]["template"] == "wathet"
        assert "Swarm 分布式协同中" in last_sent["card"]["header"]["title"]["content"]
        live_tracker_1_id = last_sent["message_id"]

        # 3. Follow-up 2 ("目前已经完成了吗") hands off the empty live tracker cleanly to grey collapse
        await orch.handle_message(
            _make_msg("目前已经完成了吗", event_id="ev_nc3", message_id="om_nc3")
        )
        await asyncio.sleep(0.05)
        tracker_1_updates = [
            u for u in fake_feishu_client.updated_cards if u["message_id"] == live_tracker_1_id
        ]
        assert tracker_1_updates
        assert tracker_1_updates[-1]["card"]["header"]["template"] == "grey"
        assert "执行进度已收起" in tracker_1_updates[-1]["card"]["header"]["title"]["content"]

        await client.emit_text(cid, "主体功能已上线，verifier 正在做最后截图验收。")
        await client.emit_usage(cid)
        await asyncio.sleep(0.05)

        # Still ZERO green cards while workers are active!
        all_cards_before_finish = [
            m["card"] for m in fake_feishu_client.sent_messages if m["kind"] == "interactive"
        ] + [u["card"] for u in fake_feishu_client.updated_cards]
        assert not any(c["header"]["template"] == "green" for c in all_cards_before_finish)

        # 4. Workers finally finish -> NOW we get exactly ONE green `✅ Swarm 协作回复` card!
        session_key = "oc_acp_1::thread::om_acp_root"
        watcher = orch._active_swarm_sessions[session_key].current_watcher_task
        assert watcher is not None
        _seed_swarm_state(app_dir, cid, coord_state="waiting", worker_state="killed")
        await client.emit_text(cid, "全部验收完成，截图已就绪。")
        client.resolve_active(cid, stop_reason="end_turn")
        await asyncio.wait_for(watcher, timeout=5.0)

        green_sent = [
            m
            for m in fake_feishu_client.sent_messages
            if m["kind"] == "interactive" and m["card"]["header"]["template"] == "green"
        ]
        assert len(green_sent) == 1
        assert green_sent[0]["card"]["header"]["title"]["content"] == "✅ Swarm 协作回复"
        assert "全部验收完成" in _card_md(green_sent[0]["card"])
    finally:
        await orch.stop()


# ======================================================================
# 3. Back-to-Back Follow-Ups M2 + M3 (Plus `/now <text>`) Serialized Cleanly
# ======================================================================
async def test_acp_swarm_back_to_back_followups_and_slash_now_without_killing_workers(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
    tmp_path: Path,
) -> None:
    app_dir = tmp_path / "antigravity-cli"
    cid = "cccc0003-1111-2222-3333-444455556666"
    _seed_swarm_state(app_dir, cid, coord_state="waiting", worker_state="working")

    settings = _make_settings(test_settings, app_dir, feishu_overrides={"swarm_auto_graph": False})
    created_clients: dict[str, _FakeAcpClient] = {}
    pool = AgyAcpPool(
        settings,
        client_factory=lambda s, b: created_clients.setdefault(b, _FakeAcpClient(s, b, default_session_id=cid)),
    )
    orch = BridgeOrchestrator(
        settings,
        fake_feishu_client,
        _DummyDocsService(),  # type: ignore[arg-type]
        _TrackingRunner(),  # type: ignore[arg-type]
        state_store,
        acp_pool=pool,
    )
    await orch.start()
    try:
        await orch.handle_message(_make_msg("/swarm 多任务", event_id="ev_bb1", message_id="om_bb1"))
        client = created_clients["agy"]

        # Send M2 and M3 back-to-back concurrently + `/now` follow-up
        await asyncio.gather(
            orch.handle_message(_make_msg("顺便关注性能", event_id="ev_bb2", message_id="om_bb2")),
            orch.handle_message(_make_msg("/now 再加一条安全检查", event_id="ev_bb3", message_id="om_bb3")),
        )
        await asyncio.sleep(0.05)

        # All 3 prompts delivered cleanly, ZERO session/cancel!
        assert len(client.prompt_calls) == 3
        assert client.cancel_calls == []
        assert client.prompt_calls[0]["handle"].handed_off is True
        assert client.prompt_calls[1]["handle"].handed_off is True
        assert client.prompt_calls[2]["handle"].handed_off is False

        # Final completion on the latest handle delivers final summary cleanly
        await client.emit_text(cid, "性能与安全检查全部完成。")
        client.resolve_active(cid)
        await asyncio.sleep(0.1)

        assert not orch._active_swarm_sessions
        pings = [m for m in fake_feishu_client.sent_messages if m["kind"] == "text"]
        assert len(pings) == 1
        assert "性能与安全检查全部完成" in pings[0]["text"]
    finally:
        await orch.stop()


# ======================================================================
# 4. `/cancel` + `/status` Running Indicator
# ======================================================================
async def test_acp_swarm_status_and_cancel_calls_cancel_and_close_session(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
    tmp_path: Path,
) -> None:
    app_dir = tmp_path / "antigravity-cli"
    cid = "dddd0004-1111-2222-3333-444455556666"
    _seed_swarm_state(app_dir, cid)

    settings = _make_settings(test_settings, app_dir)
    created_clients: dict[str, _FakeAcpClient] = {}
    pool = AgyAcpPool(
        settings,
        client_factory=lambda s, b: created_clients.setdefault(b, _FakeAcpClient(s, b, default_session_id=cid)),
    )
    orch = BridgeOrchestrator(
        settings,
        fake_feishu_client,
        _DummyDocsService(),  # type: ignore[arg-type]
        _TrackingRunner(),  # type: ignore[arg-type]
        state_store,
        acp_pool=pool,
    )
    await orch.start()
    try:
        await orch.handle_message(_make_msg("/swarm 长时间任务", event_id="ev_c1", message_id="om_c1"))
        client = created_clients["agy"]
        session_key = "oc_acp_1::thread::om_acp_root"
        assert session_key in orch._active_swarm_sessions

        # `/status` OOB recognizes the live ACP Swarm as running
        await orch.handle_message(_make_msg("/status", event_id="ev_c2", message_id="om_c2"))
        status_card = fake_feishu_client.sent_messages[-1]["card"]
        assert "执行中" in _card_md(status_card)

        # `/menu` also sees running state
        menu_resp = await asyncio.to_thread(
            orch.handle_card_action_sync,
            CardActionEvent(
                operator_open_id="ou_owner_1",
                open_message_id="om_m1",
                chat_id="oc_acp_1",
                action_value={
                    "action": "menu_exec",
                    "menu_cmd": "status",
                    "session_key": session_key,
                    "feishu_chat_id": "oc_acp_1",
                    "reply_to_message_id": "om_acp_root",
                    "reply_in_thread": True,
                    "requester_open_id": "ou_owner_1",
                },
            ),
        )
        assert "执行中" in _card_md(menu_resp["card"]["data"])

        # `/cancel` sends session/cancel + closes session + delivers silent cancel card
        await orch.handle_message(_make_msg("/cancel", event_id="ev_c3", message_id="om_c3"))
        await asyncio.sleep(0.1)

        assert client.cancel_calls == [cid]
        assert client.close_calls == [cid]
        assert client.stop_count == 1
        assert session_key not in orch._active_swarm_sessions
        assert any(
            "任务已取消" in u["card"]["header"]["title"]["content"]
            for u in fake_feishu_client.updated_cards
        )
        # No completion ping sent for user-initiated cancel
        assert [m for m in fake_feishu_client.sent_messages if m["kind"] == "text"] == []
    finally:
        await orch.stop()


# ======================================================================
# 5. Multi-Account Pool Isolation & Mid-Swarm Account Hot-Switch Pinning
# ======================================================================
async def test_acp_swarm_multi_account_isolation_and_hot_switch_pinning(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
    tmp_path: Path,
) -> None:
    app_dir = tmp_path / "antigravity-cli"
    cid1 = "eeee0005-1111-2222-3333-444455556666"
    cid2 = "ffff0005-1111-2222-3333-444455556666"
    _seed_swarm_state(app_dir, cid1)
    _seed_swarm_state(app_dir, cid2)

    settings = _make_settings(
        test_settings,
        app_dir,
        agy_overrides={"accounts": {"agy": "agy", "agy2": "agy2"}},
        feishu_overrides={"swarm_auto_graph": False},
    )
    created_clients: dict[str, _FakeAcpClient] = {}

    def _factory(s: Settings, binary: str) -> Any:
        c = _FakeAcpClient(s, binary, default_session_id=(cid1 if binary == "agy" else cid2))
        created_clients[binary] = c
        return c

    pool = AgyAcpPool(settings, client_factory=_factory)
    runtime_info = AgyRuntimeInfoService(settings)
    runtime_info.list_accounts = lambda: [  # type: ignore[method-assign]
        AgyAccountInfo(name="agy", binary="agy", is_default=True, available=True),
        AgyAccountInfo(name="agy2", binary="agy2", is_default=False, available=True),
    ]
    orch = BridgeOrchestrator(
        settings,
        fake_feishu_client,
        _DummyDocsService(),  # type: ignore[arg-type]
        _TrackingRunner(),  # type: ignore[arg-type]
        state_store,
        runtime_info=runtime_info,
        acp_pool=pool,
    )
    await orch.start()
    try:
        # Chat 1 launches Swarm on `agy`
        await orch.handle_message(
            _make_msg("/swarm 账号1任务", event_id="ev_ma1", message_id="om_ma1", chat_id="oc_a1", root_id="om_ma1")
        )
        # Hot-switch global default account to `agy2` while Chat 1's Swarm is still running!
        state_store.set_runtime_setting(DEFAULT_ACCOUNT_SETTING_KEY, "agy2")

        # Chat 2 launches Swarm -> uses isolated `agy2` ACP client!
        await orch.handle_message(
            _make_msg("/swarm 账号2任务", event_id="ev_ma2", message_id="om_ma2", chat_id="oc_a2", root_id="om_ma2")
        )
        assert set(created_clients.keys()) == {"agy", "agy2"}

        # Follow-up in Chat 1 stays pinned to `agy` (the ACP client hosting its live Swarm)!
        await orch.handle_message(
            _make_msg("账号1的追问", event_id="ev_ma3", message_id="om_ma3", chat_id="oc_a1", root_id="om_ma1")
        )
        assert len(created_clients["agy"].prompt_calls) == 2
        assert len(created_clients["agy2"].prompt_calls) == 1

        created_clients["agy"].resolve_active(cid1)
        created_clients["agy2"].resolve_active(cid2)
        await asyncio.sleep(0.1)
        assert not orch._active_swarm_sessions
    finally:
        await orch.stop()


# ======================================================================
# 6. Crash / Timeout Recovery & `BridgeOrchestrator.stop()` Cleanup
# ======================================================================
async def test_acp_swarm_crash_timeout_and_stop_cleanup(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
    tmp_path: Path,
) -> None:
    app_dir = tmp_path / "antigravity-cli"
    cid = "11110006-1111-2222-3333-444455556666"
    _seed_swarm_state(app_dir, cid)

    settings = _make_settings(test_settings, app_dir, feishu_overrides={"swarm_auto_graph": False})
    clients_list: list[_FakeAcpClient] = []

    def _factory(s: Settings, binary: str) -> Any:
        c = _FakeAcpClient(s, binary, default_session_id=cid)
        clients_list.append(c)
        return c

    pool = AgyAcpPool(settings, client_factory=_factory)
    orch = BridgeOrchestrator(
        settings,
        fake_feishu_client,
        _DummyDocsService(),  # type: ignore[arg-type]
        _TrackingRunner(),  # type: ignore[arg-type]
        state_store,
        acp_pool=pool,
    )
    await orch.start()
    try:
        # 1. Crash / EOF -> delivers error card + @mention ping + drops dead client + clears session
        await orch.handle_message(_make_msg("/swarm 会崩溃的任务", event_id="ev_cr1", message_id="om_cr1"))
        c1 = clients_list[-1]
        c1.crash("ACP exited code=137")
        await asyncio.sleep(0.1)

        assert not orch._active_swarm_sessions
        assert any(
            "Antigravity 执行失败" in u["card"]["header"]["title"]["content"]
            for u in fake_feishu_client.updated_cards
        )
        pings_after_crash = [m for m in fake_feishu_client.sent_messages if m["kind"] == "text"]
        assert len(pings_after_crash) == 1
        assert "执行失败" in pings_after_crash[0]["text"]

        # 2. Timeout -> respawns fresh client, hits deadline, sends cancel_session + timeout card + @mention!
        await orch.handle_message(_make_msg("/swarm 会超时的任务", event_id="ev_to1", message_id="om_to1"))
        c2 = clients_list[-1]
        assert c2 is not c1
        session_key = "oc_acp_1::thread::om_acp_root"
        # Shorten deadline on the active swarm to trigger timeout quickly in test
        active = orch._active_swarm_sessions[session_key]
        active.deadline_monotonic = 0.0
        # Trigger a follow-up watcher with expired deadline
        await orch.handle_message(_make_msg("检查超时", event_id="ev_to2", message_id="om_to2"))
        await asyncio.sleep(0.15)

        assert session_key not in orch._active_swarm_sessions
        assert cid in c2.cancel_calls
        assert any(
            "执行超时" in u["card"]["header"]["title"]["content"]
            for u in fake_feishu_client.updated_cards
        )

        # 3. `orch.stop()` cleanly stops active ACP client pool
        await orch.handle_message(_make_msg("/swarm 停机清理任务", event_id="ev_st1", message_id="om_st1"))
        c3 = clients_list[-1]
        assert session_key in orch._active_swarm_sessions
    finally:
        await orch.stop()

    assert not orch._active_swarm_sessions
    assert c3.stop_count >= 1


# ======================================================================
# 7. Non-Swarm Turns Remain Completely Untouched on `AgyRunner`
# ======================================================================
async def test_non_swarm_turns_bypass_acp_and_use_standard_runner(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
    tmp_path: Path,
) -> None:
    app_dir = tmp_path / "antigravity-cli"
    settings = _make_settings(test_settings, app_dir)
    created: list[_FakeAcpClient] = []
    pool = AgyAcpPool(
        settings,
        client_factory=lambda s, b: created.append(_FakeAcpClient(s, b, default_session_id="unused")) or created[-1],
    )
    runner = _TrackingRunner(response="普通回合回复")
    orch = BridgeOrchestrator(
        settings,
        fake_feishu_client,
        _DummyDocsService(),  # type: ignore[arg-type]
        runner,  # type: ignore[arg-type]
        state_store,
        acp_pool=pool,
    )
    await orch.start()
    try:
        await orch.handle_message(_make_msg("你好，帮我查个配置", event_id="ev_n1", message_id="om_n1"))
        assert len(runner.calls) == 1
        assert created == []
        assert not orch._active_swarm_sessions
    finally:
        await orch.stop()


# ======================================================================
# 8. RC3 Regression: ACP Swarm Plain-Text Fallback & Unhandled Watcher Logging
# ======================================================================
async def test_acp_swarm_falls_back_to_plain_text_when_card_apis_fail(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
    tmp_path: Path,
) -> None:
    """When final card send+update both fail in ACP Swarm `_watch_handle`, reply still delivers as plain text."""
    from feishu_agent.exceptions import FeishuAPIError

    app_dir = tmp_path / "antigravity-cli"
    cid = "eeee0008-1111-2222-3333-444455556666"
    _seed_swarm_state(app_dir, cid, coord_state="waiting", worker_state="killed")

    settings = _make_settings(
        test_settings,
        app_dir,
        feishu_overrides={
            "completion_notify_mode": "new_card",
            "swarm_auto_graph": False,
        },
    )
    created_clients: dict[str, _FakeAcpClient] = {}
    pool = AgyAcpPool(
        settings,
        client_factory=lambda s, b: created_clients.setdefault(
            b, _FakeAcpClient(s, b, default_session_id=cid)
        ),
    )
    orig_send_card = fake_feishu_client.send_card_message
    send_count = 0

    def _flaky_send(*args: Any, **kwargs: Any) -> str:
        nonlocal send_count
        send_count += 1
        if send_count == 1:
            return orig_send_card(*args, **kwargs)
        raise FeishuAPIError("card send failed", code=230099)

    def _fail_update(*args: Any, **kwargs: Any) -> None:
        raise FeishuAPIError("card patch failed", code=230099)

    fake_feishu_client.send_card_message = _flaky_send
    fake_feishu_client.update_card_message = _fail_update

    orch = BridgeOrchestrator(
        settings,
        fake_feishu_client,
        _DummyDocsService(),  # type: ignore[arg-type]
        _TrackingRunner(),  # type: ignore[arg-type]
        state_store,
        acp_pool=pool,
    )
    await orch.start()
    try:
        await orch.handle_message(
            _make_msg("/swarm 卡片失败降级验证", event_id="ev_fb_sw1", message_id="om_fb_sw1")
        )
        session_key = "oc_acp_1::thread::om_acp_root"
        watcher = orch._active_swarm_sessions[session_key].current_watcher_task
        assert watcher is not None
        client = created_clients["agy"]
        await client.emit_text(cid, "Swarm 全部成员执行完毕，这里是最终交付总结。")
        client.resolve_active(cid, stop_reason="end_turn")
        await asyncio.wait_for(watcher, timeout=5.0)

        text_msgs = [m for m in fake_feishu_client.sent_messages if m["kind"] == "text"]
        assert len(text_msgs) == 1
        assert text_msgs[0]["reply_in_thread"] is True
        assert "Swarm 全部成员执行完毕" in text_msgs[0]["text"]
    finally:
        await orch.stop()


async def test_acp_swarm_watcher_logs_unhandled_delivery_error_instead_of_swallowing(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """When every delivery tier (card + text) fails in ACP Swarm `_watch_handle`, exception is logged cleanly."""
    import logging

    from feishu_agent.exceptions import FeishuAPIError

    app_dir = tmp_path / "antigravity-cli"
    cid = "eeee0009-1111-2222-3333-444455556666"
    _seed_swarm_state(app_dir, cid, coord_state="waiting", worker_state="killed")

    settings = _make_settings(
        test_settings,
        app_dir,
        feishu_overrides={"swarm_auto_graph": False},
    )
    created_clients: dict[str, _FakeAcpClient] = {}
    pool = AgyAcpPool(
        settings,
        client_factory=lambda s, b: created_clients.setdefault(
            b, _FakeAcpClient(s, b, default_session_id=cid)
        ),
    )

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise FeishuAPIError("total outage", code=500)

    fake_feishu_client.send_card_message = _boom
    fake_feishu_client.update_card_message = _boom
    fake_feishu_client.send_text_message = _boom

    orch = BridgeOrchestrator(
        settings,
        fake_feishu_client,
        _DummyDocsService(),  # type: ignore[arg-type]
        _TrackingRunner(),  # type: ignore[arg-type]
        state_store,
        acp_pool=pool,
    )
    await orch.start()
    try:
        with caplog.at_level(logging.ERROR):
            await orch.handle_message(
                _make_msg("/swarm 全链路中断日志", event_id="ev_log_sw1", message_id="om_log_sw1")
            )
            session_key = "oc_acp_1::thread::om_acp_root"
            watcher = orch._active_swarm_sessions[session_key].current_watcher_task
            assert watcher is not None
            client = created_clients["agy"]
            await client.emit_text(cid, "汇总结果")
            client.resolve_active(cid, stop_reason="end_turn")
            await asyncio.gather(watcher, return_exceptions=True)
            await asyncio.sleep(0.02)

        assert any("Unhandled error delivering ACP Swarm completion" in r.message for r in caplog.records)
        assert session_key not in orch._active_swarm_sessions
    finally:
        await orch.stop()


async def test_conversational_start_feishu_swarm_mcp_handoff_and_guards(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
    tmp_path: Path,
) -> None:
    """Natural-language request calls MCP `start_feishu_swarm` -> cleanly hands off to native ACP Swarm card."""
    import re

    from mcp.client.client import Client as MCPClient

    from feishu_agent.mcp_server.server import create_mcp_server

    app_dir = tmp_path / "antigravity-cli"
    cid = "eeee0010-1111-2222-3333-444455556666"
    _seed_swarm_state(app_dir, cid, coord_state="waiting", worker_state="working")

    settings = _make_settings(
        test_settings,
        app_dir,
        feishu_overrides={
            "swarm_auto_graph": False,
            "completion_notify_mode": "new_card",
            "completion_notify_min_seconds": 0,
        },
    )
    created_clients: dict[str, _FakeAcpClient] = {}
    pool = AgyAcpPool(
        settings,
        client_factory=lambda s, b: created_clients.setdefault(
            b, _FakeAcpClient(s, b, default_session_id=cid)
        ),
    )

    mcp_holder: dict[str, Any] = {}
    mcp_results: dict[str, Any] = {}

    class _SwarmHandoffRunner:
        async def run_turn(self, **kwargs: Any) -> AgyTurnResult:
            prompt: str = kwargs["prompt"]
            m = re.search(r"turn_[0-9a-f]+", prompt)
            assert m is not None
            turn_token = m.group(0)
            async with MCPClient(mcp_holder["server"]) as mcp:
                # Starts with "list ..." to prove conversational Swarm is NOT hijacked as `/swarm list`
                res1 = await mcp.call_tool(
                    "start_feishu_swarm",
                    {
                        "task_prompt": "list all regressions across modules A, B, and C",
                        "turn_token": turn_token,
                    },
                )
                mcp_results["first"] = json.loads(res1.content[0].text)
                # Duplicate call within the same turn must be deduplicated cleanly
                res2 = await mcp.call_tool(
                    "start_feishu_swarm",
                    {
                        "task_prompt": "duplicate swarm call",
                        "turn_token": turn_token,
                    },
                )
                mcp_results["second"] = json.loads(res2.content[0].text)
            return AgyTurnResult(
                conversation_id=cid,
                status="SUCCESS",
                response="已切换至原生 Swarm 协作模式，马上弹出实时看板。",
                duration_seconds=0.5,
            )

    orch = BridgeOrchestrator(
        settings,
        fake_feishu_client,
        _DummyDocsService(),  # type: ignore[arg-type]
        _SwarmHandoffRunner(),  # type: ignore[arg-type]
        state_store,
        acp_pool=pool,
    )
    mcp_holder["server"] = create_mcp_server(
        settings,
        docs_service=_DummyDocsService(),  # type: ignore[arg-type]
        store=state_store,
        orchestrator=orch,
    )

    await orch.start()
    try:
        # User speaks in natural language WITHOUT typing `/swarm`
        await orch.handle_message(
            _make_msg(
                "帮我开个 swarm，列出并排查 A/B/C 三个模块的回归问题",
                event_id="ev_conv_sw1",
                message_id="om_conv_sw1",
            )
        )
        assert mcp_results["first"]["status"] == "scheduled_swarm_launch"
        assert mcp_results["first"]["mode"] == "acp_swarm"
        assert mcp_results["second"]["status"] == "already_queued"

        # Wait briefly for FIFO worker to pop the queued _SwarmLaunchRequest and launch ACP Swarm
        session_key = "oc_acp_1::thread::om_acp_root"
        for _ in range(50):
            if session_key in orch._active_swarm_sessions:
                break
            await asyncio.sleep(0.02)
        assert session_key in orch._active_swarm_sessions

        client = created_clients["agy"]
        # ACP opened the exact persisted conversation_id and received `/swarm list all regressions...`
        assert len(client.open_calls) == 1
        assert client.open_calls[0]["conversation_id"] == cid
        assert len(client.prompt_calls) == 1
        assert client.prompt_calls[0]["prompt"] == "/swarm list all regressions across modules A, B, and C"

        # Calling start_feishu_swarm while ALREADY inside an active ACP Swarm returns already_in_active_swarm
        active_swarm = orch._active_swarm_sessions[session_key]
        active_token = next(iter(active_swarm.turn_tokens))
        async with MCPClient(mcp_holder["server"]) as mcp:
            res_active = await mcp.call_tool(
                "start_feishu_swarm",
                {"task_prompt": "nested swarm", "turn_token": active_token},
            )
            assert json.loads(res_active.content[0].text)["status"] == "already_in_active_swarm"

        # Feishu thread received the live Swarm launch card (`🐝 Swarm 正在启动...`) without web-prompt echo
        # and the handoff turn patched in-place cleanly without spawning an extra completion ping card
        card_msgs = [m for m in fake_feishu_client.sent_messages if m["kind"] == "interactive"]
        card_titles = [m["card"]["header"]["title"]["content"] for m in card_msgs]
        assert len(card_msgs) == 2
        assert any("🐝 Swarm 正在启动" in t for t in card_titles)
        assert not any("来自" in t for t in card_titles)
        assert all(m["reply_in_thread"] is True for m in card_msgs)

        # Handoff turn patched in-place cleanly without spawning a duplicate completion ping card
        watcher = active_swarm.current_watcher_task
        assert watcher is not None
        _seed_swarm_state(app_dir, cid, coord_state="waiting", worker_state="killed")
        await client.emit_text(cid, "全部三个模块排查完毕，无回归。")
        client.resolve_active(cid, stop_reason="end_turn")
        await asyncio.wait_for(watcher, timeout=5.0)
        assert session_key not in orch._active_swarm_sessions
    finally:
        await orch.stop()


async def test_loopback_http_swarm_endpoint_launches_acp_swarm(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
    tmp_path: Path,
) -> None:
    """Standalone stdio MCP fallback `POST /api/local/sessions/swarm` authenticates and launches ACP Swarm."""
    import httpx

    from feishu_agent.mcp_server.server import EmbeddedMcpHttpServer, compute_local_bridge_token

    app_dir = tmp_path / "antigravity-cli"
    cid = "eeee0011-1111-2222-3333-444455556666"
    _seed_swarm_state(app_dir, cid, coord_state="waiting", worker_state="killed")

    settings = _make_settings(
        test_settings,
        app_dir,
        feishu_overrides={"swarm_auto_graph": False},
    )
    created_clients: dict[str, _FakeAcpClient] = {}
    pool = AgyAcpPool(
        settings,
        client_factory=lambda s, b: created_clients.setdefault(
            b, _FakeAcpClient(s, b, default_session_id=cid)
        ),
    )
    orch = BridgeOrchestrator(
        settings,
        fake_feishu_client,
        _DummyDocsService(),  # type: ignore[arg-type]
        _TrackingRunner(),  # type: ignore[arg-type]
        state_store,
        acp_pool=pool,
    )
    await orch.start()
    http_server = EmbeddedMcpHttpServer(
        settings,
        docs_service=_DummyDocsService(),  # type: ignore[arg-type]
        store=state_store,
        orchestrator=orch,
        orchestrator_loop=asyncio.get_running_loop(),
        host="127.0.0.1",
        port=0,
    )
    http_server.start()
    try:
        url = f"http://127.0.0.1:{http_server.bound_port}/api/local/sessions/swarm"
        token = compute_local_bridge_token(settings.secrets.app_secret)

        # Reject missing auth token
        async with httpx.AsyncClient(trust_env=False) as client_http:
            unauth = await client_http.post(
                url,
                json={"session_key": "oc_acp_1::thread::om_acp_root", "task_prompt": "audit"},
            )
            assert unauth.status_code == 401

            resp = await client_http.post(
                url,
                headers={"X-Feishu-Agent-Token": token},
                json={
                    "session_key": "oc_acp_1::thread::om_acp_root",
                    "task_prompt": "/swarm 并行验证三项测试",
                    "requester_open_id": "ou_owner_1",
                    "reply_to_message_id": "om_acp_root",
                    "reply_in_thread": True,
                },
            )
        assert resp.status_code == 200
        body = resp.json()
        assert body["ok"] is True
        assert body["status"] == "scheduled_swarm_launch"

        session_key = "oc_acp_1::thread::om_acp_root"
        for _ in range(50):
            if session_key in orch._active_swarm_sessions:
                break
            await asyncio.sleep(0.02)
        assert session_key in orch._active_swarm_sessions
        client = created_clients["agy"]
        # Redundant leading `/swarm ` stripped cleanly without doubling `/swarm /swarm ...`
        assert client.prompt_calls[0]["prompt"] == "/swarm 并行验证三项测试"

        watcher = orch._active_swarm_sessions[session_key].current_watcher_task
        assert watcher is not None
        await client.emit_text(cid, "三项测试全部通过。")
        client.resolve_active(cid, stop_reason="end_turn")
        await asyncio.wait_for(watcher, timeout=5.0)
    finally:
        http_server.stop()
        await orch.stop()

