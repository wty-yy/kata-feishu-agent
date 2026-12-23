"""Unit and integration tests for `/topic` and `/rename` (`/rn`) Feishu topic naming & migration."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from feishu_agent.bridge.commands import SlashCommandHandler
from feishu_agent.bridge.orchestrator import BridgeOrchestrator
from feishu_agent.config import Settings
from feishu_agent.exceptions import AgyExecutionError, FeishuAPIError
from feishu_agent.feishu.cards import build_status_card
from feishu_agent.feishu.docs_service import FeishuDocService
from feishu_agent.models import AgyTurnResult, ChatSession, IncomingMessage
from feishu_agent.storage.store import StateStore, iso_utc
from tests.conftest import FakeFeishuClient


class _FakeAcpPool:
    def __init__(self, *, fail_error: str | None = None) -> None:
        self.fail_error = fail_error
        self.fork_calls: list[dict[str, Any]] = []
        self._counter = 0

    async def fork_conversation(
        self,
        *,
        conversation_id: str,
        cwd: Path | str,
        binary: str | None = None,
    ) -> str:
        self.fork_calls.append(
            {
                "conversation_id": conversation_id,
                "cwd": str(cwd),
                "binary": binary,
            }
        )
        if self.fail_error:
            raise AgyExecutionError(self.fail_error)
        self._counter += 1
        return f"conv-forked-{self._counter:03d}-{conversation_id[:8]}"

    async def stop_all(self) -> None:
        return None


class _FakeAgyRunner:
    def __init__(self, reply_text: str = "已完成检查。") -> None:
        self.reply_text = reply_text
        self.calls: list[dict[str, Any]] = []

    async def run_turn(
        self,
        *,
        prompt: str,
        workspace_path: Path | None = None,
        conversation_id: str | None = None,
        model: str | None = None,
        binary: str | None = None,
        on_event: Any = None,
        cancel_event: asyncio.Event | None = None,
        **kwargs: Any,
    ) -> AgyTurnResult:
        self.calls.append(
            {
                "prompt": prompt,
                "workspace_path": str(workspace_path or ""),
                "conversation_id": conversation_id,
                "model": model,
                "binary": binary,
            }
        )
        return AgyTurnResult(
            status="ok",
            response=self.reply_text,
            conversation_id=conversation_id or "conv-new-topic-001",
            duration_seconds=0.4,
        )


def _make_orchestrator(
    settings: Settings,
    store: StateStore,
    client: FakeFeishuClient,
    runner: _FakeAgyRunner | None = None,
    acp_pool: Any = None,
) -> tuple[BridgeOrchestrator, _FakeAgyRunner]:
    fake_runner = runner or _FakeAgyRunner()
    docs_service = FeishuDocService(client, settings)
    orch = BridgeOrchestrator(
        settings=settings,
        client=client,
        docs_service=docs_service,
        agy_runner=fake_runner,
        store=store,
        acp_pool=acp_pool,
    )
    return orch, fake_runner


def test_parse_topic_and_rename_commands(test_settings: Settings, state_store: StateStore) -> None:
    handler = SlashCommandHandler(test_settings, state_store)
    session = ChatSession(
        chat_id="oc_group_1::thread::om_root_1",
        workspace_name="demo",
        doc_alias="diary",
        updated_at=iso_utc(),
    )

    # Multi-word title with spaces
    resp = asyncio.run(
        handler.execute(
            chat_id=session.chat_id,
            sender_open_id="ou_owner_1",
            text="/topic Unitree 12.1 调试",
            session=session,
        )
    )
    assert resp is not None
    assert resp.topic_create_title == "Unitree 12.1 调试"
    assert resp.topic_create_prompt is None

    # Title + newline initial task
    resp_nl = asyncio.run(
        handler.execute(
            chat_id=session.chat_id,
            sender_open_id="ou_owner_1",
            text="/topic Unitree 12.1 调试\n帮我看看 12.1 的报错日志",
            session=session,
        )
    )
    assert resp_nl is not None
    assert resp_nl.topic_create_title == "Unitree 12.1 调试"
    assert resp_nl.topic_create_prompt == "帮我看看 12.1 的报错日志"

    # Title + `::` inline initial task
    resp_sep = asyncio.run(
        handler.execute(
            chat_id=session.chat_id,
            sender_open_id="ou_owner_1",
            text="/topic Agent Monitor 优化 :: 检查手机选字功能",
            session=session,
        )
    )
    assert resp_sep is not None
    assert resp_sep.topic_create_title == "Agent Monitor 优化"
    assert resp_sep.topic_create_prompt == "检查手机选字功能"

    # `/rename` and `/rn` alias
    resp_rn = asyncio.run(
        handler.execute(
            chat_id=session.chat_id,
            sender_open_id="ou_owner_1",
            text="/rn 新的清晰标题",
            session=session,
        )
    )
    assert resp_rn is not None
    assert resp_rn.topic_rename_title == "新的清晰标题"

    # Empty args show usage cards
    resp_help_topic = asyncio.run(
        handler.execute(
            chat_id=session.chat_id,
            sender_open_id="ou_owner_1",
            text="/topic",
            session=session,
        )
    )
    assert resp_help_topic is not None and resp_help_topic.card is not None
    assert resp_help_topic.topic_create_title is None

    resp_help_rename = asyncio.run(
        handler.execute(
            chat_id=session.chat_id,
            sender_open_id="ou_owner_1",
            text="/rename",
            session=session,
        )
    )
    assert resp_help_rename is not None and resp_help_rename.card is not None
    assert resp_help_rename.topic_rename_title is None


def test_topic_create_from_p2p_and_inplace_rename(
    test_settings: Settings,
    state_store: StateStore,
    fake_feishu_client: FakeFeishuClient,
) -> None:
    test_settings.feishu.require_group_mention = False
    test_settings.feishu.default_topic_chat_id = "oc_topic_group_1"
    orch, _ = _make_orchestrator(test_settings, state_store, fake_feishu_client)

    async def _run() -> None:
        # 1) Create topic cleanly from P2P chat -> lands in default_topic_chat_id
        p2p_msg = IncomingMessage(
            event_id="evt_topic_p2p_1",
            message_id="om_p2p_1",
            chat_id="oc_p2p_owner",
            chat_type="p2p",
            sender_open_id="ou_owner_1",
            msg_type="text",
            text="/topic Unitree 12.1 调试",
        )
        await orch.handle_message(p2p_msg)

        # First sent message is the top-level root card in oc_topic_group_1
        root_sent = fake_feishu_client.sent_messages[0]
        assert root_sent["chat_id"] == "oc_topic_group_1"
        assert root_sent["kind"] == "interactive"
        assert root_sent["reply_to_message_id"] is None
        assert root_sent["reply_in_thread"] is False
        assert root_sent["card"]["config"]["update_multi"] is True
        assert root_sent["card"]["config"]["summary"]["content"] == "Unitree 12.1 调试"
        assert root_sent["card"]["header"]["title"]["content"] == "📌 Unitree 12.1 调试"
        root_msg_id = root_sent["message_id"]

        # Second sent message is an in-thread @mention welcome inside the new topic
        welcome_sent = fake_feishu_client.sent_messages[1]
        assert welcome_sent["chat_id"] == "oc_topic_group_1"
        assert welcome_sent["reply_to_message_id"] == root_msg_id
        assert welcome_sent["reply_in_thread"] is True
        assert '<at user_id="ou_owner_1">你</at>' in welcome_sent["text"]

        # Third sent message is the confirmation card back in P2P
        confirm_sent = fake_feishu_client.sent_messages[2]
        assert confirm_sent["chat_id"] == "oc_p2p_owner"
        assert "Unitree 12.1 调试" in confirm_sent["card"]["header"]["title"]["content"]

        # Session persisted with bot root metadata
        new_session_key = f"oc_topic_group_1::thread::{root_msg_id}"
        saved = state_store.get_session(new_session_key)
        assert saved is not None
        assert saved.topic_title == "Unitree 12.1 调试"
        assert saved.topic_root_message_id == root_msg_id
        assert saved.agy_conversation_id is None

        # Status card displays topic title
        status_card = build_status_card(
            saved,
            settings=test_settings,
            pending_count=0,
            active_running=False,
        )
        assert "Unitree 12.1 调试" in str(status_card)

        # 2) Rename in-place inside that bot-owned topic via `/rn`
        sent_before = len(fake_feishu_client.sent_messages)
        rename_msg = IncomingMessage(
            event_id="evt_rename_inplace_1",
            message_id="om_in_thread_2",
            chat_id="oc_topic_group_1",
            chat_type="group",
            sender_open_id="ou_owner_1",
            msg_type="text",
            text="/rn Unitree 12.1 定位修复",
            root_id=root_msg_id,
            parent_id=root_msg_id,
        )
        await orch.handle_message(rename_msg)

        # Updated root card in-place via PATCH (no new root card sent!)
        assert len(fake_feishu_client.updated_cards) == 1
        patched = fake_feishu_client.updated_cards[0]
        assert patched["message_id"] == root_msg_id
        assert patched["card"]["config"]["summary"]["content"] == "Unitree 12.1 定位修复"
        assert patched["card"]["header"]["title"]["content"] == "📌 Unitree 12.1 定位修复"

        # Only 1 new message (the confirmation card inside the same thread)
        new_msgs = fake_feishu_client.sent_messages[sent_before:]
        assert len(new_msgs) == 1
        assert new_msgs[0]["reply_in_thread"] is True
        assert "原地重命名" in new_msgs[0]["card"]["header"]["title"]["content"]

        updated_session = state_store.get_session(new_session_key)
        assert updated_session is not None
        assert updated_session.topic_title == "Unitree 12.1 定位修复"
        assert updated_session.topic_root_message_id == root_msg_id

    asyncio.run(_run())


def test_topic_create_with_initial_prompt_executes_in_new_thread(
    test_settings: Settings,
    state_store: StateStore,
    fake_feishu_client: FakeFeishuClient,
) -> None:
    test_settings.feishu.require_group_mention = False
    test_settings.feishu.default_topic_chat_id = "oc_topic_group_2"
    orch, runner = _make_orchestrator(test_settings, state_store, fake_feishu_client)

    async def _run() -> None:
        await orch.start()
        try:
            msg = IncomingMessage(
                event_id="evt_topic_prompt_1",
                message_id="om_p2p_2",
                chat_id="oc_p2p_owner",
                chat_type="p2p",
                sender_open_id="ou_owner_1",
                msg_type="text",
                text="/topic 编译排查\n帮我检查一下 build 日志",
            )
            await orch.handle_message(msg)
            # Allow background worker in the new topic to finish its turn
            for _ in range(40):
                if runner.calls and any(
                    m.get("kind") == "interactive"
                    and m.get("reply_in_thread") is True
                    and "已完成检查" in str(m.get("card"))
                    for m in fake_feishu_client.sent_messages
                ):
                    break
                await asyncio.sleep(0.05)

            assert len(runner.calls) == 1
            assert "帮我检查一下 build 日志" in runner.calls[0]["prompt"]
            root_msg_id = fake_feishu_client.sent_messages[0]["message_id"]
            new_session = state_store.get_session(f"oc_topic_group_2::thread::{root_msg_id}")
            assert new_session is not None
            assert new_session.topic_title == "编译排查"
            assert new_session.agy_conversation_id == "conv-new-topic-001"
        finally:
            await orch.stop()

    asyncio.run(_run())


def test_rename_migrates_old_user_topic_preserving_context_and_goals(
    test_settings: Settings,
    state_store: StateStore,
    fake_feishu_client: FakeFeishuClient,
) -> None:
    test_settings.feishu.require_group_mention = False
    orch, _ = _make_orchestrator(test_settings, state_store, fake_feishu_client)

    old_root_id = "om_user_old_root"
    old_session_key = f"oc_topic_group_1::thread::{old_root_id}"
    state_store.upsert_session(
        ChatSession(
            chat_id=old_session_key,
            workspace_name="demo",
            doc_alias="diary",
            agy_conversation_id="conv-precious-memory-999",
            model_override="gemini-4-neon-high",
            account_override="agy2",
            auto_approve_mode="all",
            updated_at=iso_utc(),
        )
    )
    goal = state_store.create_goal_task(
        session_key=old_session_key,
        feishu_chat_id="oc_topic_group_1",
        reply_to_message_id=old_root_id,
        reply_in_thread=True,
        requester_open_id="ou_owner_1",
        goal_prompt="持续监控训练任务",
        interval_seconds=600,
        card_message_id="om_old_goal_card",
    )

    async def _run() -> None:
        rename_msg = IncomingMessage(
            event_id="evt_migrate_old_1",
            message_id="om_old_reply_1",
            chat_id="oc_topic_group_1",
            chat_type="group",
            sender_open_id="ou_owner_1",
            msg_type="text",
            text="/rename 报销与发票整理",
            root_id=old_root_id,
            parent_id=old_root_id,
        )
        await orch.handle_message(rename_msg)

        # 1) New top-level bot root card created in same group
        root_card_msg = fake_feishu_client.sent_messages[0]
        assert root_card_msg["chat_id"] == "oc_topic_group_1"
        assert root_card_msg["reply_to_message_id"] is None
        assert root_card_msg["card"]["config"]["summary"]["content"] == "报销与发票整理"
        assert root_card_msg["card"]["header"]["title"]["content"] == "📌 报销与发票整理"
        new_root_id = root_card_msg["message_id"]

        # 2) New session inherits full AI memory, account, model, workspace, auto_approve
        new_session_key = f"oc_topic_group_1::thread::{new_root_id}"
        migrated = state_store.get_session(new_session_key)
        assert migrated is not None
        assert migrated.agy_conversation_id == "conv-precious-memory-999"
        assert migrated.model_override == "gemini-4-neon-high"
        assert migrated.account_override == "agy2"
        assert migrated.auto_approve_mode == "all"
        assert migrated.topic_title == "报销与发票整理"
        assert migrated.topic_root_message_id == new_root_id

        # 3) Active goal cleanly rebound to new topic
        rebound_goal = state_store.get_goal_task(goal.goal_id)
        assert rebound_goal is not None
        assert rebound_goal.session_key == new_session_key
        assert rebound_goal.reply_to_message_id == new_root_id
        assert rebound_goal.reply_in_thread is True
        assert rebound_goal.card_message_id is None

        # 4) In-thread @mention sent inside the NEW topic & migration card sent inside the OLD topic
        welcome_msg = fake_feishu_client.sent_messages[1]
        assert welcome_msg["reply_to_message_id"] == new_root_id
        assert welcome_msg["reply_in_thread"] is True
        assert '<at user_id="ou_owner_1">你</at>' in welcome_msg["text"]

        old_confirm_msg = fake_feishu_client.sent_messages[2]
        assert old_confirm_msg["reply_to_message_id"] == "om_old_reply_1"
        assert old_confirm_msg["reply_in_thread"] is True
        assert "无缝迁名" in old_confirm_msg["card"]["header"]["title"]["content"]

        # 5) Subsequent `/rename` inside the migrated topic works IN-PLACE!
        rename_again = IncomingMessage(
            event_id="evt_migrate_then_inplace",
            message_id="om_new_reply_2",
            chat_id="oc_topic_group_1",
            chat_type="group",
            sender_open_id="ou_owner_1",
            msg_type="text",
            text="/rename 12月差旅报销",
            root_id=new_root_id,
            parent_id=new_root_id,
        )
        await orch.handle_message(rename_again)
        assert len(fake_feishu_client.updated_cards) == 1
        assert fake_feishu_client.updated_cards[0]["message_id"] == new_root_id
        assert (
            fake_feishu_client.updated_cards[0]["card"]["config"]["summary"]["content"]
            == "12月差旅报销"
        )

    asyncio.run(_run())


def test_rename_falls_back_to_migration_when_patch_fails_after_14_days(
    test_settings: Settings,
    state_store: StateStore,
    fake_feishu_client: FakeFeishuClient,
) -> None:
    test_settings.feishu.require_group_mention = False
    orch, _ = _make_orchestrator(test_settings, state_store, fake_feishu_client)

    expired_root_id = "om_expired_root_card"
    old_session_key = f"oc_topic_group_1::thread::{expired_root_id}"
    state_store.upsert_session(
        ChatSession(
            chat_id=old_session_key,
            workspace_name="demo",
            doc_alias="diary",
            agy_conversation_id="conv-expired-card-42",
            topic_title="旧标题",
            topic_root_message_id=expired_root_id,
            updated_at=iso_utc(),
        )
    )

    def _raise_230031(message_id: str, card: dict[str, Any]) -> None:
        raise FeishuAPIError("Message can only be modified within 14 days", code=230031)

    fake_feishu_client.update_card_message = _raise_230031  # type: ignore[method-assign]

    async def _run() -> None:
        msg = IncomingMessage(
            event_id="evt_expired_rename",
            message_id="om_expired_reply",
            chat_id="oc_topic_group_1",
            chat_type="group",
            sender_open_id="ou_owner_1",
            msg_type="text",
            text="/rename 新标题14天后",
            root_id=expired_root_id,
            parent_id=expired_root_id,
        )
        await orch.handle_message(msg)

        new_root = fake_feishu_client.sent_messages[0]
        assert new_root["reply_to_message_id"] is None
        assert new_root["card"]["config"]["summary"]["content"] == "新标题14天后"
        migrated = state_store.get_session(f"oc_topic_group_1::thread::{new_root['message_id']}")
        assert migrated is not None
        assert migrated.agy_conversation_id == "conv-expired-card-42"
        assert migrated.topic_title == "新标题14天后"

    asyncio.run(_run())


def test_topic_p2p_fallback_and_p2p_rename(
    test_settings: Settings,
    state_store: StateStore,
    fake_feishu_client: FakeFeishuClient,
) -> None:
    test_settings.feishu.require_group_mention = False
    test_settings.feishu.default_topic_chat_id = ""
    orch, _ = _make_orchestrator(test_settings, state_store, fake_feishu_client)

    async def _run() -> None:
        # Without default_topic_chat_id and before any group message -> helpful error card
        msg_no_group = IncomingMessage(
            event_id="evt_no_group",
            message_id="om_p2p_err",
            chat_id="oc_p2p_owner",
            chat_type="p2p",
            sender_open_id="ou_owner_1",
            msg_type="text",
            text="/topic 测试话题",
        )
        await orch.handle_message(msg_no_group)
        assert "未找到目标话题群" in fake_feishu_client.sent_messages[0]["card"]["header"]["title"]["content"]

        # P2P `/rename` stores label cleanly
        msg_p2p_rn = IncomingMessage(
            event_id="evt_p2p_rn",
            message_id="om_p2p_rn",
            chat_id="oc_p2p_owner",
            chat_type="p2p",
            sender_open_id="ou_owner_1",
            msg_type="text",
            text="/rename 私聊备忘",
        )
        await orch.handle_message(msg_p2p_rn)
        p2p_session = state_store.get_session("oc_p2p_owner")
        assert p2p_session is not None
        assert p2p_session.topic_title == "私聊备忘"

        # After seeing any group message, last_group_chat_id is remembered for P2P `/topic`
        orch._remember_chat_type("oc_auto_group_9", "group")
        before = len(fake_feishu_client.sent_messages)
        msg_auto = IncomingMessage(
            event_id="evt_p2p_auto",
            message_id="om_p2p_auto",
            chat_id="oc_p2p_owner",
            chat_type="p2p",
            sender_open_id="ou_owner_1",
            msg_type="text",
            text="/topic 自动识别群话题",
        )
        await orch.handle_message(msg_auto)
        assert fake_feishu_client.sent_messages[before]["chat_id"] == "oc_auto_group_9"

    asyncio.run(_run())


def test_parse_fork_and_topic_mode_flags(test_settings: Settings, state_store: StateStore) -> None:
    handler = SlashCommandHandler(test_settings, state_store)
    session = ChatSession(
        chat_id="oc_group_1::thread::om_root_1",
        workspace_name="demo",
        doc_alias="diary",
        updated_at=iso_utc(),
    )

    # Bare `/fork` -> fork mode, no title (auto-named later)
    resp_fork_bare = asyncio.run(
        handler.execute(
            chat_id=session.chat_id,
            sender_open_id="ou_owner_1",
            text="/fork",
            session=session,
        )
    )
    assert resp_fork_bare is not None
    assert resp_fork_bare.topic_create is True
    assert resp_fork_bare.topic_create_mode == "fork"
    assert resp_fork_bare.topic_create_title is None
    assert resp_fork_bare.topic_create_prompt is None

    # `/fork <title>` + inline task
    resp_fork_titled = asyncio.run(
        handler.execute(
            chat_id=session.chat_id,
            sender_open_id="ou_owner_1",
            text="/fork 方案B验证 :: 试一下方案B",
            session=session,
        )
    )
    assert resp_fork_titled is not None
    assert resp_fork_titled.topic_create is True
    assert resp_fork_titled.topic_create_mode == "fork"
    assert resp_fork_titled.topic_create_title == "方案B验证"
    assert resp_fork_titled.topic_create_prompt == "试一下方案B"

    # `/fork :: <task>` -> auto-title + immediate task
    resp_fork_task_only = asyncio.run(
        handler.execute(
            chat_id=session.chat_id,
            sender_open_id="ou_owner_1",
            text="/fork :: 单独测试这条思路",
            session=session,
        )
    )
    assert resp_fork_task_only is not None
    assert resp_fork_task_only.topic_create is True
    assert resp_fork_task_only.topic_create_mode == "fork"
    assert resp_fork_task_only.topic_create_title is None
    assert resp_fork_task_only.topic_create_prompt == "单独测试这条思路"

    # `/fork --help` shows help card
    resp_fork_help = asyncio.run(
        handler.execute(
            chat_id=session.chat_id,
            sender_open_id="ou_owner_1",
            text="/fork --help",
            session=session,
        )
    )
    assert resp_fork_help is not None and resp_fork_help.card is not None
    assert resp_fork_help.topic_create is False

    # `/topic --new <title>` and `-n <title>` force fresh mode
    resp_new = asyncio.run(
        handler.execute(
            chat_id=session.chat_id,
            sender_open_id="ou_owner_1",
            text="/topic --new 独立新话题\n开始新任务",
            session=session,
        )
    )
    assert resp_new is not None
    assert resp_new.topic_create is True
    assert resp_new.topic_create_mode == "new"
    assert resp_new.topic_create_title == "独立新话题"
    assert resp_new.topic_create_prompt == "开始新任务"

    # `/topic -n` with no title -> error card
    resp_new_empty = asyncio.run(
        handler.execute(
            chat_id=session.chat_id,
            sender_open_id="ou_owner_1",
            text="/topic -n",
            session=session,
        )
    )
    assert resp_new_empty is not None and resp_new_empty.card is not None
    assert resp_new_empty.topic_create is False

    # `/topic --fork` with no title -> fork mode auto-title
    resp_topic_fork = asyncio.run(
        handler.execute(
            chat_id=session.chat_id,
            sender_open_id="ou_owner_1",
            text="/topic --fork",
            session=session,
        )
    )
    assert resp_topic_fork is not None
    assert resp_topic_fork.topic_create is True
    assert resp_topic_fork.topic_create_mode == "fork"
    assert resp_topic_fork.topic_create_title is None


def test_topic_inside_group_thread_auto_forks_without_moving_goals(
    test_settings: Settings,
    state_store: StateStore,
    fake_feishu_client: FakeFeishuClient,
) -> None:
    test_settings.feishu.require_group_mention = False
    fake_pool = _FakeAcpPool()
    orch, _ = _make_orchestrator(
        test_settings, state_store, fake_feishu_client, acp_pool=fake_pool
    )

    parent_root_id = "om_parent_root_1"
    parent_key = f"oc_topic_group_1::thread::{parent_root_id}"
    state_store.upsert_session(
        ChatSession(
            chat_id=parent_key,
            workspace_name="demo",
            doc_alias="diary",
            agy_conversation_id="conv-parent-abc12345",
            model_override="gemini-4-neon-xhigh",
            account_override="agy2",
            auto_approve_mode="all",
            topic_title="调试",
            topic_root_message_id=parent_root_id,
            updated_at=iso_utc(),
        )
    )
    goal = state_store.create_goal_task(
        session_key=parent_key,
        feishu_chat_id="oc_topic_group_1",
        reply_to_message_id=parent_root_id,
        reply_in_thread=True,
        requester_open_id="ou_owner_1",
        goal_prompt="留在原话题的后台目标",
        interval_seconds=600,
    )

    async def _run() -> None:
        # 1) `/topic hbot` inside an existing topic -> auto-forks!
        msg = IncomingMessage(
            event_id="evt_topic_autofork_1",
            message_id="om_parent_reply_1",
            chat_id="oc_topic_group_1",
            chat_type="group",
            sender_open_id="ou_owner_1",
            msg_type="text",
            text="/topic hbot",
            root_id=parent_root_id,
            parent_id=parent_root_id,
        )
        await orch.handle_message(msg)

        # Native ACP fork was called with parent conversation ID
        assert len(fake_pool.fork_calls) == 1
        assert fake_pool.fork_calls[0]["conversation_id"] == "conv-parent-abc12345"

        # Root card clearly marks forked origin with clean sidebar summary
        root_sent = fake_feishu_client.sent_messages[0]
        assert root_sent["chat_id"] == "oc_topic_group_1"
        assert root_sent["reply_to_message_id"] is None
        assert root_sent["card"]["config"]["summary"]["content"] == "hbot"
        assert root_sent["card"]["header"]["title"]["content"] == "🌿 hbot"
        assert root_sent["card"]["header"]["template"] == "turquoise"
        assert "分支来源" in str(root_sent["card"])
        assert "调试" in str(root_sent["card"])
        new_root_id = root_sent["message_id"]

        # New session holds the NEW independent forked conversation ID; parent stays untouched
        new_key = f"oc_topic_group_1::thread::{new_root_id}"
        forked_session = state_store.get_session(new_key)
        assert forked_session is not None
        assert forked_session.agy_conversation_id == "conv-forked-001-conv-par"
        assert forked_session.agy_conversation_id != "conv-parent-abc12345"
        assert forked_session.topic_title == "hbot"
        assert forked_session.topic_root_message_id == new_root_id
        assert forked_session.account_override == "agy2"
        assert forked_session.model_override == "gemini-4-neon-xhigh"

        parent_after = state_store.get_session(parent_key)
        assert parent_after is not None
        assert parent_after.agy_conversation_id == "conv-parent-abc12345"

        # Parent's `/goal` was NOT moved away
        goal_after = state_store.get_goal_task(goal.goal_id)
        assert goal_after is not None
        assert goal_after.session_key == parent_key

        # Confirmation card back in parent thread mentions forked branch
        confirm_sent = fake_feishu_client.sent_messages[2]
        assert "已分支创建话题：hbot" in confirm_sent["card"]["header"]["title"]["content"]

        # 2) `/topic --new 纯新分支` inside the SAME parent topic -> forces pure fresh (no fork!)
        before = len(fake_feishu_client.sent_messages)
        msg_new = IncomingMessage(
            event_id="evt_topic_force_new",
            message_id="om_parent_reply_2",
            chat_id="oc_topic_group_1",
            chat_type="group",
            sender_open_id="ou_owner_1",
            msg_type="text",
            text="/topic --new 纯新任务",
            root_id=parent_root_id,
            parent_id=parent_root_id,
        )
        await orch.handle_message(msg_new)
        assert len(fake_pool.fork_calls) == 1  # unchanged!
        fresh_root = fake_feishu_client.sent_messages[before]
        assert fresh_root["card"]["header"]["title"]["content"] == "📌 纯新任务"
        assert "全新对话" in str(fresh_root["card"])
        fresh_session = state_store.get_session(
            f"oc_topic_group_1::thread::{fresh_root['message_id']}"
        )
        assert fresh_session is not None
        assert fresh_session.agy_conversation_id is None

        # 3) Subsequent `/rename` on the forked topic works IN-PLACE
        msg_rn = IncomingMessage(
            event_id="evt_rename_forked",
            message_id="om_fork_reply_1",
            chat_id="oc_topic_group_1",
            chat_type="group",
            sender_open_id="ou_owner_1",
            msg_type="text",
            text="/rn hbot 实机联调",
            root_id=new_root_id,
            parent_id=new_root_id,
        )
        await orch.handle_message(msg_rn)
        assert len(fake_feishu_client.updated_cards) == 1
        assert fake_feishu_client.updated_cards[0]["message_id"] == new_root_id
        assert (
            fake_feishu_client.updated_cards[0]["card"]["config"]["summary"]["content"]
            == "hbot 实机联调"
        )

    asyncio.run(_run())


def test_bare_fork_auto_titles_and_fork_with_prompt_resumes_forked_id(
    test_settings: Settings,
    state_store: StateStore,
    fake_feishu_client: FakeFeishuClient,
) -> None:
    test_settings.feishu.require_group_mention = False
    fake_pool = _FakeAcpPool()
    orch, runner = _make_orchestrator(
        test_settings, state_store, fake_feishu_client, acp_pool=fake_pool
    )

    parent_root_id = "om_named_root"
    parent_key = f"oc_topic_group_1::thread::{parent_root_id}"
    state_store.upsert_session(
        ChatSession(
            chat_id=parent_key,
            workspace_name="demo",
            doc_alias="diary",
            agy_conversation_id="conv-named-99999999",
            topic_title="算法调优",
            topic_root_message_id=parent_root_id,
            updated_at=iso_utc(),
        )
    )

    unnamed_root_id = "om_unnamed_old_root"
    unnamed_key = f"oc_topic_group_1::thread::{unnamed_root_id}"
    state_store.upsert_session(
        ChatSession(
            chat_id=unnamed_key,
            workspace_name="demo",
            doc_alias="diary",
            agy_conversation_id="abcdef12-3456-7890-abcd-ef1234567890",
            updated_at=iso_utc(),
        )
    )

    async def _run() -> None:
        await orch.start()
        try:
            # 1) Bare `/fork` inside named topic -> auto-title `算法调优 · Fork`
            await orch.handle_message(
                IncomingMessage(
                    event_id="evt_bare_fork_1",
                    message_id="om_bare_1",
                    chat_id="oc_topic_group_1",
                    chat_type="group",
                    sender_open_id="ou_owner_1",
                    msg_type="text",
                    text="/fork",
                    root_id=parent_root_id,
                    parent_id=parent_root_id,
                )
            )
            root_1 = fake_feishu_client.sent_messages[0]
            assert root_1["card"]["config"]["summary"]["content"] == "算法调优 · Fork"
            assert root_1["card"]["header"]["title"]["content"] == "🌿 算法调优 · Fork"
            fork1_root_id = root_1["message_id"]

            # 2) Bare `/fork` inside an already `· Fork`-suffixed topic avoids `· Fork · Fork`
            before = len(fake_feishu_client.sent_messages)
            await orch.handle_message(
                IncomingMessage(
                    event_id="evt_bare_fork_nested",
                    message_id="om_bare_nested",
                    chat_id="oc_topic_group_1",
                    chat_type="group",
                    sender_open_id="ou_owner_1",
                    msg_type="text",
                    text="/fork",
                    root_id=fork1_root_id,
                    parent_id=fork1_root_id,
                )
            )
            root_nested = fake_feishu_client.sent_messages[before]
            assert root_nested["card"]["config"]["summary"]["content"] == "算法调优 · Fork"

            # 3) Bare `/fork` inside unnamed old topic -> `分支对话 (abcdef)`
            before = len(fake_feishu_client.sent_messages)
            await orch.handle_message(
                IncomingMessage(
                    event_id="evt_bare_fork_unnamed",
                    message_id="om_bare_unnamed",
                    chat_id="oc_topic_group_1",
                    chat_type="group",
                    sender_open_id="ou_owner_1",
                    msg_type="text",
                    text="/fork",
                    root_id=unnamed_root_id,
                    parent_id=unnamed_root_id,
                )
            )
            root_unnamed = fake_feishu_client.sent_messages[before]
            assert root_unnamed["card"]["config"]["summary"]["content"] == "分支对话 (abcdef)"

            # 4) `/fork 实验B :: 跑一下消融实验` executes first turn using the FORKED conversation_id!
            await orch.handle_message(
                IncomingMessage(
                    event_id="evt_fork_with_prompt",
                    message_id="om_fork_prompt_1",
                    chat_id="oc_topic_group_1",
                    chat_type="group",
                    sender_open_id="ou_owner_1",
                    msg_type="text",
                    text="/fork 实验B :: 跑一下消融实验",
                    root_id=parent_root_id,
                    parent_id=parent_root_id,
                )
            )
            for _ in range(40):
                if runner.calls:
                    break
                await asyncio.sleep(0.05)

            assert len(runner.calls) == 1
            assert runner.calls[0]["conversation_id"] == "conv-forked-004-conv-nam"
            assert "跑一下消融实验" in runner.calls[0]["prompt"]
        finally:
            await orch.stop()

    asyncio.run(_run())


def test_p2p_topic_stays_fresh_while_p2p_fork_clones_p2p_history(
    test_settings: Settings,
    state_store: StateStore,
    fake_feishu_client: FakeFeishuClient,
) -> None:
    test_settings.feishu.require_group_mention = False
    test_settings.feishu.default_topic_chat_id = "oc_topic_group_1"
    fake_pool = _FakeAcpPool()
    orch, _ = _make_orchestrator(
        test_settings, state_store, fake_feishu_client, acp_pool=fake_pool
    )

    state_store.upsert_session(
        ChatSession(
            chat_id="oc_p2p_owner",
            workspace_name="demo",
            doc_alias="diary",
            agy_conversation_id="conv-p2p-history-777",
            updated_at=iso_utc(),
        )
    )

    async def _run() -> None:
        # 1) P2P `/topic 新项目` -> pure fresh (does NOT drag P2P history!)
        await orch.handle_message(
            IncomingMessage(
                event_id="evt_p2p_fresh_topic",
                message_id="om_p2p_t1",
                chat_id="oc_p2p_owner",
                chat_type="p2p",
                sender_open_id="ou_owner_1",
                msg_type="text",
                text="/topic 新项目",
            )
        )
        assert len(fake_pool.fork_calls) == 0
        root_fresh = fake_feishu_client.sent_messages[0]
        assert root_fresh["card"]["header"]["title"]["content"] == "📌 新项目"
        fresh_sess = state_store.get_session(
            f"oc_topic_group_1::thread::{root_fresh['message_id']}"
        )
        assert fresh_sess is not None and fresh_sess.agy_conversation_id is None

        # 2) P2P `/fork` -> explicitly forks P2P history into default topic group with auto-title
        before = len(fake_feishu_client.sent_messages)
        await orch.handle_message(
            IncomingMessage(
                event_id="evt_p2p_fork_bare",
                message_id="om_p2p_f1",
                chat_id="oc_p2p_owner",
                chat_type="p2p",
                sender_open_id="ou_owner_1",
                msg_type="text",
                text="/fork",
            )
        )
        assert len(fake_pool.fork_calls) == 1
        assert fake_pool.fork_calls[0]["conversation_id"] == "conv-p2p-history-777"
        root_fork = fake_feishu_client.sent_messages[before]
        assert root_fork["chat_id"] == "oc_topic_group_1"
        assert root_fork["card"]["config"]["summary"]["content"] == "私聊对话 · Fork"
        assert root_fork["card"]["header"]["title"]["content"] == "🌿 私聊对话 · Fork"
        fork_sess = state_store.get_session(
            f"oc_topic_group_1::thread::{root_fork['message_id']}"
        )
        assert fork_sess is not None
        assert fork_sess.agy_conversation_id == "conv-forked-001-conv-p2p"

    asyncio.run(_run())


def test_fork_guards_empty_running_and_acp_error(
    test_settings: Settings,
    state_store: StateStore,
    fake_feishu_client: FakeFeishuClient,
) -> None:
    test_settings.feishu.require_group_mention = False
    fake_pool = _FakeAcpPool()
    orch, _ = _make_orchestrator(
        test_settings, state_store, fake_feishu_client, acp_pool=fake_pool
    )

    empty_root = "om_empty_root"
    empty_key = f"oc_topic_group_1::thread::{empty_root}"
    state_store.upsert_session(
        ChatSession(
            chat_id=empty_key,
            workspace_name="demo",
            doc_alias="diary",
            agy_conversation_id=None,
            topic_title="空话题",
            topic_root_message_id=empty_root,
            updated_at=iso_utc(),
        )
    )

    busy_root = "om_busy_root"
    busy_key = f"oc_topic_group_1::thread::{busy_root}"
    state_store.upsert_session(
        ChatSession(
            chat_id=busy_key,
            workspace_name="demo",
            doc_alias="diary",
            agy_conversation_id="conv-busy-11111111",
            topic_title="运行中话题",
            topic_root_message_id=busy_root,
            updated_at=iso_utc(),
        )
    )

    async def _run() -> None:
        # 1) Explicit `/fork` in an empty topic -> info card, no topic created
        await orch.handle_message(
            IncomingMessage(
                event_id="evt_empty_fork",
                message_id="om_empty_1",
                chat_id="oc_topic_group_1",
                chat_type="group",
                sender_open_id="ou_owner_1",
                msg_type="text",
                text="/fork",
                root_id=empty_root,
                parent_id=empty_root,
            )
        )
        assert len(fake_pool.fork_calls) == 0
        assert len(fake_feishu_client.sent_messages) == 1
        assert "暂无可分支" in fake_feishu_client.sent_messages[0]["card"]["header"]["title"]["content"]

        # 2) `/topic 兜底纯新` in an empty topic -> falls back gracefully to fresh topic
        before = len(fake_feishu_client.sent_messages)
        await orch.handle_message(
            IncomingMessage(
                event_id="evt_empty_topic_fallback",
                message_id="om_empty_2",
                chat_id="oc_topic_group_1",
                chat_type="group",
                sender_open_id="ou_owner_1",
                msg_type="text",
                text="/topic 兜底纯新",
                root_id=empty_root,
                parent_id=empty_root,
            )
        )
        assert len(fake_pool.fork_calls) == 0
        assert fake_feishu_client.sent_messages[before]["card"]["header"]["title"]["content"] == "📌 兜底纯新"
        assert "尚无历史对话" in str(fake_feishu_client.sent_messages[before + 2]["card"])

        # 3) Running topic blocks `/fork` and `/topic <title>` (auto-fork), but allows `/topic --new`
        orch._running_chats.add(busy_key)
        try:
            before = len(fake_feishu_client.sent_messages)
            await orch.handle_message(
                IncomingMessage(
                    event_id="evt_busy_fork",
                    message_id="om_busy_1",
                    chat_id="oc_topic_group_1",
                    chat_type="group",
                    sender_open_id="ou_owner_1",
                    msg_type="text",
                    text="/fork",
                    root_id=busy_root,
                    parent_id=busy_root,
                )
            )
            assert len(fake_pool.fork_calls) == 0
            assert "正在执行中" in fake_feishu_client.sent_messages[before]["card"]["header"]["title"]["content"]

            before = len(fake_feishu_client.sent_messages)
            await orch.handle_message(
                IncomingMessage(
                    event_id="evt_busy_new_ok",
                    message_id="om_busy_2",
                    chat_id="oc_topic_group_1",
                    chat_type="group",
                    sender_open_id="ou_owner_1",
                    msg_type="text",
                    text="/topic --new 运行中也能开纯新",
                    root_id=busy_root,
                    parent_id=busy_root,
                )
            )
            assert fake_feishu_client.sent_messages[before]["card"]["header"]["title"]["content"] == "📌 运行中也能开纯新"
        finally:
            orch._running_chats.discard(busy_key)

        # 4) ACP fork error leaves ZERO orphan root card in the group
        failing_pool = _FakeAcpPool(fail_error="ACP session/fork failed: not found")
        orch_fail, _ = _make_orchestrator(
            test_settings, state_store, fake_feishu_client, acp_pool=failing_pool
        )
        before = len(fake_feishu_client.sent_messages)
        await orch_fail.handle_message(
            IncomingMessage(
                event_id="evt_fork_err",
                message_id="om_busy_3",
                chat_id="oc_topic_group_1",
                chat_type="group",
                sender_open_id="ou_owner_1",
                msg_type="text",
                text="/fork 失败分支",
                root_id=busy_root,
                parent_id=busy_root,
            )
        )
        new_msgs = fake_feishu_client.sent_messages[before:]
        assert len(new_msgs) == 1
        assert new_msgs[0]["reply_in_thread"] is True
        assert "创建分支话题失败" in new_msgs[0]["card"]["header"]["title"]["content"]

    asyncio.run(_run())


def test_bare_fork_resolves_title_from_feishu_transcript_full(
    tmp_path: Path,
    test_settings: Settings,
    state_store: StateStore,
    fake_feishu_client: FakeFeishuClient,
) -> None:
    import json

    test_settings.feishu.require_group_mention = False
    app_data = tmp_path / "antigravity-cli"
    cid = "11111111-2222-3333-4444-555555555555"
    logs_dir = app_data / "brain" / cid / ".system_generated" / "logs"
    logs_dir.mkdir(parents=True)
    # Boilerplate metadata title should be ignored in favor of real user request
    cache_dir = app_data / "cache"
    cache_dir.mkdir(parents=True)
    (cache_dir / "conversation_metadata.json").write_text(
        json.dumps(
            {
                "conversations": {
                    cid: {"title": "You are operating as a headless Antigravity (`agy`)…"}
                }
            }
        ),
        encoding="utf-8",
    )
    (logs_dir / "transcript_full.jsonl").write_text(
        json.dumps(
            {
                "type": "USER_INPUT",
                "content": (
                    "You are operating as a headless Antigravity assistant.\n"
                    "<<<BEGIN_USER_REQUEST>>>\n"
                    "[图片]\n"
                    "检查一下 gpu-node-a 的训练曲线\n"
                    "<<<END_USER_REQUEST>>>"
                ),
            }
        )
        + "\n",
        encoding="utf-8",
    )
    test_settings.conversations.app_data_dirs = [str(app_data)]

    fake_pool = _FakeAcpPool()
    orch, _ = _make_orchestrator(
        test_settings, state_store, fake_feishu_client, acp_pool=fake_pool
    )
    old_root = "om_transcript_old_root"
    state_store.upsert_session(
        ChatSession(
            chat_id=f"oc_topic_group_1::thread::{old_root}",
            workspace_name="demo",
            doc_alias="diary",
            agy_conversation_id=cid,
            updated_at=iso_utc(),
        )
    )

    async def _run() -> None:
        await orch.handle_message(
            IncomingMessage(
                event_id="evt_transcript_title_fork",
                message_id="om_t_1",
                chat_id="oc_topic_group_1",
                chat_type="group",
                sender_open_id="ou_owner_1",
                msg_type="text",
                text="/fork",
                root_id=old_root,
                parent_id=old_root,
            )
        )
        root_sent = fake_feishu_client.sent_messages[0]
        assert root_sent["card"]["config"]["summary"]["content"] == "检查一下 gpu-node-a 的训练曲线 · Fork"

    asyncio.run(_run())
