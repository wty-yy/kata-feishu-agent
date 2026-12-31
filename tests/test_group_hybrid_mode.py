"""Comprehensive tests for Hybrid Group Session Mode (`hybrid`: Main Group Conversation + Independent Sub-Topics)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import ValidationError

from feishu_agent.agy.prompt_builder import PromptBuilder
from feishu_agent.bridge.orchestrator import BridgeOrchestrator
from feishu_agent.config import (
    FeishuConfig,
    GroupPolicyConfig,
    Settings,
    WorkspaceEntry,
    WorkspacesConfig,
    build_effective_permissions,
)
from feishu_agent.feishu.cards import (
    build_group_members_card,
    build_group_policy_card,
    build_managed_groups_card,
)
from feishu_agent.mcp_server.server import create_mcp_server
from feishu_agent.models import AgyTurnResult, CardActionEvent, IncomingMessage
from feishu_agent.storage.store import StateStore
from tests.conftest import FakeFeishuClient


def _collect_buttons(node: Any) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    if isinstance(node, list):
        for item in node:
            found.extend(_collect_buttons(item))
    elif isinstance(node, dict):
        if node.get("tag") == "button":
            found.append(node)
        for v in node.values():
            found.extend(_collect_buttons(v))
    return found


def _collect_button_values(card: dict[str, Any]) -> list[dict[str, Any]]:
    vals: list[dict[str, Any]] = []
    for btn in _collect_buttons(card):
        for beh in btn.get("behaviors") or []:
            if isinstance(beh, dict) and isinstance(beh.get("value"), dict):
                vals.append(beh["value"])
    return vals


def _card_md(card: dict[str, Any]) -> str:
    parts: list[str] = []
    for el in (card.get("body") or {}).get("elements") or []:
        if isinstance(el, dict) and el.get("tag") == "markdown":
            parts.append(str(el.get("content") or ""))
    return "\n".join(parts)


class _HybridFakeClient(FakeFeishuClient):
    """FakeFeishuClient supporting bot_info, user display names, group chats, and history backfill."""

    def __init__(
        self,
        *,
        bot_open_id: str = "ou_bot_1",
        bot_name: str = "HelperBot",
        user_names: dict[str, str] | None = None,
        history_by_container: dict[str, list[dict[str, Any]]] | None = None,
        default_history: list[dict[str, Any]] | None = None,
        bot_chats: list[dict[str, Any]] | None = None,
    ) -> None:
        super().__init__()
        self._bot_open_id = bot_open_id
        self._bot_name = bot_name
        self._user_names = dict(user_names or {})
        self._history_by_container = dict(history_by_container or {})
        self._default_history = list(default_history or [])
        self._bot_chats = list(bot_chats or [])
        self.list_chat_messages_calls: list[dict[str, Any]] = []

    def get_bot_info(self) -> dict[str, Any]:
        return {"open_id": self._bot_open_id, "app_name": self._bot_name}

    def get_user_display_name(self, open_id: str) -> str | None:
        return self._user_names.get(open_id)

    def list_bot_chats(self, page_size: int = 50, max_pages: int = 2) -> list[dict[str, Any]]:
        return list(self._bot_chats)

    def list_chat_messages(
        self,
        container_id: str,
        *,
        container_id_type: str = "chat",
        page_size: int = 50,
    ) -> list[dict[str, Any]]:
        self.list_chat_messages_calls.append(
            {
                "container_id": container_id,
                "container_id_type": container_id_type,
                "page_size": page_size,
            }
        )
        if container_id in self._history_by_container:
            return list(self._history_by_container[container_id])
        return list(self._default_history)


class _HybridFakeDocs:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.client = None

    def list_configured_docs(self) -> list[dict[str, str]]:
        return []


class _HybridRecordingRunner:
    """Runner that assigns distinct conversation IDs to new conversations and preserves existing ones."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self._counter = 0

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
        self._counter += 1
        conv_id = conversation_id or f"conv-hybrid-{self._counter:03d}"
        self.calls.append(
            {
                "prompt": prompt,
                "workspace_path": workspace_path,
                "conversation_id_in": conversation_id,
                "conversation_id_out": conv_id,
                "raw_prompt": kwargs.get("raw_prompt"),
            }
        )
        return AgyTurnResult(
            status="ok",
            response=f"REPLY_{self._counter}",
            conversation_id=conv_id,
            duration_seconds=0.2,
        )


class _HybridFakeAcpPool:
    def __init__(self) -> None:
        self.fork_calls: list[dict[str, Any]] = []
        self._counter = 0

    async def fork_conversation(
        self,
        *,
        conversation_id: str,
        cwd: Path | str,
        binary: str | None = None,
    ) -> str:
        self._counter += 1
        self.fork_calls.append(
            {
                "conversation_id": conversation_id,
                "cwd": str(cwd),
                "binary": binary,
            }
        )
        return f"conv-fork-{self._counter:03d}-from-{conversation_id}"

    async def stop_all(self) -> None:
        return None


def _make_group_msg(
    *,
    event_id: str,
    message_id: str,
    chat_id: str = "oc_hybrid_1",
    sender_open_id: str = "ou_owner_1",
    text: str,
    mentions: list[dict[str, Any]] | None = None,
    thread_id: str | None = None,
    root_id: str | None = None,
    parent_id: str | None = None,
    created_at_ms: int = 1700000000000,
) -> IncomingMessage:
    return IncomingMessage(
        event_id=event_id,
        message_id=message_id,
        chat_id=chat_id,
        chat_type="group",
        sender_open_id=sender_open_id,
        sender_type="user",
        msg_type="text",
        text=text,
        mentions=mentions or [],
        thread_id=thread_id,
        root_id=root_id,
        parent_id=parent_id,
        created_at_ms=created_at_ms,
    )


def _bot_mention() -> list[dict[str, Any]]:
    return [{"key": "@_user_1", "name": "HelperBot", "open_id": "ou_bot_1"}]


async def _call_tool_json(server: Any, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    raw = await server.call_tool(name, arguments)
    structured = getattr(raw, "structured_content", None)
    if isinstance(structured, dict):
        return structured
    content = getattr(raw, "content", None)
    if isinstance(content, list) and content:
        return json.loads(content[0].text)
    if isinstance(raw, tuple) and len(raw) == 2 and isinstance(raw[1], dict):
        return raw[1]
    if isinstance(raw, list) and raw:
        return json.loads(raw[0].text)
    if isinstance(raw, dict):
        return raw
    raise AssertionError(f"Unexpected MCP call_tool result: {raw!r}")


# ---------------------------------------------------------------------------
# 1. Config & Store Semantics
# ---------------------------------------------------------------------------


class TestHybridConfigAndStore:
    def test_config_accepts_hybrid_and_preserves_thread_default(
        self, test_settings: Settings
    ) -> None:
        # Backward compatibility: FeishuConfig class default remains "thread"
        assert FeishuConfig().group_session_scope == "thread"
        assert FeishuConfig(group_session_scope="hybrid").group_session_scope == "hybrid"
        assert GroupPolicyConfig(session_scope="hybrid").session_scope == "hybrid"

        with pytest.raises(ValidationError):
            FeishuConfig(group_session_scope="invalid")  # type: ignore[arg-type]
        with pytest.raises(ValidationError):
            GroupPolicyConfig(session_scope="invalid")  # type: ignore[arg-type]

        # Runtime override merging accepts hybrid, Chinese aliases, inherit, chat, thread
        for raw_val, expected in [
            ("hybrid", "hybrid"),
            ("混合", "hybrid"),
            ("主对话+子话题", "hybrid"),
            ("chat", "chat"),
            ("thread", "thread"),
            ("inherit", ""),
            ("", ""),
        ]:
            pol = test_settings.get_group_policy(
                "oc_hybrid_cfg",
                runtime_override={"session_scope": raw_val},
            )
            assert pol is not None
            assert pol.session_scope == expected

    def test_store_list_group_messages_thread_filter_and_get_by_id(
        self, state_store: StateStore
    ) -> None:
        state_store.record_group_message(
            message_id="om_main_1",
            chat_id="oc_h",
            thread_id="",
            sender_open_id="ou_a",
            sender_name="Alice",
            content="Main chat msg 1",
            created_at_ms=1000,
        )
        state_store.record_group_message(
            message_id="om_sub_a1",
            chat_id="oc_h",
            thread_id="omt_a",
            root_id="om_main_1",
            sender_open_id="ou_b",
            sender_name="Bob",
            content="Sub-topic A msg 1",
            created_at_ms=2000,
        )
        state_store.record_group_message(
            message_id="om_main_2",
            chat_id="oc_h",
            thread_id="",
            sender_open_id="ou_c",
            sender_name="Carol",
            content="Main chat msg 2",
            created_at_ms=3000,
        )
        state_store.record_group_message(
            message_id="om_sub_b1",
            chat_id="oc_h",
            thread_id="omt_b",
            root_id="om_main_2",
            sender_open_id="ou_b",
            sender_name="Bob",
            content="Sub-topic B msg 1",
            created_at_ms=4000,
        )

        # thread_id=None -> all messages in chat
        all_msgs = state_store.list_group_messages("oc_h", thread_id=None)
        assert [m.message_id for m in all_msgs] == [
            "om_main_1",
            "om_sub_a1",
            "om_main_2",
            "om_sub_b1",
        ]

        # thread_id="" -> strictly main-chat messages ONLY
        main_msgs = state_store.list_group_messages("oc_h", thread_id="")
        assert [m.message_id for m in main_msgs] == ["om_main_1", "om_main_2"]

        # thread_id="omt_a" -> strictly sub-topic A ONLY
        sub_a_msgs = state_store.list_group_messages("oc_h", thread_id="omt_a")
        assert [m.message_id for m in sub_a_msgs] == ["om_sub_a1"]

        # get_group_message_by_id
        found = state_store.get_group_message_by_id("oc_h", "om_main_1")
        assert found is not None
        assert found.content == "Main chat msg 1"
        assert found.thread_id == ""
        assert state_store.get_group_message_by_id("oc_other", "om_main_1") is None
        assert state_store.get_group_message_by_id("oc_h", "om_missing") is None


# ---------------------------------------------------------------------------
# 2. Main Chat vs Sub-Topic Session Routing & Context Isolation
# ---------------------------------------------------------------------------


class TestHybridMainChatAndSubTopicIsolation:
    @pytest.mark.asyncio
    async def test_main_chat_quote_reply_and_independent_subtopic_with_root_prepend(
        self, test_settings: Settings, state_store: StateStore, tmp_path: Path
    ) -> None:
        ws_dir = tmp_path / "ws_hybrid"
        ws_dir.mkdir()
        settings = test_settings.model_copy(
            update={
                "workspaces": WorkspacesConfig(
                    default="team",
                    items={"team": WorkspaceEntry(path=str(ws_dir))},
                ),
                "feishu": test_settings.feishu.model_copy(
                    update={
                        "allowed_open_ids": ["ou_owner_1"],
                        "require_group_mention": True,
                        "group_session_scope": "hybrid",
                        "groups": {
                            "oc_hybrid_1": GroupPolicyConfig(
                                name="协作主群",
                                allow_all_members=True,
                                default_member_role="member",
                                context_enabled=True,
                                context_backfill_on_miss=False,
                            )
                        },
                    }
                ),
            }
        )
        client = _HybridFakeClient(
            user_names={"ou_owner_1": "Owner", "ou_alice": "Alice", "ou_bob": "Bob"}
        )
        runner = _HybridRecordingRunner()
        orch = BridgeOrchestrator(
            settings,
            client,
            _HybridFakeDocs(settings),
            runner,
            state_store,
            prompt_builder=PromptBuilder(settings),
        )
        await orch.start()
        try:
            # 1. Non-@bot chatter in main chat (thread_id="")
            await orch.handle_message(
                _make_group_msg(
                    event_id="ev_1",
                    message_id="om_m1",
                    sender_open_id="ou_alice",
                    text="MAIN_CHAT_TOPIC_ALPHA",
                    created_at_ms=1700000001000,
                )
            )
            # 2. Non-@bot chatter inside a sub-topic (thread_id="omt_sub_1") BEFORE main @bot
            await orch.handle_message(
                _make_group_msg(
                    event_id="ev_2",
                    message_id="om_sub_pre",
                    sender_open_id="ou_bob",
                    text="SUBTOPIC_SECRET_CHATTER",
                    thread_id="omt_sub_1",
                    root_id="om_m1",
                    parent_id="om_m1",
                    created_at_ms=1700000002000,
                )
            )
            assert len(runner.calls) == 0  # zero-token silent caching

            # 3. @bot in main chat -> shares `oc_hybrid_1`, reply_in_thread=False, no subtopic leak
            await orch.handle_message(
                _make_group_msg(
                    event_id="ev_3",
                    message_id="om_m2",
                    sender_open_id="ou_owner_1",
                    text="@_user_1 总结主群讨论",
                    mentions=_bot_mention(),
                    created_at_ms=1700000003000,
                )
            )
            assert len(runner.calls) == 1
            prompt_main_1 = runner.calls[0]["prompt"]
            assert "MAIN_CHAT_TOPIC_ALPHA" in prompt_main_1
            assert "SUBTOPIC_SECRET_CHATTER" not in prompt_main_1
            conv_main = runner.calls[0]["conversation_id_out"]
            assert state_store.get_session("oc_hybrid_1") is not None
            assert state_store.get_session("oc_hybrid_1").agy_conversation_id == conv_main  # type: ignore[union-attr]
            # Replies in main chat stay in main chat (not forced into thread)
            assert all(m["reply_in_thread"] is False for m in client.sent_messages)

            # 4. Ordinary quote-reply in main chat (`parent_id` & `root_id` set, `thread_id=""`)
            # -> MUST stay in the shared main conversation (`oc_hybrid_1`), NOT create a thread session!
            await orch.handle_message(
                _make_group_msg(
                    event_id="ev_4",
                    message_id="om_m3_quote",
                    sender_open_id="ou_alice",
                    text="@_user_1 引用回复追问细节",
                    mentions=_bot_mention(),
                    parent_id="om_m1",
                    root_id="om_m1",
                    thread_id="",
                    created_at_ms=1700000004000,
                )
            )
            assert len(runner.calls) == 2
            assert runner.calls[1]["conversation_id_in"] == conv_main
            assert "SUBTOPIC_SECRET_CHATTER" not in runner.calls[1]["prompt"]
            assert all(m["reply_in_thread"] is False for m in client.sent_messages)

            # 5. Sub-topic turn 1 via "回复话题" on `om_m1` (`thread_id="omt_sub_1"`, `root_id="om_m1"`)
            # -> Isolated `oc_hybrid_1::thread::om_m1` session, `reply_in_thread=True`,
            #    prepends root message `om_m1` (recorded with thread_id="") + thread msg `om_sub_pre`!
            sent_before_sub = len(client.sent_messages)
            await orch.handle_message(
                _make_group_msg(
                    event_id="ev_5",
                    message_id="om_sub_1",
                    sender_open_id="ou_bob",
                    text="@_user_1 专门在这个子话题里深入分析",
                    mentions=_bot_mention(),
                    thread_id="omt_sub_1",
                    root_id="om_m1",
                    parent_id="om_sub_pre",
                    created_at_ms=1700000005000,
                )
            )
            assert len(runner.calls) == 3
            assert runner.calls[2]["conversation_id_in"] is None  # fresh isolated conversation!
            conv_sub = runner.calls[2]["conversation_id_out"]
            assert conv_sub != conv_main
            sub_prompt_1 = runner.calls[2]["prompt"]
            # Root message from main chat prepended before sub-topic chatter!
            assert "MAIN_CHAT_TOPIC_ALPHA" in sub_prompt_1
            assert "SUBTOPIC_SECRET_CHATTER" in sub_prompt_1
            assert sub_prompt_1.index("MAIN_CHAT_TOPIC_ALPHA") < sub_prompt_1.index(
                "SUBTOPIC_SECRET_CHATTER"
            )
            # Unrelated main-chat message (om_m2 / om_m3_quote) MUST NOT leak into sub-topic
            assert "引用回复追问细节" not in sub_prompt_1
            sub_session = state_store.get_session("oc_hybrid_1::thread::om_m1")
            assert sub_session is not None
            assert sub_session.agy_conversation_id == conv_sub
            # Sub-topic replies stay in thread!
            sub_sent = client.sent_messages[sent_before_sub:]
            assert sub_sent
            assert all(m["reply_in_thread"] is True for m in sub_sent)

            # 6. Sub-topic turn 2: independent cursor (root msg NOT duplicated; only new sub-topic msg injected)
            await orch.handle_message(
                _make_group_msg(
                    event_id="ev_6",
                    message_id="om_sub_2_note",
                    sender_open_id="ou_alice",
                    text="SUBTOPIC_FOLLOWUP_NOTE",
                    thread_id="omt_sub_1",
                    root_id="om_m1",
                    parent_id="om_sub_1",
                    created_at_ms=1700000006000,
                )
            )
            await orch.handle_message(
                _make_group_msg(
                    event_id="ev_7",
                    message_id="om_sub_3",
                    sender_open_id="ou_bob",
                    text="@_user_1 继续这个子话题",
                    mentions=_bot_mention(),
                    thread_id="omt_sub_1",
                    root_id="om_m1",
                    parent_id="om_sub_2_note",
                    created_at_ms=1700000007000,
                )
            )
            assert len(runner.calls) == 4
            assert runner.calls[3]["conversation_id_in"] == conv_sub
            sub_prompt_2 = runner.calls[3]["prompt"]
            assert "SUBTOPIC_FOLLOWUP_NOTE" in sub_prompt_2
            assert "MAIN_CHAT_TOPIC_ALPHA" not in sub_prompt_2
            assert "SUBTOPIC_SECRET_CHATTER" not in sub_prompt_2

            # 7. Main chat turn AFTER sub-topic activity -> still resumes `conv_main`, ZERO sub-topic pollution
            await orch.handle_message(
                _make_group_msg(
                    event_id="ev_8",
                    message_id="om_m4_after",
                    sender_open_id="ou_alice",
                    text="MAIN_CHAT_AFTER_SUB",
                    created_at_ms=1700000008000,
                )
            )
            sent_before_main_after = len(client.sent_messages)
            await orch.handle_message(
                _make_group_msg(
                    event_id="ev_9",
                    message_id="om_m5_ask",
                    sender_open_id="ou_owner_1",
                    text="@_user_1 回到主群继续",
                    mentions=_bot_mention(),
                    created_at_ms=1700000009000,
                )
            )
            assert len(runner.calls) == 5
            assert runner.calls[4]["conversation_id_in"] == conv_main
            prompt_main_after = runner.calls[4]["prompt"]
            assert "MAIN_CHAT_AFTER_SUB" in prompt_main_after
            assert "SUBTOPIC_FOLLOWUP_NOTE" not in prompt_main_after
            assert "SUBTOPIC_SECRET_CHATTER" not in prompt_main_after
            assert "REPLY_3" not in prompt_main_after  # sub-topic bot reply excluded!
            assert all(
                m["reply_in_thread"] is False
                for m in client.sent_messages[sent_before_main_after:]
            )

            # 8. Starting a sub-topic via "回复话题" on an @bot main-chat message (`om_m2`,
            #    which was already dispatched in main chat) STILL prepends `om_m2` on turn 1!
            await orch.handle_message(
                _make_group_msg(
                    event_id="ev_10",
                    message_id="om_sub_on_dispatched",
                    sender_open_id="ou_owner_1",
                    text="@_user_1 基于刚才那条主群提问展开子话题",
                    mentions=_bot_mention(),
                    thread_id="omt_sub_2",
                    root_id="om_m2",
                    parent_id="om_m2",
                    created_at_ms=1700000010000,
                )
            )
            assert len(runner.calls) == 6
            assert runner.calls[5]["conversation_id_in"] is None
            assert "总结主群讨论" in runner.calls[5]["prompt"]
            assert state_store.get_session("oc_hybrid_1::thread::om_m2") is not None
        finally:
            await orch.stop()


# ---------------------------------------------------------------------------
# 3. Cold-Cache Backfill Filtering in Hybrid Mode
# ---------------------------------------------------------------------------


class TestHybridBackfillOnCacheMiss:
    @pytest.mark.asyncio
    async def test_backfill_isolates_main_chat_and_subtopic_messages(
        self, test_settings: Settings, state_store: StateStore, tmp_path: Path
    ) -> None:
        ws_dir = tmp_path / "ws_bf"
        ws_dir.mkdir()
        settings = test_settings.model_copy(
            update={
                "workspaces": WorkspacesConfig(
                    default="team",
                    items={"team": WorkspaceEntry(path=str(ws_dir))},
                ),
                "feishu": test_settings.feishu.model_copy(
                    update={
                        "allowed_open_ids": ["ou_owner_1"],
                        "require_group_mention": True,
                        "group_session_scope": "hybrid",
                        "groups": {
                            "oc_bf_main": GroupPolicyConfig(
                                session_scope="hybrid",
                                context_enabled=True,
                                context_backfill_on_miss=True,
                            ),
                            "oc_bf_sub": GroupPolicyConfig(
                                session_scope="hybrid",
                                context_enabled=True,
                                context_backfill_on_miss=True,
                            ),
                        },
                    }
                ),
            }
        )
        mixed_history = [
            {
                "message_id": "om_hist_main",
                "chat_id": "oc_bf_main",
                "thread_id": "",
                "root_id": "",
                "sender_open_id": "ou_alice",
                "sender_name": "Alice",
                "sender_type": "user",
                "msg_type": "text",
                "text": "BACKFILL_MAIN_ONLY",
                "created_at_ms": 1700000001000,
                "mentions": [],
            },
            {
                "message_id": "om_hist_sub",
                "chat_id": "oc_bf_main",
                "thread_id": "omt_other",
                "root_id": "om_hist_main",
                "sender_open_id": "ou_bob",
                "sender_name": "Bob",
                "sender_type": "user",
                "msg_type": "text",
                "text": "BACKFILL_SUB_SHOULD_NOT_LEAK",
                "created_at_ms": 1700000002000,
                "mentions": [],
            },
        ]
        sub_chat_history = [
            {
                "message_id": "om_bf_unrelated_main",
                "chat_id": "oc_bf_sub",
                "thread_id": "",
                "root_id": "",
                "sender_open_id": "ou_alice",
                "sender_name": "Alice",
                "sender_type": "user",
                "msg_type": "text",
                "text": "UNRELATED_MAIN_ITEM",
                "created_at_ms": 1700000001000,
                "mentions": [],
            },
            {
                "message_id": "om_bf_root",
                "chat_id": "oc_bf_sub",
                "thread_id": "",
                "root_id": "",
                "sender_open_id": "ou_alice",
                "sender_name": "Alice",
                "sender_type": "user",
                "msg_type": "text",
                "text": "BACKFILL_ROOT_PARENT",
                "created_at_ms": 1700000002000,
                "mentions": [],
            },
        ]
        sub_thread_history = [
            {
                "message_id": "om_bf_thread_1",
                "chat_id": "oc_bf_sub",
                "thread_id": "omt_target",
                "root_id": "om_bf_root",
                "sender_open_id": "ou_bob",
                "sender_name": "Bob",
                "sender_type": "user",
                "msg_type": "text",
                "text": "BACKFILL_TARGET_THREAD_MSG",
                "created_at_ms": 1700000003000,
                "mentions": [],
            },
            {
                "message_id": "om_bf_wrong_thread",
                "chat_id": "oc_bf_sub",
                "thread_id": "omt_sibling",
                "root_id": "om_bf_unrelated_main",
                "sender_open_id": "ou_bob",
                "sender_name": "Bob",
                "sender_type": "user",
                "msg_type": "text",
                "text": "BACKFILL_SIBLING_THREAD_NOISE",
                "created_at_ms": 1700000003500,
                "mentions": [],
            },
        ]
        client = _HybridFakeClient(
            history_by_container={
                "oc_bf_main": mixed_history,
                "oc_bf_sub": sub_chat_history,
                "omt_target": sub_thread_history,
            }
        )
        runner = _HybridRecordingRunner()
        orch = BridgeOrchestrator(
            settings,
            client,
            _HybridFakeDocs(settings),
            runner,
            state_store,
            prompt_builder=PromptBuilder(settings),
        )
        await orch.start()
        try:
            # Main chat backfill ignores non-empty thread_id items
            await orch.handle_message(
                _make_group_msg(
                    event_id="ev_bf_main",
                    message_id="om_bf_main_now",
                    chat_id="oc_bf_main",
                    text="@_user_1 总结一下主群历史",
                    mentions=_bot_mention(),
                    created_at_ms=1700000005000,
                )
            )
            p_main = runner.calls[0]["prompt"]
            assert "BACKFILL_MAIN_ONLY" in p_main
            assert "BACKFILL_SUB_SHOULD_NOT_LEAK" not in p_main

            # Sub-topic backfill includes root message + matching thread_id ONLY
            await orch.handle_message(
                _make_group_msg(
                    event_id="ev_bf_sub",
                    message_id="om_bf_sub_now",
                    chat_id="oc_bf_sub",
                    text="@_user_1 看下这个子话题背景",
                    mentions=_bot_mention(),
                    thread_id="omt_target",
                    root_id="om_bf_root",
                    parent_id="om_bf_thread_1",
                    created_at_ms=1700000006000,
                )
            )
            p_sub = runner.calls[1]["prompt"]
            assert "BACKFILL_ROOT_PARENT" in p_sub
            assert "BACKFILL_TARGET_THREAD_MSG" in p_sub
            assert p_sub.index("BACKFILL_ROOT_PARENT") < p_sub.index("BACKFILL_TARGET_THREAD_MSG")
            assert "UNRELATED_MAIN_ITEM" not in p_sub
            assert "BACKFILL_SIBLING_THREAD_NOISE" not in p_sub
        finally:
            await orch.stop()


# ---------------------------------------------------------------------------
# 4. /topic, /fork, /rename, and Goal/Swarm Routing in Hybrid Mode
# ---------------------------------------------------------------------------


class TestHybridTopicAndFork:
    @pytest.mark.asyncio
    async def test_topic_and_fork_in_hybrid_group_create_thread_bound_subtopics(
        self, test_settings: Settings, state_store: StateStore, tmp_path: Path
    ) -> None:
        ws_dir = tmp_path / "ws_topics"
        ws_dir.mkdir()
        settings = test_settings.model_copy(
            update={
                "workspaces": WorkspacesConfig(
                    default="team",
                    items={"team": WorkspaceEntry(path=str(ws_dir))},
                ),
                "feishu": test_settings.feishu.model_copy(
                    update={
                        "allowed_open_ids": ["ou_owner_1"],
                        "require_group_mention": True,
                        "group_session_scope": "hybrid",
                        "groups": {
                            "oc_hybrid_1": GroupPolicyConfig(
                                name="协作主群",
                                session_scope="hybrid",
                                context_enabled=True,
                                context_backfill_on_miss=False,
                            )
                        },
                    }
                ),
            }
        )
        client = _HybridFakeClient()
        runner = _HybridRecordingRunner()
        acp_pool = _HybridFakeAcpPool()
        orch = BridgeOrchestrator(
            settings,
            client,
            _HybridFakeDocs(settings),
            runner,
            state_store,
            prompt_builder=PromptBuilder(settings),
            acp_pool=acp_pool,
        )
        await orch.start()
        try:
            # Establish main chat conversation first
            await orch.handle_message(
                _make_group_msg(
                    event_id="ev_t_main",
                    message_id="om_t_main_1",
                    text="@_user_1 主群先聊一句",
                    mentions=_bot_mention(),
                    created_at_ms=1700000001000,
                )
            )
            conv_main = runner.calls[0]["conversation_id_out"]
            assert state_store.get_session("oc_hybrid_1").agy_conversation_id == conv_main  # type: ignore[union-attr]

            # 1. `/topic 新子话题` from main chat -> creates fresh thread-bound sub-topic card
            before_count = len(client.sent_messages)
            await orch.handle_message(
                _make_group_msg(
                    event_id="ev_topic_new",
                    message_id="om_cmd_topic",
                    text="@_user_1 /topic 架构讨论",
                    mentions=_bot_mention(),
                    created_at_ms=1700000002000,
                )
            )
            new_sent = client.sent_messages[before_count:]
            assert acp_pool.fork_calls == []  # `/topic` from hybrid main chat starts fresh!
            # Root card posted in group + welcome text posted with reply_in_thread=True + confirm card in main chat
            root_card_sent = next(
                m for m in new_sent if m["kind"] == "interactive" and m["reply_to_message_id"] is None
            )
            root_card_id = root_card_sent["message_id"]
            welcome_sent = next(m for m in new_sent if m["kind"] == "text")
            assert welcome_sent["reply_to_message_id"] == root_card_id
            assert welcome_sent["reply_in_thread"] is True
            confirm_sent = new_sent[-1]
            assert confirm_sent["reply_in_thread"] is False  # confirmation in main chat

            topic_session = state_store.get_session(f"oc_hybrid_1::thread::{root_card_id}")
            assert topic_session is not None
            assert topic_session.topic_title == "架构讨论"
            assert topic_session.topic_root_message_id == root_card_id
            assert topic_session.agy_conversation_id is None

            # 2. `/fork 主群深挖` from main chat -> forks MAIN CHAT session (`conv_main`) into sub-topic!
            before_fork_main = len(client.sent_messages)
            await orch.handle_message(
                _make_group_msg(
                    event_id="ev_fork_main",
                    message_id="om_cmd_fork_main",
                    text="@_user_1 /fork 主群深挖",
                    mentions=_bot_mention(),
                    created_at_ms=1700000003000,
                )
            )
            assert len(acp_pool.fork_calls) == 1
            assert acp_pool.fork_calls[0]["conversation_id"] == conv_main
            fork_sent = client.sent_messages[before_fork_main:]
            fork_root_id = next(
                m["message_id"]
                for m in fork_sent
                if m["kind"] == "interactive" and m["reply_to_message_id"] is None
            )
            fork_welcome = next(m for m in fork_sent if m["kind"] == "text")
            assert fork_welcome["reply_to_message_id"] == fork_root_id
            assert fork_welcome["reply_in_thread"] is True
            forked_session = state_store.get_session(f"oc_hybrid_1::thread::{fork_root_id}")
            assert forked_session is not None
            assert forked_session.agy_conversation_id == f"conv-fork-001-from-{conv_main}"

            # 3. `/fork 子话题再分支` invoked INSIDE that sub-topic -> forks SUB-TOPIC session!
            before_fork_sub = len(client.sent_messages)
            await orch.handle_message(
                _make_group_msg(
                    event_id="ev_fork_sub",
                    message_id="om_cmd_fork_sub",
                    text="@_user_1 /fork 子话题再分支",
                    mentions=_bot_mention(),
                    thread_id="omt_forked_1",
                    root_id=fork_root_id,
                    parent_id=fork_root_id,
                    created_at_ms=1700000004000,
                )
            )
            assert len(acp_pool.fork_calls) == 2
            assert (
                acp_pool.fork_calls[1]["conversation_id"]
                == f"conv-fork-001-from-{conv_main}"
            )
            sub_fork_sent = client.sent_messages[before_fork_sub:]
            # Confirmation card replies inside the source sub-topic thread!
            assert sub_fork_sent[-1]["reply_in_thread"] is True
            sub_fork_root_id = next(
                m["message_id"]
                for m in sub_fork_sent
                if m["kind"] == "interactive" and m["reply_to_message_id"] is None
            )
            assert state_store.get_session(f"oc_hybrid_1::thread::{sub_fork_root_id}") is not None

            # 4. `/topic 带任务 :: 先跑个检查` -> runs initial prompt inside the new sub-topic thread!
            before_prompt_topic = len(client.sent_messages)
            await orch.handle_message(
                _make_group_msg(
                    event_id="ev_topic_init",
                    message_id="om_cmd_topic_init",
                    text="@_user_1 /topic 带任务 :: 先跑个检查",
                    mentions=_bot_mention(),
                    created_at_ms=1700000005000,
                )
            )
            # Wait briefly for synthetic initial prompt turn on new sub-topic queue to finish
            for _ in range(50):
                if len(runner.calls) >= 2:
                    break
                await asyncio.sleep(0.02)
            assert len(runner.calls) == 2
            init_sent = client.sent_messages[before_prompt_topic:]
            init_root_id = next(
                m["message_id"]
                for m in init_sent
                if m["kind"] == "interactive" and m["reply_to_message_id"] is None
            )
            init_sub_session = state_store.get_session(f"oc_hybrid_1::thread::{init_root_id}")
            assert init_sub_session is not None
            assert init_sub_session.agy_conversation_id == runner.calls[1]["conversation_id_out"]
            # At least one thinking/result card was sent with reply_to=init_root_id, reply_in_thread=True
            assert any(
                m["reply_to_message_id"] == init_root_id and m["reply_in_thread"] is True
                for m in init_sent
            )

            # 5. `/goal` in main chat vs sub-topic respects reply_in_thread!
            await orch.handle_message(
                _make_group_msg(
                    event_id="ev_goal_main",
                    message_id="om_goal_main",
                    text="@_user_1 /goal 10m 监控主群构建",
                    mentions=_bot_mention(),
                    created_at_ms=1700000006000,
                )
            )
            await orch.handle_message(
                _make_group_msg(
                    event_id="ev_goal_sub",
                    message_id="om_goal_sub",
                    text="@_user_1 /goal 10m 监控子话题实验",
                    mentions=_bot_mention(),
                    thread_id="omt_forked_1",
                    root_id=fork_root_id,
                    parent_id=fork_root_id,
                    created_at_ms=1700000007000,
                )
            )
            main_goals = state_store.list_goal_tasks(session_key="oc_hybrid_1")
            sub_goals = state_store.list_goal_tasks(
                session_key=f"oc_hybrid_1::thread::{fork_root_id}"
            )
            assert len(main_goals) == 1
            assert main_goals[0].reply_in_thread is False
            assert len(sub_goals) == 1
            assert sub_goals[0].reply_in_thread is True

            # 6. `/rename` inside a user-created sub-topic in hybrid mode migrates to a new `::thread::` session
            before_rename = len(client.sent_messages)
            await orch.handle_message(
                _make_group_msg(
                    event_id="ev_user_sub_rename",
                    message_id="om_user_sub_rename",
                    text="@_user_1 /rename 重命名后的子话题",
                    mentions=_bot_mention(),
                    thread_id="omt_user_sub",
                    root_id="om_user_root_99",
                    parent_id="om_user_root_99",
                    created_at_ms=1700000008000,
                )
            )
            rename_sent = client.sent_messages[before_rename:]
            migrated_root_id = next(
                m["message_id"]
                for m in rename_sent
                if m["kind"] == "interactive" and m["reply_to_message_id"] is None
            )
            migrated_session = state_store.get_session(f"oc_hybrid_1::thread::{migrated_root_id}")
            assert migrated_session is not None
            assert migrated_session.topic_title == "重命名后的子话题"
            assert any(
                m["kind"] == "text"
                and m["reply_to_message_id"] == migrated_root_id
                and m["reply_in_thread"] is True
                for m in rename_sent
            )
        finally:
            await orch.stop()


# ---------------------------------------------------------------------------
# 5. Card 2.0 UI, Slash Commands, Legacy Toggle & MCP Tool
# ---------------------------------------------------------------------------


class TestHybridCardCommandsAndMcp:
    def test_cards_render_three_session_scope_buttons_and_chinese_labels(self) -> None:
        policy = GroupPolicyConfig(name="研发主群", session_scope="hybrid")
        card = build_group_policy_card(
            chat_id="oc_team_1",
            policy=policy,
            effective_session_scope="hybrid",
            effective_require_mention=True,
            effective_workspace="notes",
            cached_messages_count=12,
            global_admins_count=1,
        )
        md = _card_md(card)
        assert "🔀 主对话+子话题 (hybrid)" in md

        btns = _collect_buttons(card)
        scope_btns = [
            b
            for b in btns
            if any(
                isinstance(beh.get("value"), dict)
                and beh["value"].get("action") == "group_session_scope"
                for beh in (b.get("behaviors") or [])
            )
        ]
        assert len(scope_btns) == 3
        by_scope = {
            b["behaviors"][0]["value"]["scope"]: (b["text"]["content"], b["type"])
            for b in scope_btns
        }
        assert by_scope["hybrid"] == ("✅ 🔀 主对话+子话题", "primary")
        assert by_scope["chat"] == ("💬 仅主对话", "default")
        assert by_scope["thread"] == ("🧵 全话题隔离", "default")

        # Managed groups card displays clean Chinese session scope badges
        managed = build_managed_groups_card(
            groups=[
                {
                    "chat_id": "oc_h1",
                    "name": "混合协作群",
                    "file_scope": "workspace_ro",
                    "session_scope": "hybrid",
                    "effective_workspace": "notes",
                    "allow_all_members": True,
                    "default_member_role": "member",
                    "cached_messages_count": 8,
                },
                {
                    "chat_id": "oc_t1",
                    "name": "个人话题群",
                    "file_scope": "",
                    "session_scope": "thread",
                    "effective_workspace": "notes",
                    "allow_all_members": False,
                    "default_member_role": "member",
                    "cached_messages_count": 3,
                },
                {
                    "chat_id": "oc_c1",
                    "name": "纯主对话群",
                    "file_scope": "",
                    "session_scope": "chat",
                    "effective_workspace": "notes",
                    "allow_all_members": True,
                    "default_member_role": "member",
                    "cached_messages_count": 1,
                },
            ]
        )
        managed_md = _card_md(managed)
        assert "🔀 主对话+子话题 (hybrid)" in managed_md
        assert "🧵 全话题隔离 (thread)" in managed_md
        assert "💬 仅主对话 (chat)" in managed_md

        # Members card also displays hybrid label cleanly
        members_card = build_group_members_card(
            chat_id="oc_team_1",
            policy=policy,
            effective_session_scope="hybrid",
            cached_messages_count=5,
            member_rows=[],
        )
        assert "🔀 主对话+子话题 (hybrid)" in _card_md(members_card)

    @pytest.mark.asyncio
    async def test_card_callbacks_non_admin_denial_legacy_toggle_and_slash_commands(
        self, test_settings: Settings, state_store: StateStore, tmp_path: Path
    ) -> None:
        ws_dir = tmp_path / "ws_ui"
        ws_dir.mkdir()
        settings = test_settings.model_copy(
            update={
                "workspaces": WorkspacesConfig(
                    default="team",
                    items={"team": WorkspaceEntry(path=str(ws_dir))},
                ),
                "feishu": test_settings.feishu.model_copy(
                    update={
                        "allowed_open_ids": ["ou_owner_1"],
                        "require_group_mention": True,
                        "group_session_scope": "hybrid",
                        "groups": {
                            "oc_team_1": GroupPolicyConfig(
                                name="协作测试群",
                                allow_all_members=True,
                                default_member_role="member",
                            )
                        },
                    }
                ),
            }
        )
        client = _HybridFakeClient()
        runner = _HybridRecordingRunner()
        orch = BridgeOrchestrator(
            settings,
            client,
            _HybridFakeDocs(settings),
            runner,
            state_store,
        )
        await orch.start()
        try:
            # 1. Open `/group` card and test `group_session_scope` buttons
            card = orch.command_handler.build_group_policy_card_sync("oc_team_1")
            vals = _collect_button_values(card)
            btn_chat = next(
                v for v in vals if v.get("action") == "group_session_scope" and v.get("scope") == "chat"
            )
            btn_thread = next(
                v for v in vals if v.get("action") == "group_session_scope" and v.get("scope") == "thread"
            )
            btn_hybrid = next(
                v for v in vals if v.get("action") == "group_session_scope" and v.get("scope") == "hybrid"
            )

            # Non-admin click MUST be denied with zero mutation
            denied = orch.handle_card_action_sync(
                CardActionEvent(operator_open_id="ou_random_member", action_value=btn_chat)
            )
            assert denied["toast"]["type"] == "error"
            assert "仅管理员" in denied["toast"]["content"]
            assert state_store.get_group_policy_override("oc_team_1") == {}

            # Admin clicks: chat -> thread -> hybrid
            for btn, expected_scope, expected_label in [
                (btn_chat, "chat", "💬 仅主对话 (chat)"),
                (btn_thread, "thread", "🧵 全话题隔离 (thread)"),
                (btn_hybrid, "hybrid", "🔀 主对话+子话题 (hybrid)"),
            ]:
                res = orch.handle_card_action_sync(
                    CardActionEvent(operator_open_id="ou_owner_1", action_value=btn)
                )
                assert res["toast"]["type"] == "success"
                assert state_store.get_group_policy_override("oc_team_1")["session_scope"] == expected_scope
                assert expected_label in _card_md(res["card"]["data"])

            # 2. Backward-compatible legacy `group_toggle` on `session_scope` cycles hybrid -> chat -> thread -> hybrid
            legacy_payload = {
                "action": "group_toggle",
                "chat_id": "oc_team_1",
                "target_chat_id": "oc_team_1",
                "field": "session_scope",
            }
            for expected_next in ("chat", "thread", "hybrid"):
                res_leg = orch.handle_card_action_sync(
                    CardActionEvent(operator_open_id="ou_owner_1", action_value=legacy_payload)
                )
                assert res_leg["toast"]["type"] == "success"
                assert state_store.get_group_policy_override("oc_team_1")["session_scope"] == expected_next

            # 3. Slash commands: `/group scope hybrid|混合|主对话+子话题|chat|thread` & disambiguation with `file_scope`
            for cmd_text, expected_ss in [
                ("@_user_1 /group scope chat", "chat"),
                ("@_user_1 /group scope hybrid", "hybrid"),
                ("@_user_1 /group scope thread", "thread"),
                ("@_user_1 /group scope 混合", "hybrid"),
                ("@_user_1 /group scope chat", "chat"),
                ("@_user_1 /group scope 主对话+子话题", "hybrid"),
                ("@_user_1 /group session-scope inherit", ""),
            ]:
                await orch.handle_message(
                    _make_group_msg(
                        event_id=f"ev_cmd_{abs(hash(cmd_text))}_{len(client.sent_messages)}",
                        message_id=f"om_cmd_{len(client.sent_messages)}",
                        chat_id="oc_team_1",
                        sender_open_id="ou_owner_1",
                        text=cmd_text,
                        mentions=_bot_mention(),
                    )
                )
                assert state_store.get_group_policy_override("oc_team_1")["session_scope"] == expected_ss

            # Ensure `/group scope workspace_ro` and `/group scope inherit` STILL map to `file_scope`!
            await orch.handle_message(
                _make_group_msg(
                    event_id="ev_cmd_fs_ro",
                    message_id="om_cmd_fs_ro",
                    chat_id="oc_team_1",
                    sender_open_id="ou_owner_1",
                    text="@_user_1 /group scope workspace_ro",
                    mentions=_bot_mention(),
                )
            )
            assert state_store.get_group_policy_override("oc_team_1")["file_scope"] == "workspace_ro"
            await orch.handle_message(
                _make_group_msg(
                    event_id="ev_cmd_fs_inherit",
                    message_id="om_cmd_fs_inherit",
                    chat_id="oc_team_1",
                    sender_open_id="ou_owner_1",
                    text="@_user_1 /group scope inherit",
                    mentions=_bot_mention(),
                )
            )
            assert state_store.get_group_policy_override("oc_team_1")["file_scope"] == ""
        finally:
            await orch.stop()

    @pytest.mark.asyncio
    async def test_mcp_update_group_policy_supports_hybrid_and_aliases(
        self, test_settings: Settings, state_store: StateStore, tmp_path: Path
    ) -> None:
        ws_dir = tmp_path / "ws_mcp"
        ws_dir.mkdir()
        settings = test_settings.model_copy(
            update={
                "workspaces": WorkspacesConfig(
                    default="team",
                    items={"team": WorkspaceEntry(path=str(ws_dir))},
                ),
                "feishu": test_settings.feishu.model_copy(
                    update={
                        "allowed_open_ids": ["ou_owner_1"],
                        "groups": {
                            "oc_mcp_team": GroupPolicyConfig(name="MCP 协作群", session_scope="chat")
                        },
                    }
                ),
            }
        )
        p2p_turn = state_store.create_active_turn(
            chat_id="oc_p2p_admin",
            requester_open_id="ou_owner_1",
            workspace_name="team",
            doc_alias="",
            role="admin",
            permissions=build_effective_permissions("admin"),
            chat_type="p2p",
        )
        group_turn = state_store.create_active_turn(
            chat_id="oc_mcp_team",
            requester_open_id="ou_owner_1",
            workspace_name="team",
            doc_alias="",
            role="admin",
            permissions=build_effective_permissions("admin"),
            chat_type="group",
        )
        server = create_mcp_server(
            settings=settings,
            store=state_store,
            docs_service=_HybridFakeDocs(settings),  # type: ignore[arg-type]
        )

        # P2P admin can set hybrid, Chinese aliases, chat, thread, inherit
        for raw_val, expected in [
            ("hybrid", "hybrid"),
            ("chat", "chat"),
            ("混合", "hybrid"),
            ("thread", "thread"),
            ("主对话+子话题", "hybrid"),
            ("inherit", ""),
        ]:
            res = await _call_tool_json(
                server,
                "update_group_policy",
                {
                    "chat_id_or_name": "oc_mcp_team",
                    "session_scope": raw_val,
                    "turn_token": p2p_turn.turn_token,
                },
            )
            assert res["status"] == "ok"
            assert res["changes"]["session_scope"] == expected
            assert state_store.get_group_policy_override("oc_mcp_team")["session_scope"] == expected

        # Invalid value rejected
        with pytest.raises(ToolError, match="Invalid session_scope"):
            await _call_tool_json(
                server,
                "update_group_policy",
                {
                    "chat_id_or_name": "oc_mcp_team",
                    "session_scope": "bogus_scope",
                    "turn_token": p2p_turn.turn_token,
                },
            )

        # Group turn STILL strictly forbidden from mutating group policy
        with pytest.raises(ToolError, match="cannot be called from a group turn"):
            await _call_tool_json(
                server,
                "update_group_policy",
                {
                    "chat_id_or_name": "oc_mcp_team",
                    "session_scope": "hybrid",
                    "turn_token": group_turn.turn_token,
                },
            )
