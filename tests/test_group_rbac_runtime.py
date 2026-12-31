"""Runtime integration tests for Group Full-Context Capture/Injection, Per-Member RBAC, and Interactive `/group` & `/role` Cards."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from mcp import Client

from feishu_agent.agy.prompt_builder import PromptBuilder
from feishu_agent.agy.runner import AgyRunner
from feishu_agent.bridge.orchestrator import BridgeOrchestrator
from feishu_agent.config import (
    FeishuConfig,
    GroupPolicyConfig,
    MemberConfig,
    Settings,
    WorkspaceEntry,
    WorkspacesConfig,
    build_effective_permissions,
)
from feishu_agent.exceptions import ApprovalForbiddenError
from feishu_agent.mcp_server import create_mcp_server
from feishu_agent.models import (
    AgyTurnResult,
    CardActionEvent,
    DocBlockSummary,
    DocContent,
    DocRef,
    IncomingMessage,
)
from feishu_agent.storage.store import StateStore
from tests.conftest import FakeFeishuClient


def _card_title(card: dict[str, Any]) -> str:
    return str(card.get("header", {}).get("title", {}).get("content") or "")


def _card_md(card: dict[str, Any]) -> str:
    parts: list[str] = []
    for el in card.get("body", {}).get("elements", []):
        if isinstance(el, dict) and el.get("tag") == "markdown":
            parts.append(str(el.get("content") or ""))
    return "\n".join(parts)


def _collect_button_values(card: dict[str, Any]) -> list[dict[str, Any]]:
    values: list[dict[str, Any]] = []
    for el in card.get("body", {}).get("elements", []):
        if isinstance(el, dict) and el.get("tag") == "column_set":
            for col in el.get("columns", []):
                for item in col.get("elements", []):
                    for beh in item.get("behaviors", []):
                        if isinstance(beh.get("value"), dict):
                            values.append(beh["value"])
    return values


class _GroupFakeFeishuClient(FakeFeishuClient):
    """Extends FakeFeishuClient with bot info, user names, and chat message history backfill."""

    def __init__(
        self,
        *,
        bot_open_id: str = "ou_bot_1",
        bot_name: str = "HelperBot",
        user_names: dict[str, str] | None = None,
        history_messages: list[dict[str, Any]] | None = None,
    ) -> None:
        super().__init__()
        self._bot_open_id = bot_open_id
        self._bot_name = bot_name
        self._user_names = dict(user_names or {})
        self._history_messages = list(history_messages or [])
        self.list_chat_messages_calls: list[dict[str, Any]] = []

    def get_bot_info(self) -> dict[str, Any]:
        info: dict[str, Any] = {}
        if self._bot_open_id:
            info["open_id"] = self._bot_open_id
        if self._bot_name:
            info["app_name"] = self._bot_name
        return info

    def get_user_display_name(self, open_id: str) -> str | None:
        return self._user_names.get(open_id)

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
        return list(self._history_messages)


class _RbacFakeDocsService:
    """In-memory DocsService fake supporting doc/sheet/image operations for RBAC tests."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.mutations: list[dict[str, Any]] = []
        self.sent_images: list[dict[str, Any]] = []
        self.executed_approvals: list[Any] = []

    def list_configured_docs(self) -> list[dict[str, str]]:
        return [
            {"alias": alias, "target": entry.target, "description": entry.description}
            for alias, entry in self.settings.docs.items.items()
        ]

    def resolve_doc(self, target_or_alias: str) -> DocRef:
        return DocRef(
            alias="diary",
            raw_target=target_or_alias,
            target_type="docx",
            token="doxcnDiary123",
            document_id="doxcnDiary123",
            title="Team Notes",
        )

    def read_doc(self, target_or_alias: str, *, max_chars: int = 30000) -> DocContent:
        return DocContent(
            document_id="doxcnDiary123",
            title="Team Notes",
            revision_id=1,
            markdown="# Team Notes\nContent",
            raw_text="Team Notes\nContent",
            blocks=[
                DocBlockSummary(
                    block_id="blk_1",
                    parent_id="doxcnDiary123",
                    block_type=2,
                    block_type_name="text",
                    text="Content",
                )
            ],
        )

    def get_outline(self, target_or_alias: str) -> dict[str, Any]:
        return {"document_id": "doxcnDiary123", "title": "Team Notes", "headings": [], "blocks": []}

    def append_markdown(
        self,
        target_or_alias: str,
        markdown: str,
        *,
        parent_block_id: str | None = None,
        after_block_id: str | None = None,
    ) -> dict[str, Any]:
        self.mutations.append({"op": "append_markdown", "target": target_or_alias, "md": markdown})
        return {"ok": True, "document_id": "doxcnDiary123", "created_count": 1}

    def upload_image_to_doc(
        self,
        target_or_alias: str,
        local_image_path: str,
        *,
        caption: str | None = None,
        parent_block_id: str | None = None,
    ) -> dict[str, Any]:
        self.mutations.append({"op": "upload_image_to_doc", "path": local_image_path})
        return {"ok": True, "document_id": "doxcnDiary123", "image_block_id": "blk_img_1"}

    def send_image_to_chat(
        self,
        chat_id: str,
        local_image_path: str,
        *,
        caption: str | None = None,
        reply_to_message_id: str | None = None,
        reply_in_thread: bool = False,
    ) -> dict[str, Any]:
        rec = {"chat_id": chat_id, "path": local_image_path, "caption": caption}
        self.sent_images.append(rec)
        return {"status": "ok", "image_key": "img_v3_ok", "message_id": "om_img_1"}

    def prepare_replace_block(
        self,
        target_or_alias: str,
        block_id: str,
        new_markdown: str,
    ) -> dict[str, Any]:
        return {
            "document_id": "doxcnDiary123",
            "doc_label": "Team Notes",
            "summary": f"Replace {block_id}",
            "preview_before": "old",
            "preview_after": new_markdown,
            "payload": {"document_id": "doxcnDiary123", "block_id": block_id},
        }

    def prepare_delete_blocks(
        self,
        target_or_alias: str,
        block_ids: list[str],
    ) -> dict[str, Any]:
        return {
            "document_id": "doxcnDiary123",
            "doc_label": "Team Notes",
            "summary": f"Delete {len(block_ids)}",
            "preview_before": "old",
            "preview_after": "",
            "payload": {"document_id": "doxcnDiary123", "block_ids": block_ids},
        }

    def read_sheet(self, target_or_token: str, **kwargs: Any) -> dict[str, Any]:
        return {"spreadsheet_token": target_or_token, "values": [["A1", "B1"]]}

    def execute_approved_action(self, approval: Any) -> dict[str, Any]:
        self.executed_approvals.append(approval)
        return {"ok": True, "message": "Executed"}


class _RecordingRunner:
    """Async AgyRunner fake capturing prompts, workspaces, and EffectivePermissions."""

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
        binary: str | None = None,
        on_event: Any = None,
        cancel_event: asyncio.Event | None = None,
        allow_slash_commands: bool = False,
        permissions: Any = None,
    ) -> AgyTurnResult:
        self.calls.append(
            {
                "prompt": prompt,
                "workspace_path": workspace_path,
                "conversation_id": conversation_id,
                "model": model,
                "allow_slash_commands": allow_slash_commands,
                "permissions": permissions,
            }
        )
        if self._handler is not None:
            return await self._handler(
                prompt=prompt,
                workspace_path=workspace_path,
                conversation_id=conversation_id,
                cancel_event=cancel_event,
                permissions=permissions,
            )
        return AgyTurnResult(
            conversation_id=conversation_id or "conv_grp_1",
            status="SUCCESS",
            response=f"Reply #{len(self.calls)}",
            duration_seconds=0.3,
        )


def _make_group_msg(
    *,
    event_id: str,
    message_id: str,
    text: str,
    sender_open_id: str = "ou_alice",
    chat_id: str = "oc_team_1",
    mentions: list[dict[str, Any]] | None = None,
    created_at_ms: int | None = None,
    root_id: str | None = None,
    thread_id: str | None = None,
    msg_type: str = "text",
) -> IncomingMessage:
    return IncomingMessage(
        event_id=event_id,
        message_id=message_id,
        chat_id=chat_id,
        chat_type="group",
        sender_open_id=sender_open_id,
        sender_type="user",
        msg_type=msg_type,
        text=text,
        raw_content={"text": text},
        mentions=mentions or [],
        created_at_ms=created_at_ms,
        root_id=root_id,
        thread_id=thread_id,
    )


def _write_png(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
    return path


# ---------------------------------------------------------------------------
# 1. Group Full-Context Capture, Exact @bot Mention & Incremental Cursor
# ---------------------------------------------------------------------------


class TestGroupFullContextRuntime:
    async def test_silent_context_capture_colleague_mentions_and_incremental_cursor(
        self,
        test_settings: Settings,
        state_store: StateStore,
    ) -> None:
        settings = test_settings.model_copy(
            update={
                "feishu": FeishuConfig(
                    allowed_open_ids=["ou_owner_1"],
                    allow_group_at=True,
                    require_group_mention=True,
                    group_session_scope="thread",
                    card_update_interval_seconds=0.2,
                    groups={
                        "oc_team_1": GroupPolicyConfig(
                            name="Team Alpha",
                            allow_all_members=True,
                            default_member_role="member",
                            session_scope="chat",
                            context_enabled=True,
                            context_backfill_on_miss=False,
                        )
                    },
                )
            }
        )
        client = _GroupFakeFeishuClient(
            bot_open_id="ou_bot_1",
            bot_name="HelperBot",
            user_names={"ou_alice": "Alice", "ou_bob": "Bob"},
        )
        runner = _RecordingRunner()
        docs = _RbacFakeDocsService(settings)
        prompt_builder = PromptBuilder(settings)
        orch = BridgeOrchestrator(
            settings,
            client,
            docs,
            runner,
            state_store,
            prompt_builder=prompt_builder,
        )
        await orch.start()
        try:
            # 1. Plain non-@bot message -> silently stored, 0 agy calls, 0 replies
            await orch.handle_message(
                _make_group_msg(
                    event_id="e1",
                    message_id="om_1",
                    sender_open_id="ou_alice",
                    text="我们先确定 Q4 接口协议",
                    created_at_ms=1700000001000,
                )
            )
            assert len(runner.calls) == 0
            assert len(client.sent_messages) == 0

            # 2. Message mentioning ANOTHER teammate (@Alice, NOT @bot) -> silently stored, 0 agy calls!
            await orch.handle_message(
                _make_group_msg(
                    event_id="e2",
                    message_id="om_2",
                    sender_open_id="ou_bob",
                    text="@_user_1 我建议采用 JSON-RPC v2",
                    mentions=[{"key": "@_user_1", "name": "Alice", "open_id": "ou_alice"}],
                    created_at_ms=1700000002000,
                )
            )
            assert len(runner.calls) == 0
            assert len(client.sent_messages) == 0
            assert state_store.count_group_messages("oc_team_1") == 2

            # 3. Message mentioning BOTH @bot and @Bob -> triggers 1 agy turn, strips ONLY @bot, keeps @Bob!
            await orch.handle_message(
                _make_group_msg(
                    event_id="e3",
                    message_id="om_3",
                    sender_open_id="ou_alice",
                    text="@_user_1 结合 @_user_2 的建议整理结论",
                    mentions=[
                        {"key": "@_user_1", "name": "HelperBot", "open_id": "ou_bot_1"},
                        {"key": "@_user_2", "name": "Bob", "open_id": "ou_bob"},
                    ],
                    created_at_ms=1700000003000,
                )
            )
            assert len(runner.calls) == 1
            prompt1 = runner.calls[0]["prompt"]
            assert "<group_chat_context>" in prompt1
            assert "Alice: 我们先确定 Q4 接口协议" in prompt1
            assert "Bob: @Alice 我建议采用 JSON-RPC v2" in prompt1
            assert "结合 @Bob 的建议整理结论" in prompt1
            assert "@_user_1" not in prompt1
            assert "@_user_2" not in prompt1
            assert runner.calls[0]["permissions"].role == "member"
            # session_scope="chat" overrides global "thread" -> replies not forced into thread
            assert all(m["reply_in_thread"] is False for m in client.sent_messages)

            # Bot reply was recorded into group_messages
            stored_after = state_store.list_group_messages("oc_team_1", limit=20)
            assert any(m.sender_type == "app" and "Reply #1" in m.content for m in stored_after)

            # 4. New background message after Turn 1, then 2nd @bot turn -> incremental ONLY!
            await orch.handle_message(
                _make_group_msg(
                    event_id="e4",
                    message_id="om_4",
                    sender_open_id="ou_bob",
                    text="再补一条回滚策略",
                    created_at_ms=1700000010000,
                )
            )
            assert len(runner.calls) == 1

            await orch.handle_message(
                _make_group_msg(
                    event_id="e5",
                    message_id="om_5",
                    sender_open_id="ou_alice",
                    text="@_user_1 更新一下总结",
                    mentions=[{"key": "@_user_1", "name": "HelperBot", "open_id": "ou_bot_1"}],
                    created_at_ms=1700000020000,
                )
            )
            assert len(runner.calls) == 2
            prompt2 = runner.calls[1]["prompt"]
            assert "Bob: 再补一条回滚策略" in prompt2
            # Zero duplication of already-injected messages from Turn 1!
            assert "我们先确定 Q4 接口协议" not in prompt2
            assert "采用 JSON-RPC v2" not in prompt2
        finally:
            await orch.stop()

    async def test_cold_cache_backfill_char_limit_and_group_workspace_override(
        self,
        test_settings: Settings,
        tmp_path: Path,
        state_store: StateStore,
    ) -> None:
        ws_team = tmp_path / "team_ws"
        ws_team.mkdir()
        settings = test_settings.model_copy(
            update={
                "workspaces": WorkspacesConfig(
                    default=test_settings.workspaces.default,
                    items={
                        **test_settings.workspaces.items,
                        "team": WorkspaceEntry(path=str(ws_team), description="Team WS"),
                    },
                ),
                "feishu": FeishuConfig(
                    allowed_open_ids=["ou_owner_1"],
                    allow_group_at=True,
                    require_group_mention=True,
                    card_update_interval_seconds=0.2,
                    groups={
                        "oc_backfill": GroupPolicyConfig(
                            allow_all_members=True,
                            session_scope="chat",
                            workspace="team",
                            context_enabled=True,
                            context_max_messages=20,
                            context_max_chars=95,
                            context_backfill_on_miss=True,
                        )
                    },
                ),
            }
        )
        history = [
            {
                "message_id": "om_hist_1",
                "chat_id": "oc_backfill",
                "sender_open_id": "ou_alice",
                "sender_name": "",
                "sender_type": "user",
                "msg_type": "text",
                "text": "OLD_LONG_HISTORY_MESSAGE_" + ("X" * 90),
                "created_at_ms": 1700000001000,
                "mentions": [],
            },
            {
                "message_id": "om_hist_2",
                "chat_id": "oc_backfill",
                "sender_open_id": "ou_bob",
                "sender_name": "Bob",
                "sender_type": "user",
                "msg_type": "text",
                "text": "NEWEST_CONTEXT_ITEM",
                "created_at_ms": 1700000002000,
                "mentions": [],
            },
        ]
        # Note: user_names empty simulates missing contact:user.base:readonly scope gracefully!
        client = _GroupFakeFeishuClient(
            bot_open_id="ou_bot_1",
            bot_name="HelperBot",
            user_names={},
            history_messages=history,
        )
        runner = _RecordingRunner()
        docs = _RbacFakeDocsService(settings)
        orch = BridgeOrchestrator(
            settings,
            client,
            docs,
            runner,
            state_store,
            prompt_builder=PromptBuilder(settings),
        )
        await orch.start()
        try:
            await orch.handle_message(
                _make_group_msg(
                    event_id="e_bf_1",
                    message_id="om_bf_now",
                    chat_id="oc_backfill",
                    sender_open_id="ou_owner_1",
                    text="@_user_1 帮我看下刚才聊了什么",
                    mentions=[{"key": "@_user_1", "name": "HelperBot", "open_id": "ou_bot_1"}],
                    created_at_ms=1700000005000,
                )
            )
            assert len(client.list_chat_messages_calls) == 1
            assert len(runner.calls) == 1
            assert runner.calls[0]["workspace_path"].resolve() == ws_team.resolve()
            prompt = runner.calls[0]["prompt"]
            assert "NEWEST_CONTEXT_ITEM" in prompt
            # Trimmed oldest oversized message to respect context_max_chars
            assert "OLD_LONG_HISTORY_MESSAGE_" not in prompt
        finally:
            await orch.stop()


# ---------------------------------------------------------------------------
# 2. AgyRunner CLI Boundary & PromptBuilder RBAC Enforcement
# ---------------------------------------------------------------------------


class TestAgyRunnerAndPromptBuilderRbac:
    def test_build_command_enforces_cli_and_settings_boundaries_per_role(
        self,
        test_settings: Settings,
        tmp_path: Path,
    ) -> None:
        ws = tmp_path / "ws_project"
        ws.mkdir()
        extra_dir = tmp_path / "host_extra"
        extra_dir.mkdir()
        settings = test_settings.model_copy(
            update={
                "agy": test_settings.agy.model_copy(
                    update={
                        "mode": "accept-edits",
                        "sandbox": False,
                        "dangerously_skip_permissions": True,
                        "allow_all_local_files": True,
                        "add_dirs": [str(extra_dir)],
                        "extra_permission_allows": ["command(git)"],
                    }
                )
            }
        )
        runner = AgyRunner(settings)

        # 1. None & admin -> identical unrestricted admin command
        cmd_none = runner.build_command(prompt="hello", workspace_path=ws)
        cmd_admin = runner.build_command(
            prompt="hello",
            permissions=build_effective_permissions("admin"),
            workspace_path=ws,
        )
        assert cmd_none == cmd_admin
        assert "--dangerously-skip-permissions" in cmd_admin
        assert "--add-dir" in cmd_admin
        admin_settings = json.loads(cmd_admin[cmd_admin.index("--settings") + 1])
        assert "deny" not in admin_settings["permissions"]
        assert "command(*)" in admin_settings["permissions"]["allow"]

        # 2. member -> NO skip-permissions, NO --add-dir, --mode plan, strict deny on files/cmd/mcp(*)
        cmd_member = runner.build_command(
            prompt="hello",
            permissions=build_effective_permissions("member"),
            workspace_path=ws,
        )
        assert "--dangerously-skip-permissions" not in cmd_member
        assert "--add-dir" not in cmd_member
        assert cmd_member[cmd_member.index("--mode") + 1] == "plan"
        member_settings = json.loads(cmd_member[cmd_member.index("--settings") + 1])
        assert member_settings["toolPermission"] == "strict"
        assert member_settings["permissions"]["allow"] == []
        member_deny = set(member_settings["permissions"]["deny"])
        assert {"read_file(*)", "write_file(*)", "command(*)", "execute_url(*)", "mcp(*)"} <= member_deny

        # 3. readonly -> allows feishu-docs MCP (read tools), denies files, cmd, doc writes, local_conv, goals, swarm
        cmd_ro = runner.build_command(
            prompt="read doc",
            permissions=build_effective_permissions("readonly"),
            workspace_path=ws,
        )
        assert "--dangerously-skip-permissions" not in cmd_ro
        assert "--add-dir" not in cmd_ro
        assert cmd_ro[cmd_ro.index("--mode") + 1] == "plan"
        ro_settings = json.loads(cmd_ro[cmd_ro.index("--settings") + 1])
        assert ro_settings["toolPermission"] == "strict"
        assert "mcp(feishu-docs/*)" in ro_settings["permissions"]["allow"]
        ro_deny = set(ro_settings["permissions"]["deny"])
        assert "read_file(*)" in ro_deny
        assert "write_file(*)" in ro_deny
        assert "command(*)" in ro_deny
        assert "mcp(feishu-docs/append_markdown)" in ro_deny
        assert "mcp(feishu-docs/send_to_local_conversation)" in ro_deny
        assert "mcp(feishu-docs/start_feishu_goal)" in ro_deny
        assert "mcp(feishu-docs/start_feishu_swarm)" in ro_deny
        assert "mcp(feishu-docs/read_doc)" not in ro_deny

        # 4. trusted_member -> workspace-scoped files + commands, NO skip-permissions/add-dir, denies doc writes & local_conv
        cmd_tm = runner.build_command(
            prompt="fix bug",
            permissions=build_effective_permissions("trusted_member"),
            workspace_path=ws,
        )
        assert "--dangerously-skip-permissions" not in cmd_tm
        assert "--add-dir" not in cmd_tm
        tm_settings = json.loads(cmd_tm[cmd_tm.index("--settings") + 1])
        assert tm_settings["toolPermission"] == "strict"
        tm_allow = set(tm_settings["permissions"]["allow"])
        assert f"read_file({ws.resolve()})" in tm_allow
        assert f"write_file({ws.resolve()})" in tm_allow
        assert "read_file(*)" not in tm_allow
        assert "write_file(*)" not in tm_allow
        assert "command(*)" in tm_allow
        tm_deny = set(tm_settings["permissions"]["deny"])
        assert "mcp(feishu-docs/append_markdown)" in tm_deny
        assert "mcp(feishu-docs/send_to_local_conversation)" in tm_deny
        assert "mcp(feishu-docs/start_feishu_goal)" not in tm_deny

    def test_prompt_builder_non_admin_hides_unrestricted_local_and_local_convs(
        self,
        test_settings: Settings,
        tmp_path: Path,
    ) -> None:
        settings = test_settings.model_copy(
            update={
                "agy": test_settings.agy.model_copy(
                    update={"allow_all_local_files": True, "sandbox": False}
                )
            }
        )
        pb = PromptBuilder(settings)
        member_perms = build_effective_permissions("member", display_name="Alice")
        prompt = pb.build_turn_prompt(
            user_text="总结刚才讨论",
            chat_id="oc_team_1",
            requester_open_id="ou_alice",
            workspace_name="demo",
            workspace_path=tmp_path,
            doc_alias="diary",
            doc_target=None,
            turn_token="turn_m1",
            attachments=[],
            configured_docs=[{"alias": "diary", "target": "doxcn1", "description": "secret"}],
            is_group=True,
            group_context="[10:01] Bob: 方案确定",
            speaker_name="Alice",
            permissions=member_perms,
        )
        assert "<group_chat_context>" in prompt
        assert "[10:01] Bob: 方案确定" in prompt
        assert "Current Speaker: `Alice`" in prompt
        assert "Member Role: `member`" in prompt
        assert "full-host local file debugging" not in prompt
        assert "send_to_local_conversation" not in prompt
        assert "imapmail" not in prompt
        assert "doxcn1" not in prompt


# ---------------------------------------------------------------------------
# 3. MCP Server Fine-Grained Tool RBAC Enforcement
# ---------------------------------------------------------------------------


class TestMcpServerRbacEnforcement:
    async def test_mcp_tools_enforce_per_member_capabilities_and_image_sandbox(
        self,
        test_settings: Settings,
        tmp_path: Path,
        state_store: StateStore,
    ) -> None:
        ws_dir = test_settings.resolve_workspace_path(test_settings.workspaces.default)
        ws_img = _write_png(ws_dir / "chart.png")
        outside_brain_dir = tmp_path / "app_data" / "brain" / "conv_x"
        brain_img = _write_png(outside_brain_dir / "secret.png")

        settings = test_settings.model_copy(
            update={
                "agy": test_settings.agy.model_copy(update={"allow_all_local_files": True}),
                "conversations": test_settings.conversations.model_copy(
                    update={"app_data_dirs": [str(tmp_path / "app_data")]}
                ),
            }
        )
        docs = _RbacFakeDocsService(settings)

        class _FakeConvs:
            def list_conversations(self, **kwargs: Any) -> list[Any]:
                return []

            def read_conversation(self, *args: Any, **kwargs: Any) -> Any:
                raise AssertionError("should be denied before calling read_conversation")

            def _require_send_enabled(self) -> None:
                return None

            async def send_to_conversation(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
                return {"conversation_id": "c1", "status": "ok"}

        server = create_mcp_server(
            settings,
            docs_service=docs,
            store=state_store,
            conversations_service=_FakeConvs(),  # type: ignore[arg-type]
        )

        member_turn = state_store.create_active_turn(
            chat_id="oc_team_1",
            requester_open_id="ou_member",
            workspace_name=settings.workspaces.default,
            doc_alias="diary",
            role="member",
            permissions=build_effective_permissions("member"),
        )
        ro_turn = state_store.create_active_turn(
            chat_id="oc_team_1",
            requester_open_id="ou_ro",
            workspace_name=settings.workspaces.default,
            doc_alias="diary",
            role="readonly",
            permissions=build_effective_permissions("readonly"),
        )
        trusted_turn = state_store.create_active_turn(
            chat_id="oc_team_1",
            requester_open_id="ou_trusted",
            workspace_name=settings.workspaces.default,
            doc_alias="diary",
            role="trusted_member",
            permissions=build_effective_permissions("trusted_member"),
        )
        admin_turn = state_store.create_active_turn(
            chat_id="oc_team_1",
            requester_open_id="ou_owner_1",
            workspace_name=settings.workspaces.default,
            doc_alias="diary",
            role="admin",
            permissions=build_effective_permissions("admin"),
        )

        async with Client(server) as client:
            # --- member: denied on docs read/write, local convs, goals, swarm, send_image_to_chat ---
            for tool_name, args in (
                ("read_doc", {"target_or_alias": "diary", "turn_token": member_turn.turn_token}),
                ("append_markdown", {"target_or_alias": "diary", "markdown": "hi", "turn_token": member_turn.turn_token}),
                ("list_local_conversations", {"turn_token": member_turn.turn_token}),
                ("send_to_local_conversation", {"conversation_id": "abc12345", "message": "hi", "turn_token": member_turn.turn_token}),
                ("start_feishu_goal", {"goal_prompt": "watch job", "turn_token": member_turn.turn_token}),
                ("schedule_feishu_alarm", {"message_or_prompt": "ping", "delay": "10m", "turn_token": member_turn.turn_token}),
                ("start_feishu_swarm", {"task_prompt": "audit", "turn_token": member_turn.turn_token}),
                ("send_image_to_chat", {"local_image_path": str(ws_img), "turn_token": member_turn.turn_token}),
            ):
                res = await client.call_tool(tool_name, args)
                assert res.is_error is True, f"Expected {tool_name} denied for member"
                assert "Permission denied" in res.content[0].text

            # --- readonly: read_doc & read_sheet ALLOWED; append_markdown & local_conv & goal DENIED ---
            ro_read = await client.call_tool(
                "read_doc",
                {"target_or_alias": "diary", "turn_token": ro_turn.turn_token},
            )
            assert ro_read.is_error is False
            ro_sheet = await client.call_tool(
                "read_sheet",
                {"target_or_token": "shtcn1", "turn_token": ro_turn.turn_token},
            )
            assert ro_sheet.is_error is False
            ro_write = await client.call_tool(
                "append_markdown",
                {"target_or_alias": "diary", "markdown": "nope", "turn_token": ro_turn.turn_token},
            )
            assert ro_write.is_error is True
            assert "Permission denied" in ro_write.content[0].text

            # --- trusted_member: start_feishu_goal ALLOWED; send_image_to_chat workspace OK, brain dir DENIED! ---
            tm_goal = await client.call_tool(
                "start_feishu_goal",
                {"goal_prompt": "watch build", "turn_token": trusted_turn.turn_token},
            )
            assert tm_goal.is_error is False
            tm_img_ws = await client.call_tool(
                "send_image_to_chat",
                {"local_image_path": str(ws_img), "turn_token": trusted_turn.turn_token},
            )
            assert tm_img_ws.is_error is False
            # Even with allow_all_local_files=True, non-admin cannot exfiltrate brain_img outside workspace!
            tm_img_brain = await client.call_tool(
                "send_image_to_chat",
                {"local_image_path": str(brain_img), "turn_token": trusted_turn.turn_token},
            )
            assert tm_img_brain.is_error is True
            assert "non-admin turns may only access images" in tm_img_brain.content[0].text

            tm_conv = await client.call_tool(
                "send_to_local_conversation",
                {"conversation_id": "abc12345", "message": "hi", "turn_token": trusted_turn.turn_token},
            )
            assert tm_conv.is_error is True
            assert "Permission denied" in tm_conv.content[0].text

            # --- admin turn: brain_img ALLOWED, append_markdown ALLOWED ---
            adm_img = await client.call_tool(
                "send_image_to_chat",
                {"local_image_path": str(brain_img), "turn_token": admin_turn.turn_token},
            )
            assert adm_img.is_error is False
            adm_write = await client.call_tool(
                "append_markdown",
                {"target_or_alias": "diary", "markdown": "ok", "turn_token": admin_turn.turn_token},
            )
            assert adm_write.is_error is False

            # --- standalone local CLI (empty turn_token): preserves local admin behavior ---
            local_read = await client.call_tool("read_doc", {"target_or_alias": "diary"})
            assert local_read.is_error is False
            local_list_conv = await client.call_tool("list_local_conversations", {})
            assert local_list_conv.is_error is False

        logs = state_store.list_recent_audit_logs(limit=30)
        assert any(
            log.actor_open_id == "ou_member"
            and log.action == "send_to_local_conversation"
            and log.status == "denied"
            for log in logs
        )


# ---------------------------------------------------------------------------
# 4. Slash Commands RBAC Gating, Approval Protection & Live `/role`/`/group`
# ---------------------------------------------------------------------------


class TestSlashCommandsAndRuntimeRbac:
    async def test_non_admin_denied_admin_commands_turn_cancel_and_approvals(
        self,
        test_settings: Settings,
        state_store: StateStore,
    ) -> None:
        settings = test_settings.model_copy(
            update={
                "feishu": FeishuConfig(
                    allowed_open_ids=["ou_owner_1"],
                    allow_group_at=True,
                    require_group_mention=True,
                    card_update_interval_seconds=0.2,
                    groups={
                        "oc_team_1": GroupPolicyConfig(
                            allow_all_members=True,
                            default_member_role="member",
                            session_scope="chat",
                            blocked_open_ids=["ou_blocked_1"],
                        )
                    },
                )
            }
        )
        client = _GroupFakeFeishuClient(
            bot_open_id="ou_bot_1",
            bot_name="HelperBot",
            user_names={"ou_owner_1": "Owner", "ou_alice": "Alice"},
        )
        turn_started = asyncio.Event()
        release_turn = asyncio.Event()

        async def _blocking_handler(**kwargs: Any) -> AgyTurnResult:
            turn_started.set()
            await asyncio.wait_for(release_turn.wait(), timeout=5.0)
            return AgyTurnResult(conversation_id="conv_adm", status="SUCCESS", response="admin done")

        runner = _RecordingRunner(_blocking_handler)
        docs = _RbacFakeDocsService(settings)
        orch = BridgeOrchestrator(settings, client, docs, runner, state_store)
        await orch.start()
        try:
            bot_mention = [{"key": "@_user_1", "name": "HelperBot", "open_id": "ou_bot_1"}]

            # 1. Blocked member in configured group -> polite refusal, 0 agy calls
            await orch.handle_message(
                _make_group_msg(
                    event_id="e_blk",
                    message_id="om_blk",
                    sender_open_id="ou_blocked_1",
                    text="@_user_1 hello",
                    mentions=bot_mention,
                )
            )
            assert len(runner.calls) == 0
            assert len(client.sent_messages) == 1
            assert "暂未获得本群" in client.sent_messages[-1]["text"]

            # 2. Non-admin member denied on all privileged slash commands
            for idx, cmd_text in enumerate(
                [
                    "/cwd",
                    "/ws",
                    "/model",
                    "/account",
                    "/autoapprove on",
                    "/reset",
                    "/compact",
                    "/doc",
                    "/role",
                    "/members",
                    "/group",
                    "/goal 5m test",
                    "/swarm audit",
                    "/conv list",
                ]
            ):
                await orch.handle_message(
                    _make_group_msg(
                        event_id=f"e_deny_{idx}",
                        message_id=f"om_deny_{idx}",
                        sender_open_id="ou_alice",
                        text=f"@_user_1 {cmd_text}",
                        mentions=bot_mention,
                    )
                )
                last_card = client.sent_messages[-1]["card"]
                assert "权限不足" in _card_title(last_card), f"{cmd_text} should be denied for member"

            # 3. Non-admin CAN run /help and /menu (gets member-safe menu without admin buttons)
            await orch.handle_message(
                _make_group_msg(
                    event_id="e_mem_menu",
                    message_id="om_mem_menu",
                    sender_open_id="ou_alice",
                    text="@_user_1 /",
                    mentions=bot_mention,
                )
            )
            mem_menu = client.sent_messages[-1]["card"]
            mem_cmds = {v.get("menu_cmd") for v in _collect_button_values(mem_menu)}
            assert {"status", "context", "queue", "help"} <= mem_cmds
            assert "group" not in mem_cmds
            assert "role" not in mem_cmds
            assert "account" not in mem_cmds

            # 4. Non-admin CANNOT approve high-risk doc approval card (direct or callback)
            apr = state_store.create_pending_approval(
                chat_id="oc_team_1",
                requester_open_id="ou_owner_1",
                action_type="delete_blocks",
                document_id="doxcnDiary123",
                doc_label="Team Notes",
                summary="Delete block",
                preview_before="x",
                preview_after="",
                payload={"block_ids": ["blk_1"]},
            )
            with pytest.raises(ApprovalForbiddenError):
                await orch.resolve_approval(apr.approval_id, "ou_alice", "approve")
            cb_res = orch.handle_card_action_sync(
                CardActionEvent(
                    operator_open_id="ou_alice",
                    chat_id="oc_team_1",
                    action_value={"action": "approve", "approval_id": apr.approval_id},
                )
            )
            assert cb_res["toast"]["type"] == "error"
            assert len(docs.executed_approvals) == 0

            # 5. Non-admin CANNOT /cancel or /now interrupt an admin's running turn
            adm_task = asyncio.create_task(
                orch.handle_message(
                    _make_group_msg(
                        event_id="e_adm_run",
                        message_id="om_adm_run",
                        sender_open_id="ou_owner_1",
                        text="@_user_1 long admin task",
                        mentions=bot_mention,
                    )
                )
            )
            await asyncio.wait_for(turn_started.wait(), timeout=3.0)

            await orch.handle_message(
                _make_group_msg(
                    event_id="e_alice_cancel",
                    message_id="om_alice_cancel",
                    sender_open_id="ou_alice",
                    text="@_user_1 /cancel",
                    mentions=bot_mention,
                )
            )
            assert "权限不足" in _card_title(client.sent_messages[-1]["card"])

            await orch.handle_message(
                _make_group_msg(
                    event_id="e_alice_now",
                    message_id="om_alice_now",
                    sender_open_id="ou_alice",
                    text="@_user_1 /now hijack admin turn",
                    mentions=bot_mention,
                )
            )
            assert "无权打断" in _card_title(client.sent_messages[-1]["card"])
            assert not adm_task.done()

            release_turn.set()
            await asyncio.wait_for(adm_task, timeout=3.0)
        finally:
            await orch.stop()

    async def test_admin_live_text_commands_role_and_group(
        self,
        test_settings: Settings,
        state_store: StateStore,
    ) -> None:
        settings = test_settings.model_copy(
            update={
                "feishu": FeishuConfig(
                    allowed_open_ids=["ou_owner_1"],
                    allow_group_at=True,
                    require_group_mention=True,
                    card_update_interval_seconds=0.2,
                )
            }
        )
        client = _GroupFakeFeishuClient(
            bot_open_id="ou_bot_1",
            bot_name="HelperBot",
            user_names={"ou_owner_1": "Owner", "ou_alice": "Alice"},
        )
        runner = _RecordingRunner()
        docs = _RbacFakeDocsService(settings)
        orch = BridgeOrchestrator(settings, client, docs, runner, state_store)
        await orch.start()
        try:
            bot_mention = [{"key": "@_user_1", "name": "HelperBot", "open_id": "ou_bot_1"}]

            # `/group open on`, `/group scope chat`, `/group default readonly`
            for idx, cmd in enumerate(
                ["/group open on", "/group scope chat", "/group default readonly", "/group context off"]
            ):
                await orch.handle_message(
                    _make_group_msg(
                        event_id=f"e_grp_{idx}",
                        message_id=f"om_grp_{idx}",
                        sender_open_id="ou_owner_1",
                        text=f"@_user_1 {cmd}",
                        mentions=bot_mention,
                    )
                )
                assert "群组策略配置" in _card_title(client.sent_messages[-1]["card"])

            rt = state_store.get_group_policy_override("oc_team_1")
            assert rt["allow_all_members"] is True
            assert rt["session_scope"] == "chat"
            assert rt["default_member_role"] == "readonly"
            assert rt["context_enabled"] is False

            # `/role @Alice trusted_member` using mention resolution
            await orch.handle_message(
                _make_group_msg(
                    event_id="e_role_1",
                    message_id="om_role_1",
                    sender_open_id="ou_owner_1",
                    text="@_user_1 /role @_user_2 trusted_member",
                    mentions=[
                        {"key": "@_user_1", "name": "HelperBot", "open_id": "ou_bot_1"},
                        {"key": "@_user_2", "name": "Alice", "open_id": "ou_alice"},
                    ],
                )
            )
            assert "成员权限 · Alice" in _card_title(client.sent_messages[-1]["card"])
            p_alice = orch._resolve_member_permissions("ou_alice", chat_id="oc_team_1", chat_type="group")
            assert p_alice is not None
            assert p_alice.role == "trusted_member"
            assert p_alice.can_use_local_files is True
            assert p_alice.can_write_feishu_docs is False

            # `/role @Alice +docs_write -cmd`
            await orch.handle_message(
                _make_group_msg(
                    event_id="e_role_2",
                    message_id="om_role_2",
                    sender_open_id="ou_owner_1",
                    text="@_user_1 /role @_user_2 +docs_write -cmd",
                    mentions=[
                        {"key": "@_user_1", "name": "HelperBot", "open_id": "ou_bot_1"},
                        {"key": "@_user_2", "name": "Alice", "open_id": "ou_alice"},
                    ],
                )
            )
            p_alice2 = orch._resolve_member_permissions("ou_alice", chat_id="oc_team_1", chat_type="group")
            assert p_alice2 is not None
            assert p_alice2.can_write_feishu_docs is True
            assert p_alice2.can_run_commands is False

            # Super-admin cannot be demoted via `/role`
            await orch.handle_message(
                _make_group_msg(
                    event_id="e_role_super",
                    message_id="om_role_super",
                    sender_open_id="ou_owner_1",
                    text="@_user_1 /role ou_owner_1 member",
                    mentions=bot_mention,
                )
            )
            assert "权限修改失败" in _card_title(client.sent_messages[-1]["card"]) or "角色修改失败" in _card_title(
                client.sent_messages[-1]["card"]
            )
        finally:
            await orch.stop()


# ---------------------------------------------------------------------------
# 5. Interactive Card 2.0 `/` Menu + `/group` + `/role` Callbacks & Security
# ---------------------------------------------------------------------------


class TestInteractiveGroupAndRoleCards:
    async def test_menu_group_role_cards_callbacks_and_non_admin_rejection(
        self,
        test_settings: Settings,
        state_store: StateStore,
    ) -> None:
        settings = test_settings.model_copy(
            update={
                "feishu": FeishuConfig(
                    allowed_open_ids=["ou_owner_1"],
                    allow_group_at=True,
                    require_group_mention=True,
                    card_update_interval_seconds=0.2,
                    groups={
                        "oc_team_1": GroupPolicyConfig(
                            name="Dev Group",
                            allow_all_members=False,
                            default_member_role="member",
                            session_scope="chat",
                            admins=["ou_grp_admin"],
                            members={"ou_alice": MemberConfig(role="member", display_name="Alice")},
                        )
                    },
                )
            }
        )
        client = _GroupFakeFeishuClient(
            bot_open_id="ou_bot_1",
            bot_name="HelperBot",
            user_names={"ou_owner_1": "Owner", "ou_alice": "Alice", "ou_bob": "Bob"},
        )
        runner = _RecordingRunner()
        docs = _RbacFakeDocsService(settings)
        orch = BridgeOrchestrator(settings, client, docs, runner, state_store)
        await orch.start()
        try:
            # Seed a recent group speaker (Bob) via silent group capture
            await orch.handle_message(
                _make_group_msg(
                    event_id="e_sp_bob",
                    message_id="om_sp_bob",
                    sender_open_id="ou_bob",
                    text="大家好我是 Bob",
                    created_at_ms=1700000001000,
                )
            )
            assert len(runner.calls) == 0

            # 1. Admin opens `/` menu in group -> includes `group` and `role` buttons!
            await orch.handle_message(
                _make_group_msg(
                    event_id="e_menu_adm",
                    message_id="om_menu_adm",
                    sender_open_id="ou_owner_1",
                    text="@_user_1 /",
                    mentions=[{"key": "@_user_1", "name": "HelperBot", "open_id": "ou_bot_1"}],
                )
            )
            menu_card = client.sent_messages[-1]["card"]
            menu_vals = _collect_button_values(menu_card)
            group_btn = next(v for v in menu_vals if v.get("menu_cmd") == "group")
            role_btn = next(v for v in menu_vals if v.get("menu_cmd") == "role")
            assert group_btn["action"] == "menu_exec"
            assert role_btn["action"] == "menu_exec"

            # 2. Click `group` button -> opens `/group` policy card with back button
            res_grp = orch.handle_card_action_sync(
                CardActionEvent(
                    operator_open_id="ou_owner_1",
                    open_message_id="om_card_menu",
                    action_value=group_btn,
                )
            )
            grp_card = res_grp["card"]["data"]
            assert "群组策略配置" in _card_title(grp_card)
            grp_vals = _collect_button_values(grp_card)
            assert any(v.get("action") == "menu_back" for v in grp_vals)

            # 3. Click toggles on `/group` card -> SQLite persisted & card patched in-place
            toggle_open = next(
                v for v in grp_vals if v.get("action") == "group_toggle" and v.get("field") == "allow_all_members"
            )
            res_open = orch.handle_card_action_sync(
                CardActionEvent(operator_open_id="ou_owner_1", action_value=toggle_open)
            )
            assert res_open["toast"]["type"] == "success"
            assert state_store.get_group_policy_override("oc_team_1")["allow_all_members"] is True
            assert "全员可 @" in _card_md(res_open["card"]["data"])

            toggle_ctx = next(
                v for v in grp_vals if v.get("action") == "group_toggle" and v.get("field") == "context_enabled"
            )
            res_ctx = orch.handle_card_action_sync(
                CardActionEvent(operator_open_id="ou_owner_1", action_value=toggle_ctx)
            )
            assert res_ctx["toast"]["type"] == "success"
            assert state_store.get_group_policy_override("oc_team_1")["context_enabled"] is False

            toggle_scope = next(
                v for v in grp_vals if v.get("action") == "group_toggle" and v.get("field") == "session_scope"
            )
            res_scope = orch.handle_card_action_sync(
                CardActionEvent(operator_open_id="ou_owner_1", action_value=toggle_scope)
            )
            assert res_scope["toast"]["type"] == "success"
            assert state_store.get_group_policy_override("oc_team_1")["session_scope"] == "thread"

            def_ro_btn = next(
                v for v in grp_vals if v.get("action") == "group_default_role" and v.get("role") == "readonly"
            )
            res_def = orch.handle_card_action_sync(
                CardActionEvent(operator_open_id="ou_owner_1", action_value=def_ro_btn)
            )
            assert res_def["toast"]["type"] == "success"
            assert state_store.get_group_policy_override("oc_team_1")["default_member_role"] == "readonly"

            # 4. Click `role_list` from `/group` card -> shows configured members + recent speaker Bob!
            role_list_btn = next(v for v in grp_vals if v.get("action") == "role_list")
            res_roles = orch.handle_card_action_sync(
                CardActionEvent(operator_open_id="ou_owner_1", action_value=role_list_btn)
            )
            roles_card = res_roles["card"]["data"]
            assert "群成员与权限管理" in _card_title(roles_card)
            roles_vals = _collect_button_values(roles_card)
            bob_open_btn = next(
                v for v in roles_vals
                if v.get("action") == "role_open_member" and v.get("target_open_id") == "ou_bob"
            )

            # 5. Click Bob -> opens per-member capability card, click preset + fine-grained toggles
            res_bob = orch.handle_card_action_sync(
                CardActionEvent(operator_open_id="ou_owner_1", action_value=bob_open_btn)
            )
            bob_card = res_bob["card"]["data"]
            assert "成员权限 · Bob" in _card_title(bob_card)
            bob_vals = _collect_button_values(bob_card)

            set_trusted = next(
                v for v in bob_vals if v.get("action") == "role_set_preset" and v.get("preset") == "trusted_member"
            )
            res_tm = orch.handle_card_action_sync(
                CardActionEvent(operator_open_id="ou_owner_1", action_value=set_trusted)
            )
            assert res_tm["toast"]["type"] == "success"
            p_bob = orch._resolve_member_permissions("ou_bob", chat_id="oc_team_1", chat_type="group")
            assert p_bob is not None and p_bob.role == "trusted_member"
            assert p_bob.can_write_feishu_docs is False
            assert p_bob.can_run_commands is True

            toggle_docs_w = next(
                v for v in bob_vals
                if v.get("action") == "role_toggle_cap" and v.get("capability") == "can_write_feishu_docs"
            )
            res_dw = orch.handle_card_action_sync(
                CardActionEvent(operator_open_id="ou_owner_1", action_value=toggle_docs_w)
            )
            assert res_dw["toast"]["type"] == "success"
            p_bob2 = orch._resolve_member_permissions("ou_bob", chat_id="oc_team_1", chat_type="group")
            assert p_bob2 is not None and p_bob2.can_write_feishu_docs is True

            toggle_cmd = next(
                v for v in bob_vals
                if v.get("action") == "role_toggle_cap" and v.get("capability") == "can_run_commands"
            )
            res_cmd = orch.handle_card_action_sync(
                CardActionEvent(operator_open_id="ou_owner_1", action_value=toggle_cmd)
            )
            assert res_cmd["toast"]["type"] == "success"
            p_bob3 = orch._resolve_member_permissions("ou_bob", chat_id="oc_team_1", chat_type="group")
            assert p_bob3 is not None and p_bob3.can_run_commands is False

            # 6. SECURITY: Non-admin (Alice) clicking ANY /group or /role button -> rejected, ZERO DB mutation!
            before_override = state_store.get_group_policy_override("oc_team_1")
            for malicious_payload in (
                toggle_open,
                def_ro_btn,
                bob_open_btn,
                set_trusted,
                toggle_docs_w,
            ):
                rej = orch.handle_card_action_sync(
                    CardActionEvent(operator_open_id="ou_alice", action_value=malicious_payload)
                )
                assert rej["toast"]["type"] == "error"
                assert "仅管理员" in rej["toast"]["content"]
                assert "card" not in rej
            assert state_store.get_group_policy_override("oc_team_1") == before_override

            # 7. SECURITY: Group admin cannot demote/block global super-admin or self-demote!
            demote_super = orch.handle_card_action_sync(
                CardActionEvent(
                    operator_open_id="ou_grp_admin",
                    action_value={
                        "action": "role_set_preset",
                        "chat_id": "oc_team_1",
                        "target_open_id": "ou_owner_1",
                        "preset": "block",
                    },
                )
            )
            assert demote_super["toast"]["type"] == "error"
            assert "超级管理员" in demote_super["toast"]["content"]

            self_demote = orch.handle_card_action_sync(
                CardActionEvent(
                    operator_open_id="ou_grp_admin",
                    action_value={
                        "action": "role_set_preset",
                        "chat_id": "oc_team_1",
                        "target_open_id": "ou_grp_admin",
                        "preset": "member",
                    },
                )
            )
            assert self_demote["toast"]["type"] == "error"
            assert "误锁" in self_demote["toast"]["content"]
            assert state_store.get_group_policy_override("oc_team_1") == before_override
        finally:
            await orch.stop()
