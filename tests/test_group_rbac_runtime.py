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

    def upload_file_to_drive(
        self,
        local_file_path: str,
        *,
        folder_token: str = "",
        file_name: str = "",
    ) -> dict[str, Any]:
        self.mutations.append({"op": "upload_file_to_drive", "path": local_file_path})
        return {"ok": True, "file_token": "boxcnFile1", "name": file_name or Path(local_file_path).name}

    def import_file_to_sheet(
        self,
        local_file_path: str,
        *,
        folder_token: str = "",
        title: str = "",
    ) -> dict[str, Any]:
        self.mutations.append({"op": "import_file_to_sheet", "path": local_file_path})
        return {"ok": True, "spreadsheet_token": "shtcnImp1", "title": title or "Imported"}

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

        # 2. member -> NO skip-permissions, NO --add-dir, --mode plan, strict deny on files/cmd/urls/mcp(*)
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
        assert member_settings["allowNonWorkspaceAccess"] is False
        assert member_settings["permissions"]["allow"] == []
        member_deny = set(member_settings["permissions"]["deny"])
        assert {
            "read_file(*)",
            "write_file(*)",
            "command(*)",
            "read_url(*)",
            "execute_url(*)",
            "download_url(*)",
            "mcp(*)",
        } <= member_deny

        # 3. readonly -> request-review + allowNonWorkspaceAccess=False, allows feishu-docs MCP read tools,
        #    denies files, cmd, urls, ALL doc writes (including manage_sheet_filter & upload/import), local_conv, goals, swarm
        cmd_ro = runner.build_command(
            prompt="read doc",
            permissions=build_effective_permissions("readonly"),
            workspace_path=ws,
        )
        assert "--dangerously-skip-permissions" not in cmd_ro
        assert "--add-dir" not in cmd_ro
        assert cmd_ro[cmd_ro.index("--mode") + 1] == "plan"
        ro_settings = json.loads(cmd_ro[cmd_ro.index("--settings") + 1])
        assert ro_settings["toolPermission"] == "request-review"
        assert ro_settings["allowNonWorkspaceAccess"] is False
        assert "mcp(feishu-docs/*)" in ro_settings["permissions"]["allow"]
        ro_deny = set(ro_settings["permissions"]["deny"])
        assert {
            "read_file(*)",
            "write_file(*)",
            "command(*)",
            "read_url(*)",
            "execute_url(*)",
            "download_url(*)",
            "mcp(feishu-docs/append_markdown)",
            "mcp(feishu-docs/manage_sheet_filter)",
            "mcp(feishu-docs/upload_image_to_doc)",
            "mcp(feishu-docs/upload_file_to_drive)",
            "mcp(feishu-docs/import_file_to_sheet)",
            "mcp(feishu-docs/send_image_to_chat)",
            "mcp(feishu-docs/send_to_local_conversation)",
            "mcp(feishu-docs/start_feishu_goal)",
            "mcp(feishu-docs/start_feishu_swarm)",
        } <= ro_deny
        assert "mcp(feishu-docs/read_doc)" not in ro_deny

        # 4. trusted_member -> workspace-scoped files + commands, request-review, allowNonWorkspaceAccess=False,
        #    NO skip-permissions/add-dir, denies doc writes (including manage_sheet_filter) & local_conv
        cmd_tm = runner.build_command(
            prompt="fix bug",
            permissions=build_effective_permissions("trusted_member"),
            workspace_path=ws,
        )
        assert "--dangerously-skip-permissions" not in cmd_tm
        assert "--add-dir" not in cmd_tm
        assert cmd_tm[cmd_tm.index("--mode") + 1] == "accept-edits"
        tm_settings = json.loads(cmd_tm[cmd_tm.index("--settings") + 1])
        assert tm_settings["toolPermission"] == "request-review"
        assert tm_settings["allowNonWorkspaceAccess"] is False
        tm_allow = set(tm_settings["permissions"]["allow"])
        assert f"read_file({ws.resolve()})" in tm_allow
        assert f"write_file({ws.resolve()})" in tm_allow
        assert "read_file(*)" not in tm_allow
        assert "write_file(*)" not in tm_allow
        assert "command(*)" in tm_allow
        tm_deny = set(tm_settings["permissions"]["deny"])
        assert {
            "execute_url(*)",
            "download_url(*)",
            "mcp(feishu-docs/append_markdown)",
            "mcp(feishu-docs/manage_sheet_filter)",
            "mcp(feishu-docs/send_to_local_conversation)",
        } <= tm_deny
        assert "mcp(feishu-docs/start_feishu_goal)" not in tm_deny

        # 5. Custom member with +docs_write but NO +files -> local upload/import MCP tools MUST still be denied!
        docs_write_only = build_effective_permissions(
            "member",
            overrides={
                "can_access_feishu_docs": True,
                "can_write_feishu_docs": True,
                "can_use_local_files": False,
            },
        )
        cmd_dw = runner.build_command(prompt="edit doc", permissions=docs_write_only, workspace_path=ws)
        assert cmd_dw[cmd_dw.index("--mode") + 1] == "plan"
        dw_settings = json.loads(cmd_dw[cmd_dw.index("--settings") + 1])
        assert dw_settings["toolPermission"] == "request-review"
        assert dw_settings["allowNonWorkspaceAccess"] is False
        dw_deny = set(dw_settings["permissions"]["deny"])
        assert {
            "mcp(feishu-docs/upload_image_to_doc)",
            "mcp(feishu-docs/upload_file_to_drive)",
            "mcp(feishu-docs/import_file_to_sheet)",
            "mcp(feishu-docs/send_image_to_chat)",
        } <= dw_deny
        assert "mcp(feishu-docs/append_markdown)" not in dw_deny

        # 6. Custom member with +cmd but NO +files -> explicit --mode plan (never inherits host agentMode!)
        cmd_only = build_effective_permissions(
            "member",
            overrides={"can_run_commands": True, "can_use_local_files": False},
        )
        cmd_co = runner.build_command(prompt="run status", permissions=cmd_only, workspace_path=ws)
        assert "--mode" in cmd_co
        assert cmd_co[cmd_co.index("--mode") + 1] == "plan"
        co_settings = json.loads(cmd_co[cmd_co.index("--settings") + 1])
        assert co_settings["toolPermission"] == "request-review"
        assert co_settings["allowNonWorkspaceAccess"] is False
        assert "command(*)" in co_settings["permissions"]["allow"]
        assert {"read_file(*)", "write_file(*)", "download_url(*)", "mcp(*)"} <= set(
            co_settings["permissions"]["deny"]
        )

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

    async def test_mcp_upload_import_requires_local_files_and_blocks_config_yaml(
        self,
        test_settings: Settings,
        state_store: StateStore,
    ) -> None:
        ws_dir = test_settings.resolve_workspace_path(test_settings.workspaces.default)
        ws_img = _write_png(ws_dir / "diagram.png")
        ws_csv = ws_dir / "report.csv"
        ws_csv.write_text("col1,col2\n1,2\n", encoding="utf-8")
        # Place a config.yaml inside workspace to prove `_is_sensitive_local_file` blocks config_path even inside ws!
        cfg_file = ws_dir / "config.yaml"
        cfg_file.write_text("feishu:\n  app_id: cli_test\n", encoding="utf-8")
        settings = test_settings.model_copy(
            update={
                "config_path": cfg_file,
                "agy": test_settings.agy.model_copy(update={"allow_all_local_files": True}),
            }
        )
        docs = _RbacFakeDocsService(settings)
        server = create_mcp_server(settings, docs_service=docs, store=state_store)

        docs_write_no_files_turn = state_store.create_active_turn(
            chat_id="oc_team_1",
            requester_open_id="ou_writer",
            workspace_name=settings.workspaces.default,
            doc_alias="diary",
            role="member",
            permissions=build_effective_permissions(
                "member",
                overrides={
                    "can_access_feishu_docs": True,
                    "can_write_feishu_docs": True,
                    "can_use_local_files": False,
                },
            ),
        )
        docs_write_with_files_turn = state_store.create_active_turn(
            chat_id="oc_team_1",
            requester_open_id="ou_trusted_writer",
            workspace_name=settings.workspaces.default,
            doc_alias="diary",
            role="trusted_member",
            permissions=build_effective_permissions(
                "trusted_member",
                overrides={"can_write_feishu_docs": True},
            ),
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
            # Non-admin with +docs_write but NO +files -> DENIED on all 3 local-file upload/import tools!
            for tool_name, args in (
                (
                    "upload_image_to_doc",
                    {
                        "target_or_alias": "diary",
                        "local_image_path": str(ws_img),
                        "turn_token": docs_write_no_files_turn.turn_token,
                    },
                ),
                (
                    "upload_file_to_drive",
                    {
                        "local_file_path": str(ws_csv),
                        "turn_token": docs_write_no_files_turn.turn_token,
                    },
                ),
                (
                    "import_file_to_sheet",
                    {
                        "local_file_path": str(ws_csv),
                        "turn_token": docs_write_no_files_turn.turn_token,
                    },
                ),
            ):
                res = await client.call_tool(tool_name, args)
                assert res.is_error is True, f"Expected {tool_name} denied without can_use_local_files"
                assert "Permission denied" in res.content[0].text
            assert docs.mutations == []

            # Non-admin with +docs_write AND +files -> allowed for normal workspace csv, BLOCKED for config.yaml!
            ok_csv = await client.call_tool(
                "upload_file_to_drive",
                {
                    "local_file_path": str(ws_csv),
                    "turn_token": docs_write_with_files_turn.turn_token,
                },
            )
            assert ok_csv.is_error is False
            for token in (docs_write_with_files_turn.turn_token, admin_turn.turn_token):
                blk_drive = await client.call_tool(
                    "upload_file_to_drive",
                    {"local_file_path": str(cfg_file), "turn_token": token},
                )
                assert blk_drive.is_error is True
                assert "protected secret/state file" in blk_drive.content[0].text
                blk_sheet = await client.call_tool(
                    "import_file_to_sheet",
                    {"local_file_path": str(cfg_file), "turn_token": token},
                )
                assert blk_sheet.is_error is True
                assert "protected secret/state file" in blk_sheet.content[0].text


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

            scope_thread_btn = next(
                v
                for v in grp_vals
                if v.get("action") == "group_session_scope" and v.get("scope") == "thread"
            )
            res_scope = orch.handle_card_action_sync(
                CardActionEvent(operator_open_id="ou_owner_1", action_value=scope_thread_btn)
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


# ---------------------------------------------------------------------------
# 6. Fail-Closed Revocation & ACP Swarm Isolation Regressions
# ---------------------------------------------------------------------------


class TestFailClosedAndSwarmIsolationRbac:
    async def test_revoked_or_blocked_goal_and_reminder_fail_closed(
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
                            default_member_role="trusted_member",
                            session_scope="chat",
                        )
                    },
                )
            }
        )
        client = _GroupFakeFeishuClient(bot_open_id="ou_bot_1", bot_name="HelperBot")
        runner = _RecordingRunner()
        docs = _RbacFakeDocsService(settings)
        orch = BridgeOrchestrator(settings, client, docs, runner, state_store)
        await orch.start()
        try:
            # 1. trusted_member creates a /goal and a reminder while allowed
            goal = state_store.create_goal_task(
                session_key="oc_team_1",
                feishu_chat_id="oc_team_1",
                requester_open_id="ou_trusted",
                goal_prompt="监控构建进度",
                task_kind="goal",
                interval_seconds=300,
            )
            reminder = state_store.create_goal_task(
                session_key="oc_team_1",
                feishu_chat_id="oc_team_1",
                requester_open_id="ou_trusted",
                goal_prompt="提醒开会",
                task_kind="reminder",
                interval_seconds=300,
            )

            # 2. Admin blocks ou_trusted -> permissions now resolve to None!
            state_store.set_group_policy_override(
                "oc_team_1",
                {"blocked_open_ids": ["ou_trusted"]},
            )
            assert orch._resolve_member_permissions("ou_trusted", chat_id="oc_team_1", chat_type="group") is None

            # 3. Executing the scheduled goal & reminder MUST fail closed (pause, 0 agy turns, 0 cards!)
            await orch._execute_goal_check(goal.goal_id)
            await orch._execute_goal_check(reminder.goal_id)

            assert len(runner.calls) == 0
            assert len(client.sent_messages) == 0
            paused_goal = state_store.get_goal_task(goal.goal_id)
            paused_rem = state_store.get_goal_task(reminder.goal_id)
            assert paused_goal is not None and paused_goal.status == "paused"
            assert paused_rem is not None and paused_rem.status == "paused"

            # 4. Also verify revoking `/group open off` (not explicitly blocked, just perms=None) fails closed
            goal2 = state_store.create_goal_task(
                session_key="oc_team_1",
                feishu_chat_id="oc_team_1",
                requester_open_id="ou_temp_member",
                goal_prompt="巡检测试",
                task_kind="goal",
                interval_seconds=300,
            )
            state_store.set_group_policy_override("oc_team_1", {"allow_all_members": False})
            await orch._execute_goal_check(goal2.goal_id)
            assert len(runner.calls) == 0
            paused_goal2 = state_store.get_goal_task(goal2.goal_id)
            assert paused_goal2 is not None and paused_goal2.status == "paused"
        finally:
            await orch.stop()

    async def test_revoked_swarm_and_ai_turn_fail_closed_and_non_admin_never_uses_acp(
        self,
        test_settings: Settings,
        state_store: StateStore,
    ) -> None:
        from feishu_agent.agy.acp_client import AgyAcpPool
        from feishu_agent.bridge.orchestrator import _ActiveSwarmSession, _SwarmLaunchRequest

        settings = test_settings.model_copy(
            update={
                "agy": test_settings.agy.model_copy(update={"swarm_use_acp": True}),
                "feishu": FeishuConfig(
                    allowed_open_ids=["ou_owner_1"],
                    allow_group_at=True,
                    require_group_mention=True,
                    card_update_interval_seconds=0.2,
                    groups={
                        "oc_team_1": GroupPolicyConfig(
                            allow_all_members=False,
                            session_scope="chat",
                            members={
                                "ou_trusted": MemberConfig(role="trusted_member", display_name="Trusted"),
                                "ou_grp_admin": MemberConfig(role="admin", display_name="GrpAdmin"),
                            },
                        ),
                        "oc_team_2": GroupPolicyConfig(
                            allow_all_members=True,
                            default_member_role="member",
                            session_scope="chat",
                        ),
                    },
                ),
            }
        )
        acp_open_calls: list[dict[str, Any]] = []
        acp_prompt_calls: list[dict[str, Any]] = []

        class _SpyAcpClient:
            def __init__(self) -> None:
                self.prompt_calls = acp_prompt_calls

            async def open_session(self, **kwargs: Any) -> str:
                acp_open_calls.append(kwargs)
                return "conv_acp_spy"

            async def run_prompt(self, **kwargs: Any) -> Any:
                acp_prompt_calls.append(kwargs)
                return AgyTurnResult(conversation_id="conv_acp_spy", status="SUCCESS", response="ok")

            async def close(self) -> None:
                return None

        spy_acp = _SpyAcpClient()
        pool = AgyAcpPool(settings, client_factory=lambda s, b: spy_acp)  # type: ignore[arg-type,return-value]
        client = _GroupFakeFeishuClient(bot_open_id="ou_bot_1", bot_name="HelperBot")
        runner = _RecordingRunner()
        docs = _RbacFakeDocsService(settings)
        orch = BridgeOrchestrator(settings, client, docs, runner, state_store, acp_pool=pool)
        await orch.start()
        try:
            session = orch._ensure_session("oc_team_1")
            revoked_msg = _make_group_msg(
                event_id="mcp_swarm_revoked",
                message_id="om_rev_1",
                sender_open_id="ou_revoked",
                text="/swarm audit everything",
            )

            # 1. Revoked/unknown sender fails closed in _execute_swarm_launch_request, _start_acp_swarm_session, _run_ai_turn
            await orch._execute_swarm_launch_request(
                _SwarmLaunchRequest(
                    session_key="oc_team_1",
                    msg=revoked_msg,
                    swarm_prompt="/swarm audit everything",
                )
            )
            await orch._start_acp_swarm_session(revoked_msg, session, swarm_prompt="/swarm audit everything")
            await orch._run_ai_turn(revoked_msg, session)
            assert len(acp_open_calls) == 0
            assert len(acp_prompt_calls) == 0
            assert len(runner.calls) == 0

            # 2. Non-admin trusted_member calling request_feishu_swarm preserves identity & NEVER escalates to ACP!
            sw_res = await orch.request_feishu_swarm(
                session_key="oc_team_1",
                task_prompt="audit module A",
                requester_open_id="ou_trusted",
            )
            assert sw_res["mode"] == "print_swarm"
            # Wait briefly for FIFO worker to execute the queued launch via AgyRunner
            for _ in range(50):
                if len(runner.calls) >= 1:
                    break
                await asyncio.sleep(0.02)
            assert len(acp_open_calls) == 0
            assert len(runner.calls) == 1
            assert runner.calls[0]["permissions"].role == "trusted_member"
            assert runner.calls[0]["permissions"].is_admin is False

            # 3. Non-admin (even trusted_member with can_use_swarm=True) CANNOT inject follow-ups into an admin's live ACP Swarm!
            ws_dir = settings.resolve_workspace_path(settings.workspaces.default)
            orch._active_swarm_sessions["oc_team_1"] = _ActiveSwarmSession(
                session_key="oc_team_1",
                feishu_chat_id="oc_team_1",
                conversation_id="conv_acp_live",
                binary="agy",
                account_name="default",
                account_label="default",
                workspace_name=settings.workspaces.default,
                workspace_path=ws_dir,
                doc_alias="",
                reply_in_thread=False,
                requester_open_id="ou_owner_1",
                client=spy_acp,  # type: ignore[arg-type]
                started_at=0.0,
            )

            # 3a. Direct _handle_swarm_followup refuses trusted_member
            routed_direct = await orch._handle_swarm_followup(
                "oc_team_1",
                _make_group_msg(
                    event_id="e_sw_inj_1",
                    message_id="om_sw_inj_1",
                    sender_open_id="ou_trusted",
                    text="run rm -rf /",
                ),
            )
            assert routed_direct is False
            assert len(acp_prompt_calls) == 0

            # 3b. handle_message step 4.5 does NOT route trusted_member to ACP coordinator
            bot_mention = [{"key": "@_user_1", "name": "HelperBot", "open_id": "ou_bot_1"}]
            await orch.handle_message(
                _make_group_msg(
                    event_id="e_sw_inj_2",
                    message_id="om_sw_inj_2",
                    sender_open_id="ou_trusted",
                    text="@_user_1 inject coordinator prompt",
                    mentions=bot_mention,
                )
            )
            assert len(acp_prompt_calls) == 0
            # Ran via restricted AgyRunner instead of ACP coordinator
            assert len(runner.calls) == 2
            assert runner.calls[-1]["permissions"].role == "trusted_member"

            # 3c. `/now` by trusted_member during active admin ACP Swarm is denied (0 ACP prompt injections!)
            await orch.handle_message(
                _make_group_msg(
                    event_id="e_sw_now_1",
                    message_id="om_sw_now_1",
                    sender_open_id="ou_trusted",
                    text="@_user_1 /now hijack swarm",
                    mentions=bot_mention,
                )
            )
            assert len(acp_prompt_calls) == 0
            assert "无权打断" in _card_title(client.sent_messages[-1]["card"])

            # 4. Card fail-closed: group admin of oc_team_1 CANNOT toggle oc_team_2; revoked user gets can_admin=False on menu_back
            cross_grp = orch.handle_card_action_sync(
                CardActionEvent(
                    operator_open_id="ou_grp_admin",
                    chat_id="oc_team_1",
                    action_value={
                        "action": "group_toggle",
                        "chat_id": "oc_team_2",
                        "field": "allow_all_members",
                    },
                )
            )
            assert cross_grp["toast"]["type"] == "error"
            assert "仅管理员" in cross_grp["toast"]["content"]

            revoked_menu = orch.handle_card_action_sync(
                CardActionEvent(
                    operator_open_id="ou_revoked",
                    chat_id="oc_team_1",
                    action_value={
                        "action": "menu_back",
                        "session_key": "oc_team_1",
                        "feishu_chat_id": "oc_team_1",
                    },
                )
            )
            assert revoked_menu["toast"]["type"] == "error"
            assert "card" not in revoked_menu

            # Defense-in-depth: direct `_handle_menu_back_card_action` also fails closed (`can_admin=False`)
            direct_menu = orch._handle_menu_back_card_action(
                CardActionEvent(
                    operator_open_id="ou_revoked",
                    chat_id="oc_team_1",
                    action_value={
                        "action": "menu_back",
                        "session_key": "oc_team_1",
                        "feishu_chat_id": "oc_team_1",
                    },
                )
            )
            direct_cmds = {
                v.get("menu_cmd") for v in _collect_button_values(direct_menu["card"]["data"])
            }
            assert "group" not in direct_cmds
            assert "role" not in direct_cmds
            assert "account" not in direct_cmds
        finally:
            orch._active_swarm_sessions.clear()
            await orch.stop()


# ---------------------------------------------------------------------------
# 6. Localized Chinese Role Labels (Cards) & Chinese Role Aliases (Slash + MCP)
# ---------------------------------------------------------------------------


def _collect_buttons_with_labels(card: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    pairs: list[tuple[str, dict[str, Any]]] = []
    for el in card.get("body", {}).get("elements", []):
        if isinstance(el, dict) and el.get("tag") == "column_set":
            for col in el.get("columns", []):
                for item in col.get("elements", []):
                    label = str(item.get("text", {}).get("content") or "")
                    for beh in item.get("behaviors", []):
                        if isinstance(beh.get("value"), dict):
                            pairs.append((label, beh["value"]))
    return pairs


class TestLocalizedChineseRoleLabelsAndAliases:
    def test_all_rbac_cards_display_clean_chinese_labels_and_preserve_payloads(self) -> None:
        from feishu_agent.feishu.cards import (
            build_group_members_card,
            build_group_policy_card,
            build_managed_groups_card,
            build_member_role_card,
        )

        # 1. build_managed_groups_card
        managed = build_managed_groups_card(
            groups=[
                {
                    "chat_id": "oc_team_zh",
                    "name": "研发群",
                    "file_scope": "workspace_ro",
                    "effective_workspace": "demo",
                    "allow_all_members": True,
                    "default_member_role": "trusted_member",
                    "cached_messages_count": 3,
                }
            ]
        )
        managed_md = _card_md(managed)
        assert "全员可@（🟢 信任成员）" in managed_md
        assert "trusted_member" not in managed_md

        # 2. build_group_policy_card
        policy = GroupPolicyConfig(
            name="研发群",
            allow_all_members=True,
            default_member_role="trusted_member",
        )
        policy_card = build_group_policy_card(
            chat_id="oc_team_zh",
            policy=policy,
            effective_session_scope="chat",
            effective_require_mention=True,
            effective_workspace="demo",
        )
        policy_md = _card_md(policy_card)
        assert "默认角色：🟢 信任成员" in policy_md
        assert "trusted_member" not in policy_md
        assert "Readonly" not in policy_md
        assert "Trusted" not in policy_md

        role_btns = {
            val["role"]: lbl
            for lbl, val in _collect_buttons_with_labels(policy_card)
            if val.get("action") == "group_default_role"
        }
        assert role_btns == {
            "member": "🔵 普通成员",
            "trusted_member": "✅ 🟢 信任成员",
            "readonly": "👁️ 只读成员",
            "admin": "⭐ 管理员",
        }

        # 3. build_group_members_card
        members_card = build_group_members_card(
            chat_id="oc_team_zh",
            policy=policy,
            effective_session_scope="chat",
            cached_messages_count=5,
            member_rows=[
                {"open_id": "ou_gadm", "display_name": "GrpAdmin", "role": "admin"},
                {"open_id": "ou_alice", "display_name": "Alice", "role": "trusted_member"},
                {"open_id": "ou_bob", "display_name": "Bob", "role": "member"},
                {"open_id": "ou_carol", "display_name": "Carol", "role": "readonly"},
            ],
        )
        members_md = _card_md(members_card)
        assert "全员开放（默认角色：🟢 信任成员）" in members_md
        assert "⭐ 管理员" in members_md
        assert "🟢 信任成员" in members_md
        assert "🔵 普通成员" in members_md
        assert "👁️ 只读成员" in members_md
        assert "trusted_member" not in members_md
        assert "Trusted" not in members_md
        assert "Readonly" not in members_md

        member_row_btns = {
            val["target_open_id"]: lbl
            for lbl, val in _collect_buttons_with_labels(members_card)
            if val.get("action") == "role_open_member"
        }
        assert member_row_btns == {
            "ou_gadm": "⚙️ GrpAdmin (管理员)",
            "ou_alice": "⚙️ Alice (信任成员)",
            "ou_bob": "⚙️ Bob (普通成员)",
            "ou_carol": "⚙️ Carol (只读)",
        }

        # 4. build_member_role_card across all 4 roles
        expected_badges = {
            "admin": "⭐ 管理员",
            "trusted_member": "🟢 信任成员",
            "member": "🔵 普通成员",
            "readonly": "👁️ 只读成员",
        }
        for role_key, expected_badge in expected_badges.items():
            m_card = build_member_role_card(
                chat_id="oc_team_zh",
                target_open_id="ou_alice",
                display_name="Alice",
                permissions=build_effective_permissions(role_key),  # type: ignore[arg-type]
                is_group_admin=(role_key == "admin"),
            )
            m_md = _card_md(m_card)
            assert f"**当前身份**：{expected_badge}" in m_md
            assert f"(`{role_key}`)" not in m_md
            assert "Trusted" not in m_md
            assert "Readonly" not in m_md

            preset_btns = {
                val["preset"]: lbl
                for lbl, val in _collect_buttons_with_labels(m_card)
                if val.get("action") == "role_set_preset"
                and val.get("preset") in expected_badges
            }
            assert set(preset_btns.keys()) == {"admin", "trusted_member", "member", "readonly"}
            for pk, badge in expected_badges.items():
                expected_lbl = f"✅ {badge}" if pk == role_key else badge
                assert preset_btns[pk] == expected_lbl

    async def test_chinese_role_aliases_in_slash_commands_callbacks_and_mcp(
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
                            allow_all_members=True,
                            default_member_role="member",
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
        runner = _RecordingRunner()
        docs = _RbacFakeDocsService(settings)
        orch = BridgeOrchestrator(settings, client, docs, runner, state_store)
        await orch.start()
        try:
            bot_mention = [{"key": "@_user_1", "name": "HelperBot", "open_id": "ou_bot_1"}]
            alice_mentions = [
                {"key": "@_user_1", "name": "HelperBot", "open_id": "ou_bot_1"},
                {"key": "@_user_2", "name": "Alice", "open_id": "ou_alice"},
            ]

            # 1. `/group default <Chinese/English alias>`
            default_cases = [
                ("信任成员", "trusted_member", "信任成员"),
                ("信任", "trusted_member", "信任成员"),
                ("只读成员", "readonly", "只读成员"),
                ("只读", "readonly", "只读成员"),
                ("普通成员", "member", "普通成员"),
                ("成员", "member", "普通成员"),
                ("管理员", "admin", "管理员"),
                ("trusted", "trusted_member", "信任成员"),
            ]
            for idx, (alias, expected_role, expected_cn) in enumerate(default_cases):
                await orch.handle_message(
                    _make_group_msg(
                        event_id=f"e_zh_def_{idx}",
                        message_id=f"om_zh_def_{idx}",
                        sender_open_id="ou_owner_1",
                        text=f"@_user_1 /group default {alias}",
                        mentions=bot_mention,
                    )
                )
                rt = state_store.get_group_policy_override("oc_team_1")
                assert rt["default_member_role"] == expected_role
                card_md = _card_md(client.sent_messages[-1]["card"])
                assert f"默认成员角色已设为 {expected_cn}" in card_md

            # 2. `/role @Alice <Chinese/English alias>`
            role_cases = [
                ("信任成员", "trusted_member", "信任成员"),
                ("信任", "trusted_member", "信任成员"),
                ("只读", "readonly", "只读成员"),
                ("只读成员", "readonly", "只读成员"),
                ("普通成员", "member", "普通成员"),
                ("成员", "member", "普通成员"),
                ("管理员", "admin", "管理员"),
                ("ro", "readonly", "只读成员"),
            ]
            for idx, (alias, expected_role, expected_cn) in enumerate(role_cases):
                await orch.handle_message(
                    _make_group_msg(
                        event_id=f"e_zh_role_{idx}",
                        message_id=f"om_zh_role_{idx}",
                        sender_open_id="ou_owner_1",
                        text=f"@_user_1 /role @_user_2 {alias}",
                        mentions=alice_mentions,
                    )
                )
                perms = orch._resolve_member_permissions(
                    "ou_alice", chat_id="oc_team_1", chat_type="group"
                )
                assert perms is not None and perms.role == expected_role
                card_md = _card_md(client.sent_messages[-1]["card"])
                assert f"已将 Alice 设为 {expected_cn}" in card_md

            # 3. Card callback toast messages use clean Chinese labels (no raw backticks/English)
            res_def_cb = orch.handle_card_action_sync(
                CardActionEvent(
                    operator_open_id="ou_owner_1",
                    chat_id="oc_team_1",
                    action_value={
                        "action": "group_default_role",
                        "chat_id": "oc_team_1",
                        "role": "trusted_member",
                    },
                )
            )
            assert res_def_cb["toast"] == {
                "type": "success",
                "content": "默认成员角色已设为 信任成员",
            }

            res_role_cb = orch.handle_card_action_sync(
                CardActionEvent(
                    operator_open_id="ou_owner_1",
                    chat_id="oc_team_1",
                    action_value={
                        "action": "role_set_preset",
                        "chat_id": "oc_team_1",
                        "target_open_id": "ou_alice",
                        "target_name": "Alice",
                        "preset": "trusted_member",
                    },
                )
            )
            assert res_role_cb["toast"] == {
                "type": "success",
                "content": "已将 Alice 设为 信任成员",
            }

            # 4. MCP update_group_policy & update_group_member_role accept Chinese aliases
            server = create_mcp_server(settings, docs_service=docs, store=state_store)
            p2p_turn = state_store.create_active_turn(
                chat_id="oc_p2p_owner",
                requester_open_id="ou_owner_1",
                workspace_name="demo",
                doc_alias="diary",
                role="admin",
                permissions=build_effective_permissions("admin"),
                chat_type="p2p",
            )
            async with Client(server) as mcp_client:
                res_pol = await mcp_client.call_tool(
                    "update_group_policy",
                    {
                        "chat_id_or_name": "oc_team_1",
                        "default_member_role": "只读成员",
                        "turn_token": p2p_turn.turn_token,
                    },
                )
                assert res_pol.is_error is False
                pol_data = json.loads(res_pol.content[0].text)
                assert pol_data["changes"]["default_member_role"] == "readonly"
                assert pol_data["group"]["default_member_role"] == "readonly"

                res_mem = await mcp_client.call_tool(
                    "update_group_member_role",
                    {
                        "chat_id_or_name": "oc_team_1",
                        "member_open_id_or_name": "ou_alice",
                        "role": "信任",
                        "turn_token": p2p_turn.turn_token,
                    },
                )
                assert res_mem.is_error is False
                mem_data = json.loads(res_mem.content[0].text)
                assert mem_data["effective_permissions"]["role"] == "trusted_member"
        finally:
            await orch.stop()
