"""End-to-end runtime, prompt, ACP Swarm safety, and P2P/group Card 2.0 tests for Per-Group File Access Scope."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from mcp import Client

from feishu_agent.agy.acp_client import AgyAcpPool
from feishu_agent.agy.prompt_builder import PromptBuilder
from feishu_agent.agy.runner import AgyRunner
from feishu_agent.bridge.orchestrator import (
    BridgeOrchestrator,
    _ActiveSwarmSession,
    _SwarmLaunchRequest,
)
from feishu_agent.config import (
    FeishuConfig,
    GroupPolicyConfig,
    MemberConfig,
    Settings,
    WorkspaceEntry,
    WorkspacesConfig,
)
from feishu_agent.mcp_server import create_mcp_server
from feishu_agent.models import (
    ActiveTurn,
    AgyTurnResult,
    CardActionEvent,
    EffectiveFileAccess,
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


def _collect_buttons(card: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    out: list[tuple[str, dict[str, Any]]] = []
    for el in card.get("body", {}).get("elements", []):
        if isinstance(el, dict) and el.get("tag") == "column_set":
            for col in el.get("columns", []):
                for item in col.get("elements", []):
                    label = str(item.get("text", {}).get("content") or "")
                    for beh in item.get("behaviors", []):
                        if isinstance(beh.get("value"), dict):
                            out.append((label, beh["value"]))
    return out


def _collect_button_values(card: dict[str, Any]) -> list[dict[str, Any]]:
    return [val for _, val in _collect_buttons(card)]


class _ScopeFakeFeishuClient(FakeFeishuClient):
    """Fake Feishu client supporting bot info, user display names, and joined group listing."""

    def __init__(
        self,
        *,
        bot_open_id: str = "ou_test_bot",
        bot_name: str = "TestHelperBot",
        bot_chats: list[dict[str, Any]] | None = None,
        user_names: dict[str, str] | None = None,
    ) -> None:
        super().__init__()
        self._bot_open_id = bot_open_id
        self._bot_name = bot_name
        self._bot_chats = list(bot_chats or [])
        self._user_names = dict(user_names or {})

    def get_bot_info(self) -> dict[str, Any]:
        return {"open_id": self._bot_open_id, "app_name": self._bot_name}

    def get_user_display_name(self, open_id: str) -> str | None:
        return self._user_names.get(open_id)

    def list_bot_chats(
        self,
        *,
        page_size: int = 50,
        max_pages: int = 4,
    ) -> list[dict[str, Any]]:
        return list(self._bot_chats)


class _DummyDocsService:
    def __init__(self, settings: Settings, client: Any = None) -> None:
        self.settings = settings
        self.client = client

    def list_configured_docs(self) -> list[dict[str, str]]:
        return [
            {"alias": alias, "target": entry.target, "description": entry.description}
            for alias, entry in self.settings.docs.items.items()
        ]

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


class _ScopeRecordingRunner:
    """Async AgyRunner fake capturing `file_access`, `workspace_path`, `prompt`, and active SQLite turns."""

    def __init__(self, store: StateStore) -> None:
        self.store = store
        self.calls: list[dict[str, Any]] = []
        self.active_turns_seen: list[ActiveTurn | None] = []
        self.on_turn_callback: Any = None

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
        file_access: EffectiveFileAccess | None = None,
    ) -> AgyTurnResult:
        # Extract turn_token from prompt when present so we can inspect the live ActiveTurn in SQLite
        token = ""
        for line in prompt.splitlines():
            if "Turn Token" in line and "`" in line:
                token = line.rsplit("`", 2)[1].strip()
                break
            if "Turn token (pass to MCP tools):" in line:
                token = line.split(":", 1)[1].strip()
                break
        active_turn = self.store.get_active_turn(token) if token else None
        self.active_turns_seen.append(active_turn)
        rec = {
            "prompt": prompt,
            "workspace_path": workspace_path,
            "conversation_id": conversation_id,
            "model": model,
            "allow_slash_commands": allow_slash_commands,
            "permissions": permissions,
            "file_access": file_access,
            "turn_token": token,
            "active_turn": active_turn,
        }
        self.calls.append(rec)
        if self.on_turn_callback is not None:
            await self.on_turn_callback(rec)
        return AgyTurnResult(
            conversation_id=conversation_id or f"conv_scope_{len(self.calls)}",
            status="SUCCESS",
            response=f"Done #{len(self.calls)}",
            duration_seconds=0.2,
        )


def _make_group_msg(
    *,
    event_id: str,
    message_id: str,
    text: str,
    sender_open_id: str = "ou_test_admin",
    chat_id: str = "oc_test_alpha",
    mentions: list[dict[str, Any]] | None = None,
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
        raw_content={"text": text},
        mentions=mentions
        if mentions is not None
        else [{"key": "@_user_1", "name": "TestHelperBot", "open_id": "ou_test_bot"}],
    )


def _make_p2p_msg(
    *,
    event_id: str,
    message_id: str,
    text: str,
    sender_open_id: str = "ou_test_admin",
    chat_id: str = "oc_test_p2p",
) -> IncomingMessage:
    return IncomingMessage(
        event_id=event_id,
        message_id=message_id,
        chat_id=chat_id,
        chat_type="p2p",
        sender_open_id=sender_open_id,
        sender_type="user",
        msg_type="text",
        text=text,
        raw_content={"text": text},
    )


def _build_scope_settings(
    test_settings: Settings,
    tmp_path: Path,
    *,
    groups: dict[str, GroupPolicyConfig] | None = None,
    members: dict[str, MemberConfig] | None = None,
) -> tuple[Settings, Path, Path, Path]:
    ws_default = tmp_path / "ws_default"
    ws_proj = tmp_path / "ws_proj"
    custom_dir = tmp_path / "custom_ro_dir"
    ws_default.mkdir(exist_ok=True)
    ws_proj.mkdir(exist_ok=True)
    custom_dir.mkdir(exist_ok=True)

    settings = test_settings.model_copy(
        update={
            "workspaces": WorkspacesConfig(
                default="default",
                items={
                    "default": WorkspaceEntry(path=str(ws_default), description="Default WS"),
                    "proj": WorkspaceEntry(path=str(ws_proj), description="Project WS"),
                },
            ),
            "agy": test_settings.agy.model_copy(
                update={
                    "mode": "accept-edits",
                    "sandbox": False,
                    "dangerously_skip_permissions": True,
                    "allow_all_local_files": True,
                    "swarm_use_acp": True,
                    "add_dirs": [str(tmp_path)],
                }
            ),
            "feishu": FeishuConfig(
                allowed_open_ids=["ou_test_admin"],
                allow_group_at=True,
                require_group_mention=True,
                group_session_scope="chat",
                card_update_interval_seconds=0.2,
                members=members or {},
                groups=groups or {},
            ),
        }
    )
    return settings, ws_default, ws_proj, custom_dir


# ---------------------------------------------------------------------------
# 1. Runtime Group Ceiling vs P2P Unrestricted Admin + ACP Swarm Safety
# ---------------------------------------------------------------------------


class TestGroupFileScopeRuntimeIsolation:
    async def test_group_workspace_ro_restricts_admin_and_blocks_acp_while_p2p_stays_unrestricted(
        self,
        test_settings: Settings,
        tmp_path: Path,
        state_store: StateStore,
    ) -> None:
        settings, ws_default, ws_proj, custom_dir = _build_scope_settings(
            test_settings,
            tmp_path,
            groups={
                "oc_test_alpha": GroupPolicyConfig(
                    name="Alpha Team",
                    allow_all_members=True,
                    default_member_role="member",
                    session_scope="chat",
                    workspace="proj",
                    file_scope="workspace_ro",
                    enforce_scope_for_admins=True,
                    context_enabled=True,
                    context_backfill_on_miss=False,
                ),
            },
        )
        acp_open_calls: list[dict[str, Any]] = []
        acp_prompt_calls: list[dict[str, Any]] = []

        class _SpyAcpClient:
            async def open_session(self, **kwargs: Any) -> str:
                acp_open_calls.append(kwargs)
                return "conv_acp_spy"

            async def run_prompt(self, **kwargs: Any) -> Any:
                acp_prompt_calls.append(kwargs)
                return AgyTurnResult(conversation_id="conv_acp_spy", status="SUCCESS", response="ok")

            async def close(self) -> None:
                return None

        spy_acp = _SpyAcpClient()
        acp_pool = AgyAcpPool(settings, client_factory=lambda s, b: spy_acp)  # type: ignore[arg-type,return-value]
        client = _ScopeFakeFeishuClient(
            bot_chats=[{"chat_id": "oc_test_alpha", "name": "Alpha Team"}],
            user_names={"ou_test_admin": "AdminUser", "ou_test_member": "MemberUser"},
        )
        docs = _DummyDocsService(settings, client=client)
        runner = _ScopeRecordingRunner(state_store)
        orch = BridgeOrchestrator(
            settings,
            client,
            docs,
            runner,
            state_store,
            prompt_builder=PromptBuilder(settings),
            acp_pool=acp_pool,
        )
        mcp_server = create_mcp_server(
            settings,
            docs_service=docs,  # type: ignore[arg-type]
            store=state_store,
            orchestrator=orch,
        )

        # Track live MCP invocations inside the turn (while ActiveTurn is still active in SQLite!)
        mcp_results: dict[str, Any] = {}

        async def _probe_mcp_during_turn(rec: dict[str, Any]) -> None:
            token = rec["turn_token"]
            if not token:
                return
            async with Client(mcp_server) as mcp_client:
                if rec["active_turn"] and rec["active_turn"].chat_type == "group":
                    # Group turn MUST fail closed on update_group_policy even for admin!
                    res_grp = await mcp_client.call_tool(
                        "update_group_policy",
                        {
                            "chat_id_or_name": "Alpha Team",
                            "file_scope": "unrestricted",
                            "turn_token": token,
                        },
                    )
                    mcp_results["group_mutate_error"] = res_grp.is_error
                    mcp_results["group_mutate_text"] = res_grp.content[0].text
                elif rec["active_turn"] and rec["active_turn"].chat_type == "p2p":
                    # P2P admin turn MUST succeed on update_group_policy!
                    res_p2p = await mcp_client.call_tool(
                        "update_group_policy",
                        {
                            "chat_id_or_name": "Alpha Team",
                            "file_scope": "workspace_ro",
                            "allowed_paths": [str(custom_dir)],
                            "enforce_scope_for_admins": True,
                            "default_member_can_use_local_files": True,
                            "turn_token": token,
                        },
                    )
                    mcp_results["p2p_mutate_error"] = res_p2p.is_error
                    mcp_results["p2p_mutate_text"] = res_p2p.content[0].text

        runner.on_turn_callback = _probe_mcp_during_turn

        await orch.start()
        try:
            # 1. Pre-seed group session on `default` workspace to verify group policy `workspace="proj"` overrides it
            sess = orch._ensure_session("oc_test_alpha")
            state_store.upsert_session(sess.model_copy(update={"workspace_name": "default"}))

            # 2. Admin triggers a turn inside the `workspace_ro` group
            await orch.handle_message(
                _make_group_msg(
                    event_id="ev_g1",
                    message_id="om_g1",
                    sender_open_id="ou_test_admin",
                    text="@_user_1 查看项目 README",
                )
            )
            assert len(runner.calls) == 1
            g_call = runner.calls[0]
            g_fa: EffectiveFileAccess = g_call["file_access"]
            assert g_fa is not None
            assert g_fa.scope == "workspace_ro"
            assert g_fa.enforced_by_group is True
            assert g_fa.is_group_turn is True
            assert g_fa.can_read_files is True
            assert g_fa.can_write_files is False
            assert g_fa.can_run_commands is False
            assert g_fa.restrict_to_allowed_dirs is True
            assert g_fa.primary_workspace == str(ws_proj.resolve())
            assert g_fa.allowed_dirs == [str(ws_proj.resolve())]
            assert g_call["workspace_path"].resolve() == ws_proj.resolve()

            # Verify ActiveTurn persisted chat_type, file_scope, allowed_paths
            g_turn: ActiveTurn = g_call["active_turn"]
            assert g_turn is not None
            assert g_turn.chat_type == "group"
            assert g_turn.file_scope == "workspace_ro"
            assert g_turn.allowed_paths == [str(ws_proj.resolve())]

            # Verify PromptBuilder injected <file_access_policy> and withheld unrestricted/P2P admin/local-conv hints
            g_prompt = g_call["prompt"]
            assert "<file_access_policy>" in g_prompt
            assert "workspace_ro" in g_prompt
            assert str(ws_proj.resolve()) in g_prompt
            assert "full-host local file debugging" not in g_prompt
            assert "P2P Admin Cross-Group Control Plane" not in g_prompt
            assert "send_to_local_conversation" not in g_prompt
            assert "list_local_conversations" not in g_prompt

            # Verify AgyRunner.build_command enforces strict CLI guardrails for this exact EffectiveFileAccess
            real_runner = AgyRunner(settings)
            cli_cmd = real_runner.build_command(
                prompt=g_prompt,
                workspace_path=g_call["workspace_path"],
                permissions=g_call["permissions"],
                file_access=g_fa,
            )
            assert "--dangerously-skip-permissions" not in cli_cmd
            assert "--add-dir" not in cli_cmd
            assert cli_cmd[cli_cmd.index("--mode") + 1] == "plan"
            cli_settings = json.loads(cli_cmd[cli_cmd.index("--settings") + 1])
            assert cli_settings["allowNonWorkspaceAccess"] is False
            cli_deny = set(cli_settings["permissions"]["deny"])
            assert {
                "write_file(*)",
                "command(*)",
                "execute_url(*)",
                "download_url(*)",
                "mcp(feishu-docs/upload_image_to_doc)",
                "mcp(feishu-docs/upload_file_to_drive)",
                "mcp(feishu-docs/import_file_to_sheet)",
                "mcp(feishu-docs/update_group_policy)",
                "mcp(feishu-docs/update_group_member_role)",
            } <= cli_deny

            # Verify MCP update_group_policy was DENIED during the group admin turn!
            assert mcp_results["group_mutate_error"] is True
            assert "Permission denied" in mcp_results["group_mutate_text"]

            # 3. ACP Swarm MUST NOT start or steer in the restricted group (routes to print mode / fails closed)
            await orch.handle_message(
                _make_group_msg(
                    event_id="ev_g_swarm",
                    message_id="om_g_swarm",
                    sender_open_id="ou_test_admin",
                    text="@_user_1 /swarm inspect codebase",
                )
            )
            assert len(acp_open_calls) == 0
            assert len(runner.calls) == 2
            assert runner.calls[1]["allow_slash_commands"] is True
            assert runner.calls[1]["file_access"].scope == "workspace_ro"
            assert runner.calls[1]["file_access"].enforced_by_group is True

            # Direct request_feishu_swarm also selects print_swarm
            sw_req_res = await orch.request_feishu_swarm(
                session_key="oc_test_alpha",
                task_prompt="audit docs",
                requester_open_id="ou_test_admin",
            )
            assert sw_req_res["mode"] == "print_swarm"
            for _ in range(50):
                if len(runner.calls) >= 3:
                    break
                await asyncio.sleep(0.02)
            assert len(acp_open_calls) == 0
            assert len(runner.calls) == 3

            # Direct _start_acp_swarm_session and _handle_swarm_followup MUST fail closed!
            await orch._start_acp_swarm_session(
                _make_group_msg(event_id="ev_dir_sw", message_id="om_dir_sw", text="/swarm hijack"),
                orch._ensure_session("oc_test_alpha"),
                swarm_prompt="/swarm hijack",
            )
            await orch._execute_swarm_launch_request(
                _SwarmLaunchRequest(
                    session_key="oc_test_alpha",
                    msg=_make_group_msg(event_id="ev_req_sw", message_id="om_req_sw", text="/swarm test"),
                    swarm_prompt="/swarm test",
                )
            )
            assert len(acp_open_calls) == 0

            # Even if an ACP session somehow already existed, follow-up steering is blocked!
            orch._active_swarm_sessions["oc_test_alpha"] = _ActiveSwarmSession(
                session_key="oc_test_alpha",
                feishu_chat_id="oc_test_alpha",
                conversation_id="conv_live_acp",
                binary="agy",
                account_name="default",
                account_label="default",
                workspace_name="proj",
                workspace_path=ws_proj,
                doc_alias="",
                reply_in_thread=False,
                requester_open_id="ou_test_admin",
                client=spy_acp,  # type: ignore[arg-type]
                started_at=0.0,
            )
            routed_followup = await orch._handle_swarm_followup(
                "oc_test_alpha",
                _make_group_msg(event_id="ev_fup", message_id="om_fup", text="read /etc/passwd"),
            )
            assert routed_followup is False
            assert len(acp_prompt_calls) == 0
            orch._active_swarm_sessions.clear()

            # 4. SAME admin in P2P private chat stays 100% unrestricted and invokes update_group_policy!
            await orch.handle_message(
                _make_p2p_msg(
                    event_id="ev_p2p_1",
                    message_id="om_p2p_1",
                    sender_open_id="ou_test_admin",
                    text="把 Alpha Team 限制为只能查看 custom_ro_dir 下的文件，全员可读",
                )
            )
            p2p_call = runner.calls[-1]
            p2p_fa: EffectiveFileAccess = p2p_call["file_access"]
            assert p2p_fa.scope == "unrestricted"
            assert p2p_fa.enforced_by_group is False
            assert p2p_fa.is_group_turn is False
            assert p2p_fa.can_read_files is True
            assert p2p_fa.can_write_files is True
            assert p2p_fa.can_run_commands is True
            assert p2p_call["workspace_path"].resolve() == ws_default.resolve()

            p2p_turn: ActiveTurn = p2p_call["active_turn"]
            assert p2p_turn.chat_type == "p2p"
            assert p2p_turn.file_scope == ""

            p2p_prompt = p2p_call["prompt"]
            assert "<file_access_policy>" not in p2p_prompt
            assert "full-host local file debugging" in p2p_prompt
            assert "send_to_local_conversation" in p2p_prompt
            assert "list_managed_groups" in p2p_prompt
            assert "update_group_policy" in p2p_prompt
            assert "update_group_member_role" in p2p_prompt
            assert mcp_results["p2p_mutate_error"] is False

            # 5. Next turn by a regular member in Alpha Team immediately reflects P2P's update
            #    (custom_dir allowed_paths + default_member_can_use_local_files=True, read-only!)
            runner.on_turn_callback = None
            await orch.handle_message(
                _make_group_msg(
                    event_id="ev_g_mem",
                    message_id="om_g_mem",
                    sender_open_id="ou_test_member",
                    text="@_user_1 看一下 custom_ro_dir 里的笔记",
                )
            )
            mem_call = runner.calls[-1]
            mem_fa: EffectiveFileAccess = mem_call["file_access"]
            assert mem_fa.scope == "workspace_ro"
            assert mem_fa.enforced_by_group is True
            assert mem_fa.can_read_files is True
            assert mem_fa.can_write_files is False
            assert mem_fa.can_run_commands is False
            assert mem_fa.primary_workspace == str(custom_dir.resolve())
            assert mem_fa.allowed_dirs == [str(custom_dir.resolve())]
            assert mem_call["workspace_path"].resolve() == custom_dir.resolve()
            assert mem_call["active_turn"].allowed_paths == [str(custom_dir.resolve())]

            # 6. Goal check in restricted group also enforces file_access & ActiveTurn persistence
            goal = state_store.create_goal_task(
                session_key="oc_test_alpha",
                feishu_chat_id="oc_test_alpha",
                requester_open_id="ou_test_admin",
                goal_prompt="检查目录状态",
                task_kind="goal",
                interval_seconds=300,
            )
            await orch._execute_goal_check(goal.goal_id)
            goal_call = runner.calls[-1]
            assert goal_call["file_access"].scope == "workspace_ro"
            assert goal_call["file_access"].enforced_by_group is True
            assert goal_call["workspace_path"].resolve() == custom_dir.resolve()
            assert goal_call["active_turn"].chat_type == "group"
            assert goal_call["active_turn"].file_scope == "workspace_ro"
            assert "<file_access_policy>" in goal_call["prompt"]
        finally:
            await orch.stop()


# ---------------------------------------------------------------------------
# 2. P2P Cross-Group Interactive Card 2.0 Flow & Non-Admin Callback Rejection
# ---------------------------------------------------------------------------


class TestP2pCrossGroupCardsAndCallbacks:
    async def test_p2p_menu_group_cards_inplace_updates_and_non_admin_rejection(
        self,
        test_settings: Settings,
        tmp_path: Path,
        state_store: StateStore,
    ) -> None:
        settings, _ws_default, _ws_proj, _custom_dir = _build_scope_settings(
            test_settings,
            tmp_path,
            groups={
                "oc_test_alpha": GroupPolicyConfig(
                    name="Alpha Team",
                    allow_all_members=True,
                    default_member_role="member",
                    session_scope="chat",
                    admins=["ou_alpha_admin"],
                    members={"ou_member_1": MemberConfig(role="member", display_name="MemberOne")},
                ),
                "oc_test_beta": GroupPolicyConfig(
                    name="Beta Ops",
                    allow_all_members=False,
                    session_scope="chat",
                    file_scope="none",
                ),
            },
        )
        # Seed a third group known only via SQLite group_messages + a fourth via list_bot_chats
        state_store.record_group_message(
            chat_id="oc_test_sqlite",
            message_id="om_sql_1",
            sender_open_id="ou_member_1",
            sender_name="MemberOne",
            content="hello from sqlite group",
            created_at_ms=1700000001000,
        )
        client = _ScopeFakeFeishuClient(
            bot_chats=[
                {"chat_id": "oc_test_alpha", "name": "Alpha Team"},
                {"chat_id": "oc_test_botapi", "name": "Bot API Group"},
            ],
            user_names={"ou_test_admin": "SuperAdmin", "ou_member_1": "MemberOne"},
        )
        docs = _DummyDocsService(settings)
        runner = _ScopeRecordingRunner(state_store)
        orch = BridgeOrchestrator(settings, client, docs, runner, state_store)
        await orch.start()
        try:
            # 1. Admin opens `/` command menu in P2P -> MUST show ⚙️ 群管理 (/group) button!
            await orch.handle_message(
                _make_p2p_msg(event_id="ev_p_menu", message_id="om_p_menu", text="/")
            )
            p2p_menu = client.sent_messages[-1]["card"]
            menu_btns = _collect_buttons(p2p_menu)
            group_menu_entry = next(
                (lbl, val) for lbl, val in menu_btns if val.get("menu_cmd") == "group"
            )
            assert "群管理" in group_menu_entry[0]
            assert group_menu_entry[1].get("from_p2p") is True

            # 2. Click `group` in P2P menu -> opens Cross-Group Management Overview card merging all 4 groups!
            res_overview = orch.handle_card_action_sync(
                CardActionEvent(
                    operator_open_id="ou_test_admin",
                    open_message_id="om_card_p2p",
                    action_value=group_menu_entry[1],
                )
            )
            overview_card = res_overview["card"]["data"]
            assert "跨群权限" in _card_title(overview_card)
            overview_md = _card_md(overview_card)
            assert "Alpha Team" in overview_md
            assert "Beta Ops" in overview_md
            assert "Bot API Group" in overview_md
            assert "oc_test_sq" in overview_md
            assert "🚫 禁读本地" in overview_md
            ov_vals = _collect_button_values(overview_card)
            assert any(v.get("action") == "menu_back" for v in ov_vals)

            # 3. Click ⚙️ 配置该群 for Alpha Team -> opens policy card right inside P2P with ↩️ 返回群列表 + ⬅️ 返回指令面板!
            open_alpha = next(
                v
                for v in ov_vals
                if v.get("action") == "group_open" and v.get("target_chat_id") == "oc_test_alpha"
            )
            res_alpha = orch.handle_card_action_sync(
                CardActionEvent(
                    operator_open_id="ou_test_admin",
                    open_message_id="om_card_p2p",
                    action_value=open_alpha,
                )
            )
            alpha_card = res_alpha["card"]["data"]
            assert "群组策略配置" in _card_title(alpha_card)
            alpha_vals = _collect_button_values(alpha_card)
            assert any(v.get("action") == "group_list" for v in alpha_vals)
            assert any(v.get("action") == "menu_back" for v in alpha_vals)

            # 4. Click `file_scope = workspace_ro` -> updates SQLite & refreshes card with member-files button!
            set_ro_btn = next(
                v
                for v in alpha_vals
                if v.get("action") == "group_file_scope" and v.get("file_scope") == "workspace_ro"
            )
            res_ro = orch.handle_card_action_sync(
                CardActionEvent(operator_open_id="ou_test_admin", action_value=set_ro_btn)
            )
            assert res_ro["toast"]["type"] == "success"
            assert state_store.get_group_policy_override("oc_test_alpha")["file_scope"] == "workspace_ro"
            ro_card = res_ro["card"]["data"]
            assert "👁️ 仅看工作区" in _card_md(ro_card)
            ro_vals = _collect_button_values(ro_card)

            # 5. Click `default_member_can_use_local_files` toggle -> enables read-only workspace access for default members!
            toggle_mf = next(
                v
                for v in ro_vals
                if v.get("action") == "group_toggle"
                and v.get("field") == "default_member_can_use_local_files"
            )
            res_mf = orch.handle_card_action_sync(
                CardActionEvent(operator_open_id="ou_test_admin", action_value=toggle_mf)
            )
            assert res_mf["toast"]["type"] == "success"
            assert (
                state_store.get_group_policy_override("oc_test_alpha")[
                    "default_member_overrides"
                ]["can_use_local_files"]
                is True
            )

            # 6. Click `enforce_scope_for_admins` toggle -> turns off then back on!
            toggle_adm_scope = next(
                v
                for v in ro_vals
                if v.get("action") == "group_toggle"
                and v.get("field") == "enforce_scope_for_admins"
            )
            res_as = orch.handle_card_action_sync(
                CardActionEvent(operator_open_id="ou_test_admin", action_value=toggle_adm_scope)
            )
            assert res_as["toast"]["type"] == "success"
            assert (
                state_store.get_group_policy_override("oc_test_alpha")[
                    "enforce_scope_for_admins"
                ]
                is False
            )

            # 7. Click `workspace = proj` button -> binds group workspace in SQLite!
            ws_proj_btn = next(
                v
                for v in ro_vals
                if v.get("action") == "group_workspace" and v.get("workspace") == "proj"
            )
            res_ws = orch.handle_card_action_sync(
                CardActionEvent(operator_open_id="ou_test_admin", action_value=ws_proj_btn)
            )
            assert res_ws["toast"]["type"] == "success"
            assert state_store.get_group_policy_override("oc_test_alpha")["workspace"] == "proj"

            # 8. Click 👥 成员权限 from P2P card -> opens members card with ↩️ 返回群列表, then back to list, then back to P2P menu!
            role_list_btn = next(v for v in ro_vals if v.get("action") == "role_list")
            res_roles = orch.handle_card_action_sync(
                CardActionEvent(operator_open_id="ou_test_admin", action_value=role_list_btn)
            )
            roles_card = res_roles["card"]["data"]
            assert "群成员与权限管理" in _card_title(roles_card)
            roles_vals = _collect_button_values(roles_card)
            back_to_list = next(v for v in roles_vals if v.get("action") == "group_list")

            res_back_list = orch.handle_card_action_sync(
                CardActionEvent(operator_open_id="ou_test_admin", action_value=back_to_list)
            )
            assert "跨群权限" in _card_title(res_back_list["card"]["data"])

            back_to_menu = next(
                v
                for v in _collect_button_values(res_back_list["card"]["data"])
                if v.get("action") == "menu_back"
            )
            res_back_menu = orch.handle_card_action_sync(
                CardActionEvent(operator_open_id="ou_test_admin", action_value=back_to_menu)
            )
            back_menu_card = res_back_menu["card"]["data"]
            assert "快捷指令面板" in _card_title(back_menu_card)
            # Still P2P menu (has ⚙️ 群管理, NOT group-only 🛡️ 成员权限)!
            back_menu_cmds = {v.get("menu_cmd") for v in _collect_button_values(back_menu_card)}
            assert "group" in back_menu_cmds
            assert "role" not in back_menu_cmds

            # 9. SECURITY: Non-admin & cross-group admin callbacks REJECTED with 0 DB mutations!
            before_alpha = state_store.get_group_policy_override("oc_test_alpha")
            before_beta = state_store.get_group_policy_override("oc_test_beta")

            for bad_payload in (
                set_ro_btn,
                toggle_mf,
                toggle_adm_scope,
                ws_proj_btn,
                role_list_btn,
                back_to_list,
            ):
                rej = orch.handle_card_action_sync(
                    CardActionEvent(operator_open_id="ou_member_1", action_value=bad_payload)
                )
                assert rej["toast"]["type"] == "error"
                assert "仅管理员" in rej["toast"]["content"]
                assert "card" not in rej

            # Alpha's group admin CANNOT mutate Beta Ops via forged P2P callback!
            forged_beta = {
                "action": "group_file_scope",
                "target_chat_id": "oc_test_beta",
                "chat_id": "oc_test_beta",
                "file_scope": "unrestricted",
                "from_p2p": True,
            }
            rej_cross = orch.handle_card_action_sync(
                CardActionEvent(operator_open_id="ou_alpha_admin", action_value=forged_beta)
            )
            assert rej_cross["toast"]["type"] == "error"
            assert "仅管理员" in rej_cross["toast"]["content"]
            assert state_store.get_group_policy_override("oc_test_alpha") == before_alpha
            assert state_store.get_group_policy_override("oc_test_beta") == before_beta
        finally:
            await orch.stop()


# ---------------------------------------------------------------------------
# 3. Text Commands in Group and P2P (`/group ...` & `/group <name> ...`)
# ---------------------------------------------------------------------------


class TestGroupFileScopeTextCommands:
    async def test_group_and_p2p_text_subcommands(
        self,
        test_settings: Settings,
        tmp_path: Path,
        state_store: StateStore,
    ) -> None:
        settings, _ws_default, _ws_proj, custom_dir = _build_scope_settings(
            test_settings,
            tmp_path,
            groups={
                "oc_test_alpha": GroupPolicyConfig(name="Alpha Team", session_scope="chat"),
                "oc_test_beta": GroupPolicyConfig(name="Beta Ops", session_scope="chat"),
            },
        )
        client = _ScopeFakeFeishuClient(
            bot_chats=[
                {"chat_id": "oc_test_alpha", "name": "Alpha Team"},
                {"chat_id": "oc_test_beta", "name": "Beta Ops"},
            ]
        )
        docs = _DummyDocsService(settings)
        runner = _ScopeRecordingRunner(state_store)
        orch = BridgeOrchestrator(settings, client, docs, runner, state_store)
        await orch.start()
        try:
            # 1. Inside group text subcommands
            for idx, cmd in enumerate(
                [
                    "/group scope workspace_ro",
                    "/group ws proj",
                    f"/group paths {custom_dir}",
                    "/group admin-scope off",
                    "/group admin-scope on",
                    "/group member-files on",
                    "/group scope thread",  # backward compat: session_scope!
                ]
            ):
                await orch.handle_message(
                    _make_group_msg(
                        event_id=f"ev_tc_{idx}",
                        message_id=f"om_tc_{idx}",
                        text=f"@_user_1 {cmd}",
                    )
                )
                assert "群组策略配置" in _card_title(client.sent_messages[-1]["card"])

            rt_alpha = state_store.get_group_policy_override("oc_test_alpha")
            assert rt_alpha["file_scope"] == "workspace_ro"
            assert rt_alpha["workspace"] == "proj"
            assert rt_alpha["allowed_paths"] == [str(custom_dir.resolve())]
            assert rt_alpha["enforce_scope_for_admins"] is True
            assert rt_alpha["default_member_overrides"]["can_use_local_files"] is True
            assert rt_alpha["session_scope"] == "thread"

            # Reject sensitive path `/etc` with 0 DB mutations!
            await orch.handle_message(
                _make_group_msg(
                    event_id="ev_tc_badpath",
                    message_id="om_tc_badpath",
                    text="@_user_1 /group paths /etc",
                )
            )
            assert "失败" in _card_title(client.sent_messages[-1]["card"])
            assert state_store.get_group_policy_override("oc_test_alpha")["allowed_paths"] == [
                str(custom_dir.resolve())
            ]

            # Clear paths & workspace, set scope inherit
            for idx, cmd in enumerate(["/group paths clear", "/group ws clear", "/group scope inherit"]):
                await orch.handle_message(
                    _make_group_msg(
                        event_id=f"ev_clr_{idx}",
                        message_id=f"om_clr_{idx}",
                        text=f"@_user_1 {cmd}",
                    )
                )
                assert "群组策略配置" in _card_title(client.sent_messages[-1]["card"])

            rt_after_clr = state_store.get_group_policy_override("oc_test_alpha")
            assert rt_after_clr["allowed_paths"] == []
            assert rt_after_clr["workspace"] == ""
            assert rt_after_clr["file_scope"] == ""

            # 2. P2P `/group` overview & `/group <multi-word group name> ...` remote commands!
            await orch.handle_message(
                _make_p2p_msg(event_id="ev_p2p_list", message_id="om_p2p_list", text="/group")
            )
            assert "跨群权限" in _card_title(client.sent_messages[-1]["card"])

            for idx, cmd in enumerate(
                [
                    "/group Alpha Team scope workspace_ro",
                    "/group Alpha Team ws proj",
                    f"/group Alpha Team paths {custom_dir}",
                    "/group Alpha Team admin-scope on",
                    "/group Alpha Team member-files on",
                    "/group Beta Ops scope none",
                ]
            ):
                await orch.handle_message(
                    _make_p2p_msg(
                        event_id=f"ev_p2p_cmd_{idx}",
                        message_id=f"om_p2p_cmd_{idx}",
                        text=cmd,
                    )
                )
                card = client.sent_messages[-1]["card"]
                assert "群组策略配置" in _card_title(card)
                # P2P-opened group card has ↩️ 返回群列表 button!
                assert any(v.get("action") == "group_list" for v in _collect_button_values(card))

            rt_a2 = state_store.get_group_policy_override("oc_test_alpha")
            assert rt_a2["file_scope"] == "workspace_ro"
            assert rt_a2["workspace"] == "proj"
            assert rt_a2["allowed_paths"] == [str(custom_dir.resolve())]
            assert rt_a2["enforce_scope_for_admins"] is True
            assert rt_a2["default_member_overrides"]["can_use_local_files"] is True
            assert state_store.get_group_policy_override("oc_test_beta")["file_scope"] == "none"
        finally:
            await orch.stop()


# ---------------------------------------------------------------------------
# 4. Security Hardening Regressions (Defect 3a / 3b / 3c)
# ---------------------------------------------------------------------------


class TestSecurityHardeningRegressions:
    async def test_empty_operator_fail_closed_and_cold_goal_chat_scope_detection(
        self,
        test_settings: Settings,
        tmp_path: Path,
        state_store: StateStore,
    ) -> None:
        settings, _ws_default, ws_proj, _custom_dir = _build_scope_settings(
            test_settings,
            tmp_path,
            groups={
                "oc_yaml_group": GroupPolicyConfig(
                    name="YAML Chat Group",
                    session_scope="chat",
                    workspace="proj",
                    file_scope="workspace_ro",
                    enforce_scope_for_admins=True,
                ),
            },
        )
        # Seed a second group configured purely via P2P SQLite override (no chat_type:<cid> persisted!)
        state_store.set_group_policy_override(
            "oc_p2p_configured",
            {
                "file_scope": "workspace_ro",
                "workspace": "proj",
                "enforce_scope_for_admins": True,
            },
        )

        client = _ScopeFakeFeishuClient(
            bot_chats=[
                {"chat_id": "oc_yaml_group", "name": "YAML Chat Group"},
                {"chat_id": "oc_p2p_configured", "name": "P2P Configured Group"},
            ]
        )
        docs = _DummyDocsService(settings, client=client)
        runner = _ScopeRecordingRunner(state_store)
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
            # 3a. Empty/whitespace operator_open_id MUST fail closed on group_list & list_managed_groups_sync
            assert orch.command_handler.list_managed_groups_sync(actor_open_id="") == []
            assert orch.command_handler.list_managed_groups_sync(actor_open_id="   ") == []
            assert (
                len(
                    orch.command_handler.list_managed_groups_sync(
                        actor_open_id="",
                        allow_unfiltered=True,
                    )
                )
                >= 2
            )
            for empty_op in ("", "   "):
                res_list = orch.handle_card_action_sync(
                    CardActionEvent(
                        operator_open_id=empty_op,
                        chat_id="oc_test_p2p",
                        action_value={"action": "group_list", "from_p2p": True},
                    )
                )
                assert res_list["toast"]["type"] == "error"
                assert "card" not in res_list

            # 3b. Cold orchestrator with NO cached chat_type:<cid> MUST detect YAML & SQLite groups as group chats!
            assert state_store.get_runtime_setting("chat_type:oc_yaml_group") is None
            assert state_store.get_runtime_setting("chat_type:oc_p2p_configured") is None
            assert orch._is_group_chat_for_goal("oc_yaml_group", "oc_yaml_group", False) is True
            assert orch._is_group_chat_for_goal("oc_p2p_configured", "oc_p2p_configured", False) is True
            assert orch._is_group_chat_for_goal("oc_unknown_p2p", "oc_unknown_p2p", False) is False

            for cid in ("oc_yaml_group", "oc_p2p_configured"):
                goal = state_store.create_goal_task(
                    session_key=cid,
                    feishu_chat_id=cid,
                    requester_open_id="ou_test_admin",
                    goal_prompt="检查受限群状态",
                    task_kind="goal",
                    interval_seconds=300,
                )
                await orch._execute_goal_check(goal.goal_id)
                call = runner.calls[-1]
                assert call["file_access"].scope == "workspace_ro"
                assert call["file_access"].enforced_by_group is True
                assert call["file_access"].is_group_turn is True
                assert call["workspace_path"].resolve() == ws_proj.resolve()
                assert call["active_turn"].chat_type == "group"
                assert call["active_turn"].file_scope == "workspace_ro"
                # 3c. Restricted group goal prompt MUST NOT advertise local-conversation tools
                assert "<file_access_policy>" in call["prompt"]
                assert "send_to_local_conversation" not in call["prompt"]
                assert "list_local_conversations" not in call["prompt"]
        finally:
            await orch.stop()
